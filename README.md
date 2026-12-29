# Job Match Search

Semantic job search and resume-to-job matching, small enough to read in one sitting.

- **Search by meaning.** "help people find the right role for them" finds the *Talent Matching Engineer* posting even though they share no keywords.
- **Match a resume.** Ranks jobs for a candidate, respects their preferences (city, remote, internship or full-time, minimum pay) and says **why** each job was suggested.
- **Measured.** An eval compares it with keyword search (BM25) on 40 labelled queries.

Runs locally on CPU with an open embedding model. No API key.

```
$ python -m jobmatch match data/sample_resume.txt --type internship --min-stipend 50000 -k 3
0.879  J36  Text-to-SQL Engineer Intern @ Querybird  [Bengaluru / remote ok, internship, INR 60,000/mo]
       why: text similarity 0.83; you have 4 of 4 listed skills (python, llm, sql, postgresql)
0.776  J05  AI Agent Engineer Intern @ Loopwise  [Gurgaon / remote ok, internship, INR 75,000/mo]
       why: text similarity 0.79; you have 3 of 4 listed skills (python, llm, tool calling); not found: prompt engineering
0.742  J25  Conversational AI Intern @ Chatterbox  [Gurgaon, internship, INR 50,000/mo]
       why: text similarity 0.74; you have 3 of 4 listed skills (python, llm, rest apis); not found: prompt engineering
```

The 48 postings in [`data/jobs.json`](data/jobs.json) are made-up sample data. The companies are fictional.

## How it works

```
jobs.json ──► job text ──► embedding model ──► matrix of unit vectors (the index)
                                                        │
query / resume ──► embedding model ──► query vector ──► dot product = cosine similarity
                                                        │
                               preference filter ──► + skill overlap ──► ranked jobs + "why"
```

1. **Embed.** Each job becomes one piece of text (title, description, skills) and then a 384-number vector from [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5). Texts with similar meaning get vectors that point in similar directions. See [`jobmatch/embedder.py`](jobmatch/embedder.py).
2. **Index.** All job vectors are stacked into one NumPy matrix and scaled to length 1, so a single matrix-vector product gives the cosine similarity of a query against every job. See [`jobmatch/index.py`](jobmatch/index.py). At this size a plain matrix is faster and simpler than a vector database.
3. **Filter.** Preferences are hard constraints, applied before ranking. A remote job fits any city.
4. **Score.** `score = 0.7 * cosine similarity + 0.3 * share of the job's listed skills found in the resume`. Skills are matched as whole words, so `go` does not match `google` and `java` does not match `javascript`. See [`jobmatch/match.py`](jobmatch/match.py).
5. **Explain.** Every result shows the similarity, the skills that matched and the ones that did not.

## Eval: semantic vs keyword vs hybrid search

`python evals/run_eval.py` runs 40 labelled queries ([`evals/queries.json`](evals/queries.json)) through BM25 keyword search, through the embedding index, and through two ways of combining them.

| Queries | n | Method | recall@1 | recall@3 | recall@5 | MRR | nDCG@5 |
|---|---|---|---|---|---|---|---|
| Keyword-style ("kubernetes devops") | 12 | BM25 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| | | Semantic | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| | | Hybrid | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| | | Hybrid (RRF) | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| Paraphrased ("keep servers up and get paged when they break") | 28 | BM25 | 0.18 | 0.36 | 0.39 | 0.29 | 0.29 |
| | | Semantic | 0.68 | 0.89 | 1.00 | 0.81 | 0.85 |
| | | Hybrid | 0.61 | 1.00 | 1.00 | 0.77 | 0.82 |
| | | Hybrid (RRF) | 0.36 | 0.61 | 0.71 | 0.51 | 0.53 |
| All | 40 | BM25 | 0.42 | 0.55 | 0.57 | 0.50 | 0.50 |
| | | Semantic | 0.78 | 0.93 | 1.00 | 0.87 | 0.89 |
| | | Hybrid | 0.72 | 1.00 | 1.00 | 0.84 | 0.87 |
| | | Hybrid (RRF) | 0.55 | 0.72 | 0.80 | 0.66 | 0.67 |

*recall@k*: a relevant job is in the top k. *MRR*: mean of 1/rank of the first relevant job. *nDCG@5*: how close the top 5 is to the ideal order, where every relevant job comes first; it is the only column that rewards finding the second and third relevant job of a query that has several. A job that shares no word with the query counts as not found by BM25.

All four put a relevant job first when the query uses the posting's own words. Their nDCG@5 there differs only in how high the other relevant jobs of a query land. When the query describes the job in different words, keyword search finds a relevant job in the top 3 for 10 of the 28 queries and semantic search for 25 of them. Semantic search puts a relevant job first for 19 of the 28 and always has one in the top 5.

**Hybrid** (`search --hybrid`, [`jobmatch/hybrid.py`](jobmatch/hybrid.py)) scales both scores to run from 0 to 1 within a query and adds them, 80% meaning and 20% keywords. On this set it trades first places for top-3 places against plain semantic search: it gets the three queries semantic search missed into the top 3, and puts a relevant job first for two queries fewer (17 of 28 against 19). The 80/20 split was picked by hand on these same queries, so it is not evidence that hybrid is better.

**Hybrid (RRF)** (`search --hybrid --fusion rrf`) is reciprocal rank fusion: each job gets `1 / (60 + rank)` from its place in the semantic ranking and the same from its place in the keyword ranking, and the two are added. It needs no weight and no common scale. On this set it is clearly worse than the 80/20 mix on paraphrased queries (a relevant job in the top 3 for 17 of the 28, against 28). RRF gives both rankings an equal say, and on a paraphrase the keyword ranking is mostly noise. It is here as the standard alternative, not as the recommended setting.

`python evals/run_eval.py --misses` also lists, for each method, the queries with no relevant job in the top 3 and the rank where one did turn up. The BM25 list has 18 queries and the RRF list 11; these are the other two:

```
semantic: 3 of 40 queries have no relevant job in the top 3
     rank 5  check that an AI model gives correct answers
     rank 4  reply to users who write in when the product stops working
     rank 5  translate a programming language into instructions a processor runs

hybrid: 0 of 40 queries have no relevant job in the top 3
```

This is a small set written by the same person who wrote the postings, so read the numbers as a sanity check, not a benchmark.

## Quick start

```bash
git clone https://github.com/Shubhamnish1030/job-match-search.git
cd job-match-search
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m jobmatch index                      # embeds the jobs (downloads the ~130 MB model once)
python -m jobmatch search "make the search bar return better results"
python -m jobmatch search "train models" --type internship --location Pune   # same filters as match
python -m jobmatch search "kubernetes on call" --hybrid                       # mix in keyword matches
python -m jobmatch search "kubernetes on call" --hybrid --fusion rrf          # combine by rank instead of score
python -m jobmatch match data/sample_resume.txt --remote-only --type internship
python -m jobmatch match path/to/resume.pdf                                   # a PDF works too
python -m jobmatch search "work with data" --skill sql --skill python         # only jobs that list both skills
python -m jobmatch match data/sample_resume.txt --min-score 0.7               # hide weak matches
python -m jobmatch match data/sample_resume.txt --json > matches.json         # also works with search
python -m jobmatch show J05                                                   # one posting in full
python evals/run_eval.py                                                      # add --misses or --json
python evals/run_eval.py --queries my_queries.json                            # your own labelled queries
python -m pytest -q                           # offline tests (use a fake embedder)
```

## Example output

Real runs against the sample postings. The score is cosine similarity for `search`, and the 0.7 / 0.3 mix with skill overlap for `match`.

A query that shares no keyword with the posting it should find:

```
$ python -m jobmatch search "let blind users browse our site" -k 3
0.708  J40  Accessibility Engineer Intern @ Brightdesk  [Chennai / remote ok, internship, INR 32,000/mo]
0.528  J03  Frontend Developer Intern @ Pixelcart  [Remote, internship, INR 25,000/mo]
0.517  J06  Search Relevance Engineer @ Findly  [Bengaluru, full-time, INR 120,000/mo]
```

The same kind of query with filters:

```
$ python -m jobmatch search "turn what people say out loud into written words" -k 3 --type internship --remote-only
0.610  J37  Speech Recognition Engineer Intern @ Vaani Labs  [Hyderabad / remote ok, internship, INR 55,000/mo]
0.543  J13  NLP Research Intern @ Lexica  [Remote, internship, INR 50,000/mo]
0.536  J17  RAG Engineer Intern @ Docsmith  [Remote, internship, INR 60,000/mo]
```

Hybrid mode. Its scores are scaled within the query, so they are not comparable with the ones above:

```
$ python -m jobmatch search "kubernetes on call" --hybrid -k 3
0.954  J24  Kubernetes Operator Developer @ Stackfield  [Remote, full-time, INR 140,000/mo]
0.808  J08  Site Reliability Engineer @ Halcyon Cloud  [Hyderabad / remote ok, full-time, INR 150,000/mo]
0.725  J07  DevOps Intern @ Stackfield  [Pune, internship, INR 30,000/mo]
```

Matching the sample resume. `-k 5` was asked for, but only four remote jobs score 0.7 or more:

```
$ python -m jobmatch match data/sample_resume.txt --remote-only --min-score 0.7 -k 5
0.879  J36  Text-to-SQL Engineer Intern @ Querybird  [Bengaluru / remote ok, internship, INR 60,000/mo]
       why: text similarity 0.83; you have 4 of 4 listed skills (python, llm, sql, postgresql)
0.776  J05  AI Agent Engineer Intern @ Loopwise  [Gurgaon / remote ok, internship, INR 75,000/mo]
       why: text similarity 0.79; you have 3 of 4 listed skills (python, llm, tool calling); not found: prompt engineering
0.738  J09  Database Engineer @ Shardline  [Remote, full-time, INR 160,000/mo]
       why: text similarity 0.73; you have 3 of 4 listed skills (mysql, go, sql); not found: distributed systems
0.715  J29  MLOps Engineer @ Kestrel AI  [Gurgaon / remote ok, full-time, INR 135,000/mo]
       why: text similarity 0.70; you have 3 of 4 listed skills (python, docker, kubernetes); not found: mlflow
```

One posting in full, by the id shown in front of each result. This does not load the model:

```
$ python -m jobmatch show J05
J05  AI Agent Engineer Intern @ Loopwise  [Gurgaon / remote ok, internship, INR 75,000/mo]
Skills: python, llm, tool calling, prompt engineering
Build LLM agents that plan steps, call tools and recover from errors. You will write evaluation suites that measure whether the agent completes real tasks.
```

JSON for scripts:

```
$ python -m jobmatch search "study genes with code" -k 1 --json
[
  {
    "score": 0.729,
    "job": {
      "id": "J32",
      "title": "Bioinformatics Intern",
      "company": "Genoma",
      "location": "Hyderabad",
      "remote": false,
      "type": "internship",
      "stipend": 30000,
      "skills": [
        "python",
        "r",
        "genomics",
        "statistics"
      ],
      "description": "Analyse DNA sequencing data. Run alignment pipelines, clean results and plot findings for lab scientists."
    }
  }
]
```

## Layout

```
data/jobs.json         the sample postings
data/sample_resume.txt a short resume to try `match` with
jobmatch/data.py       load the postings, turn one into the text that gets embedded
jobmatch/embedder.py   text -> unit vector (fastembed, ONNX on CPU)
jobmatch/index.py      build / save / load / cosine search
jobmatch/match.py      preferences, skill overlap, scoring, explanations
jobmatch/resume.py     read a resume from a text file or a PDF
jobmatch/keyword.py    BM25 keyword search (eval baseline, and half of hybrid)
jobmatch/hybrid.py     semantic + keyword search combined: weighted scores or reciprocal rank fusion
jobmatch/__main__.py   CLI
evals/queries.json     labelled queries: a query and the ids of the jobs that answer it
evals/run_eval.py      the comparison script
tests/                 offline unit tests (tests/fakes.py holds the fake embedder they use)
jobs_index.npz         the saved index; made on first use, not in git, rebuilt when the postings change
```

## Limits and next steps

- Skill matching is exact text plus a short hand-written list of other spellings (`ALIASES` in [`jobmatch/match.py`](jobmatch/match.py): "Postgres" counts as `postgresql`, "k8s" as `kubernetes`). A skill written any other way is not found.
- The 0.7 / 0.3 weights are hand-picked, not learned.
- PDF resumes need a text layer. A scanned image has no text to read, and there is no OCR.
- Next: a cross-encoder re-ranker on the top results, a fuller skill synonym list, and an LLM-written explanation.

## License

MIT
