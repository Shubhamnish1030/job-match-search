"""Offline tests. A fake embedder (word counts) replaces the real model."""
import numpy as np
import pytest

from fakes import FakeEmbedder
from jobmatch.data import job_text, load_jobs
from jobmatch.embedder import normalize
from jobmatch.index import JobIndex, top_k
from jobmatch.keyword import BM25, tokenize
from jobmatch.match import ALIASES, CITY_ALIASES, SEMANTIC_WEIGHT, SKILL_WEIGHT, Preferences, canonical_city, canonical_skill, explain, has_skill, match, mentions_skill, skill_gaps, skill_overlap


@pytest.fixture(scope="module")
def jobs():
    return load_jobs()


@pytest.fixture(scope="module")
def embedder(jobs):
    return FakeEmbedder([job_text(j) for j in jobs])


@pytest.fixture(scope="module")
def index(jobs, embedder):
    return JobIndex.build(jobs, embedder)


def test_jobs_are_well_formed(jobs):
    assert len({j["id"] for j in jobs}) == len(jobs)
    for j in jobs:
        assert j["type"] in {"internship", "full-time"}
        assert j["skills"] and j["description"]


def test_normalize_gives_unit_vectors():
    out = normalize([[3.0, 4.0], [0.0, 0.0]])
    assert np.allclose(out[0], [0.6, 0.8])
    assert np.allclose(out[1], [0.0, 0.0])  # zero vector must not divide by zero


def test_search_ranks_exact_text_first(index, embedder, jobs):
    target = jobs[5]
    results = index.search(embedder.embed_query(job_text(target)), k=3)
    assert results[0][0]["id"] == target["id"]
    assert results[0][1] == pytest.approx(1.0, abs=1e-5)
    assert [s for _, s in results] == sorted((s for _, s in results), reverse=True)


def test_search_respects_allowed_ids(index, embedder):
    results = index.search(embedder.embed_query("python"), k=5, allowed={"J01", "J02"})
    assert {job["id"] for job, _ in results} <= {"J01", "J02"}


def test_search_keeps_jobs_with_equal_scores_in_file_order():
    jobs = [{"id": f"J{n:02d}"} for n in range(1, 41)]
    same = JobIndex(jobs, np.ones((40, 2), dtype=np.float32))  # every job scores the same
    results = same.search(np.array([1.0, 0.0]), k=5)
    assert [job["id"] for job, _ in results] == ["J01", "J02", "J03", "J04", "J05"]


def test_similar_ranks_the_other_jobs_and_leaves_out_the_job_itself(index):
    results = index.similar("J07", k=3)  # DevOps Intern: linux, docker, kubernetes, ci/cd
    ids = [job["id"] for job, _ in results]
    assert len(ids) == 3 and "J07" not in ids
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True) and scores[0] > 0
    assert set(results[0][0]["skills"]) & {"linux", "docker", "kubernetes", "ci/cd"}  # the nearest shares a skill


def test_similar_respects_allowed_ids_and_never_returns_the_job_itself(index):
    assert [job["id"] for job, _ in index.similar("J07", k=5, allowed={"J01", "J07"})] == ["J01"]
    assert len(index.similar("J07", k=500)) == len(index.jobs) - 1


def test_similar_raises_for_an_unknown_id(index):
    with pytest.raises(KeyError):
        index.similar("J999")


def test_top_k_sorts_cuts_and_filters():
    jobs = [{"id": "A"}, {"id": "B"}, {"id": "C"}, {"id": "D"}]
    scores = [0.1, 0.9, 0.5, 0.7]
    assert [(job["id"], score) for job, score in top_k(jobs, scores, k=2)] == [("B", 0.9), ("D", 0.7)]
    assert [job["id"] for job, _ in top_k(jobs, scores, k=10)] == ["B", "D", "C", "A"]  # k larger than the list
    assert [job["id"] for job, _ in top_k(jobs, scores, k=2, allowed={"A", "C", "D"})] == ["D", "C"]
    assert top_k(jobs, scores, k=2, allowed=set()) == []


def test_top_k_of_zero_or_less_is_empty():
    jobs = [{"id": "A"}, {"id": "B"}]
    assert top_k(jobs, [0.1, 0.9], k=0) == []
    assert top_k(jobs, [0.1, 0.9], k=-1) == []


def test_index_save_and_load_roundtrip(index, jobs, tmp_path):
    path = tmp_path / "index.npz"
    index.save(path)
    loaded = JobIndex.load(path, jobs)
    assert [j["id"] for j in loaded.jobs] == [j["id"] for j in index.jobs]
    assert np.allclose(loaded.vectors, index.vectors)


def test_index_load_rejects_stale_index(index, jobs, tmp_path):
    path = tmp_path / "index.npz"
    index.save(path)
    with pytest.raises(ValueError):
        JobIndex.load(path, jobs[:-1])


def test_index_load_rejects_an_index_built_before_a_job_was_edited(index, jobs, tmp_path):
    path = tmp_path / "index.npz"
    index.save(path)
    edited = [dict(job) for job in jobs]
    edited[0]["description"] = "A completely different job now."
    with pytest.raises(ValueError, match="out of date"):
        JobIndex.load(path, edited)


def test_index_load_rejects_a_file_saved_without_a_fingerprint(index, jobs, tmp_path):
    path = tmp_path / "index.npz"
    np.savez(path, vectors=index.vectors, ids=np.array([j["id"] for j in jobs]))  # the old file format
    with pytest.raises(ValueError, match="out of date"):
        JobIndex.load(path, jobs)


@pytest.mark.parametrize("how", ["empty", "cut off", "not an index"])
def test_index_load_rejects_a_damaged_file(index, jobs, tmp_path, how):
    path = tmp_path / "index.npz"
    index.save(path)
    if how == "empty":
        path.write_bytes(b"")
    elif how == "cut off":
        path.write_bytes(path.read_bytes()[:200])
    else:
        np.savez(path, something_else=np.zeros(3))
    with pytest.raises(ValueError, match="damaged"):
        JobIndex.load(path, jobs)


def test_has_skill_matches_whole_words_only():
    assert has_skill("I write Go and Python", "go")
    assert not has_skill("I use Google Sheets", "go")
    assert has_skill("C++ and C# experience", "c++")
    assert not has_skill("JavaScript developer", "java")
    assert has_skill("built CI/CD pipelines", "ci/cd")


def test_has_skill_does_not_mistake_c_plus_plus_or_c_sharp_for_c():
    assert not has_skill("C++ and C# experience", "c")
    assert has_skill("C++ and C# experience", "c#")
    assert has_skill("Embedded C, RTOS", "c")
    assert has_skill("I write C.", "c")
    assert has_skill("C/C++ firmware", "c") and has_skill("C/C++ firmware", "c++")


def test_has_skill_does_not_find_a_skill_in_the_tail_of_a_dotted_name():
    assert not has_skill("Node.js services", "js")
    assert not has_skill("built with React.js", "js")
    assert has_skill("Plain JS, no framework.", "js")
    assert has_skill("Node.js services", "node.js")
    assert has_skill("I like Go. Python too.", "python")  # a sentence end is not a dotted name


def test_js_and_ts_count_as_javascript_and_typescript():
    assert mentions_skill("Frontend in JS and TS", "javascript")
    assert mentions_skill("Frontend in JS and TS", "typescript")
    assert mentions_skill("ReactJS dashboards", "react") and mentions_skill("React.js dashboards", "react")
    assert not mentions_skill("Node.js services", "javascript")  # node.js is its own skill
    assert not mentions_skill("ran the tests", "typescript")


@pytest.mark.parametrize("text, skill", [
    ("Trained natural language processing models", "nlp"),
    ("Built a retrieval-augmented generation chatbot", "rag"),
    ("Fine-tuned large language models", "llm"),
    ("Speech-to-text for call recordings", "asr"),
    ("Deployed on Amazon Web Services", "aws"),
    ("Set up continuous integration", "ci/cd"),
    ("Firmware in CPP", "c++"),
    ("Unity scripts in C Sharp", "c#"),
    ("Ran AB testing on the checkout page", "a/b testing"),
    ("PowerBI reports", "power bi"),
])
def test_a_skill_written_out_in_full_or_run_together_still_counts(text, skill):
    assert mentions_skill(text, skill)
    assert not has_skill(text, skill)  # found through ALIASES, not by the posting's spelling


def test_skill_overlap_splits_matched_and_missing():
    job = {"skills": ["python", "docker", "spark"]}
    matched, missing = skill_overlap("Python services in Docker", job)
    assert matched == ["python", "docker"]
    assert missing == ["spark"]


def test_mentions_skill_accepts_the_other_spellings_in_aliases():
    assert mentions_skill("Postgres and K8s in production", "postgresql")
    assert mentions_skill("Postgres and K8s in production", "kubernetes")
    assert mentions_skill("Golang services", "go")
    assert mentions_skill("Built a REST API", "rest apis")
    assert mentions_skill("PostgreSQL 16", "postgresql")  # the posting's own spelling still works
    assert not mentions_skill("Golang services", "kubernetes")
    assert not mentions_skill("I use Google Sheets", "go")  # aliases are whole words too


def test_skill_overlap_counts_an_alias_as_matched():
    job = {"skills": ["postgresql", "kubernetes", "spark"]}
    matched, missing = skill_overlap("Ran Postgres on k8s", job)
    assert matched == ["postgresql", "kubernetes"]  # reported under the posting's name
    assert missing == ["spark"]


def test_every_alias_is_for_a_skill_some_posting_lists(jobs):
    listed = {skill for job in jobs for skill in job["skills"]}
    assert set(ALIASES) <= listed


def test_preferences_filter():
    onsite = {"remote": False, "location": "Pune", "type": "internship", "stipend": 30000}
    remote = {"remote": True, "location": "Remote", "type": "full-time", "stipend": 90000}
    assert Preferences().allows(onsite) and Preferences().allows(remote)
    assert not Preferences(remote_only=True).allows(onsite)
    assert Preferences(location="pune").allows(onsite)
    assert not Preferences(location="Mumbai").allows(onsite)
    assert Preferences(location="Mumbai").allows(remote)  # remote jobs fit any city
    assert not Preferences(job_type="full-time").allows(onsite)
    assert not Preferences(min_stipend=50000).allows(onsite)


def test_preferences_stipend_equal_to_the_minimum_is_allowed():
    job = {"remote": False, "location": "Pune", "type": "internship", "stipend": 30000}
    assert Preferences(min_stipend=30000).allows(job)
    assert not Preferences(min_stipend=30001).allows(job)


def test_preferences_remote_job_tied_to_a_city_fits_any_location():
    # "remote ok" postings keep their office city in `location`
    job = {"remote": True, "location": "Gurgaon", "type": "internship", "stipend": 30000}
    assert Preferences(location="Chennai").allows(job)
    assert Preferences(location="Chennai", remote_only=True).allows(job)


def test_preferences_must_all_hold_at_once():
    job = {"remote": False, "location": "Pune", "type": "internship", "stipend": 30000}
    assert Preferences(location="Pune", job_type="internship", min_stipend=30000).allows(job)
    assert not Preferences(location="Pune", job_type="full-time", min_stipend=30000).allows(job)
    assert not Preferences(location="Pune", job_type="internship", remote_only=True).allows(job)
    assert not Preferences(location="Pune", job_type="internship", min_stipend=40000).allows(job)


def test_preferences_can_require_skills():
    job = {"remote": True, "location": "Remote", "type": "full-time", "stipend": 90000, "skills": ["python", "sql"]}
    assert Preferences(skills=("python",)).allows(job)
    assert Preferences(skills=("SQL", " python ")).allows(job)  # case and spaces do not matter
    assert not Preferences(skills=("python", "go")).allows(job)  # every skill asked for must be listed
    assert not Preferences(skills=("py",)).allows(job)  # part of a skill name is not enough


def test_canonical_city_turns_an_older_name_into_the_current_one():
    assert canonical_city("Bangalore") == "bengaluru"
    assert canonical_city(" Gurugram ") == "gurgaon"
    assert canonical_city("Pune") == "pune"


def test_every_city_alias_points_at_a_city_some_posting_is_in(jobs):
    assert set(CITY_ALIASES.values()) <= {job["location"].lower() for job in jobs}


def test_preferences_location_accepts_an_older_city_name():
    job = {"location": "Bengaluru", "remote": False, "type": "full-time", "stipend": 1, "skills": []}
    assert Preferences(location="Bangalore").allows(job)
    assert not Preferences(location="Bombay").allows(job)


def test_canonical_skill_turns_an_alias_into_the_postings_name():
    assert canonical_skill("K8s") == "kubernetes"
    assert canonical_skill(" Postgres ") == "postgresql"
    assert canonical_skill("REST  API") == "rest apis"  # extra spaces do not matter
    assert canonical_skill("Python") == "python"
    assert canonical_skill("cobol") == "cobol"  # unknown names pass through


def test_preferences_accept_an_alias_for_a_required_skill():
    job = {"location": "Pune", "remote": False, "type": "full-time", "stipend": 1, "skills": ["kubernetes", "postgresql"]}
    assert Preferences(skills=("k8s", "Postgres")).allows(job)
    assert not Preferences(skills=("k8s", "golang")).allows(job)


def test_match_applies_preferences_and_sorts(index, embedder):
    prefs = Preferences(job_type="internship", min_stipend=50000)
    results = match("python llm sql agent", index, embedder, prefs, k=50)
    assert results
    assert all(r["job"]["type"] == "internship" and r["job"]["stipend"] >= 50000 for r in results)
    assert [r["score"] for r in results] == sorted((r["score"] for r in results), reverse=True)


def test_skill_overlap_raises_the_score(index, embedder):
    with_skill = match("kubernetes go controllers databases", index, embedder, k=50)
    top = with_skill[0]
    assert top["job"]["id"] == "J24"
    assert top["missing_skills"] == []
    assert top["score"] > 0.7 * top["similarity"]  # the skill term added something


TWO_JOBS = [
    {"id": "A", "remote": True, "location": "Remote", "type": "internship", "stipend": 10000,
     "skills": ["python", "sql", "spark", "airflow"]},
    {"id": "B", "remote": True, "location": "Remote", "type": "internship", "stipend": 10000, "skills": []},
]


class OneVectorEmbedder:
    """Every text gets the same vector, so the similarities below are known in advance."""

    def embed_query(self, text):
        return np.array([1.0, 0.0], dtype=np.float32)


def test_match_score_is_the_weighted_sum_of_similarity_and_skill_coverage():
    index = JobIndex(TWO_JOBS, np.array([[0.5, 0.0], [0.6, 0.0]], dtype=np.float32))  # similarity 0.5 and 0.6
    by_id = {r["job"]["id"]: r for r in match("Python and SQL", index, OneVectorEmbedder())}
    assert by_id["A"]["similarity"] == pytest.approx(0.5)
    assert by_id["A"]["matched_skills"] == ["python", "sql"]  # 2 of 4 skills: coverage 0.5
    assert by_id["A"]["score"] == pytest.approx(SEMANTIC_WEIGHT * 0.5 + SKILL_WEIGHT * 0.5, abs=1e-4)
    assert SEMANTIC_WEIGHT + SKILL_WEIGHT == pytest.approx(1.0)


def test_match_scores_a_job_without_listed_skills_on_similarity_alone():
    index = JobIndex(TWO_JOBS, np.array([[0.5, 0.0], [0.6, 0.0]], dtype=np.float32))
    by_id = {r["job"]["id"]: r for r in match("Python and SQL", index, OneVectorEmbedder())}
    assert by_id["B"]["matched_skills"] == [] and by_id["B"]["missing_skills"] == []
    assert by_id["B"]["score"] == pytest.approx(SEMANTIC_WEIGHT * 0.6, abs=1e-4)  # no division by zero


def test_match_lets_skill_coverage_overtake_a_slightly_higher_similarity():
    index = JobIndex(TWO_JOBS, np.array([[0.5, 0.0], [0.6, 0.0]], dtype=np.float32))
    results = match("Python and SQL", index, OneVectorEmbedder())
    assert [r["job"]["id"] for r in results] == ["A", "B"]  # 0.50 against 0.42


def test_match_measures_similarity_against_query_text_but_finds_skills_in_the_resume(index, embedder):
    resume = "I know Python and SQL."
    plain = match(resume, index, embedder, k=50)
    focused = match(resume, index, embedder, k=50, query_text="kubernetes go controllers")
    assert focused[0]["job"]["id"] != plain[0]["job"]["id"]
    assert max(focused, key=lambda r: r["similarity"])["job"]["id"] == "J24"  # the query text decides similarity
    skills = {r["job"]["id"]: r["matched_skills"] for r in plain}
    assert {r["job"]["id"]: r["matched_skills"] for r in focused} == skills  # the resume decides skills


def test_match_returns_nothing_when_no_job_fits(index, embedder):
    assert match("python", index, embedder, Preferences(min_stipend=10**9)) == []


def test_match_with_k_of_zero_or_less_returns_nothing(index, embedder):
    assert match("python", index, embedder, k=0) == []
    assert match("python", index, embedder, k=-1) == []


def test_skill_gaps_counts_missing_skills_most_wanted_first():
    results = [
        {"job": {"id": "A"}, "missing_skills": ["docker", "go"]},
        {"job": {"id": "B"}, "missing_skills": ["go"]},
        {"job": {"id": "C"}, "missing_skills": []},
        {"job": {"id": "D"}, "missing_skills": ["rust", "go"]},
    ]
    assert skill_gaps(results) == [
        {"skill": "go", "count": 3, "jobs": ["A", "B", "D"]},
        {"skill": "docker", "count": 1, "jobs": ["A"]},  # ties stay in first-seen order
        {"skill": "rust", "count": 1, "jobs": ["D"]},
    ]


def test_skill_gaps_of_no_results_or_no_missing_skill_is_empty():
    assert skill_gaps([]) == []
    assert skill_gaps([{"job": {"id": "A"}, "missing_skills": []}]) == []


def test_explain_mentions_matched_and_missing():
    result = {
        "job": {"skills": ["python", "spark"]},
        "similarity": 0.5,
        "matched_skills": ["python"],
        "missing_skills": ["spark"],
    }
    text = explain(result)
    assert "1 of 2" in text and "python" in text and "not found: spark" in text


def test_explain_when_no_listed_skill_is_in_the_resume():
    result = {
        "job": {"skills": ["python", "spark"]},
        "similarity": 0.412,
        "matched_skills": [],
        "missing_skills": ["python", "spark"],
    }
    assert explain(result) == (
        "text similarity 0.41; none of the listed skills appear in your resume; not found: python, spark"
    )


def test_explain_when_every_listed_skill_is_in_the_resume():
    result = {
        "job": {"skills": ["python", "spark"]},
        "similarity": 0.8,
        "matched_skills": ["python", "spark"],
        "missing_skills": [],
    }
    assert explain(result) == "text similarity 0.80; you have 2 of 2 listed skills (python, spark)"


def test_bm25_prefers_documents_with_query_terms():
    bm25 = BM25(["python backend api", "react frontend", "python python data"])
    scores = bm25.scores("python")
    assert scores[1] == 0
    assert scores[0] > 0 and scores[2] > 0
    assert bm25.scores("unknownword") == [0, 0, 0]


def test_tokenize_empty_and_punctuation_only():
    assert tokenize("") == []
    assert tokenize("   \n\t ") == []
    assert tokenize("... /// !!! ???") == []


def test_tokenize_keeps_symbols_that_are_part_of_a_skill():
    assert tokenize("C++, C#, Node.js and CI/CD.") == ["c++", "c#", "node.js", "and", "ci/cd"]
    assert tokenize("End of sentence. Next/") == ["end", "of", "sentence", "next"]


def test_tokenize_lowercases_and_drops_other_punctuation():
    assert tokenize("Python (3.12) & SQL!") == ["python", "3.12", "sql"]


def test_bm25_empty_query_scores_nothing():
    bm25 = BM25(["python backend api", "react frontend"])
    assert bm25.scores("") == [0.0, 0.0]
    assert bm25.scores("?!, ...") == [0.0, 0.0]


def test_bm25_ignores_unknown_words_next_to_known_ones():
    bm25 = BM25(["python backend api", "react frontend"])
    assert bm25.scores("zzz qqq") == [0.0, 0.0]
    assert bm25.scores("python zzz") == bm25.scores("python")


def test_bm25_query_punctuation_does_not_change_the_score():
    bm25 = BM25(["python backend api", "react frontend"])
    assert bm25.scores("Python, backend!") == bm25.scores("python backend")


def test_bm25_with_no_documents_or_an_empty_document():
    assert BM25([]).scores("python") == []
    scores = BM25(["", "python"]).scores("python")
    assert scores[0] == 0.0 and scores[1] > 0
