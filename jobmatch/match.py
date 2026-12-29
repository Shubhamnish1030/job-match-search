"""Match a candidate to jobs: preference filters + semantic score + skill overlap."""
import re
from dataclasses import dataclass

SEMANTIC_WEIGHT = 0.7
SKILL_WEIGHT = 0.3

# Other ways a resume may spell a skill. The key is the name the postings use.
ALIASES = {
    "postgresql": ["postgres"],
    "kubernetes": ["k8s"],
    "go": ["golang"],
    "node.js": ["nodejs"],
    "rest apis": ["rest api"],
    "javascript": ["js"],
    "typescript": ["ts"],
    "react": ["reactjs"],
    "c++": ["cpp"],
    "c#": ["csharp", "c sharp"],
    "ci/cd": ["cicd", "ci cd", "continuous integration"],
    "a/b testing": ["ab testing", "a/b tests", "split testing"],
    "power bi": ["powerbi"],
    "spring boot": ["springboot"],
    "nlp": ["natural language processing"],
    "rag": ["retrieval augmented generation", "retrieval-augmented generation"],
    "asr": ["speech recognition", "speech to text", "speech-to-text"],
    "aws": ["amazon web services"],
    "llm": ["llms", "large language model", "large language models"],
}


# Older or alternative names of the cities the postings use.
CITY_ALIASES = {
    "bangalore": "bengaluru",
    "gurugram": "gurgaon",
    "bombay": "mumbai",
    "madras": "chennai",
}


def canonical_city(name):
    """A city name in lowercase, with an older name turned into the one the postings use ('Bangalore' -> 'bengaluru')."""
    name = " ".join(name.lower().split())
    return CITY_ALIASES.get(name, name)


def canonical_skill(name):
    """The name the postings use for a skill: lowercase, and with an alias turned into its key ('k8s' -> 'kubernetes')."""
    name = " ".join(name.lower().split())
    for skill, other_spellings in ALIASES.items():
        if name in other_spellings:
            return skill
    return name


@dataclass
class Preferences:
    """Hard constraints. A job that breaks one is never shown."""
    location: str | None = None   # city the candidate will work from
    remote_only: bool = False
    job_type: str | None = None   # "internship" or "full-time"
    min_stipend: int = 0          # INR per month
    skills: tuple = ()            # skills the job must list, all of them; an alias such as "k8s" is fine

    def allows(self, job):
        """True if the job breaks none of the constraints."""
        if self.remote_only and not job["remote"]:
            return False
        if self.location and not job["remote"] and job["location"].lower() != canonical_city(self.location):
            return False
        if self.job_type and job["type"] != self.job_type:
            return False
        if job["stipend"] < self.min_stipend:
            return False
        if self.skills:
            listed = {s.lower() for s in job["skills"]}
            if any(canonical_skill(wanted) not in listed for wanted in self.skills):
                return False
        return True


def has_skill(text, skill):
    """True if the skill appears in the text as a whole word.

    'go' must not match 'google', 'c' must not match 'c++' or 'c#', and
    'js' must not match the end of 'node.js'.
    """
    before = r"(?<![a-z0-9])(?<![a-z0-9]\.)"   # no letter or digit right before the skill, nor "x." as in node.js
    after = r"(?![a-z0-9+#])"   # no letter, digit, + or # right after it
    return re.search(before + re.escape(skill.lower()) + after, text.lower()) is not None


def mentions_skill(text, skill):
    """True if the text names the skill, by the posting's spelling or one listed in ALIASES."""
    spellings = [skill] + ALIASES.get(skill.lower(), [])
    return any(has_skill(text, spelling) for spelling in spellings)


def skill_overlap(resume_text, job):
    """Split the job's skills into (found in the resume, not found), keeping the posting's order."""
    matched = [s for s in job["skills"] if mentions_skill(resume_text, s)]
    missing = [s for s in job["skills"] if s not in matched]
    return matched, missing


def match(resume_text, index, embedder, prefs=None, k=5, query_text=None):
    """Rank jobs for a candidate. Returns dicts with the score broken down.

    The similarity is measured against `query_text` when it is given (for example
    a summary of the resume), otherwise against the whole resume. Skills are
    always looked for in the whole resume.
    """
    prefs = prefs or Preferences()
    similarities = index.scores(embedder.embed_query(query_text or resume_text))
    results = []
    for job, similarity in zip(index.jobs, similarities):
        if not prefs.allows(job):
            continue
        matched, missing = skill_overlap(resume_text, job)
        coverage = len(matched) / len(job["skills"]) if job["skills"] else 0.0
        score = SEMANTIC_WEIGHT * float(similarity) + SKILL_WEIGHT * coverage
        results.append({
            "job": job,
            "score": round(score, 4),
            "similarity": round(float(similarity), 4),
            "matched_skills": matched,
            "missing_skills": missing,
        })
    results.sort(key=lambda r: -r["score"])
    return results[:max(k, 0)]  # a negative k would otherwise cut from the wrong end


def explain(result):
    """One plain sentence on why this job was suggested."""
    job, matched, missing = result["job"], result["matched_skills"], result["missing_skills"]
    parts = [f"text similarity {result['similarity']:.2f}"]
    if matched:
        parts.append(f"you have {len(matched)} of {len(job['skills'])} listed skills ({', '.join(matched)})")
    else:
        parts.append("none of the listed skills appear in your resume")
    if missing:
        parts.append(f"not found: {', '.join(missing)}")
    return "; ".join(parts)


def skill_gaps(results):
    """The skills the matched jobs ask for that the resume lacks, most often asked for first.

    `results` is what match() returns. Gives a list of
    {"skill": ..., "count": ..., "jobs": [ids]}; skills asked for equally
    often stay in the order they were first seen.
    """
    wanted_by = {}
    for r in results:
        for skill in r["missing_skills"]:
            wanted_by.setdefault(skill, []).append(r["job"]["id"])
    gaps = [{"skill": skill, "count": len(ids), "jobs": ids} for skill, ids in wanted_by.items()]
    gaps.sort(key=lambda g: -g["count"])  # stable: ties keep first-seen order
    return gaps
