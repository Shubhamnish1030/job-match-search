"""Loading job postings and turning them into text for embedding."""
import json
from pathlib import Path

DEFAULT_JOBS = Path(__file__).resolve().parent.parent / "data" / "jobs.json"


def load_jobs(path=DEFAULT_JOBS):
    """The postings as a list of dicts, in file order. Defaults to data/jobs.json."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def job_text(job):
    """The text that represents a job in the index."""
    skills = ", ".join(job["skills"])
    return f"{job['title']}. {job['description']} Skills: {skills}."
