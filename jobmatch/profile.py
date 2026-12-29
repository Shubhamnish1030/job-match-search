"""What a resume says about a candidate, read with plain text rules (no model, standard library only)."""
from .match import mentions_skill


def known_skills(jobs):
    """Every skill some posting lists, each once, in the order they first appear."""
    seen = {}
    for job in jobs:
        for skill in job["skills"]:
            seen.setdefault(skill.lower(), None)
    return list(seen)


def extract_skills(text, jobs):
    """The skills from the postings that the resume names, by the posting's spelling or an alias.

    Only skills that some posting lists can be found: the postings are the vocabulary.
    """
    return [skill for skill in known_skills(jobs) if mentions_skill(text, skill)]
