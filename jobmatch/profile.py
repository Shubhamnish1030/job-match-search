"""What a resume says about a candidate, read with plain text rules (no model, standard library only)."""
import re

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


YEARS = re.compile(r"(?<![\d.])(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:years?|yrs?)\b(?!\s*-?\s*old)", re.IGNORECASE)
MONTHS = re.compile(r"(?<![\d./])(\d{1,3})\s*\+?\s*months?\b(?!\s*-?\s*old)", re.IGNORECASE)


def stated_years(text):
    """The longest stretch of time the resume states in words, in years, or None if it states none.

    "3+ years of experience" gives 3.0 and "18 months" gives 1.5. Of several figures
    the largest wins, since a resume tends to give a total next to shorter stints.
    Ages ("21 years old") and words such as "third-year" are not counted.
    """
    found = [float(n) for n in YEARS.findall(text)]
    found += [int(n) / 12 for n in MONTHS.findall(text)]
    return round(max(found), 1) if found else None
