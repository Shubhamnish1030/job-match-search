"""What a resume says about a candidate, read with plain text rules (no model, standard library only)."""
import re
from dataclasses import dataclass
from datetime import date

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


# Headings a resume commonly uses, and the section name each one stands for.
HEADINGS = {
    "summary": "summary", "objective": "summary", "profile": "summary", "about": "summary", "about me": "summary",
    "experience": "experience", "work experience": "experience", "professional experience": "experience",
    "employment": "experience", "work history": "experience", "internships": "experience",
    "education": "education", "academics": "education",
    "skills": "skills", "technical skills": "skills",
    "projects": "projects", "personal projects": "projects",
}


def split_sections(text):
    """The resume's lines grouped under its headings, as {section name: [lines]}.

    A heading is a line that holds nothing but a word from HEADINGS, in any case,
    with or without a colon or markdown '#'. Lines before the first heading go
    under "top". A resume with no headings is one "top" section.
    """
    sections = {"top": []}
    current = "top"
    for line in text.splitlines():
        label = line.strip().strip("#:").strip().lower()
        if label in HEADINGS:
            current = HEADINGS[label]
            sections.setdefault(current, [])
        elif line.strip():
            sections[current].append(line.strip())
    return {name: lines for name, lines in sections.items() if lines or name != "top"}


MONTH_NUMBERS = {name: i + 1 for i, name in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
_MONTH = r"(?:(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+|(0?[1-9]|1[0-2])/)?"
_YEAR = r"((?:19|20)\d{2})"
DATE_RANGE = re.compile(
    r"(?<![\d/])" + _MONTH + _YEAR + r"\s*(?:-|–|—|to|until)\s*(?:" + _MONTH + _YEAR + r"|(present|current|now|ongoing|today))(?![\d/])",
    re.IGNORECASE,
)


def _month_index(month_name, month_number, year):
    """(months since year 0, whether a month was given). A bare year counts from its January."""
    month = MONTH_NUMBERS.get((month_name or "").lower()) or (int(month_number) if month_number else None)
    return int(year) * 12 + (month or 1) - 1, month is not None


def date_ranges(text, today=None):
    """Every "start - end" period in the text as (first month, month after the last), in months since year 0.

    Understands "Jun 2021 - Aug 2023", "06/2021 - 08/2023", "2019 to 2021" and an
    open end such as "Jan 2024 - Present", which runs up to `today`. When the end
    names a month, that month is included; a bare end year stops at its January,
    so "2019 - 2021" is two years. A range that ends before it starts is skipped.
    """
    today = today or date.today()
    ranges = []
    for m in DATE_RANGE.finditer(text):
        start, _ = _month_index(m.group(1), m.group(2), m.group(3))
        if m.group(7):
            end = today.year * 12 + today.month  # the current month is included
        else:
            end, has_month = _month_index(m.group(4), m.group(5), m.group(6))
            end += 1 if has_month else 0
        if end > start:
            ranges.append((start, end))
    return ranges


def months_covered(ranges):
    """Total months inside the ranges, counting a month that two of them share only once."""
    total, covered_to = 0, None
    for start, end in sorted(ranges):
        if covered_to is None or start > covered_to:
            total += end - start
            covered_to = end
        elif end > covered_to:
            total += end - covered_to
            covered_to = end
    return total


def years_of_experience(text, today=None):
    """Years of work experience: the stated figure if there is one, else the dated periods added up.

    Dated periods are read from the experience section only, so the years of a
    degree are not counted. A resume with neither gives None, which means
    "not stated", not zero.
    """
    stated = stated_years(text)
    if stated is not None:
        return stated
    lines = split_sections(text).get("experience", [])
    months = months_covered(date_ranges("\n".join(lines), today))
    return round(months / 12, 1) if months else None


INTEREST = re.compile(
    r"\b(?:interested in|interests?:|looking for|seeking|passionate about|keen on|want(?:s)? to work (?:on|in|with))\s+"
    r"(.+?)(?:\.(?=\s|$)|[;\n]|$)",
    re.IGNORECASE,
)
_FILLER = re.compile(r"^(?:an?|the|roles?|work|jobs?|internships?|opportunit(?:y|ies)|positions?)\s+(?:in|on|with|as)\s+|^(?:an?|the)\s+",
                     re.IGNORECASE)


def interests(text):
    """What the resume says the candidate wants to work on, as short lowercase phrases.

    Reads the list after wording such as "Interested in", "Looking for" or
    "Seeking", up to the end of the sentence, and splits it at commas and "and".
    "Interested in AI agents, semantic search and backend engineering." gives
    ["ai agents", "semantic search", "backend engineering"].
    """
    found = []
    for listing in INTEREST.findall(text):
        for phrase in re.split(r",|\band\b|\bor\b|&", listing):
            phrase = _FILLER.sub("", phrase.strip()).strip(" .:").lower()
            if phrase and phrase not in found:
                found.append(phrase)
    return found


@dataclass
class Profile:
    """What was read out of one resume."""
    skills: list           # skills from the postings that the resume names
    years: float | None    # years of experience, None if the resume does not say
    interests: list        # what the candidate says they want to work on


def parse_profile(text, jobs, today=None):
    """Read a Profile out of resume text. `jobs` supplies the skill names to look for."""
    return Profile(
        skills=extract_skills(text, jobs),
        years=years_of_experience(text, today),
        interests=interests(text),
    )


def profile_query(profile):
    """A short search text made from a profile: its interests, then its skills. Empty if it has neither.

    Embedding this in place of the whole resume keeps addresses, grades and
    hobbies out of the vector, which matters more the longer the resume is.
    """
    parts = []
    if profile.interests:
        parts.append(f"Interested in {', '.join(profile.interests)}.")
    if profile.skills:
        parts.append(f"Skills: {', '.join(profile.skills)}.")
    return " ".join(parts)
