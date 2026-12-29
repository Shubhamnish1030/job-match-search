"""Tests for reading a candidate profile out of resume text."""
from pathlib import Path

import pytest

from jobmatch.data import load_jobs
from jobmatch.profile import extract_skills, known_skills, split_sections, stated_years

SAMPLE = (Path(__file__).resolve().parent.parent / "data" / "sample_resume.txt").read_text(encoding="utf-8")
JOBS = [
    {"id": "A", "skills": ["Python", "sql"]},
    {"id": "B", "skills": ["go", "python", "kubernetes"]},
    {"id": "C", "skills": []},
]


def test_known_skills_lists_each_skill_once_in_first_seen_order():
    assert known_skills(JOBS) == ["python", "sql", "go", "kubernetes"]
    assert known_skills([]) == []


def test_extract_skills_finds_whole_words_and_aliases():
    text = "Wrote Python services at Google and ran them on k8s."
    assert extract_skills(text, JOBS) == ["python", "kubernetes"]  # 'go' is not in 'Google'


def test_extract_skills_of_a_text_with_none_is_empty():
    assert extract_skills("I like long walks.", JOBS) == []


def test_extract_skills_from_the_sample_resume():
    skills = extract_skills(SAMPLE, load_jobs())
    for expected in ["python", "llm", "sql", "tool calling", "go", "kubernetes", "mysql", "docker", "postgresql"]:
        assert expected in skills
    assert "javascript" not in skills and "c" not in skills


@pytest.mark.parametrize("text, years", [
    ("3 years of experience in backend work", 3.0),
    ("5+ years building data pipelines", 5.0),
    ("2.5 yrs at a startup", 2.5),
    ("Interned for 6 months", 0.5),
    ("18 months as a contractor, part of 4 years in total", 4.0),
    ("1 year of Python", 1.0),
])
def test_stated_years_reads_years_and_months(text, years):
    assert stated_years(text) == years


@pytest.mark.parametrize("text", [
    "Third-year B.Tech student",
    "I am 21 years old",
    "Graduating in 2027",
    "A 4-year degree",
    "",
])
def test_stated_years_is_none_when_no_length_of_time_is_given(text):
    assert stated_years(text) is None


def test_the_sample_resume_states_no_years():
    assert stated_years(SAMPLE) is None


SECTIONED = """Asha Rao
asha@example.com

SUMMARY
Backend developer.

Work Experience:
Backend Engineer, Northwind Labs
Jun 2021 - Aug 2023

## Education
B.Tech, 2017 - 2021

Skills
Python, SQL
"""


def test_split_sections_groups_lines_under_their_headings():
    sections = split_sections(SECTIONED)
    assert sections == {
        "top": ["Asha Rao", "asha@example.com"],
        "summary": ["Backend developer."],
        "experience": ["Backend Engineer, Northwind Labs", "Jun 2021 - Aug 2023"],
        "education": ["B.Tech, 2017 - 2021"],
        "skills": ["Python, SQL"],
    }


def test_split_sections_merges_two_headings_for_the_same_section():
    sections = split_sections("Experience\nJob one\nEducation\nSchool\nInternships\nJob two")
    assert sections["experience"] == ["Job one", "Job two"]


def test_split_sections_needs_the_heading_alone_on_its_line():
    sections = split_sections("My skills are many.\nExperience with Python.")
    assert sections == {"top": ["My skills are many.", "Experience with Python."]}


def test_split_sections_of_a_resume_without_headings_is_one_top_section():
    assert list(split_sections(SAMPLE)) == ["top"]
    assert split_sections("") == {}
