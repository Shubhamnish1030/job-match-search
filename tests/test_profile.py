"""Tests for reading a candidate profile out of resume text."""
from datetime import date
from pathlib import Path

import pytest

from jobmatch.data import load_jobs
from jobmatch.profile import (
    Profile,
    date_ranges,
    extract_skills,
    interests,
    known_skills,
    months_covered,
    parse_profile,
    profile_query,
    split_sections,
    stated_years,
    years_of_experience,
)

DATA = Path(__file__).resolve().parent.parent / "data"
SAMPLE = (DATA / "sample_resume.txt").read_text(encoding="utf-8")
EXPERIENCED = (DATA / "sample_resume_experienced.txt").read_text(encoding="utf-8")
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


TODAY = date(2026, 3, 15)


@pytest.mark.parametrize("text, months", [
    ("Jun 2021 - Aug 2023", 27),          # both end months are included
    ("June 2021 – August 2023", 27),
    ("06/2021 - 08/2023", 27),
    ("2019 to 2021", 24),                 # bare years: January to January
    ("Jan 2026 - Present", 3),            # January, February and March 2026
    ("2025 — current", 15),
    ("Sept. 2022 until Dec 2022", 4),
])
def test_date_ranges_measures_one_period(text, months):
    [(start, end)] = date_ranges(text, TODAY)
    assert end - start == months


@pytest.mark.parametrize("text", ["Aug 2023 - Jun 2021", "2021 - 2021", "call 2021-5550", "born in 1999", "v2.0 - v3.1"])
def test_date_ranges_skips_what_is_not_a_period(text):
    assert date_ranges(text, TODAY) == []


def test_months_covered_counts_an_overlap_once():
    assert months_covered([(0, 12), (6, 18)]) == 18
    assert months_covered([(0, 12), (2, 5)]) == 12       # one inside the other
    assert months_covered([(20, 24), (0, 12)]) == 16     # apart, and given out of order
    assert months_covered([]) == 0


def test_years_of_experience_adds_up_the_experience_section_and_skips_education():
    assert years_of_experience(SECTIONED, TODAY) == 2.2  # 27 months; the 2017 - 2021 degree is left out


def test_years_of_experience_prefers_a_stated_figure():
    text = "4 years of experience.\nExperience\nJun 2021 - Aug 2023"
    assert years_of_experience(text, TODAY) == 4.0


def test_years_of_experience_is_none_when_nothing_says():
    assert years_of_experience(SAMPLE, TODAY) is None
    assert years_of_experience("Education\n2017 - 2021", TODAY) is None


def test_interests_splits_the_list_after_interested_in():
    assert interests(SAMPLE) == ["ai agents", "semantic search", "backend engineering"]


@pytest.mark.parametrize("text, expected", [
    ("Seeking a backend internship.", ["backend internship"]),
    ("Looking for roles in data engineering or MLOps; open to relocation.", ["data engineering", "mlops"]),
    ("Passionate about Node.js and developer tools. Also plays chess.", ["node.js", "developer tools"]),
    ("Interests: search, ranking & recommendations\nHobbies: chess", ["search", "ranking", "recommendations"]),
    ("Interested in search. Keen on search, and on-call work.", ["search", "on-call work"]),
])
def test_interests_reads_other_wordings_and_stops_at_the_sentence_end(text, expected):
    assert interests(text) == expected


def test_interests_is_empty_when_the_resume_states_none():
    assert interests("Built APIs in Python. I find Go interesting.") == []


def test_parse_profile_puts_the_three_readings_together():
    profile = parse_profile(SECTIONED + "Interested in search.", JOBS, TODAY)
    assert profile == Profile(skills=["python", "sql"], years=2.2, interests=["search"])


def test_parse_profile_of_a_resume_that_says_little():
    assert parse_profile("Hello.", JOBS, TODAY) == Profile(skills=[], years=None, interests=[])


def test_profile_query_lists_interests_then_skills():
    profile = Profile(skills=["python", "sql"], years=2.0, interests=["search", "ranking"])
    assert profile_query(profile) == "Interested in search, ranking. Skills: python, sql."
    assert profile_query(Profile(skills=["go"], years=None, interests=[])) == "Skills: go."
    assert profile_query(Profile(skills=[], years=None, interests=[])) == ""


def test_the_experienced_sample_resume_has_sections_dates_and_a_stated_goal():
    assert list(split_sections(EXPERIENCED)) == ["top", "summary", "experience", "education", "skills"]
    profile = parse_profile(EXPERIENCED, load_jobs(), TODAY)
    assert profile.years == 5.0  # 30 + 30 months of work; the four years of the degree are not counted
    assert profile.interests == ["data engineering", "search"]
    assert profile.skills == ["python", "fastapi", "postgresql", "docker", "sql", "elasticsearch",
                              "kubernetes", "git", "airflow", "spark"]


def test_the_experienced_sample_resume_reads_the_same_on_any_day():
    # it has no open-ended period such as "2024 - Present", so the years do not drift with the date
    assert years_of_experience(EXPERIENCED, date(2040, 1, 1)) == years_of_experience(EXPERIENCED, date(2026, 7, 1))


def test_both_sample_resumes_say_they_are_made_up_or_name_no_person():
    assert "made-up person" in EXPERIENCED
    assert "@" not in SAMPLE + EXPERIENCED  # no contact details in sample data
