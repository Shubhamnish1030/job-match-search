"""Tests for reading a candidate profile out of resume text."""
from pathlib import Path

from jobmatch.data import load_jobs
from jobmatch.profile import extract_skills, known_skills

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
