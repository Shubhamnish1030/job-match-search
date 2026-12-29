"""Checks on loading the data, and on the sample data itself so a typo in data/jobs.json fails a test."""
import json
import re
from pathlib import Path

import pytest

from jobmatch.data import job_text, load_jobs

QUERIES_PATH = Path(__file__).resolve().parent.parent / "evals" / "queries.json"

FIELDS = {
    "id": str,
    "title": str,
    "company": str,
    "location": str,
    "remote": bool,
    "type": str,
    "stipend": int,
    "skills": list,
    "description": str,
}


@pytest.fixture(scope="module")
def jobs():
    return load_jobs()


def test_load_jobs_reads_the_file_it_is_given(tmp_path):
    path = tmp_path / "mine.json"
    path.write_text('[{"id": "X1", "title": "Café Manager"}]', encoding="utf-8")
    assert load_jobs(path) == [{"id": "X1", "title": "Café Manager"}]  # non-ASCII text survives


def test_job_text_joins_title_description_and_skills():
    job = {"title": "Data Analyst", "description": "Build dashboards.", "skills": ["sql", "excel"], "company": "Acme"}
    assert job_text(job) == "Data Analyst. Build dashboards. Skills: sql, excel."


def test_job_text_leaves_out_company_place_and_pay(jobs):
    # only what the work is about gets embedded, so search does not match on a company or city name
    job = jobs[0]
    text = job_text(job)
    assert job["company"] not in text and job["location"] not in text and str(job["stipend"]) not in text


def test_every_job_has_exactly_the_expected_fields_with_the_right_types(jobs):
    for job in jobs:
        assert set(job) == set(FIELDS), job["id"]
        for field, kind in FIELDS.items():
            assert type(job[field]) is kind, f"{job['id']}: {field}"


def test_job_ids_are_unique_and_numbered_in_file_order(jobs):
    ids = [job["id"] for job in jobs]
    assert all(re.fullmatch(r"J\d\d", i) for i in ids)
    assert ids == [f"J{n:02d}" for n in range(1, len(jobs) + 1)]


def test_text_fields_are_filled_in_and_trimmed(jobs):
    for job in jobs:
        for field in ("title", "company", "location", "description"):
            assert job[field] and job[field] == job[field].strip(), f"{job['id']}: {field}"


def test_type_is_one_the_command_line_accepts(jobs):
    assert {job["type"] for job in jobs} == {"internship", "full-time"}


def test_stipend_is_a_plausible_monthly_amount(jobs):
    for job in jobs:
        assert 5_000 <= job["stipend"] <= 500_000, job["id"]


def test_skills_are_lowercase_and_listed_once(jobs):
    for job in jobs:
        skills = job["skills"]
        assert skills, job["id"]
        assert all(type(s) is str and s and s == s.strip().lower() for s in skills), job["id"]
        assert len(set(skills)) == len(skills), job["id"]


def test_a_job_located_in_remote_is_marked_remote(jobs):
    for job in jobs:
        if job["location"] == "Remote":
            assert job["remote"], job["id"]


@pytest.fixture(scope="module")
def queries():
    return json.loads(QUERIES_PATH.read_text(encoding="utf-8"))


def test_every_eval_query_has_text_and_a_list_of_relevant_jobs(queries):
    for q in queries:
        assert set(q) == {"query", "style", "relevant"}, q
        assert q["style"] in ("keyword", "paraphrase"), q["query"]
        assert type(q["query"]) is str and q["query"].strip(), q
        assert type(q["relevant"]) is list and q["relevant"], q["query"]
        assert len(set(q["relevant"])) == len(q["relevant"]), q["query"]


def test_eval_queries_only_name_jobs_that_exist(jobs, queries):
    known = {job["id"] for job in jobs}
    for q in queries:
        unknown = set(q["relevant"]) - known
        assert not unknown, f"{q['query']!r} names {sorted(unknown)}"


def test_no_eval_query_is_listed_twice(queries):
    texts = [q["query"].lower() for q in queries]
    assert len(set(texts)) == len(texts)


def test_both_query_styles_are_present(queries):
    assert {q["style"] for q in queries} == {"keyword", "paraphrase"}
