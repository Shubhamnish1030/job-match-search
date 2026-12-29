"""Command-line tests. The real model is swapped for the fake embedder, so they run offline."""
import json
import socket
import threading
import urllib.request

import pytest

import jobmatch.__main__ as cli
from jobmatch.data import load_jobs


@pytest.fixture
def run(offline_cli, capsys):
    """Call main() with the given arguments and return what it printed."""

    def call(*argv):
        cli.main(list(argv))
        return capsys.readouterr().out

    return call


def test_search_prints_k_scored_jobs_best_first(run):
    lines = run("search", "kubernetes go controllers", "-k", "3").splitlines()
    assert len(lines) == 3
    scores = [float(line.split()[0]) for line in lines]
    assert scores == sorted(scores, reverse=True)
    assert lines[0].split()[1] == "J24"
    assert "Kubernetes" in lines[0] and "INR " in lines[0]


def test_search_defaults_to_five_results(run):
    assert len(run("search", "python").splitlines()) == 5


@pytest.mark.parametrize("command", [("search", "python"), ("match", "data/sample_resume.txt")])
@pytest.mark.parametrize("bad_k", ["0", "-3", "many"])
def test_k_must_be_one_or_more(run, capsys, command, bad_k):
    with pytest.raises(SystemExit):
        run(*command, "-k", bad_k)
    assert "must be a whole number, 1 or more" in capsys.readouterr().err


@pytest.mark.parametrize("query", ["", "   "])
def test_search_refuses_an_empty_query(run, query):
    with pytest.raises(SystemExit) as exit_info:
        run("search", query)
    assert str(exit_info.value.code).startswith("The search query is empty.")


def test_search_builds_the_index_once_and_reuses_it(run, monkeypatch):
    first = run("search", "python")
    assert cli.INDEX_PATH.exists()
    monkeypatch.setattr(cli.JobIndex, "build", lambda *a: pytest.fail("index was rebuilt"))
    assert run("search", "python") == first


def test_search_rebuilds_the_index_when_the_saved_file_is_damaged(run):
    first = run("search", "python")
    cli.INDEX_PATH.write_bytes(cli.INDEX_PATH.read_bytes()[:200])  # as if saving was interrupted
    assert run("search", "python") == first
    assert cli.INDEX_PATH.stat().st_size > 200  # a good file was saved again


def test_search_rebuilds_the_index_after_a_job_is_edited(run, monkeypatch):
    run("search", "python")  # builds and saves the index
    edited = load_jobs()
    edited[10]["title"] = "Zebra Keeper"
    edited[10]["description"] = "Feed the zebra."
    monkeypatch.setattr(cli, "load_jobs", lambda: edited)
    top = run("search", "zebra keeper", "-k", "1")
    assert "Zebra Keeper" in top  # the saved vectors were not reused


def _ids(output):
    return [line.split()[1] for line in output.splitlines()]


def test_search_filters_by_type_and_remote(run):
    jobs = {j["id"]: j for j in load_jobs()}
    ids = _ids(run("search", "python", "-k", "50", "--type", "internship", "--remote-only"))
    assert ids
    assert all(jobs[i]["type"] == "internship" and jobs[i]["remote"] for i in ids)
    expected = [j for j in jobs.values() if j["type"] == "internship" and j["remote"]]
    assert len(ids) == len(expected)  # nothing that fits was dropped


def test_search_location_keeps_that_city_and_remote_jobs(run):
    jobs = {j["id"]: j for j in load_jobs()}
    ids = _ids(run("search", "python", "-k", "50", "--location", "pune"))
    assert any(jobs[i]["location"] == "Pune" for i in ids)
    assert all(jobs[i]["location"] == "Pune" or jobs[i]["remote"] for i in ids)


@pytest.mark.parametrize("command", [("search", "backend services"), ("match", "data/sample_resume.txt")])
def test_skill_option_keeps_only_jobs_that_list_every_skill(run, command):
    jobs = load_jobs()
    results = json.loads(run(*command, "-k", "50", "--skill", "Python", "--skill", "sql", "--json"))
    expected = {j["id"] for j in jobs if "python" in j["skills"] and "sql" in j["skills"]}
    assert expected and len(expected) < len(jobs)
    assert {r["job"]["id"] for r in results} == expected


def test_skill_option_accepts_another_spelling_of_a_skill(run):
    by_alias = run("search", "run services", "-k", "50", "--skill", "k8s", "--skill", "Golang")
    by_name = run("search", "run services", "-k", "50", "--skill", "kubernetes", "--skill", "go")
    assert by_alias == by_name and _ids(by_name)


def test_skill_option_with_an_unlisted_skill_finds_nothing(run):
    assert run("search", "python", "--skill", "cobol") == "No jobs satisfy these preferences.\n"


def test_a_misspelt_skill_gets_a_note_that_suggests_the_nearest_names(offline_cli, capsys):
    cli.main(["search", "python", "--skill", "pythn", "--skill", "sql", "--json"])
    captured = capsys.readouterr()
    assert captured.err == "Note: no posting lists the skill 'pythn', so nothing can match. Did you mean: python?\n"
    assert json.loads(captured.out) == []


def test_a_skill_nothing_resembles_gets_a_note_without_suggestions(offline_cli, capsys):
    cli.main(["search", "python", "--skill", "cobol"])
    err = capsys.readouterr().err
    assert err.startswith("Note: no posting lists the skill 'cobol'") and "Did you mean" not in err
    assert "python -m jobmatch skills" in err  # where to look the names up


@pytest.mark.parametrize("skill", ["python", "SQL", "k8s", " postgres "])
def test_a_listed_skill_or_its_alias_gets_no_note(offline_cli, capsys, skill):
    cli.main(["search", "python", "--skill", skill])
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("command", [("search", "python"), ("match", "data/sample_resume.txt")])
def test_a_location_no_posting_is_in_gets_a_note_on_stderr(offline_cli, capsys, command):
    cli.main([*command, "-k", "50", "--location", "Kolkata", "--json"])
    captured = capsys.readouterr()
    assert captured.err.startswith("Note: no posting is in 'Kolkata', so only remote jobs can fit.")
    assert "Bengaluru" in captured.err  # the cities that do exist are listed
    results = json.loads(captured.out)  # the note did not get mixed into the JSON
    assert results and all(r["job"]["remote"] for r in results)


def test_an_older_city_name_finds_the_same_jobs_as_the_current_one(offline_cli, capsys):
    cli.main(["search", "python", "-k", "50", "--location", "Bangalore"])
    old_name = capsys.readouterr()
    cli.main(["search", "python", "-k", "50", "--location", "Bengaluru"])
    new_name = capsys.readouterr()
    assert old_name.err == "" and old_name.out == new_name.out
    assert "[Bengaluru, " in old_name.out  # jobs tied to the city, not only remote ones


@pytest.mark.parametrize("location", ["Pune", "pune", "Remote", "Gurugram", " bombay "])
def test_a_known_location_gets_no_note(offline_cli, capsys, location):
    cli.main(["search", "python", "--location", location])
    assert capsys.readouterr().err == ""


def test_search_filters_apply_before_the_top_k_cut(run):
    unfiltered = _ids(run("search", "kubernetes go controllers", "-k", "2"))
    filtered = _ids(run("search", "kubernetes go controllers", "-k", "2", "--type", "internship"))
    assert len(filtered) == 2 and filtered != unfiltered


def test_search_says_so_when_no_job_fits(run):
    assert run("search", "python", "--min-stipend", "999999999") == "No jobs satisfy these preferences.\n"


def test_search_json_has_the_same_jobs_as_the_text_output(run):
    text_ids = _ids(run("search", "kubernetes go controllers", "-k", "3"))
    results = json.loads(run("search", "kubernetes go controllers", "-k", "3", "--json"))
    assert [r["job"]["id"] for r in results] == text_ids
    assert set(results[0]) == {"score", "job"}
    assert results[0]["job"] == next(j for j in load_jobs() if j["id"] == text_ids[0])
    assert all(isinstance(r["score"], float) for r in results)


def test_match_json_includes_the_score_breakdown(run):
    results = json.loads(run("match", "data/sample_resume.txt", "-k", "2", "--type", "internship", "--json"))
    assert len(results) == 2
    top = results[0]
    assert set(top) == {"job", "score", "similarity", "matched_skills", "missing_skills", "why"}
    assert top["job"]["type"] == "internship"
    assert sorted(top["matched_skills"] + top["missing_skills"]) == sorted(top["job"]["skills"])
    assert top["why"].startswith("text similarity")


@pytest.mark.parametrize("command", [("search", "python"), ("match", "data/sample_resume.txt")])
def test_json_is_an_empty_list_when_no_job_fits(run, command):
    assert json.loads(run(*command, "--min-stipend", "999999999", "--json")) == []


def _json_scores(output):
    return [r["score"] for r in json.loads(output)]


@pytest.mark.parametrize("command", [("search", "kubernetes go controllers"), ("match", "data/sample_resume.txt")])
def test_min_score_hides_weak_results(run, command):
    everything = _json_scores(run(*command, "-k", "50", "--json"))
    assert everything[2] > everything[3]
    cutoff = (everything[2] + everything[3]) / 2  # between the third and fourth best
    kept = _json_scores(run(*command, "-k", "50", "--json", "--min-score", str(cutoff)))
    assert kept == everything[:3]
    assert len(run(*command, "-k", "50", "--min-score", str(cutoff)).splitlines()) in (3, 6)  # match adds a "why" line


@pytest.mark.parametrize("command", [("search", "python"), ("match", "data/sample_resume.txt")])
def test_min_score_above_every_job_says_so(run, command):
    assert run(*command, "--min-score", "2") == "No jobs score 2 or higher with these preferences.\n"
    assert json.loads(run(*command, "--min-score", "2", "--json")) == []


def test_min_score_must_be_a_number(run):
    with pytest.raises(SystemExit):
        run("search", "python", "--min-score", "high")


def test_search_hybrid_returns_k_jobs_and_keeps_the_filters(run):
    jobs = {j["id"]: j for j in load_jobs()}
    results = json.loads(run("search", "kubernetes go controllers", "--hybrid", "-k", "4", "--type", "full-time", "--json"))
    assert len(results) == 4
    assert results[0]["job"]["id"] == "J24"
    assert all(jobs[r["job"]["id"]]["type"] == "full-time" for r in results)
    assert all(0 <= r["score"] <= 1.0001 for r in results)


def test_search_hybrid_with_rrf_fusion_ranks_by_position(run):
    results = json.loads(run("search", "kubernetes go controllers", "--hybrid", "--fusion", "rrf", "-k", "4", "--json"))
    assert len(results) == 4 and results[0]["job"]["id"] == "J24"
    assert results[0]["score"] == pytest.approx(1.0)  # first by meaning and by keyword
    weighted = json.loads(run("search", "kubernetes go controllers", "--hybrid", "--fusion", "weighted", "-k", "4", "--json"))
    assert weighted == json.loads(run("search", "kubernetes go controllers", "--hybrid", "-k", "4", "--json"))
    assert [r["score"] for r in weighted] != [r["score"] for r in results]


def test_fusion_without_hybrid_is_refused(run):
    with pytest.raises(SystemExit) as exit_info:
        run("search", "python", "--fusion", "rrf")
    assert str(exit_info.value.code) == "--fusion only applies to hybrid search. Add --hybrid."


def test_index_command_reports_how_many_jobs_it_saved(run):
    out = run("index")
    assert out.startswith(f"Indexed {len(load_jobs())} jobs")
    assert cli.INDEX_PATH.exists()


def test_a_command_is_required(run):
    with pytest.raises(SystemExit):
        run()


@pytest.fixture
def no_model(monkeypatch):
    """Fail the test if the command tries to load the embedding model."""
    monkeypatch.setattr(cli, "Embedder", lambda: pytest.fail("the model was loaded"))


def test_show_prints_the_whole_posting_without_loading_the_model(run, no_model):
    job = next(j for j in load_jobs() if j["id"] == "J05")
    lines = run("show", "J05").splitlines()
    assert lines[0].startswith("J05  AI Agent Engineer Intern @ Loopwise")
    assert lines[1] == "Skills: " + ", ".join(job["skills"])
    assert lines[2] == job["description"]
    assert len(lines) == 3


def test_show_accepts_a_lowercase_id(run, no_model):
    assert run("show", "j05") == run("show", "J05")


def test_show_json_is_the_posting_as_stored(run, no_model):
    job = next(j for j in load_jobs() if j["id"] == "J12")
    assert json.loads(run("show", "J12", "--json")) == job


def test_show_exits_with_a_message_for_an_unknown_id(run, no_model):
    with pytest.raises(SystemExit) as exit_info:
        run("show", "J99")
    assert str(exit_info.value.code).startswith("No job has the id 'J99'.")


def test_profile_prints_what_was_read_without_loading_the_model(run, no_model):
    lines = run("profile", "data/sample_resume.txt").splitlines()
    assert lines[0].startswith("Skills (13): python, ")
    assert lines[1] == "Experience: not stated"
    assert lines[2] == "Interests: ai agents, semantic search, backend engineering"
    assert len(lines) == 3


def test_profile_of_a_resume_with_dates_and_no_known_skill(run, no_model, tmp_path):
    resume = tmp_path / "resume.txt"
    resume.write_text("Experience\nGardener, 2019 - 2022\n", encoding="utf-8")
    assert run("profile", str(resume)).splitlines() == [
        "Skills (0): none found",
        "Experience: 3 years",
        "Interests: none stated",
    ]


def test_profile_json_has_the_three_fields(run, no_model):
    profile = json.loads(run("profile", "data/sample_resume.txt", "--json"))
    assert set(profile) == {"skills", "years", "interests"}
    assert profile["years"] is None and "python" in profile["skills"]


def test_profile_exits_with_a_message_for_a_missing_file(run, no_model):
    with pytest.raises(SystemExit) as exit_info:
        run("profile", "no_such_resume.txt")
    assert str(exit_info.value.code).startswith("Could not read the resume:")


def test_match_from_profile_compares_with_the_profile_not_the_whole_resume(run, tmp_path):
    resume = tmp_path / "resume.txt"
    resume.write_text(
        "I spent a summer on a farm with zebra, sheep, goats and cattle, feeding animals at dawn.\n"
        "Interested in kubernetes controllers. I write Go.\n", encoding="utf-8")
    whole = json.loads(run("match", str(resume), "-k", "50", "--json"))
    focused = json.loads(run("match", str(resume), "-k", "50", "--json", "--from-profile"))
    by_id = {r["job"]["id"]: r for r in whole}
    assert focused[0]["job"]["id"] == "J24"
    assert focused[0]["similarity"] > by_id["J24"]["similarity"]  # the farm sentence no longer dilutes it
    assert focused[0]["matched_skills"] == by_id["J24"]["matched_skills"]


def test_match_from_profile_falls_back_to_the_whole_text_with_a_note(offline_cli, capsys, tmp_path):
    resume = tmp_path / "resume.txt"
    resume.write_text("I build services and write tests.", encoding="utf-8")
    cli.main(["match", str(resume), "--json"])
    plain = capsys.readouterr()
    cli.main(["match", str(resume), "--json", "--from-profile"])
    focused = capsys.readouterr()
    assert plain.err == "" and focused.err.startswith("Note: no interests or known skills were found")
    assert focused.out == plain.out


def test_gaps_counts_the_skills_missing_from_the_best_matches(run):
    matches = json.loads(run("match", "data/sample_resume.txt", "-k", "4", "--json"))
    gaps = json.loads(run("gaps", "data/sample_resume.txt", "-k", "4", "--json"))
    missing = [s for m in matches for s in m["missing_skills"]]
    assert missing and sum(g["count"] for g in gaps) == len(missing)
    assert {g["skill"] for g in gaps} == set(missing)
    counts = [g["count"] for g in gaps]
    assert counts == sorted(counts, reverse=True)


def test_gaps_text_output_names_each_skill_and_the_jobs_that_want_it(run):
    gaps = json.loads(run("gaps", "data/sample_resume.txt", "-k", "4", "--json"))
    lines = run("gaps", "data/sample_resume.txt", "-k", "4").splitlines()
    assert lines[0] == "Skills your top 4 matches list that were not found in your resume:"
    assert len(lines) == 1 + len(gaps)
    first = lines[1].split()
    assert lines[1].strip().startswith(gaps[0]["skill"]) and gaps[0]["jobs"][0] in lines[1]
    assert f"{gaps[0]['count']} of 4" in lines[1] and first


def test_gaps_says_so_when_the_resume_has_every_listed_skill(run, tmp_path):
    job = load_jobs()[0]
    resume = tmp_path / "resume.txt"
    resume.write_text(job["description"] + " " + ", ".join(job["skills"]), encoding="utf-8")
    assert run("gaps", str(resume), "-k", "1") == "Your resume shows every skill your top match lists.\n"


def test_gaps_wording_for_a_single_match_and_for_fewer_matches_than_asked_for(run):
    one = run("gaps", "data/sample_resume.txt", "-k", "1", "--skill", "fastapi").splitlines()
    assert one[0] == "Skills your top match lists that were not found in your resume:"
    assert "1 of 1" in one[1]
    n_remote_interns = sum(j["remote"] and j["type"] == "internship" and j["stipend"] >= 60000 for j in load_jobs())
    few = run("gaps", "data/sample_resume.txt", "-k", "50", "--remote-only", "--type", "internship",
              "--min-stipend", "60000").splitlines()
    assert 1 < n_remote_interns < 50
    assert few[0].startswith(f"Skills your top {n_remote_interns} matches list")  # the number found, not the 50 asked for


def test_gaps_with_no_fitting_job(run):
    assert run("gaps", "data/sample_resume.txt", "--min-stipend", "999999999") == "No jobs satisfy these preferences.\n"
    assert json.loads(run("gaps", "data/sample_resume.txt", "--min-stipend", "999999999", "--json")) == []


def test_list_prints_every_posting_in_file_order_without_loading_the_model(run, no_model):
    jobs = load_jobs()
    lines = run("list").splitlines()
    assert [line.split()[0] for line in lines] == [j["id"] for j in jobs]
    assert lines[0] == cli.describe(jobs[0])


def test_list_applies_the_same_filters_as_search(run, no_model):
    jobs = load_jobs()
    lines = run("list", "--type", "internship", "--location", "Pune", "--min-stipend", "30000", "--skill", "python").splitlines()
    expected = [
        j["id"] for j in jobs
        if j["type"] == "internship" and (j["remote"] or j["location"] == "Pune")
        and j["stipend"] >= 30000 and "python" in j["skills"]
    ]
    assert expected and [line.split()[0] for line in lines] == expected


def test_list_json_is_the_fitting_postings_as_stored(run, no_model):
    jobs = load_jobs()
    assert json.loads(run("list", "--remote-only", "--json")) == [j for j in jobs if j["remote"]]


def test_list_says_so_when_no_posting_fits(run, no_model):
    assert run("list", "--min-stipend", "999999999") == "No jobs satisfy these preferences.\n"


def test_list_json_of_an_unlisted_skill_is_empty_with_a_note(offline_cli, no_model, capsys):
    cli.main(["list", "--skill", "cobol", "--json"])
    captured = capsys.readouterr()
    assert json.loads(captured.out) == []
    assert "no posting lists the skill 'cobol'" in captured.err


def test_list_sort_stipend_puts_the_highest_pay_first(run, no_model):
    listed = json.loads(run("list", "--type", "internship", "--sort", "stipend", "--json"))
    stipends = [j["stipend"] for j in listed]
    assert stipends == sorted(stipends, reverse=True) and stipends[0] > stipends[-1]
    assert {j["id"] for j in listed} == {j["id"] for j in load_jobs() if j["type"] == "internship"}
    for a, b in zip(listed, listed[1:]):
        if a["stipend"] == b["stipend"]:
            assert a["id"] < b["id"]  # equal pay stays in file order


def test_list_sort_company_is_alphabetical(run, no_model):
    companies = [j["company"].lower() for j in json.loads(run("list", "--sort", "company", "--json"))]
    assert companies == sorted(companies)


def test_list_sort_rejects_an_unknown_order(run, no_model):
    with pytest.raises(SystemExit):
        run("list", "--sort", "title")


def test_skill_counts_orders_by_count_then_name():
    jobs = [{"skills": ["sql", "Python"]}, {"skills": ["python", "go"]}, {"skills": []}]
    assert cli.skill_counts(jobs) == [("python", 2), ("go", 1), ("sql", 1)]


def test_skills_counts_every_skill_without_loading_the_model(run, no_model):
    jobs = load_jobs()
    lines = run("skills").splitlines()
    n_skills = len({s for j in jobs for s in j["skills"]})
    assert lines[0] == f"{n_skills} skills across {len(jobs)} postings:"
    assert len(lines) == 1 + n_skills
    count, skill = lines[1].split(maxsplit=1)
    assert skill == "python" and int(count) == sum("python" in j["skills"] for j in jobs)


def test_skills_counts_only_the_postings_that_fit_the_filters(run, no_model):
    jobs = [j for j in load_jobs() if j["type"] == "internship" and j["remote"]]
    counts = json.loads(run("skills", "--type", "internship", "--remote-only", "--json"))
    assert sum(c["postings"] for c in counts) == sum(len(j["skills"]) for j in jobs)
    assert {c["skill"] for c in counts} == {s for j in jobs for s in j["skills"]}


def test_skills_says_so_when_no_posting_fits(run, no_model):
    assert run("skills", "--min-stipend", "999999999") == "No jobs satisfy these preferences.\n"


def test_similar_prints_k_other_postings_best_first(run):
    lines = run("similar", "j07", "-k", "3").splitlines()  # a lowercase id is fine
    assert len(lines) == 3 and "J07" not in _ids("\n".join(lines))
    scores = [float(line.split()[0]) for line in lines]
    assert scores == sorted(scores, reverse=True)


def test_similar_keeps_the_filters_and_json_shape_of_search(run):
    results = json.loads(run("similar", "J07", "-k", "50", "--type", "full-time", "--json"))
    assert results and all(r["job"]["type"] == "full-time" for r in results)
    assert set(results[0]) == {"score", "job"}


def test_similar_exits_with_a_message_for_an_unknown_id(run):
    with pytest.raises(SystemExit) as exit_info:
        run("similar", "J99")
    assert str(exit_info.value.code) == "No job has the id 'J99'."


def test_diversity_changes_which_jobs_are_shown_but_keeps_the_best_one_first(run):
    plain = json.loads(run("search", "python llm", "-k", "5", "--json"))
    diverse = json.loads(run("search", "python llm", "-k", "5", "--diversity", "0.9", "--json"))
    assert len(diverse) == 5 and diverse[0] == plain[0]
    assert [r["job"]["id"] for r in diverse] != [r["job"]["id"] for r in plain]
    everything = {r["job"]["id"]: r["score"] for r in json.loads(run("search", "python llm", "-k", "500", "--json"))}
    assert all(everything[r["job"]["id"]] == r["score"] for r in diverse)  # the scores are the plain ones


def test_diversity_only_chooses_among_the_most_relevant_jobs(run):
    assert cli.diversity_pool(1) == 10 and cli.diversity_pool(5) == 20
    pool = {r["job"]["id"] for r in json.loads(run("search", "python llm", "-k", "12", "--json"))}
    diverse = json.loads(run("search", "python llm", "-k", "3", "--diversity", "1", "--json"))
    assert len(diverse) == 3 and {r["job"]["id"] for r in diverse} <= pool  # 4 x 3 = the top 12, even at full diversity


def test_diversity_of_zero_is_the_plain_ranking(run):
    assert run("search", "python llm", "--diversity", "0") == run("search", "python llm")


def test_diversity_keeps_the_filters_and_min_score(run):
    scores = _json_scores(run("search", "python llm", "-k", "50", "--type", "internship", "--json"))
    cutoff = (scores[3] + scores[4]) / 2
    diverse = json.loads(run("search", "python llm", "-k", "50", "--type", "internship",
                             "--min-score", str(cutoff), "--diversity", "0.8", "--json"))
    assert len(diverse) == 4 and all(r["job"]["type"] == "internship" and r["score"] >= cutoff for r in diverse)


def test_diversity_works_with_hybrid_and_with_similar(run):
    assert len(run("search", "python llm", "--hybrid", "--diversity", "0.5", "-k", "4").splitlines()) == 4
    lines = run("similar", "J05", "--diversity", "0.5", "-k", "4").splitlines()
    assert len(lines) == 4 and "J05" not in _ids("\n".join(lines))


@pytest.mark.parametrize("bad", ["1.5", "-0.2", "lots"])
def test_diversity_must_be_from_zero_to_one(run, capsys, bad):
    with pytest.raises(SystemExit):
        run("search", "python", "--diversity", bad)
    assert "must be a number from 0 to 1" in capsys.readouterr().err


@pytest.fixture
def served(offline_cli, monkeypatch):
    """Capture the server the serve command makes, so a test can reach it and stop it."""
    made = []
    real_make_server = cli.make_server

    def make_and_keep(*args):
        made.append(real_make_server(*args))
        return made[-1]

    monkeypatch.setattr(cli, "make_server", make_and_keep)
    yield made
    for server in made:
        server.server_close()


def test_serve_answers_requests_until_it_is_stopped(served, capsys):
    thread = threading.Thread(target=cli.main, args=(["serve", "--port", "0"],), daemon=True)
    thread.start()
    for _ in range(500):  # wait for the index to be built and the server to exist
        if served:
            break
        thread.join(timeout=0.01)
    server = served[0]
    host, port = server.server_address
    try:
        assert host == "127.0.0.1"  # the default: this machine only
        with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=5) as response:
            assert json.loads(response.read()) == {"status": "ok", "jobs": len(load_jobs())}
    finally:
        server.shutdown()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert f"Serving {len(load_jobs())} jobs on http://127.0.0.1:{port}" in capsys.readouterr().out


def test_serve_stops_cleanly_on_ctrl_c(served, monkeypatch, capsys):
    def interrupted(self, poll_interval=0.5):
        raise KeyboardInterrupt

    monkeypatch.setattr("jobmatch.server.ThreadingHTTPServer.serve_forever", interrupted)
    cli.main(["serve", "--port", "0"])
    out = capsys.readouterr().out
    assert out.startswith("Serving ") and out.endswith("Stopped.\n")
    assert served[0].socket.fileno() == -1  # the listening socket was closed


def test_serve_exits_with_a_message_when_the_port_is_taken(offline_cli):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        with pytest.raises(SystemExit) as exit_info:
            cli.main(["serve", "--port", str(port)])
    assert str(exit_info.value.code).startswith(f"Could not start the server on 127.0.0.1:{port}:")


@pytest.mark.parametrize("bad", ["-1", "70000", "http"])
def test_serve_port_must_be_a_port_number(run, capsys, bad):
    with pytest.raises(SystemExit):
        run("serve", "--port", bad)
    assert "must be a port number from 0 to 65535" in capsys.readouterr().err


def test_match_and_gaps_run_on_the_experienced_sample_resume(run):
    matches = json.loads(run("match", "data/sample_resume_experienced.txt", "-k", "3", "--from-profile", "--json"))
    assert len(matches) == 3 and all(m["matched_skills"] for m in matches)
    assert run("gaps", "data/sample_resume_experienced.txt", "-k", "3")
