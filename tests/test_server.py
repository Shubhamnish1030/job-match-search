"""API tests. Each one starts the server on a free port of 127.0.0.1 and shuts it down again."""
import json
import socket
import threading
import urllib.error
import urllib.request
from urllib.parse import quote

import pytest

from fakes import FakeEmbedder
from jobmatch.data import job_text, load_jobs
from jobmatch.diversify import diversity_pool, mmr
from jobmatch.hybrid import HybridSearch
from jobmatch.index import JobIndex
from jobmatch.match import Preferences, explain, match
from jobmatch.profile import parse_profile, profile_query
from jobmatch.server import ENDPOINTS, MAX_BODY_BYTES, ApiError, JobAPI, make_server


@pytest.fixture(scope="module")
def api():
    jobs = load_jobs()
    embedder = FakeEmbedder([job_text(j) for j in jobs])
    return JobAPI(JobIndex.build(jobs, embedder), embedder)


@pytest.fixture
def base_url(api):
    """The address of a running server. It is stopped when the test ends."""
    server = make_server(api)  # 127.0.0.1, any free port
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    host, port = server.server_address
    yield f"http://{host}:{port}"
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def post(url, payload):
    """POST a JSON-serialisable payload (or raw bytes) and return what fetch returns."""
    data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    return fetch(url, data=data, method="POST")


def fetch(url, data=None, method=None):
    """(status, parsed JSON body, headers) of a request, for error statuses too."""
    request = urllib.request.Request(url, data=data, method=method)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read()), response.headers
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), e.headers


def test_the_server_listens_on_localhost_only(api):
    server = make_server(api)
    try:
        assert server.server_address[0] == "127.0.0.1" and server.server_address[1] > 0
    finally:
        server.server_close()


def test_health_reports_ok_and_the_number_of_jobs(base_url):
    status, body, headers = fetch(base_url + "/health")
    assert status == 200 and body == {"status": "ok", "jobs": len(load_jobs())}
    assert headers["Content-Type"] == "application/json; charset=utf-8"


def test_a_trailing_slash_and_a_query_string_do_not_matter(base_url):
    assert fetch(base_url + "/health/?x=1")[:2] == fetch(base_url + "/health")[:2]


def test_an_unknown_path_is_a_json_404(base_url):
    status, body, headers = fetch(base_url + "/nope")
    assert status == 404 and body == {"error": "There is nothing at /nope."}
    assert headers["Content-Type"].startswith("application/json")


def test_a_job_is_served_by_its_id_in_any_case(base_url):
    job = next(j for j in load_jobs() if j["id"] == "J05")
    assert fetch(base_url + "/jobs/J05")[:2] == (200, job)
    assert fetch(base_url + "/jobs/j05")[:2] == (200, job)


def test_an_unknown_job_id_is_a_404(base_url):
    status, body, _ = fetch(base_url + "/jobs/J999")
    assert status == 404 and body == {"error": "No job has the id 'J999'."}


def test_job_lookup_without_a_server(api):
    assert api.get("/jobs/J01", {})[1]["id"] == "J01"
    with pytest.raises(ApiError) as error:
        api.get("/jobs/J01/extra/parts", {})
    assert error.value.status == 404


def test_jobs_lists_every_posting(base_url):
    status, body, _ = fetch(base_url + "/jobs")
    assert status == 200 and body == {"count": len(load_jobs()), "jobs": load_jobs()}


def test_jobs_takes_the_same_filters_as_the_command_line(base_url):
    url = base_url + "/jobs?type=internship&location=Bangalore&min_stipend=40000&skill=python&skill=SQL&remote_only=false"
    status, body, _ = fetch(url)
    expected = [
        j for j in load_jobs()
        if j["type"] == "internship" and (j["remote"] or j["location"] == "Bengaluru")
        and j["stipend"] >= 40000 and {"python", "sql"} <= set(j["skills"])
    ]
    assert status == 200 and expected and body == {"count": len(expected), "jobs": expected}


def test_jobs_remote_only(base_url):
    body = fetch(base_url + "/jobs?remote_only=true")[1]
    assert body["count"] == sum(j["remote"] for j in load_jobs()) and all(j["remote"] for j in body["jobs"])


def test_jobs_that_fit_nothing_is_an_empty_list_not_an_error(base_url):
    assert fetch(base_url + "/jobs?min_stipend=999999999")[:2] == (200, {"count": 0, "jobs": []})


@pytest.mark.parametrize("query, message", [
    ("type=contract", "'type' must be internship or full-time, not 'contract'."),
    ("min_stipend=lots", "'min_stipend' must be a whole number, not 'lots'."),
    ("min_stipend=-5", "'min_stipend' must be 0 or more, not -5."),
    ("remote_only=maybe", "'remote_only' must be true or false, not 'maybe'."),
    ("type=internship&type=full-time", "Give 'type' once, not 2 times."),
    ("stipend=5", "Unknown parameter: stipend. Allowed here: location, remote_only, type, min_stipend, skill."),
])
def test_a_bad_filter_is_a_400_that_says_what_is_wrong(base_url, query, message):
    assert fetch(base_url + "/jobs?" + query)[:2] == (400, {"error": message})


def test_search_returns_k_scored_jobs_best_first(base_url):
    status, body, _ = fetch(base_url + "/search?q=" + quote("kubernetes go controllers") + "&k=3")
    assert status == 200 and body["query"] == "kubernetes go controllers" and body["count"] == 3
    scores = [r["score"] for r in body["results"]]
    assert scores == sorted(scores, reverse=True)
    assert body["results"][0]["job"] == next(j for j in load_jobs() if j["id"] == "J24")


def test_search_defaults_to_five_results(base_url):
    assert fetch(base_url + "/search?q=python")[1]["count"] == 5


def test_search_gives_the_same_ranking_as_the_index(api, base_url):
    expected = api.index.search(api.embedder.embed_query("train models"), k=4)
    body = fetch(base_url + "/search?q=train+models&k=4")[1]
    assert [r["job"]["id"] for r in body["results"]] == [job["id"] for job, _ in expected]


@pytest.mark.parametrize("query, message", [
    ("", "Give the search text as 'q', for example /search?q=backend+internship."),
    ("q=+++", "Give the search text as 'q', for example /search?q=backend+internship."),
    ("q=python&k=0", "'k' must be from 1 to 50, not 0."),
    ("q=python&k=51", "'k' must be from 1 to 50, not 51."),
    ("q=python&k=many", "'k' must be a whole number, not 'many'."),
    ("q=python&q=go", "Give 'q' once, not 2 times."),
    ("q=python&limit=3", "Unknown parameter: limit. Allowed here: q, k, mode, min_score, diversity, "
                         "location, remote_only, type, min_stipend, skill."),
    ("q=python&min_score=high", "'min_score' must be a number, not 'high'."),
    ("q=python&min_score=nan", "'min_score' must be a number, not 'nan'."),
    ("q=python&mode=fuzzy", "'mode' must be one of semantic, hybrid, rrf, not 'fuzzy'."),
    ("q=python&diversity=2", "'diversity' must be from 0 to 1, not 2."),
    ("q=python&diversity=some", "'diversity' must be a number, not 'some'."),
    ("q=python&type=gig", "'type' must be internship or full-time, not 'gig'."),
    ("q=" + "x" * 1001, "'q' is 1001 characters long; the limit is 1000."),
])
def test_a_bad_search_request_is_a_400_that_says_what_is_wrong(base_url, query, message):
    assert fetch(base_url + "/search?" + query)[:2] == (400, {"error": message})


def test_search_filters_apply_before_the_top_k_cut(base_url):
    plain = fetch(base_url + "/search?q=kubernetes+go+controllers&k=2")[1]
    filtered = fetch(base_url + "/search?q=kubernetes+go+controllers&k=2&type=full-time&skill=k8s")[1]
    assert filtered["count"] == 2
    assert all(r["job"]["type"] == "full-time" and "kubernetes" in r["job"]["skills"] for r in filtered["results"])
    interns = fetch(base_url + "/search?q=kubernetes+go+controllers&k=2&type=internship")[1]
    assert all(r["job"]["type"] == "internship" for r in interns["results"])
    assert [r["job"]["id"] for r in interns["results"]] != [r["job"]["id"] for r in plain["results"]]


def test_search_min_score_drops_weak_results(base_url):
    scores = [r["score"] for r in fetch(base_url + "/search?q=kubernetes+go+controllers&k=50")[1]["results"]]
    cutoff = (scores[2] + scores[3]) / 2
    body = fetch(base_url + f"/search?q=kubernetes+go+controllers&k=50&min_score={cutoff}")[1]
    assert body["count"] == 3 and [r["score"] for r in body["results"]] == scores[:3]


def test_search_that_fits_nothing_is_an_empty_list(base_url):
    status, body, _ = fetch(base_url + "/search?q=python&min_stipend=999999999")
    assert status == 200 and body["count"] == 0 and body["results"] == []


def test_search_mode_defaults_to_semantic(base_url):
    default = fetch(base_url + "/search?q=python+sql")[1]
    assert default["mode"] == "semantic"
    assert fetch(base_url + "/search?q=python+sql&mode=semantic")[1] == default


@pytest.mark.parametrize("mode, fusion", [("hybrid", "weighted"), ("rrf", "rrf")])
def test_search_mode_hybrid_and_rrf_match_hybrid_search(api, base_url, mode, fusion):
    query = "kubernetes on call"
    expected = HybridSearch(api.index, fusion=fusion).search(query, api.embedder.embed_query(query), k=4)
    body = fetch(base_url + "/search?q=" + quote(query) + f"&k=4&mode={mode}&type=full-time")[1]
    assert body["mode"] == mode and body["count"] == 4
    assert all(r["job"]["type"] == "full-time" and 0 <= r["score"] <= 1.0001 for r in body["results"])
    unfiltered = fetch(base_url + "/search?q=" + quote(query) + f"&k=4&mode={mode}")[1]
    assert [(r["job"]["id"], r["score"]) for r in unfiltered["results"]] == [
        (job["id"], round(score, 4)) for job, score in expected]


RESUME = "Built an LLM agent in Python with tool calling. Comfortable with SQL, Docker and Postgres."


def test_match_ranks_jobs_for_a_resume_and_says_why(api, base_url):
    status, body, _ = post(base_url + "/match", {"resume": RESUME, "k": 3})
    expected = match(RESUME, api.index, api.embedder, k=3)
    assert status == 200 and body["count"] == 3
    assert [r["job"]["id"] for r in body["results"]] == [r["job"]["id"] for r in expected]
    top = body["results"][0]
    assert set(top) == {"job", "score", "similarity", "matched_skills", "missing_skills", "why"}
    assert top["why"] == explain(expected[0])


def test_match_takes_the_filters_as_json_fields(api, base_url):
    payload = {"resume": RESUME, "k": 50, "type": "internship", "remote_only": True,
               "min_stipend": 30000, "location": "Pune", "skills": ["python", "llm"]}
    body = post(base_url + "/match", payload)[1]
    prefs = Preferences("Pune", True, "internship", 30000, ("python", "llm"))
    expected = match(RESUME, api.index, api.embedder, prefs, k=50)
    assert expected and [r["job"]["id"] for r in body["results"]] == [r["job"]["id"] for r in expected]


@pytest.mark.parametrize("payload, message", [
    ({}, "Give the resume text as the string field 'resume'."),
    ({"resume": "   "}, "Give the resume text as the string field 'resume'."),
    ({"resume": 5}, "'resume' must be a string."),
    ({"resume": "x", "k": 0}, "'k' must be from 1 to 50, not 0."),
    ({"resume": "x", "k": "3"}, "'k' must be a whole number."),
    ({"resume": "x", "k": True}, "'k' must be a whole number."),
    ({"resume": "x", "remote_only": "yes"}, "'remote_only' must be true or false."),
    ({"resume": "x", "from_profile": "yes"}, "'from_profile' must be true or false."),
    ({"resume": "x", "type": "gig"}, "'type' must be internship or full-time, not 'gig'."),
    ({"resume": "x", "min_stipend": -1}, "'min_stipend' must be 0 or more, not -1."),
    ({"resume": "x", "skills": "python"}, "'skills' must be a list."),
    ({"resume": "x", "skills": ["python", 3]}, "'skills' must be a list of strings."),
    ({"resume": "x", "top": 3}, "Unknown parameter: top. Allowed here: resume, k, from_profile, location, remote_only, "
                                "type, min_stipend, skills."),
    ([1, 2], 'The body must be a JSON object, such as {"resume": "..."}.'),
    (b"{not json", "The body must be JSON in UTF-8."),
    (b"\xff\xfe", "The body must be JSON in UTF-8."),
])
def test_a_bad_match_request_is_a_400_that_says_what_is_wrong(base_url, payload, message):
    assert post(base_url + "/match", payload)[:2] == (400, {"error": message})


def test_a_post_to_an_unknown_path_is_a_404(base_url):
    assert post(base_url + "/nope", {})[:2] == (404, {"error": "There is nothing at /nope."})


def raw_request(base_url, head):
    """Send request lines exactly as given (no body) and return (status, parsed JSON body)."""
    host, port = base_url.removeprefix("http://").split(":")
    with socket.create_connection((host, int(port)), timeout=5) as conn:
        conn.sendall(head.encode("ascii") + b"\r\n\r\n")
        reply = b""
        while chunk := conn.recv(65536):
            reply += chunk
    headers, _, body = reply.partition(b"\r\n\r\n")
    return int(headers.split()[1]), json.loads(body)


def test_a_body_over_the_limit_is_refused_with_413_before_it_is_read(base_url):
    too_long = MAX_BODY_BYTES + 1
    status, body = raw_request(base_url, f"POST /match HTTP/1.1\r\nHost: x\r\nContent-Length: {too_long}")
    assert status == 413 and body == {"error": f"The body is {too_long} bytes; the limit is {MAX_BODY_BYTES}."}


def test_a_body_at_the_limit_is_read(base_url):
    resume = "python " * 20000
    payload = json.dumps({"resume": resume}).encode("utf-8")
    payload += b" " * (MAX_BODY_BYTES - len(payload))  # JSON allows trailing spaces
    assert len(payload) == MAX_BODY_BYTES
    assert post(base_url + "/match", payload)[0] == 200


def test_a_post_without_content_length_is_a_411(base_url):
    status, body = raw_request(base_url, "POST /match HTTP/1.1\r\nHost: x")
    assert status == 411 and body == {"error": "Send a Content-Length header with the body."}


def test_a_negative_content_length_is_a_400(base_url):
    status, body = raw_request(base_url, "POST /match HTTP/1.1\r\nHost: x\r\nContent-Length: -5")
    assert status == 400 and body == {"error": "Content-Length cannot be negative."}


@pytest.mark.parametrize("method, path, takes", [
    ("POST", "/search?q=python", "GET"),
    ("POST", "/health", "GET"),
    ("DELETE", "/jobs/J01", "GET"),
    ("PUT", "/jobs", "GET"),
    ("GET", "/match", "POST"),
    ("PATCH", "/match", "POST"),
])
def test_the_wrong_method_is_a_405_that_names_the_right_one(base_url, method, path, takes):
    status, body, headers = fetch(base_url + path, method=method)
    assert status == 405 and headers["Allow"] == takes
    assert body == {"error": f"{path.split('?')[0]} takes {takes}, not {method}."}


def test_a_post_with_the_wrong_method_is_refused_before_its_body_is_looked_at(base_url):
    assert post(base_url + "/health", b"{not json")[0] == 405


def test_any_method_on_an_unknown_path_is_a_404(base_url):
    for method in ("GET", "POST", "DELETE"):
        assert fetch(base_url + "/nope", method=method)[:2] == (404, {"error": "There is nothing at /nope."})


def test_head_gets_the_status_and_headers_without_a_body(base_url):
    request = urllib.request.Request(base_url + "/health", method="HEAD")
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(request, timeout=5)
    assert error.value.code == 405 and error.value.headers["Allow"] == "GET"
    assert error.value.read() == b""


def test_method_for_knows_every_endpoint(api):
    assert [api.method_for(p) for p in ("/health", "/search", "/jobs", "/jobs/J01", "/match")] == [
        "GET", "GET", "GET", "GET", "POST"]
    assert api.method_for("/nope") is None and api.method_for("/jobs/J01/x/y") is None


def test_similar_lists_the_postings_most_like_one(api, base_url):
    status, body, _ = fetch(base_url + "/jobs/j07/similar?k=3")
    expected = api.index.similar("J07", k=3)
    assert status == 200 and body["id"] == "J07" and body["count"] == 3
    assert [(r["job"]["id"], r["score"]) for r in body["results"]] == [
        (job["id"], round(score, 4)) for job, score in expected]
    assert "J07" not in [r["job"]["id"] for r in body["results"]]


def test_similar_takes_the_filters(base_url):
    body = fetch(base_url + "/jobs/J07/similar?k=50&type=full-time&remote_only=true")[1]
    assert body["count"] and all(r["job"]["type"] == "full-time" and r["job"]["remote"] for r in body["results"])


@pytest.mark.parametrize("path, status, message", [
    ("/jobs/J999/similar", 404, "No job has the id 'J999'."),
    ("/jobs/J07/similar?k=0", 400, "'k' must be from 1 to 50, not 0."),
    ("/jobs/J07/similar?q=x", 400, "Unknown parameter: q. Allowed here: k, diversity, location, remote_only, type, min_stipend, skill."),
    ("/jobs/J07/alike", 404, "There is nothing at /jobs/J07/alike."),
])
def test_a_bad_similar_request_says_what_is_wrong(base_url, path, status, message):
    assert fetch(base_url + path)[:2] == (status, {"error": message})


def test_the_root_lists_the_endpoints(base_url):
    status, body, _ = fetch(base_url + "/")
    assert status == 200 and body == {"name": "jobmatch", "endpoints": ENDPOINTS}
    assert fetch(base_url)[1] == body  # with or without the slash


def test_every_listed_endpoint_exists_under_the_listed_method(api):
    for entry in ENDPOINTS:
        method, path = entry.split()
        assert api.method_for(path.replace("<id>", "J01")) == method, entry


def test_profile_reads_skills_experience_and_interests_from_a_resume(base_url):
    resume = "3 years of experience with Python and k8s. Interested in search and ranking."
    status, body, _ = post(base_url + "/profile", {"resume": resume})
    assert status == 200 and set(body) == {"skills", "years", "interests"}
    assert body["years"] == 3.0 and body["interests"] == ["search", "ranking"]
    assert "python" in body["skills"] and "kubernetes" in body["skills"]


def test_profile_of_a_resume_that_states_no_experience_has_null_years(base_url):
    assert post(base_url + "/profile", {"resume": "I like Go."})[1] == {"skills": ["go"], "years": None, "interests": []}


@pytest.mark.parametrize("payload, message", [
    ({}, "Give the resume text as the string field 'resume'."),
    ({"resume": ["a"]}, "'resume' must be a string."),
    ({"resume": "x", "k": 3}, "Unknown parameter: k. Allowed here: resume."),
])
def test_a_bad_profile_request_is_a_400(base_url, payload, message):
    assert post(base_url + "/profile", payload)[:2] == (400, {"error": message})


def test_search_diversity_picks_with_mmr_from_the_most_relevant_jobs(api, base_url):
    pool = api.index.search(api.embedder.embed_query("python llm"), k=diversity_pool(5))
    expected = mmr(pool, api.index, k=5, diversity=0.9)
    body = fetch(base_url + "/search?q=python+llm&k=5&diversity=0.9")[1]
    plain = fetch(base_url + "/search?q=python+llm&k=5")[1]
    assert [r["job"]["id"] for r in body["results"]] == [job["id"] for job, _ in expected]
    assert body["results"][0] == plain["results"][0] and body["results"] != plain["results"]
    assert fetch(base_url + "/search?q=python+llm&k=5&diversity=0")[1] == plain


def test_similar_diversity_changes_the_list_but_never_returns_the_job_itself(base_url):
    plain = fetch(base_url + "/jobs/J05/similar?k=5")[1]
    diverse = fetch(base_url + "/jobs/J05/similar?k=5&diversity=0.9")[1]
    assert diverse["count"] == 5 and diverse["results"][0] == plain["results"][0]
    assert diverse["results"] != plain["results"]
    assert "J05" not in [r["job"]["id"] for r in diverse["results"]]


FARM_RESUME = ("I spent a summer on a farm with zebra, sheep, goats and cattle, feeding animals at dawn.\n"
               "Interested in kubernetes controllers. I write Go.\n")


def test_match_from_profile_compares_with_the_interests_and_skills_only(api, base_url):
    query_text = profile_query(parse_profile(FARM_RESUME, api.index.jobs))
    expected = match(FARM_RESUME, api.index, api.embedder, k=3, query_text=query_text)
    body = post(base_url + "/match", {"resume": FARM_RESUME, "k": 3, "from_profile": True})[1]
    whole = post(base_url + "/match", {"resume": FARM_RESUME, "k": 3, "from_profile": False})[1]
    assert set(body) == {"count", "results"}
    assert [(r["job"]["id"], r["similarity"]) for r in body["results"]] == [
        (r["job"]["id"], r["similarity"]) for r in expected]
    assert body["results"][0]["similarity"] > whole["results"][0]["similarity"]  # the farm sentence is left out
    assert whole == post(base_url + "/match", {"resume": FARM_RESUME, "k": 3})[1]  # false is the default


def test_match_from_profile_says_so_when_it_falls_back_to_the_whole_text(base_url):
    resume = "I build services and write tests."
    body = post(base_url + "/match", {"resume": resume, "from_profile": True})[1]
    plain = post(base_url + "/match", {"resume": resume})[1]
    assert body.pop("note") == "No interests or known skills were found in the resume, so its whole text was used."
    assert body == plain and "note" not in plain
