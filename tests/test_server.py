"""API tests. Each one starts the server on a free port of 127.0.0.1 and shuts it down again."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from fakes import FakeEmbedder
from jobmatch.data import job_text, load_jobs
from jobmatch.index import JobIndex
from jobmatch.server import JobAPI, make_server


@pytest.fixture(scope="module")
def api():
    jobs = load_jobs()
    embedder = FakeEmbedder([job_text(j) for j in jobs])
    return JobAPI(JobIndex.build(jobs, embedder), embedder)


@pytest.fixture
def base_url(api):
    """The address of a running server. It is stopped when the test ends."""
    server = make_server(api)  # 127.0.0.1, any free port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    yield f"http://{host}:{port}"
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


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
