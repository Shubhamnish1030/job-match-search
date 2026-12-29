"""A small JSON API over the job index, on the standard library's http.server.

Every answer is JSON. An error is {"error": "..."} with a 4xx status.
"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from .hybrid import HybridSearch
from .match import Preferences


class ApiError(Exception):
    """A request that cannot be answered. Becomes a JSON error with this status."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


MAX_K = 50            # the most results one request may ask for
MAX_QUERY_CHARS = 1000
SEARCH_MODES = ("semantic", "hybrid", "rrf")
FILTER_PARAMS = ("location", "remote_only", "type", "min_stipend", "skill")
JOB_TYPES = ("internship", "full-time")


def one(params, name, default=None):
    """The single value of a parameter, or `default` if it is absent. Giving it twice is a 400."""
    values = params.get(name, [])
    if len(values) > 1:
        raise ApiError(400, f"Give {name!r} once, not {len(values)} times.")
    return values[0] if values else default


def check_names(params, allowed):
    """A 400 that names any parameter this endpoint does not take, so a typo is not silently ignored."""
    unknown = sorted(set(params) - set(allowed))
    if unknown:
        raise ApiError(400, f"Unknown parameter: {', '.join(unknown)}. Allowed here: {', '.join(allowed)}.")


def parse_bool(params, name):
    value = one(params, name, "false").lower()
    if value not in ("true", "false", "1", "0"):
        raise ApiError(400, f"{name!r} must be true or false, not {value!r}.")
    return value in ("true", "1")


def parse_int(params, name, default, lowest, highest=None):
    text = one(params, name)
    if text is None:
        return default
    try:
        value = int(text)
    except ValueError:
        raise ApiError(400, f"{name!r} must be a whole number, not {text!r}.") from None
    if value < lowest or (highest is not None and value > highest):
        limits = f"from {lowest} to {highest}" if highest is not None else f"{lowest} or more"
        raise ApiError(400, f"{name!r} must be {limits}, not {value}.")
    return value


def parse_float(params, name, default=None):
    text = one(params, name)
    if text is None:
        return default
    try:
        value = float(text)
    except ValueError:
        value = float("nan")
    if value != value or value in (float("inf"), float("-inf")):
        raise ApiError(400, f"{name!r} must be a number, not {text!r}.")
    return value


def preferences_from_params(params):
    """The Preferences the filter parameters ask for. The names match the command line's options."""
    job_type = one(params, "type")
    if job_type is not None and job_type not in JOB_TYPES:
        raise ApiError(400, f"'type' must be {' or '.join(JOB_TYPES)}, not {job_type!r}.")
    return Preferences(
        location=one(params, "location"),
        remote_only=parse_bool(params, "remote_only"),
        job_type=job_type,
        min_stipend=parse_int(params, "min_stipend", default=0, lowest=0),
        skills=tuple(params.get("skill", [])),  # repeat skill=... to require several
    )


class JobAPI:
    """Answers requests from an index and an embedder. Knows nothing about sockets, so it is easy to test."""

    def __init__(self, index, embedder):
        self.index = index
        self.embedder = embedder
        self.by_id = {job["id"]: job for job in index.jobs}
        self.hybrid = {"hybrid": HybridSearch(index), "rrf": HybridSearch(index, fusion="rrf")}

    def job(self, job_id):
        """The posting with this id, in any letter case, or a 404."""
        job = self.by_id.get(job_id.strip().upper())
        if job is None:
            raise ApiError(404, f"No job has the id {job_id!r}.")
        return job

    def search(self, params):
        """GET /search?q=...&k=...: the k postings closest in meaning to q.

        Takes the /jobs filters too, applied before ranking, and min_score to drop weak results.
        mode=hybrid mixes in keyword matches and mode=rrf fuses the two rankings by position;
        either way the scores then run from 0 to 1 within the query.
        """
        check_names(params, ("q", "k", "mode", "min_score", *FILTER_PARAMS))
        mode = one(params, "mode", "semantic")
        if mode not in SEARCH_MODES:
            raise ApiError(400, f"'mode' must be one of {', '.join(SEARCH_MODES)}, not {mode!r}.")
        query = (one(params, "q") or "").strip()
        if not query:
            raise ApiError(400, "Give the search text as 'q', for example /search?q=backend+internship.")
        if len(query) > MAX_QUERY_CHARS:
            raise ApiError(400, f"'q' is {len(query)} characters long; the limit is {MAX_QUERY_CHARS}.")
        k = parse_int(params, "k", default=5, lowest=1, highest=MAX_K)
        min_score = parse_float(params, "min_score")
        prefs = preferences_from_params(params)
        allowed = {job["id"] for job in self.index.jobs if prefs.allows(job)}
        vector = self.embedder.embed_query(query)
        if mode == "semantic":
            results = self.index.search(vector, k=k, allowed=allowed)
        else:
            results = self.hybrid[mode].search(query, vector, k=k, allowed=allowed)
        if min_score is not None:
            results = [(job, score) for job, score in results if score >= min_score]
        return 200, {
            "query": query,
            "mode": mode,
            "count": len(results),
            "results": [{"score": round(score, 4), "job": job} for job, score in results],
        }

    def get(self, path, params):
        """The (status, payload) for a GET. `params` maps each query-string name to its list of values."""
        if path == "/health":
            return 200, {"status": "ok", "jobs": len(self.index.jobs)}
        if path == "/search":
            return self.search(params)
        if path == "/jobs":
            check_names(params, FILTER_PARAMS)
            prefs = preferences_from_params(params)
            fitting = [job for job in self.index.jobs if prefs.allows(job)]
            return 200, {"count": len(fitting), "jobs": fitting}
        parts = path.strip("/").split("/")
        if parts[0] == "jobs" and len(parts) == 2:
            return 200, self.job(parts[1])
        raise ApiError(404, f"There is nothing at {path}.")


def make_handler(api):
    """A request handler class bound to this JobAPI."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "jobmatch"

        def do_GET(self):
            url = urlsplit(self.path)
            try:
                status, payload = api.get(unquote(url.path).rstrip("/") or "/", parse_qs(url.query))
            except ApiError as e:
                status, payload = e.status, {"error": e.message}
            self.send_json(status, payload)

        def send_json(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass  # no line on stderr for every request

    return Handler


def make_server(api, host="127.0.0.1", port=0):
    """An HTTP server for this JobAPI. Port 0 asks the system for any free port (see server_address)."""
    return ThreadingHTTPServer((host, port), make_handler(api))
