"""A small JSON API over the job index, on the standard library's http.server.

Every answer is JSON. An error is {"error": "..."} with a 4xx status.
"""
import json
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from .diversify import diversity_pool, mmr
from .hybrid import HybridSearch
from .match import Preferences, explain, match
from .profile import parse_profile, profile_query


class ApiError(Exception):
    """A request that cannot be answered. Becomes a JSON error with this status."""

    def __init__(self, status, message, allow=None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.allow = allow  # for a 405: the method the path does take


MAX_K = 50            # the most results one request may ask for
MAX_QUERY_CHARS = 1000
MAX_BODY_BYTES = 200_000  # a resume as text is a few thousand bytes; this leaves room and still bounds memory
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


def parse_diversity(params):
    """The 'diversity' parameter: 0 (off, the default) to 1, as for the command line's --diversity."""
    value = parse_float(params, "diversity", 0.0)
    if not 0 <= value <= 1:
        raise ApiError(400, f"'diversity' must be from 0 to 1, not {value:g}.")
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


MATCH_FIELDS = ("resume", "k", "from_profile", "location", "remote_only", "type", "min_stipend", "skills")


def field(body, name, kind, default=None):
    """A field of a JSON body, checked to be of the given type. bool is not accepted where int is asked for."""
    if name not in body or body[name] is None:
        return default
    value = body[name]
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        names = {str: "a string", int: "a whole number", bool: "true or false", list: "a list"}
        raise ApiError(400, f"{name!r} must be {names[kind]}.")
    return value


def preferences_from_body(body):
    """The Preferences a JSON body asks for: the /jobs filters as typed JSON fields, with skills as a list."""
    job_type = field(body, "type", str)
    if job_type is not None and job_type not in JOB_TYPES:
        raise ApiError(400, f"'type' must be {' or '.join(JOB_TYPES)}, not {job_type!r}.")
    min_stipend = field(body, "min_stipend", int, 0)
    if min_stipend < 0:
        raise ApiError(400, f"'min_stipend' must be 0 or more, not {min_stipend}.")
    skills = field(body, "skills", list, [])
    if not all(isinstance(skill, str) for skill in skills):
        raise ApiError(400, "'skills' must be a list of strings.")
    return Preferences(field(body, "location", str), field(body, "remote_only", bool, False),
                       job_type, min_stipend, tuple(skills))


# What GET / answers with: one line per endpoint, so the API explains itself.
ENDPOINTS = {
    "GET /": "this list",
    "GET /health": "status and the number of postings",
    "GET /jobs": "postings that fit the filters: location, remote_only, type, min_stipend, skill (repeatable)",
    "GET /jobs/<id>": "one posting",
    "GET /jobs/<id>/similar": "postings most like one; takes k, diversity and the filters",
    "GET /search": "postings closest in meaning to q; takes k, mode (semantic, hybrid, rrf), min_score, "
                   "diversity (0 to 1) and the filters",
    "POST /match": "jobs ranked for a resume: JSON body with resume, and optionally k, from_profile and the filters "
                   "(skills as a list)",
    "POST /profile": "skills, years of experience and interests read from a resume: JSON body with resume",
}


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
        check_names(params, ("q", "k", "mode", "min_score", "diversity", *FILTER_PARAMS))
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
        diversity = parse_diversity(params)
        pool = diversity_pool(k) if diversity else k
        prefs = preferences_from_params(params)
        allowed = {job["id"] for job in self.index.jobs if prefs.allows(job)}
        vector = self.embedder.embed_query(query)
        if mode == "semantic":
            results = self.index.search(vector, k=pool, allowed=allowed)
        else:
            results = self.hybrid[mode].search(query, vector, k=pool, allowed=allowed)
        if min_score is not None:
            results = [(job, score) for job, score in results if score >= min_score]
        if diversity:
            results = mmr(results, self.index, k=k, diversity=diversity)  # listed in the order picked
        return 200, {
            "query": query,
            "mode": mode,
            "count": len(results),
            "results": [{"score": round(score, 4), "job": job} for job, score in results],
        }

    def similar(self, job_id, params):
        """GET /jobs/<id>/similar?k=...: the postings most like this one. Takes the /jobs filters too."""
        check_names(params, ("k", "diversity", *FILTER_PARAMS))
        job = self.job(job_id)
        k = parse_int(params, "k", default=5, lowest=1, highest=MAX_K)
        diversity = parse_diversity(params)
        prefs = preferences_from_params(params)
        allowed = {other["id"] for other in self.index.jobs if prefs.allows(other)}
        results = self.index.similar(job["id"], k=diversity_pool(k) if diversity else k, allowed=allowed)
        if diversity:
            results = mmr(results, self.index, k=k, diversity=diversity)
        return 200, {
            "id": job["id"],
            "count": len(results),
            "results": [{"score": round(score, 4), "job": other} for other, score in results],
        }

    def match(self, body):
        """POST /match with {"resume": "...text..."}: the jobs ranked for that resume, each with its "why".

        Optional fields: k, and the filters location, remote_only, type, min_stipend, skills.
        With "from_profile": true, jobs are compared with the interests and skills read
        from the resume instead of its whole text, as `match --from-profile` does.
        """
        check_names(body, MATCH_FIELDS)
        resume = field(body, "resume", str, "")
        if not resume.strip():
            raise ApiError(400, "Give the resume text as the string field 'resume'.")
        k = field(body, "k", int, 5)
        if not 1 <= k <= MAX_K:
            raise ApiError(400, f"'k' must be from 1 to {MAX_K}, not {k}.")
        payload = {}
        query_text = None
        if field(body, "from_profile", bool, False):
            query_text = profile_query(parse_profile(resume, self.index.jobs))
            if not query_text:
                payload["note"] = "No interests or known skills were found in the resume, so its whole text was used."
        results = match(resume, self.index, self.embedder, preferences_from_body(body), k=k, query_text=query_text)
        payload.update(count=len(results), results=[{**r, "why": explain(r)} for r in results])
        return 200, payload

    def profile(self, body):
        """POST /profile with {"resume": "...text..."}: the skills, years of experience and interests read from it."""
        check_names(body, ("resume",))
        resume = field(body, "resume", str, "")
        if not resume.strip():
            raise ApiError(400, "Give the resume text as the string field 'resume'.")
        return 200, asdict(parse_profile(resume, self.index.jobs))

    def post(self, path, body):
        """The (status, payload) for a POST whose JSON body is the dict `body`."""
        if path == "/match":
            return self.match(body)
        if path == "/profile":
            return self.profile(body)
        raise self.no_route(path, "POST")

    def method_for(self, path):
        """The one method this path answers to ("GET" or "POST"), or None if nothing is there."""
        if path in ("/match", "/profile"):
            return "POST"
        parts = path.strip("/").split("/")
        if path in ("/", "/health", "/search", "/jobs") or (parts[0] == "jobs" and len(parts) == 2):
            return "GET"
        if parts[0] == "jobs" and len(parts) == 3 and parts[2] == "similar":
            return "GET"
        return None

    def no_route(self, path, method):
        """The error for a request no endpoint took: 405 if the path exists under another method, else 404."""
        right_method = self.method_for(path)
        if right_method and right_method != method:
            return ApiError(405, f"{path} takes {right_method}, not {method}.", allow=right_method)
        return ApiError(404, f"There is nothing at {path}.")

    def get(self, path, params):
        """The (status, payload) for a GET. `params` maps each query-string name to its list of values."""
        if path == "/":
            return 200, {"name": "jobmatch", "endpoints": ENDPOINTS}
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
        if parts[0] == "jobs" and len(parts) == 3 and parts[2] == "similar":
            return self.similar(parts[1], params)
        raise self.no_route(path, "GET")


def make_handler(api):
    """A request handler class bound to this JobAPI."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "jobmatch"

        def do_GET(self):
            self.answer(lambda path, params: api.get(path, params))

        def do_POST(self):
            self.answer(lambda path, params: api.post(path, self.read_json()))

        def refuse(self):
            self.answer(None)  # no endpoint takes this method: a 405 or a 404, depending on the path

        do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = refuse

        def answer(self, respond):
            """Send respond(path, query parameters), or the ApiError raised on the way, as JSON."""
            url = urlsplit(self.path)
            path = unquote(url.path).rstrip("/") or "/"
            allow = None
            try:
                if api.method_for(path) != self.command:  # checked first, so a wrong method never reads a body
                    raise api.no_route(path, self.command)
                status, payload = respond(path, parse_qs(url.query))
            except ApiError as e:
                status, payload, allow = e.status, {"error": e.message}, e.allow
            self.send_json(status, payload, allow)

        def read_json(self):
            """The request body as a dict, or an ApiError that says why it is not one."""
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                raise ApiError(411, "Send a Content-Length header with the body.") from None
            if length < 0:
                raise ApiError(400, "Content-Length cannot be negative.")
            if length > MAX_BODY_BYTES:
                # answered without reading the body, so the size of a request never decides how much memory is used
                self.close_connection = True
                raise ApiError(413, f"The body is {length} bytes; the limit is {MAX_BODY_BYTES}.")
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except ValueError:  # covers bad UTF-8 and bad JSON
                raise ApiError(400, "The body must be JSON in UTF-8.") from None
            if not isinstance(body, dict):
                raise ApiError(400, "The body must be a JSON object, such as {\"resume\": \"...\"}.")
            return body

        def send_json(self, status, payload, allow=None):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            if allow:
                self.send_header("Allow", allow)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":  # a HEAD answer has headers only
                self.wfile.write(body)

        def log_message(self, format, *args):
            pass  # no line on stderr for every request

    return Handler


def make_server(api, host="127.0.0.1", port=0):
    """An HTTP server for this JobAPI. Port 0 asks the system for any free port (see server_address)."""
    return ThreadingHTTPServer((host, port), make_handler(api))
