"""A small JSON API over the job index, on the standard library's http.server.

Every answer is JSON. An error is {"error": "..."} with a 4xx status.
"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit


class ApiError(Exception):
    """A request that cannot be answered. Becomes a JSON error with this status."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


class JobAPI:
    """Answers requests from an index and an embedder. Knows nothing about sockets, so it is easy to test."""

    def __init__(self, index, embedder):
        self.index = index
        self.embedder = embedder
        self.by_id = {job["id"]: job for job in index.jobs}

    def job(self, job_id):
        """The posting with this id, in any letter case, or a 404."""
        job = self.by_id.get(job_id.strip().upper())
        if job is None:
            raise ApiError(404, f"No job has the id {job_id!r}.")
        return job

    def get(self, path, params):
        """The (status, payload) for a GET. `params` maps each query-string name to its list of values."""
        if path == "/health":
            return 200, {"status": "ok", "jobs": len(self.index.jobs)}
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
