"""Serve the custom local frontend and a thin, same-origin search API.

Run from the workspace root:
  SciFact/.venv/bin/python TREC-COVID/web/server.py
"""
import argparse
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

from service import RequestError, SearchService

ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT / "public"
COOKIE = "scientific_search_session"
MAX_BODY = 32 * 1024
STATIC = {
    "/": (PUBLIC / "index.html", "text/html; charset=utf-8"),
    "/app.css": (PUBLIC / "app.css", "text/css; charset=utf-8"),
    "/app.js": (PUBLIC / "app.js", "text/javascript; charset=utf-8"),
    "/icons.svg": (PUBLIC / "icons.svg", "image/svg+xml"),
    **{f"/fonts/source-serif-4-{subset}.woff2":
       (ROOT.parent / "assets/fonts" / f"source-serif-4-{subset}.woff2", "font/woff2")
       for subset in ("latin", "latin-ext")},
}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "ScientificSearch"
    sys_version = ""

    def setup(self):
        super().setup()
        self.connection.settimeout(240)

    def log_message(self, format, *args):
        # No question text, bodies, cookies or provider responses in access logs.
        pass

    def respond(self, status, body=b"", content_type="application/json", cookie=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        if cookie:
            self.send_header("Set-Cookie", f"{COOKIE}={cookie}; Path=/; HttpOnly; SameSite=Strict")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def json(self, status, value, cookie=None):
        self.respond(status, json.dumps(value, ensure_ascii=False, allow_nan=False).encode(), cookie=cookie)

    def allowed_host(self):
        port = self.server.server_port
        host = self.headers.get("Host", "")
        if host not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            raise RequestError("Use the local Scientific Search address.", 403)
        origin = self.headers.get("Origin")
        if origin is not None and origin != "http://" + host:
            raise RequestError("This request must come from Scientific Search.", 403)
        if self.headers.get("Sec-Fetch-Site") == "cross-site":
            raise RequestError("This request must come from Scientific Search.", 403)

    def identity(self):
        try:
            cookie = SimpleCookie(self.headers.get("Cookie", ""))
            return cookie[COOKIE].value if COOKIE in cookie else None
        except Exception:
            return None

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        try:
            self.allowed_host()
            path = urlsplit(self.path).path
            if path in STATIC:
                file, mime = STATIC[path]
                self.respond(200, file.read_bytes(), mime)
            elif path == "/favicon.ico":
                self.respond(204)
            elif path == "/api/session":
                session = self.server.service.session(self.identity())
                self.json(200, self.server.service.bootstrap(session), cookie=session.id)
            elif path == "/api/status":
                self.json(200, self.server.service.health())
            else:
                self.json(404, dict(error="This page could not be found."))
        except RequestError as error:
            self.json(error.status, dict(error=str(error)))
        except (OSError, ValueError):
            self.json(503, dict(error="Search is temporarily unavailable."))

    def do_POST(self):
        try:
            self.allowed_host()
            if self.headers.get("Content-Type", "").split(";", 1)[0] != "application/json":
                raise RequestError("Send a JSON request.", 415)
            length = self.headers.get("Content-Length", "")
            if not length.isdigit() or not 0 < int(length) <= MAX_BODY:
                raise RequestError("The request is too large or incomplete.", 413)
            if self.headers.get("Transfer-Encoding"):
                raise RequestError("Chunked requests are not supported.")
            body = json.loads(self.rfile.read(int(length)))
            if not isinstance(body, dict):
                raise RequestError("Send a JSON object.")
            session = self.server.service.existing_session(self.identity(), self.headers.get("X-CSRF-Token"))
            path = urlsplit(self.path).path
            if path == "/api/search":
                if set(body) != {"query"}:
                    raise RequestError("Search accepts a question only.")
                self.json(200, self.server.service.search(session, body["query"]))
            elif path == "/api/feedback":
                if set(body) != {"result_id", "paper_id", "label"}:
                    raise RequestError("Unexpected feedback fields.")
                self.json(200, self.server.service.vote(session, body))
            else:
                self.json(404, dict(error="This action could not be found."))
        except RequestError as error:
            self.close_connection = True
            self.json(error.status, dict(error=str(error)))
        except (ValueError, UnicodeError):
            self.close_connection = True
            self.json(400, dict(error="The request could not be read. Please try again."))
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True


def make_server(port=8512, service=None):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.service = service if service is not None else SearchService()
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8512)
    args = parser.parse_args()
    server = make_server(args.port)
    server.service.start()
    print(f"Scientific Search: http://127.0.0.1:{server.server_port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.service.close()


if __name__ == "__main__":
    main()
