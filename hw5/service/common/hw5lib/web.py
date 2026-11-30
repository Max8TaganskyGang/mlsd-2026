"""Минимальный JSON HTTP-сервер на стандартной библиотеке (без внешних зависимостей)."""

from __future__ import annotations

import json
import logging
import re
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

log = logging.getLogger("hw5.web")


class HttpError(Exception):
    def __init__(self, status: int, code: str, message: str = "") -> None:
        super().__init__(code)
        self.status = status
        self.code = code
        self.message = message or code


class Request:
    def __init__(self, method: str, path: str, query: dict[str, list[str]], body: bytes, params: dict[str, str]):
        self.method = method
        self.path = path
        self.query = query
        self.body = body
        self.params = params

    def arg(self, name: str) -> str | None:
        values = self.query.get(name)
        return values[0] if values else None

    def json(self) -> Any:
        if not self.body:
            raise HttpError(400, "invalid_request", "пустое тело запроса")
        try:
            return json.loads(self.body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            raise HttpError(400, "invalid_request", "тело не является JSON") from error


Handler = Callable[[Request], tuple[int, Any]]


class App:
    def __init__(self, name: str, failure_code: str = "internal_error", failure_status: int = 500) -> None:
        self.name = name
        # необработанный сбой отвечает объявленным кодом ошибки сервиса
        self.failure_code = failure_code
        self.failure_status = failure_status
        self.routes: list[tuple[str, re.Pattern[str], Handler]] = []

    def route(self, method: str, pattern: str) -> Callable[[Handler], Handler]:
        regex = re.compile("^" + re.sub(r"\{(\w+)\}", r"(?P<\1>[^/]+)", pattern) + "$")

        def decorator(func: Handler) -> Handler:
            self.routes.append((method, regex, func))
            return func

        return decorator

    def dispatch(self, method: str, raw_path: str, body: bytes) -> tuple[int, Any]:
        parts = urlsplit(raw_path)
        path = parts.path.rstrip("/") or "/"
        path_matched = False
        for route_method, regex, func in self.routes:
            match = regex.match(path)
            if not match:
                continue
            path_matched = True
            if route_method != method:
                continue
            request = Request(method, path, parse_qs(parts.query), body, match.groupdict())
            try:
                return func(request)
            except HttpError as error:
                return error.status, {"error": {"code": error.code, "message": error.message}}
            except Exception as error:  # noqa: BLE001
                log.error("unhandled error: %s\n%s", error, traceback.format_exc())
                return self.failure_status, {
                    "error": {"code": self.failure_code, "message": f"{type(error).__name__}: {str(error)[:200]}"}
                }
        if path_matched:
            return 405, {"error": {"code": "method_not_allowed", "message": method}}
        return 404, {"error": {"code": "invalid_request", "message": "unknown endpoint " + path}}

    def serve(self, port: int) -> None:
        app = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _handle(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length > 0 else b""
                status, payload = app.dispatch(self.command, self.path, body)
                data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    log.debug("client closed connection before the response")

            do_GET = _handle
            do_POST = _handle
            do_PUT = _handle
            do_DELETE = _handle

            def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D401
                log.debug("%s " + fmt, app.name, *args)

        ThreadingHTTPServer.daemon_threads = True
        server = ThreadingHTTPServer(("0.0.0.0", port), _Handler)
        log.info("%s listening on %d", self.name, port)
        server.serve_forever()


def http_json(method: str, url: str, payload: Any = None, timeout: float = 5.0) -> tuple[int, Any]:
    """HTTP-вызов другого сервиса; сетевые ошибки поднимаются как OSError."""
    import urllib.error
    import urllib.request

    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            return response.status, json.loads(raw.decode("utf-8")) if raw else None
    except urllib.error.HTTPError as error:
        raw = error.read()
        try:
            return error.code, json.loads(raw.decode("utf-8")) if raw else None
        except ValueError:
            return error.code, None
