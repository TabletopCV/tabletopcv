# SPDX-License-Identifier: Apache-2.0
"""Stdlib ``ThreadingHTTPServer`` HTTP + SSE server for ``tabletopcv bridge``."""

from __future__ import annotations

import json
import queue
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

import cardvision
from cardvision.bridge.state import _UNSET, MAX_T_SEC, BridgeState
from cardvision.bridge.ui import STATIC_ASSETS, render_desk_html, render_overlay_html
from cardvision.serve.server import (
    IMAGE_CONTENT_TYPES,
    MAX_IMAGE_BODY_BYTES,
    _ApiError,
    _check_request_framing,
    _decode_base64_payload,
    _decode_image_rgb,
    _media_type,
    _parse_float,
    _read_bounded_body,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8788
DEFAULT_REQUEST_TIMEOUT_SEC = 30.0
_SSE_WAIT_SEC = 1.0
_SSE_KEEPALIVE_SEC = 15.0


@dataclass(frozen=True)
class BridgeResponse:
    """One serialized HTTP response returned by ``BridgeApp.dispatch``."""

    status: int
    body: bytes
    content_type: str = "application/json; charset=utf-8"
    headers: dict[str, str] = field(default_factory=dict)


def _json_response(status: int, payload: Mapping[str, Any], headers: Mapping[str, str] | None = None) -> BridgeResponse:
    body = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    return BridgeResponse(status=status, body=body, headers=dict(headers or {}))


def _error_response(status: int, code: str, message: str, headers: Mapping[str, str] | None = None) -> BridgeResponse:
    return _json_response(status, {"error": {"code": code, "message": message}}, headers=headers)


def _format_sse(event_kind: str, seq: int, payload: Mapping[str, Any]) -> bytes:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event_kind}\nid: {seq}\ndata: {data}\n\n".encode("utf-8")


def _parse_last_event_id(headers: Mapping[str, Any]) -> int | None:
    """Parse an SSE ``Last-Event-ID`` header as a non-negative integer, else ``None``."""
    get_all = getattr(headers, "get_all", None)
    values = (get_all("Last-Event-ID") or []) if callable(get_all) else (
        [headers["Last-Event-ID"]]
        if "Last-Event-ID" in headers
        else ([headers["last-event-id"]] if "last-event-id" in headers else [])
    )
    if len(values) != 1:
        return None
    raw = str(values[0]).strip()
    if not raw or not raw.isascii() or not raw.isdigit():
        return None
    return int(raw)


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _parse_host_header(raw_host: str, *, default_port: int) -> tuple[str, int] | None:
    text = raw_host.strip()
    if not text or any(ch.isspace() for ch in text) or "/" in text or "@" in text or "\\" in text:
        return None
    try:
        parsed = urlsplit(f"//{text}")
        port = parsed.port
    except ValueError:
        return None
    if not parsed.hostname or parsed.path or parsed.query or parsed.fragment:
        return None
    hostname = parsed.hostname.lower().rstrip(".")
    resolved_port = default_port if port is None else port
    return hostname, resolved_port


def _check_host_header(headers: Mapping[str, Any], *, enforce_loopback: bool, expected_port: int | None) -> _ApiError | None:
    get_all = getattr(headers, "get_all", None)
    host_headers = (get_all("Host") or []) if callable(get_all) else (
        [headers["Host"]] if "Host" in headers else ([headers["host"]] if "host" in headers else [])
    )
    if len(host_headers) > 1:
        return _ApiError(400, "INVALID_HOST", "multiple Host headers are not allowed")
    if not enforce_loopback:
        return None
    if not host_headers:
        return _ApiError(403, "FORBIDDEN_HOST", "missing Host header on loopback bridge")
    parsed_host = _parse_host_header(str(host_headers[0]), default_port=80)
    if parsed_host is None:
        return _ApiError(403, "FORBIDDEN_HOST", "invalid Host header")
    hostname, port = parsed_host
    if hostname not in _LOOPBACK_HOSTS:
        return _ApiError(403, "FORBIDDEN_HOST", "foreign Host header rejected (DNS rebinding guard)")
    if expected_port is not None and port != expected_port:
        return _ApiError(403, "FORBIDDEN_HOST", "Host port does not match bridge listen port")
    return None


def _same_origin_check(headers: Mapping[str, Any]) -> None:
    """Reject duplicate or cross-origin browser POSTs targeting local operator or frame endpoints."""
    get_all = getattr(headers, "get_all", None)
    origin_headers = (get_all("Origin") or []) if callable(get_all) else (
        [headers["Origin"]] if "Origin" in headers else ([headers["origin"]] if "origin" in headers else [])
    )
    if len(origin_headers) > 1:
        raise _ApiError(403, "CROSS_ORIGIN_FORBIDDEN", "multiple Origin headers are not allowed")
    if not origin_headers:
        return
    origin = str(origin_headers[0]).strip()
    if not origin:
        raise _ApiError(403, "CROSS_ORIGIN_FORBIDDEN", "empty Origin header")
    try:
        parsed_origin = urlsplit(origin)
        origin_port = parsed_origin.port
    except ValueError:
        raise _ApiError(403, "CROSS_ORIGIN_FORBIDDEN", "invalid Origin header") from None
    if (
        parsed_origin.scheme.lower() != "http"
        or not parsed_origin.hostname
        or parsed_origin.username is not None
        or parsed_origin.password is not None
        or parsed_origin.path != ""
        or parsed_origin.query != ""
        or parsed_origin.fragment != ""
    ):
        raise _ApiError(403, "CROSS_ORIGIN_FORBIDDEN", "cross-origin POST requests are forbidden")
    raw_host = headers.get("Host") if "Host" in headers else headers.get("host", "")
    parsed_host = _parse_host_header(str(raw_host), default_port=80)
    if parsed_host is None:
        raise _ApiError(403, "CROSS_ORIGIN_FORBIDDEN", "cross-origin POST requests are forbidden")
    origin_resolved = (parsed_origin.hostname.lower().rstrip("."), 80 if origin_port is None else origin_port)
    if origin_resolved != parsed_host:
        raise _ApiError(403, "CROSS_ORIGIN_FORBIDDEN", "cross-origin POST requests are forbidden")


class BridgeApp:
    """Request router for ``tabletopcv bridge`` API routes and built-in local UIs."""

    def __init__(
        self,
        state: BridgeState,
        *,
        max_image_bytes: int = MAX_IMAGE_BODY_BYTES,
        enforce_loopback_host: bool = False,
        expected_port: int | None = None,
    ) -> None:
        self.state = state
        self.max_image_bytes = max_image_bytes
        self.enforce_loopback_host = enforce_loopback_host
        self.expected_port = expected_port
        self._overlay_html = render_overlay_html(state.slot.display_name).encode("utf-8")
        self._desk_html = render_desk_html(state.slot.display_name).encode("utf-8")

    def _api_headers(self) -> dict[str, str]:
        return {
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'",
            "Cache-Control": "no-store",
        }

    def _html_csp(self, *, allow_media: bool, frame_ancestors: str) -> str:
        img_src = "img-src 'self' data: blob:" if allow_media else "img-src 'self' data:"
        if self.state.allowed_art_origin:
            img_src += f" {self.state.allowed_art_origin}"
        parts = [
            "default-src 'none'",
            "script-src 'self'",
            "style-src 'self'",
            "connect-src 'self'",
            img_src,
            "base-uri 'none'",
            f"frame-ancestors {frame_ancestors}",
        ]
        if allow_media:
            parts.append("media-src 'self' blob: mediastream:")
        return "; ".join(parts)

    def _html_headers(self, *, allow_media: bool, frame_ancestors: str) -> dict[str, str]:
        return {
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": self._html_csp(allow_media=allow_media, frame_ancestors=frame_ancestors),
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
        }

    def _asset_headers(self) -> dict[str, str]:
        return {
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        }

    def max_body_bytes(self, method: str) -> int:
        if method.upper() != "POST":
            return 0
        return self.max_image_bytes

    def _parse_json_object(self, body: bytes) -> dict[str, Any]:
        if not body:
            return {}
        try:
            doc = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _ApiError(400, "INVALID_JSON", f"request body is not valid UTF-8 JSON: {exc}") from None
        if not isinstance(doc, dict):
            raise _ApiError(400, "INVALID_JSON", "JSON request body must be an object")
        return doc

    def dispatch(
        self,
        method: str,
        raw_target: str,
        headers: Mapping[str, str],
        body: bytes = b"",
    ) -> BridgeResponse:
        method_upper = method.upper()
        parsed = urlsplit(raw_target)
        path = parsed.path
        query = {k: vals[-1] for k, vals in parse_qs(parsed.query, keep_blank_values=False).items() if vals}
        headers_lower = {k.lower(): v for k, v in headers.items()}
        api_headers = self._api_headers()

        try:
            host_err = _check_host_header(
                headers,
                enforce_loopback=self.enforce_loopback_host,
                expected_port=self.expected_port,
            )
            if host_err is not None:
                raise host_err

            if path == "/":
                if method_upper != "GET":
                    raise _ApiError(405, "METHOD_NOT_ALLOWED", "use GET /")
                return BridgeResponse(
                    status=302,
                    body=b"",
                    content_type="text/plain; charset=utf-8",
                    headers={**api_headers, "Location": "/desk"},
                )

            if path == "/overlay":
                if method_upper != "GET":
                    raise _ApiError(405, "METHOD_NOT_ALLOWED", "use GET /overlay")
                return BridgeResponse(
                    status=200,
                    body=self._overlay_html,
                    content_type="text/html; charset=utf-8",
                    headers=self._html_headers(allow_media=False, frame_ancestors="'self'"),
                )

            if path == "/desk":
                if method_upper != "GET":
                    raise _ApiError(405, "METHOD_NOT_ALLOWED", "use GET /desk")
                return BridgeResponse(
                    status=200,
                    body=self._desk_html,
                    content_type="text/html; charset=utf-8",
                    headers=self._html_headers(allow_media=True, frame_ancestors="'none'"),
                )

            if path.startswith("/assets/"):
                if method_upper != "GET":
                    raise _ApiError(405, "METHOD_NOT_ALLOWED", "use GET /assets/<name>")
                name = path[len("/assets/") :]
                asset = STATIC_ASSETS.get(name)
                if asset is None:
                    raise _ApiError(404, "NOT_FOUND", f"unknown asset {name!r}")
                ctype, data = asset
                return BridgeResponse(status=200, body=data, content_type=ctype, headers=self._asset_headers())

            if path == "/v1/health":
                if method_upper != "GET":
                    raise _ApiError(405, "METHOD_NOT_ALLOWED", "use GET /v1/health")
                payload = self.state.health()
                payload["version"] = cardvision.__version__
                return _json_response(200, payload, headers=api_headers)

            if path == "/events":
                raise _ApiError(405, "METHOD_NOT_ALLOWED", "use GET /events")

            if path == "/v2/events":
                raise _ApiError(405, "METHOD_NOT_ALLOWED", "use GET /v2/events")

            if path == "/v1/state":
                if method_upper != "GET":
                    raise _ApiError(405, "METHOD_NOT_ALLOWED", "use GET /v1/state")
                return _json_response(200, self.state.snapshot_event().to_json(), headers=api_headers)

            if path == "/v2/state":
                if method_upper != "GET":
                    raise _ApiError(405, "METHOD_NOT_ALLOWED", "use GET /v2/state")
                return _json_response(200, self.state.v2_snapshot_event(), headers=api_headers)

            if path == "/v1/chapters":
                if method_upper != "GET":
                    raise _ApiError(405, "METHOD_NOT_ALLOWED", "use GET /v1/chapters")
                return _json_response(200, self.state.chapters_payload(), headers=api_headers)

            if path == "/v1/operator/chapters/reset":
                if method_upper != "POST":
                    raise _ApiError(405, "METHOD_NOT_ALLOWED", "use POST /v1/operator/chapters/reset")
                _same_origin_check(headers)
                return _json_response(200, self.state.reset_chapters(), headers=api_headers)

            if path == "/v1/frame":
                if method_upper != "POST":
                    raise _ApiError(405, "METHOD_NOT_ALLOWED", "use POST /v1/frame")
                _same_origin_check(headers)
                if len(body) > self.max_image_bytes:
                    raise _ApiError(413, "PAYLOAD_TOO_LARGE", f"request body exceeds {self.max_image_bytes} bytes")
                snap = self._handle_frame(headers_lower, query, body)
                return _json_response(200, snap, headers=api_headers)

            if path == "/v1/operator/spotlight":
                if method_upper != "POST":
                    raise _ApiError(405, "METHOD_NOT_ALLOWED", "use POST /v1/operator/spotlight")
                _same_origin_check(headers)
                doc = self._parse_json_object(body)
                if "cardId" not in doc:
                    raise _ApiError(400, "INVALID_REQUEST", "cardId is required")
                try:
                    snap_ev = self.state.spotlight(
                        doc["cardId"],
                        name=doc.get("name"),
                        art_url=doc.get("artUrl"),
                        ttl_sec=doc.get("ttlSec"),
                    )
                except ValueError as exc:
                    raise _ApiError(400, "INVALID_REQUEST", str(exc)) from None
                return _json_response(200, snap_ev.to_json(), headers=api_headers)

            if path == "/v1/operator/clear":
                if method_upper != "POST":
                    raise _ApiError(405, "METHOD_NOT_ALLOWED", "use POST /v1/operator/clear")
                _same_origin_check(headers)
                return _json_response(200, self.state.clear_spotlight().to_json(), headers=api_headers)

            if path == "/v1/operator/suppress":
                if method_upper != "POST":
                    raise _ApiError(405, "METHOD_NOT_ALLOWED", "use POST /v1/operator/suppress")
                _same_origin_check(headers)
                doc = self._parse_json_object(body)
                if "suppressed" not in doc:
                    raise _ApiError(400, "INVALID_REQUEST", "suppressed is required")
                try:
                    if doc.get("instanceId") is not None:
                        snap_ev = self.state.set_instance_suppressed(doc["instanceId"], doc["suppressed"])
                    elif doc.get("trackId") is not None:
                        snap_ev = self.state.set_track_suppressed(doc["trackId"], doc["suppressed"])
                    elif "cardId" in doc:
                        snap_ev = self.state.set_suppressed(doc["cardId"], doc["suppressed"])
                    else:
                        raise _ApiError(
                            400,
                            "INVALID_REQUEST",
                            "one of cardId, instanceId, or trackId and suppressed are required",
                        )
                except ValueError as exc:
                    raise _ApiError(400, "INVALID_REQUEST", str(exc)) from None
                return _json_response(200, snap_ev.to_json(), headers=api_headers)

            if path == "/v1/operator/config":
                if method_upper != "POST":
                    raise _ApiError(405, "METHOD_NOT_ALLOWED", "use POST /v1/operator/config")
                _same_origin_check(headers)
                doc = self._parse_json_object(body)
                try:
                    snap_ev = self.state.update_config(
                        auto_spotlight=doc.get("autoSpotlight"),
                        auto_spotlight_ttl_sec=doc.get("autoSpotlightTtlSec"),
                        auto_spotlight_cooldown_sec=doc.get("autoSpotlightCooldownSec"),
                        deck_prior=doc.get("deckPrior"),
                        allowlist_boost=doc.get("allowlistBoost"),
                        exclude_rects=doc.get("excludeRects"),
                        layout=doc.get("layout"),
                        table_roi=doc["tableRoi"] if "tableRoi" in doc else _UNSET,
                    )
                except ValueError as exc:
                    raise _ApiError(400, "INVALID_REQUEST", str(exc)) from None
                return _json_response(200, snap_ev.to_json(), headers=api_headers)

            raise _ApiError(404, "NOT_FOUND", f"unknown route {path!r}")
        except _ApiError as err:
            return _error_response(err.status, err.code, err.message, headers=api_headers)
        except Exception:
            return _error_response(500, "INTERNAL_ERROR", "unexpected internal server error", headers=api_headers)

    def _handle_frame(
        self,
        headers_lower: Mapping[str, str],
        query: Mapping[str, str],
        body: bytes,
    ) -> dict[str, Any]:
        media = _media_type(headers_lower.get("content-type", ""))
        if media in ("application/json", ""):
            doc = self._parse_json_object(body)
            img_bytes = _decode_base64_payload(
                doc.get("imageBase64"),
                field_name="imageBase64",
                max_bytes=self.max_image_bytes,
            )
            raw_t = doc.get("tSec", query.get("tSec"))
        elif media in IMAGE_CONTENT_TYPES:
            img_bytes = body
            raw_t = query.get("tSec")
        else:
            raise _ApiError(
                415,
                "UNSUPPORTED_MEDIA_TYPE",
                f"expected application/json or one of {', '.join(sorted(IMAGE_CONTENT_TYPES))}, got {media!r}",
            )

        t_sec: float | None = None
        if raw_t is not None:
            t_sec = _parse_float(raw_t, "tSec", default=0.0, min_val=0.0, max_val=MAX_T_SEC)
        rgb = _decode_image_rgb(img_bytes)
        return self.state.process_frame(rgb, t_sec=t_sec, source="http").to_json()


class BridgeHTTPServer(ThreadingHTTPServer):
    """``ThreadingHTTPServer`` with clean shutdown support for active SSE connections."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], handler_class: type[BaseHTTPRequestHandler], state: BridgeState):
        self.bridge_state = state
        self.stop_event = threading.Event()
        super().__init__(server_address, handler_class)

    def shutdown(self) -> None:
        self.stop_event.set()
        self.bridge_state.shutdown_subscribers()
        super().shutdown()


def create_bridge_server(
    state: BridgeState,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    max_image_bytes: int = MAX_IMAGE_BODY_BYTES,
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT_SEC,
    quiet: bool = False,
    enforce_loopback_host: bool | None = None,
) -> tuple[BridgeHTTPServer, BridgeApp]:
    """Create a configured ``BridgeHTTPServer`` bound to ``(host, port)``."""
    enforce_loopback = (
        host.strip().lower().strip("[]") in _LOOPBACK_HOSTS
        if enforce_loopback_host is None
        else bool(enforce_loopback_host)
    )
    app = BridgeApp(
        state,
        max_image_bytes=max_image_bytes,
        enforce_loopback_host=enforce_loopback,
        expected_port=port if port > 0 else None,
    )

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = request_timeout

        def _send(self, resp: BridgeResponse) -> None:
            self.send_response(resp.status)
            self.send_header("Content-Type", resp.content_type)
            self.send_header("Content-Length", str(len(resp.body)))
            self.send_header("Connection", "close")
            for key, value in resp.headers.items():
                self.send_header(key, value)
            self.end_headers()
            if resp.body:
                self.wfile.write(resp.body)

        def _stream_sse(self) -> None:
            self.close_connection = True
            host_err = _check_host_header(
                self.headers,
                enforce_loopback=app.enforce_loopback_host,
                expected_port=app.expected_port,
            )
            if host_err is not None:
                self._send(_error_response(host_err.status, host_err.code, host_err.message, headers=app._api_headers()))
                return
            try:
                sub_queue = state.subscribe()
            except RuntimeError as exc:
                self._send(_error_response(503, "TOO_MANY_SUBSCRIBERS", str(exc), headers=app._api_headers()))
                return

            stop_event: threading.Event = self.server.stop_event  # type: ignore[attr-defined]
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache, no-store")
                self.send_header("Connection", "close")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()

                initial = state.snapshot_event()
                self.wfile.write(_format_sse(initial.kind, initial.seq, initial.to_json()))
                self.wfile.flush()

                waited_idle = 0.0
                while not stop_event.is_set():
                    try:
                        event = sub_queue.get(timeout=_SSE_WAIT_SEC)
                        waited_idle = 0.0
                    except queue.Empty:
                        state.check_expirations()
                        waited_idle += _SSE_WAIT_SEC
                        if waited_idle >= _SSE_KEEPALIVE_SEC:
                            waited_idle = 0.0
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                        continue

                    if event is None:
                        break
                    self.wfile.write(_format_sse(event.kind, event.seq, event.to_json()))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                pass
            finally:
                state.unsubscribe(sub_queue)

        def _stream_sse_v2(self) -> None:
            self.close_connection = True
            host_err = _check_host_header(
                self.headers,
                enforce_loopback=app.enforce_loopback_host,
                expected_port=app.expected_port,
            )
            if host_err is not None:
                self._send(_error_response(host_err.status, host_err.code, host_err.message, headers=app._api_headers()))
                return
            last_event_id = _parse_last_event_id(self.headers)
            try:
                sub_queue, initial_events = state.subscribe_v2(last_event_id=last_event_id)
            except RuntimeError as exc:
                self._send(_error_response(503, "TOO_MANY_SUBSCRIBERS", str(exc), headers=app._api_headers()))
                return

            stop_event: threading.Event = self.server.stop_event  # type: ignore[attr-defined]
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache, no-store")
                self.send_header("Connection", "close")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()

                for ev_seq, ev_kind, ev_doc in initial_events:
                    self.wfile.write(_format_sse(ev_kind, ev_seq, ev_doc))
                self.wfile.flush()

                waited_idle = 0.0
                while not stop_event.is_set():
                    try:
                        item = sub_queue.get(timeout=_SSE_WAIT_SEC)
                        waited_idle = 0.0
                    except queue.Empty:
                        waited_idle += _SSE_WAIT_SEC
                        if waited_idle >= _SSE_KEEPALIVE_SEC:
                            waited_idle = 0.0
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                        continue

                    if item is None:
                        break
                    ev_seq, ev_kind, ev_doc = item
                    self.wfile.write(_format_sse(ev_kind, ev_seq, ev_doc))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                pass
            finally:
                state.unsubscribe_v2(sub_queue)

        def _handle(self, method: str) -> None:
            req_path = urlsplit(self.path).path
            if method == "GET" and req_path in ("/events", "/v2/events"):
                framing_err = _check_request_framing(self)
                if framing_err is not None:
                    self._send(
                        BridgeResponse(
                            status=framing_err.status,
                            body=framing_err.body,
                            content_type=framing_err.content_type,
                            headers={**app._api_headers(), **framing_err.headers},
                        )
                    )
                    return
                if req_path == "/v2/events":
                    self._stream_sse_v2()
                else:
                    self._stream_sse()
                return

            max_bytes = app.max_body_bytes(method)
            if method == "POST":
                body, err_resp = _read_bounded_body(self, max_bytes)
            else:
                body, err_resp = b"", _check_request_framing(self)
            if err_resp is not None:
                self._send(
                    BridgeResponse(
                        status=err_resp.status,
                        body=err_resp.body,
                        content_type=err_resp.content_type,
                        headers={**app._api_headers(), **err_resp.headers},
                    )
                )
                return
            assert body is not None
            resp = app.dispatch(method, self.path, self.headers, body)
            self._send(resp)

        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            if not quiet:
                super().log_message(format, *args)

    server = BridgeHTTPServer((host, port), _Handler, state)
    app.expected_port = int(server.server_address[1])
    return server, app
