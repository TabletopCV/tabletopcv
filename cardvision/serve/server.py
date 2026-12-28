# SPDX-License-Identifier: Apache-2.0
"""Stdlib ``ThreadingHTTPServer`` HTTP handler and request dispatcher for ``tabletopcv serve``."""

from __future__ import annotations

import base64
import binascii
import io
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

import cardvision
from cardvision.core.constants import DETECTOR_HAND_CLASS
from cardvision.detect.quad import quad_tilt_deg
from cardvision.infer.frames import VIDEO_SUFFIXES, VideoSupportMissing, read_video
from cardvision.infer.pipeline import Card, reported_box
from cardvision.infer.scanner import CardAppearance, CardAppearanceScanner, ScannerOptions
from cardvision.recognize.recognizer import DEFAULT_ALLOWLIST_BOOST
from cardvision.serve.loader import GameSlot, ServeRegistry
from cardvision.serve.openapi import build_openapi_spec

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787
MAX_IMAGE_BODY_BYTES = 32 * 1024 * 1024    # 32 MiB
MAX_VIDEO_BODY_BYTES = 128 * 1024 * 1024   # 128 MiB
_READ_CHUNK_BYTES = 64 * 1024
_DEFAULT_TOP_K = 3
_MAX_TOP_K = 20

IMAGE_CONTENT_TYPES = frozenset({"image/jpeg", "image/jpg", "image/png", "image/webp"})
VIDEO_CONTENT_TYPE_SUFFIXES: dict[str, str] = {
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/quicktime": ".mov",
    "video/x-matroska": ".mkv",
    "video/x-msvideo": ".avi",
    "video/mp2t": ".ts",
    "video/x-flv": ".flv",
    "application/octet-stream": ".mp4",
}


class _ApiError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ApiResponse:
    """One serialized HTTP response returned by ``ServeApp.dispatch``."""

    status: int
    body: bytes
    content_type: str = "application/json; charset=utf-8"
    headers: dict[str, str] = field(default_factory=dict)


def _json_response(status: int, payload: Mapping[str, Any], headers: dict[str, str] | None = None) -> ApiResponse:
    body = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    return ApiResponse(status=status, body=body, headers=dict(headers or {}))


def _error_response(status: int, code: str, message: str, headers: dict[str, str] | None = None) -> ApiResponse:
    return _json_response(status, {"error": {"code": code, "message": message}}, headers=headers)


def _media_type(content_type: str) -> str:
    return content_type.split(";", 1)[0].strip().lower()


def _decode_base64_payload(value: Any, *, field_name: str, max_bytes: int) -> bytes:
    if not isinstance(value, str) or not value.strip():
        raise _ApiError(400, "INVALID_REQUEST", f"{field_name} must be a non-empty base64 string")
    raw_str = value.strip()
    if raw_str.startswith("data:") and "," in raw_str:
        raw_str = raw_str.split(",", 1)[1].strip()
    # Rough pre-check to reject huge base64 strings before decoding.
    if len(raw_str) > ((max_bytes * 4) // 3) + 64:
        raise _ApiError(413, "PAYLOAD_TOO_LARGE", f"{field_name} exceeds maximum size of {max_bytes} bytes")
    try:
        decoded = base64.b64decode(raw_str, validate=True)
    except (binascii.Error, ValueError):
        raise _ApiError(400, "INVALID_BASE64", f"{field_name} is not valid base64") from None
    if len(decoded) > max_bytes:
        raise _ApiError(413, "PAYLOAD_TOO_LARGE", f"{field_name} decoded size exceeds {max_bytes} bytes")
    if not decoded:
        raise _ApiError(400, "INVALID_REQUEST", f"{field_name} decoded to 0 bytes")
    return decoded


def _decode_image_rgb(raw: bytes) -> np.ndarray:
    if not raw:
        raise _ApiError(400, "INVALID_IMAGE", "empty image body")
    try:
        with Image.open(io.BytesIO(raw)) as img:
            transposed = ImageOps.exif_transpose(img)
            rgb_img = transposed.convert("RGB")
            return np.ascontiguousarray(np.asarray(rgb_img, dtype=np.uint8))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise _ApiError(400, "INVALID_IMAGE", f"cannot decode image: {exc}") from None


def _card_quad(card: Card) -> list[list[float]]:
    if card.quad is not None:
        return [[round(float(x), 3), round(float(y), 3)] for x, y in card.quad]
    x, y, w, h = card.box
    return [
        [round(float(x), 3), round(float(y), 3)],
        [round(float(x + w), 3), round(float(y), 3)],
        [round(float(x + w), 3), round(float(y + h), 3)],
        [round(float(x), 3), round(float(y + h), 3)],
    ]


def _card_angle_deg(card: Card, look: int) -> float:
    tilt = quad_tilt_deg(card.quad) if card.quad is not None else 0.0
    total = (look * 90.0 + tilt) % 360.0
    if total > 180.0:
        total -= 360.0
    return round(total, 2)


def _format_timestamp(seconds: float) -> str:
    whole = max(0, int(round(seconds)))
    hours, rem = divmod(whole, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def format_chapters(appearances: Sequence[CardAppearance]) -> str:
    """Format debounced card appearances as newline-separated YouTube chapter timestamps."""
    lines: list[str] = []
    for app in sorted(appearances, key=lambda a: (a.t_first_sec, a.card_id)):
        label = app.name or app.card_id
        lines.append(f"{_format_timestamp(app.t_first_sec)} {label}")
    return "\n".join(lines)


def _external_ids_of(slot: GameSlot, card_id: str) -> dict[str, str] | None:
    if card_id not in slot.catalog:
        return None
    ext = slot.catalog.card(card_id).external_ids
    return dict(ext) if ext else None


def _parse_optional_allowlist(raw: Any) -> list[str] | None:
    if raw is None:
        return None
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        raise _ApiError(400, "INVALID_REQUEST", "deckPrior must be a list of strings")
    return [x.strip() for x in raw if x.strip()]


def _parse_allowlist_mode(raw: Any) -> str:
    if raw is None:
        return "boost"
    if raw not in ("boost", "filter"):
        raise _ApiError(400, "INVALID_REQUEST", "allowlistMode must be 'boost' or 'filter'")
    return str(raw)


def _parse_float(raw: Any, name: str, *, default: float, min_val: float | None = None, exclusive_min: float | None = None) -> float:
    if raw is None:
        return default
    if isinstance(raw, bool):
        raise _ApiError(400, "INVALID_REQUEST", f"{name} must be a number")
    try:
        val = float(raw)
    except (TypeError, ValueError):
        raise _ApiError(400, "INVALID_REQUEST", f"{name} must be a number") from None
    if not math.isfinite(val):
        raise _ApiError(400, "INVALID_REQUEST", f"{name} must be finite")
    if min_val is not None and val < min_val:
        raise _ApiError(400, "INVALID_REQUEST", f"{name} must be >= {min_val}")
    if exclusive_min is not None and val <= exclusive_min:
        raise _ApiError(400, "INVALID_REQUEST", f"{name} must be > {exclusive_min}")
    return val


def _parse_int(raw: Any, name: str, *, default: int, min_val: int, max_val: int | None = None) -> int:
    if raw is None:
        return default
    if isinstance(raw, bool):
        raise _ApiError(400, "INVALID_REQUEST", f"{name} must be an integer")
    try:
        if isinstance(raw, str):
            val = int(raw)
        elif isinstance(raw, int):
            val = raw
        else:
            raise ValueError()
    except ValueError:
        raise _ApiError(400, "INVALID_REQUEST", f"{name} must be an integer") from None
    if val < min_val:
        raise _ApiError(400, "INVALID_REQUEST", f"{name} must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise _ApiError(400, "INVALID_REQUEST", f"{name} must be <= {max_val}")
    return val


def _safe_video_suffix(filename: Any, media_type: str) -> str:
    if isinstance(filename, str) and filename.strip():
        suffix = Path(filename.strip()).suffix.lower()
        if suffix in VIDEO_SUFFIXES:
            return suffix
    return VIDEO_CONTENT_TYPE_SUFFIXES.get(media_type, ".mp4")


class ServeApp:
    """Stateless HTTP request router over a loaded ``ServeRegistry``."""

    def __init__(
        self,
        registry: ServeRegistry,
        *,
        cors_origin: str | None = None,
        max_image_bytes: int = MAX_IMAGE_BODY_BYTES,
        max_video_bytes: int = MAX_VIDEO_BODY_BYTES,
    ) -> None:
        self.registry = registry
        self.cors_origin = cors_origin
        self.max_image_bytes = max_image_bytes
        self.max_video_bytes = max_video_bytes
        self._openapi_bytes = (
            json.dumps(
                build_openapi_spec(cardvision.__version__, registry.game_names),
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        ).encode("utf-8")

    def base_headers(self) -> dict[str, str]:
        headers = {
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'",
            "Cache-Control": "no-store",
        }
        if self.cors_origin is not None:
            headers["Access-Control-Allow-Origin"] = self.cors_origin
            if self.cors_origin != "*":
                headers["Vary"] = "Origin"
        return headers

    def max_body_bytes(self, method: str, raw_target: str) -> int:
        if method.upper() != "POST":
            return 0
        path = urlsplit(raw_target).path
        if path == "/v1/timeline":
            return self.max_video_bytes
        return self.max_image_bytes

    def dispatch(
        self,
        method: str,
        raw_target: str,
        headers: Mapping[str, str],
        body: bytes = b"",
    ) -> ApiResponse:
        base = self.base_headers()
        method_upper = method.upper()
        parsed = urlsplit(raw_target)
        path = parsed.path
        query = {k: vals[-1] for k, vals in parse_qs(parsed.query, keep_blank_values=False).items() if vals}
        headers_lower = {k.lower(): v for k, v in headers.items()}

        if method_upper == "OPTIONS":
            opt_headers = {
                **base,
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": "Content-Type",
            }
            return ApiResponse(status=204, body=b"", content_type="text/plain; charset=utf-8", headers=opt_headers)

        try:
            if path == "/v1/health":
                if method_upper != "GET":
                    raise _ApiError(405, "METHOD_NOT_ALLOWED", "use GET /v1/health")
                return _json_response(
                    200,
                    {
                        "status": "ok",
                        "version": cardvision.__version__,
                        "games": list(self.registry.game_names),
                        "models": self.registry.models_summary(),
                    },
                    headers=base,
                )

            if path == "/v1/games":
                if method_upper != "GET":
                    raise _ApiError(405, "METHOD_NOT_ALLOWED", "use GET /v1/games")
                return _json_response(200, {"games": self.registry.games_info()}, headers=base)

            if path == "/openapi.json":
                if method_upper != "GET":
                    raise _ApiError(405, "METHOD_NOT_ALLOWED", "use GET /openapi.json")
                return ApiResponse(status=200, body=self._openapi_bytes, headers=base)

            if path == "/v1/recognize":
                if method_upper != "POST":
                    raise _ApiError(405, "METHOD_NOT_ALLOWED", "use POST /v1/recognize")
                if len(body) > self.max_image_bytes:
                    raise _ApiError(
                        413,
                        "PAYLOAD_TOO_LARGE",
                        f"request body exceeds {self.max_image_bytes} bytes limit",
                    )
                payload = self._handle_recognize(headers_lower, query, body)
                return _json_response(200, payload, headers=base)

            if path == "/v1/timeline":
                if method_upper != "POST":
                    raise _ApiError(405, "METHOD_NOT_ALLOWED", "use POST /v1/timeline")
                if len(body) > self.max_video_bytes:
                    raise _ApiError(
                        413,
                        "PAYLOAD_TOO_LARGE",
                        f"request body exceeds {self.max_video_bytes} bytes limit",
                    )
                payload = self._handle_timeline(headers_lower, query, body)
                return _json_response(200, payload, headers=base)

            raise _ApiError(404, "NOT_FOUND", f"unknown route {path!r}")
        except _ApiError as err:
            return _error_response(err.status, err.code, err.message, headers=base)
        except Exception:
            return _error_response(500, "INTERNAL_ERROR", "unexpected internal server error", headers=base)

    def _resolve_slot(self, game: Any) -> GameSlot:
        if game is not None and not isinstance(game, str):
            raise _ApiError(400, "INVALID_REQUEST", "game must be a string")
        try:
            return self.registry.resolve_game(game)
        except KeyError as exc:
            raise _ApiError(400, "UNKNOWN_GAME", str(exc.args[0])) from None
        except ValueError as exc:
            raise _ApiError(400, "GAME_REQUIRED", str(exc)) from None

    def _parse_json_body(self, body: bytes) -> dict[str, Any]:
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _ApiError(400, "INVALID_JSON", f"request body is not valid UTF-8 JSON: {exc}") from None
        if not isinstance(parsed, dict):
            raise _ApiError(400, "INVALID_JSON", "JSON request body must be an object")
        return parsed

    def _handle_recognize(
        self,
        headers_lower: Mapping[str, str],
        query: Mapping[str, str],
        body: bytes,
    ) -> dict[str, Any]:
        media = _media_type(headers_lower.get("content-type", ""))
        if media in ("application/json", ""):
            doc = self._parse_json_body(body)
            img_bytes = _decode_base64_payload(
                doc.get("imageBase64"),
                field_name="imageBase64",
                max_bytes=self.max_image_bytes,
            )
            game_name = doc.get("game", query.get("game"))
            deck_prior = _parse_optional_allowlist(doc.get("deckPrior"))
            allowlist_mode = _parse_allowlist_mode(doc.get("allowlistMode", query.get("allowlistMode")))
            allowlist_boost = _parse_float(
                doc.get("allowlistBoost", query.get("allowlistBoost")),
                "allowlistBoost",
                default=DEFAULT_ALLOWLIST_BOOST,
                min_val=0.0,
            )
            top_k = _parse_int(
                doc.get("topK", query.get("topK")),
                "topK",
                default=_DEFAULT_TOP_K,
                min_val=1,
                max_val=_MAX_TOP_K,
            )
        elif media in IMAGE_CONTENT_TYPES:
            img_bytes = body
            game_name = query.get("game")
            raw_prior = query.get("deckPrior")
            deck_prior = [item.strip() for item in raw_prior.split(",") if item.strip()] if raw_prior is not None else None
            allowlist_mode = _parse_allowlist_mode(query.get("allowlistMode"))
            allowlist_boost = _parse_float(
                query.get("allowlistBoost"),
                "allowlistBoost",
                default=DEFAULT_ALLOWLIST_BOOST,
                min_val=0.0,
            )
            top_k = _parse_int(
                query.get("topK"),
                "topK",
                default=_DEFAULT_TOP_K,
                min_val=1,
                max_val=_MAX_TOP_K,
            )
        else:
            raise _ApiError(
                415,
                "UNSUPPORTED_MEDIA_TYPE",
                f"expected application/json or one of {', '.join(sorted(IMAGE_CONTENT_TYPES))}, got {media!r}",
            )

        slot = self._resolve_slot(game_name)
        rgb = _decode_image_rgb(img_bytes)

        with slot.lock:
            result = slot.pipeline.analyze(
                rgb,
                name="request",
                source="http",
                allowlist=deck_prior,
                allowlist_mode=allowlist_mode,
                allowlist_boost=allowlist_boost,
                top_k=top_k,
            )

        cards_out: list[dict[str, Any]] = []
        hands_out: list[dict[str, Any]] = []
        rejected_count = 0

        for det in result.cards:
            if det.cls == DETECTOR_HAND_CLASS:
                hands_out.append(
                    {
                        "box": reported_box(det.box),
                        "quad": _card_quad(det),
                        "score": round(float(det.score), 6),
                    }
                )
                continue
            if not det.is_face:
                continue
            rec = det.recognition
            if rec is None or not rec.accepted or rec.card_id is None:
                rejected_count += 1
                continue

            top_k_out: list[dict[str, Any]] = []
            for cand in (rec.top_k or ()):
                cand_entry: dict[str, Any] = {
                    "cardId": cand.card_id,
                    "name": cand.name,
                    "score": round(float(cand.similarity), 6),
                    "margin": round(float(0.0 if cand.margin is None else cand.margin), 6),
                }
                cand_ext = _external_ids_of(slot, cand.card_id)
                if cand_ext:
                    cand_entry["externalIds"] = cand_ext
                top_k_out.append(cand_entry)

            card_entry: dict[str, Any] = {
                "cardId": rec.card_id,
                "name": rec.name,
                "box": reported_box(det.box),
                "quad": _card_quad(det),
                "angleDeg": _card_angle_deg(det, rec.look),
                "score": round(float(rec.similarity), 6),
                "margin": round(float(rec.margin), 6),
                "topK": top_k_out,
            }
            ext = _external_ids_of(slot, rec.card_id)
            if ext:
                card_entry["externalIds"] = ext
            cards_out.append(card_entry)

        return {
            "game": slot.game,
            "width": result.frame_width,
            "height": result.frame_height,
            "elapsedMs": result.ms,
            "cards": cards_out,
            "hands": hands_out,
            "rejectedCount": rejected_count,
        }

    def _handle_timeline(
        self,
        headers_lower: Mapping[str, str],
        query: Mapping[str, str],
        body: bytes,
    ) -> dict[str, Any]:
        media = _media_type(headers_lower.get("content-type", ""))
        if media == "application/json":
            doc = self._parse_json_body(body)
            video_bytes = _decode_base64_payload(
                doc.get("videoBase64"),
                field_name="videoBase64",
                max_bytes=self.max_video_bytes,
            )
            suffix = _safe_video_suffix(doc.get("filename"), media)
            game_name = doc.get("game", query.get("game"))
            every = _parse_float(doc.get("every", query.get("every")), "every", default=1.0, exclusive_min=0.0)
            deck_prior = _parse_optional_allowlist(doc.get("deckPrior"))
            allowlist_mode = _parse_allowlist_mode(doc.get("allowlistMode", query.get("allowlistMode")))
            allowlist_boost = _parse_float(
                doc.get("allowlistBoost", query.get("allowlistBoost")),
                "allowlistBoost",
                default=DEFAULT_ALLOWLIST_BOOST,
                min_val=0.0,
            )
            confirm_frames = _parse_int(
                doc.get("confirmFrames", query.get("confirmFrames")),
                "confirmFrames",
                default=2,
                min_val=1,
            )
            confirm_window = _parse_float(
                doc.get("confirmWindowSec", query.get("confirmWindowSec")),
                "confirmWindowSec",
                default=3.0,
                min_val=0.0,
            )
            disappear_after = _parse_float(
                doc.get("disappearAfterSec", query.get("disappearAfterSec")),
                "disappearAfterSec",
                default=4.0,
                min_val=0.0,
            )
        elif media in VIDEO_CONTENT_TYPE_SUFFIXES:
            if not body:
                raise _ApiError(400, "INVALID_VIDEO", "empty video body")
            video_bytes = body
            suffix = _safe_video_suffix(query.get("filename"), media)
            game_name = query.get("game")
            every = _parse_float(query.get("every"), "every", default=1.0, exclusive_min=0.0)
            raw_prior = query.get("deckPrior")
            deck_prior = [item.strip() for item in raw_prior.split(",") if item.strip()] if raw_prior is not None else None
            allowlist_mode = _parse_allowlist_mode(query.get("allowlistMode"))
            allowlist_boost = _parse_float(
                query.get("allowlistBoost"),
                "allowlistBoost",
                default=DEFAULT_ALLOWLIST_BOOST,
                min_val=0.0,
            )
            confirm_frames = _parse_int(query.get("confirmFrames"), "confirmFrames", default=2, min_val=1)
            confirm_window = _parse_float(query.get("confirmWindowSec"), "confirmWindowSec", default=3.0, min_val=0.0)
            disappear_after = _parse_float(
                query.get("disappearAfterSec"),
                "disappearAfterSec",
                default=4.0,
                min_val=0.0,
            )
        else:
            raise _ApiError(
                415,
                "UNSUPPORTED_MEDIA_TYPE",
                f"expected application/json or one of {', '.join(sorted(VIDEO_CONTENT_TYPE_SUFFIXES))}, got {media!r}",
            )

        slot = self._resolve_slot(game_name)
        scanner = CardAppearanceScanner(
            slot.pipeline,
            ScannerOptions(
                allowlist=deck_prior,
                allowlist_mode=allowlist_mode,
                allowlist_boost=allowlist_boost,
                confirm_frames=confirm_frames,
                confirm_window_sec=confirm_window,
                disappear_after_sec=disappear_after,
            ),
        )

        tmp_path: str | None = None
        duration_sec = 0.0
        try:
            with tempfile.NamedTemporaryFile(prefix="tabletopcv-serve-", suffix=suffix, delete=False) as handle:
                handle.write(video_bytes)
                tmp_path = handle.name

            with slot.lock:
                for frame in read_video(tmp_path, every=every):
                    duration_sec = max(duration_sec, float(frame.t))
                    scanner.push(frame.rgb, frame.t, name=frame.name, source="http")
                appearances = scanner.finish()
        except VideoSupportMissing as exc:
            raise _ApiError(
                501,
                "VIDEO_SUPPORT_MISSING",
                f'{exc} (install with: pip install "tabletopcv[video]")',
            ) from None
        except ValueError as exc:
            raise _ApiError(400, "INVALID_VIDEO", f"cannot read video: {exc}") from None
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        appearances_out: list[dict[str, Any]] = []
        for app in appearances:
            entry = app.to_json()
            ext = _external_ids_of(slot, app.card_id)
            if ext:
                entry["externalIds"] = ext
            appearances_out.append(entry)

        return {
            "game": slot.game,
            "durationSec": round(duration_sec, 3),
            "appearances": appearances_out,
            "chapters": format_chapters(appearances),
        }


def _read_bounded_body(handler: BaseHTTPRequestHandler, max_bytes: int) -> tuple[bytes | None, ApiResponse | None]:
    raw_len = handler.headers.get("Content-Length")
    if raw_len is None:
        return b"", None
    try:
        declared = int(raw_len.strip())
    except ValueError:
        return None, _error_response(400, "INVALID_CONTENT_LENGTH", "Content-Length must be a non-negative integer")
    if declared < 0:
        return None, _error_response(400, "INVALID_CONTENT_LENGTH", "Content-Length must be non-negative")
    if declared > max_bytes:
        return None, _error_response(
            413,
            "PAYLOAD_TOO_LARGE",
            f"Content-Length {declared} exceeds limit of {max_bytes} bytes",
        )
    chunks: list[bytes] = []
    remaining = declared
    total = 0
    while remaining > 0:
        piece = handler.rfile.read(min(_READ_CHUNK_BYTES, remaining))
        if not piece:
            break
        total += len(piece)
        if total > max_bytes:
            return None, _error_response(
                413,
                "PAYLOAD_TOO_LARGE",
                f"request body exceeds limit of {max_bytes} bytes",
            )
        chunks.append(piece)
        remaining -= len(piece)
    return b"".join(chunks), None


def create_server(
    registry: ServeRegistry,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    cors_origin: str | None = None,
    max_image_bytes: int = MAX_IMAGE_BODY_BYTES,
    max_video_bytes: int = MAX_VIDEO_BODY_BYTES,
    quiet: bool = False,
) -> tuple[ThreadingHTTPServer, ServeApp]:
    """Create a configured ``ThreadingHTTPServer`` bound to ``(host, port)``."""
    app = ServeApp(
        registry,
        cors_origin=cors_origin,
        max_image_bytes=max_image_bytes,
        max_video_bytes=max_video_bytes,
    )

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, resp: ApiResponse) -> None:
            self.send_response(resp.status)
            self.send_header("Content-Type", resp.content_type)
            self.send_header("Content-Length", str(len(resp.body)))
            self.send_header("Connection", "close")
            for key, value in resp.headers.items():
                self.send_header(key, value)
            self.end_headers()
            if resp.body:
                self.wfile.write(resp.body)

        def _handle(self, method: str) -> None:
            max_bytes = app.max_body_bytes(method, self.path)
            if method == "POST":
                body, err_resp = _read_bounded_body(self, max_bytes)
                if err_resp is not None:
                    merged = {**app.base_headers(), **err_resp.headers}
                    self._send(
                        ApiResponse(
                            status=err_resp.status,
                            body=err_resp.body,
                            content_type=err_resp.content_type,
                            headers=merged,
                        )
                    )
                    return
                assert body is not None
            else:
                body = b""
            resp = app.dispatch(method, self.path, self.headers, body)
            self._send(resp)

        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._handle("OPTIONS")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            if not quiet:
                super().log_message(format, *args)

    class _Server(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    server = _Server((host, port), _Handler)
    return server, app
