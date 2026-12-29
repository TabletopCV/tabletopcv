# SPDX-License-Identifier: Apache-2.0
"""Stdlib ``ThreadingHTTPServer`` HTTP handler and request dispatcher for ``tabletopcv serve``."""

from __future__ import annotations

import base64
import binascii
import io
import json
import math
import os
import re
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
from cardvision.detect.quad import card_up_angle_deg
from cardvision.infer.frames import VIDEO_SUFFIXES, VideoSupportMissing, _import_cv2, read_video
from cardvision.infer.pipeline import Card, reported_box
from cardvision.infer.scanner import CardAppearance, CardAppearanceScanner, ScannerOptions
from cardvision.recognize.recognizer import DEFAULT_ALLOWLIST_BOOST
from cardvision.serve.loader import GameSlot, ServeRegistry
from cardvision.serve.openapi import build_openapi_spec

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787
DEFAULT_REQUEST_TIMEOUT_SEC = 30.0
MAX_IMAGE_BODY_BYTES = 32 * 1024 * 1024    # 32 MiB
MAX_VIDEO_BODY_BYTES = 128 * 1024 * 1024   # 128 MiB
MAX_IMAGE_PIXELS = 64_000_000
MAX_ALLOWLIST_BOOST = 0.5
MAX_DECK_PRIOR_ITEMS = 512
MAX_DECK_PRIOR_ITEM_LENGTH = 128
_READ_CHUNK_BYTES = 64 * 1024
_DEFAULT_TOP_K = 3
_MAX_TOP_K = 20
_ASCII_DIGITS_RE = re.compile(r"^[0-9]+$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")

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


def validate_cors_origin(origin: str) -> str:
    """Validate an optional ``Access-Control-Allow-Origin`` value (``*`` or ``http(s)://host[:port]``)."""
    if not isinstance(origin, str) or not origin or origin != origin.strip() or _CONTROL_RE.search(origin):
        raise ValueError("cors_origin must be '*' or an http(s)://host[:port] origin without control characters")
    if origin == "*":
        return origin
    try:
        parsed = urlsplit(origin)
        _ = parsed.port
    except ValueError as exc:
        raise ValueError(f"invalid cors_origin {origin!r}: {exc}") from None
    if (
        parsed.scheme.lower() not in ("http", "https")
        or not parsed.netloc
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path != ""
        or parsed.query != ""
        or parsed.fragment != ""
    ):
        raise ValueError("cors_origin must be '*' or an exact http(s)://host[:port] origin with no path or query")
    return origin


def _decode_image_rgb(raw: bytes) -> np.ndarray:
    if not raw:
        raise _ApiError(400, "INVALID_IMAGE", "empty image body")
    try:
        with Image.open(io.BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as img:
            width, height = img.size
            if width <= 0 or height <= 0 or (width * height) > MAX_IMAGE_PIXELS:
                raise _ApiError(
                    400,
                    "IMAGE_TOO_LARGE",
                    f"image dimensions {width}x{height} exceed pixel limit {MAX_IMAGE_PIXELS}",
                )
            transposed = ImageOps.exif_transpose(img)
            rgb_img = transposed.convert("RGB")
            return np.ascontiguousarray(np.asarray(rgb_img, dtype=np.uint8))
    except _ApiError:
        raise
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
    if card.quad is not None:
        total = round(card_up_angle_deg(card.quad, look), 2)
    else:
        total = (int(look) * 90.0) % 360.0
        if total > 180.0:
            total -= 360.0
        total = round(total, 2)
    if total <= -180.0:
        return 180.0
    return 0.0 if total == 0.0 else total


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
    cleaned = [x.strip() for x in raw if x.strip()]
    if len(cleaned) > MAX_DECK_PRIOR_ITEMS:
        raise _ApiError(400, "INVALID_REQUEST", f"deckPrior has {len(cleaned)} items (max {MAX_DECK_PRIOR_ITEMS})")
    for item in cleaned:
        if len(item) > MAX_DECK_PRIOR_ITEM_LENGTH:
            raise _ApiError(
                400,
                "INVALID_REQUEST",
                f"deckPrior entry exceeds maximum length {MAX_DECK_PRIOR_ITEM_LENGTH}",
            )
    return cleaned


def _parse_allowlist_mode(raw: Any) -> str:
    if raw is None:
        return "boost"
    if raw not in ("boost", "filter"):
        raise _ApiError(400, "INVALID_REQUEST", "allowlistMode must be 'boost' or 'filter'")
    return str(raw)


def _parse_float(
    raw: Any,
    name: str,
    *,
    default: float,
    min_val: float | None = None,
    max_val: float | None = None,
    exclusive_min: float | None = None,
) -> float:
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
    if max_val is not None and val > max_val:
        raise _ApiError(400, "INVALID_REQUEST", f"{name} must be <= {max_val}")
    if exclusive_min is not None and val <= exclusive_min:
        raise _ApiError(400, "INVALID_REQUEST", f"{name} must be > {exclusive_min}")
    return val


def _parse_bool(
    raw: Any,
    name: str,
    *,
    default: bool = False,
    allow_string: bool = False,
    allow_none: bool = True,
) -> bool:
    if raw is None:
        if not allow_none:
            raise _ApiError(400, "INVALID_REQUEST", f"{name} must be a boolean")
        return default
    if isinstance(raw, bool):
        return raw
    if allow_string and isinstance(raw, str):
        norm = raw.strip().lower()
        if norm == "true":
            return True
        if norm == "false":
            return False
    raise _ApiError(400, "INVALID_REQUEST", f"{name} must be a boolean")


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
        for allowed in (".mp4", ".webm", ".mov", ".mkv", ".avi"):
            if suffix == allowed:
                return allowed
    for content_type, allowed in (
        ("video/mp4", ".mp4"),
        ("video/webm", ".webm"),
        ("video/quicktime", ".mov"),
        ("video/x-matroska", ".mkv"),
        ("video/x-msvideo", ".avi"),
    ):
        if media_type == content_type:
            return allowed
    return ".mp4"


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
        self.cors_origin = validate_cors_origin(cors_origin) if cors_origin is not None else None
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
                max_val=MAX_ALLOWLIST_BOOST,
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
            deck_prior = _parse_optional_allowlist(raw_prior.split(",")) if raw_prior is not None else None
            allowlist_mode = _parse_allowlist_mode(query.get("allowlistMode"))
            allowlist_boost = _parse_float(
                query.get("allowlistBoost"),
                "allowlistBoost",
                default=DEFAULT_ALLOWLIST_BOOST,
                min_val=0.0,
                max_val=MAX_ALLOWLIST_BOOST,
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
                max_val=MAX_ALLOWLIST_BOOST,
            )
            if "boardGraph" in doc:
                board_graph = _parse_bool(
                    doc["boardGraph"], "boardGraph", default=False, allow_string=False, allow_none=False
                )
            else:
                board_graph = _parse_bool(query.get("boardGraph"), "boardGraph", default=False, allow_string=True)
            confirm_frames = _parse_int(
                doc.get("confirmFrames", query.get("confirmFrames")),
                "confirmFrames",
                default=1 if board_graph else 2,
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
            deck_prior = _parse_optional_allowlist(raw_prior.split(",")) if raw_prior is not None else None
            allowlist_mode = _parse_allowlist_mode(query.get("allowlistMode"))
            allowlist_boost = _parse_float(
                query.get("allowlistBoost"),
                "allowlistBoost",
                default=DEFAULT_ALLOWLIST_BOOST,
                min_val=0.0,
                max_val=MAX_ALLOWLIST_BOOST,
            )
            board_graph = _parse_bool(query.get("boardGraph"), "boardGraph", default=False, allow_string=True)
            confirm_frames = _parse_int(
                query.get("confirmFrames"),
                "confirmFrames",
                default=1 if board_graph else 2,
                min_val=1,
            )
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
                use_board_graph=board_graph,
            ),
        )

        tmp_path: str | None = None
        duration_sec = 0.0
        try:
            _import_cv2()
            with tempfile.NamedTemporaryFile(prefix="tabletopcv-serve-", suffix=suffix, delete=False) as handle:
                tmp_path = handle.name
                handle.write(video_bytes)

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
            detail = str(exc)
            if tmp_path is not None:
                detail = detail.replace(tmp_path, "uploaded video").replace(Path(tmp_path).name, "uploaded video")
            raise _ApiError(400, "INVALID_VIDEO", f"cannot read video: {detail}") from None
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


def _check_request_framing(handler: BaseHTTPRequestHandler) -> ApiResponse | None:
    te_headers = handler.headers.get_all("Transfer-Encoding") or []
    cl_headers = handler.headers.get_all("Content-Length") or []
    if te_headers:
        if cl_headers:
            return _error_response(
                400,
                "INVALID_FRAMING",
                "Transfer-Encoding and Content-Length headers cannot be combined",
            )
        return _error_response(
            501,
            "TRANSFER_ENCODING_NOT_SUPPORTED",
            "Transfer-Encoding is not supported; send a single Content-Length header",
        )
    if len(cl_headers) > 1:
        return _error_response(
            400,
            "INVALID_CONTENT_LENGTH",
            "multiple Content-Length headers are not allowed",
        )
    return None


def _read_bounded_body(handler: BaseHTTPRequestHandler, max_bytes: int) -> tuple[bytes | None, ApiResponse | None]:
    framing_err = _check_request_framing(handler)
    if framing_err is not None:
        return None, framing_err
    cl_headers = handler.headers.get_all("Content-Length") or []
    if not cl_headers:
        return b"", None
    raw_len = cl_headers[0].strip()
    if "," in raw_len or not _ASCII_DIGITS_RE.fullmatch(raw_len):
        return None, _error_response(
            400,
            "INVALID_CONTENT_LENGTH",
            "Content-Length must be a single non-negative ASCII integer",
        )
    declared = int(raw_len)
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
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT_SEC,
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
        timeout = request_timeout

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
            else:
                body, err_resp = b"", _check_request_framing(self)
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
