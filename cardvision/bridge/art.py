# SPDX-License-Identifier: Apache-2.0
"""Pack v1 opt-in template art URL resolver for ``tabletopcv bridge``.

Mirrors the Pack v1 ``art.mode = "template"`` token and safety rules so template-enabled packs
populate ``artUrl``, ``artAttribution``, and ``artAttributionUrl`` cleanly without coupling this
module to unpublished manifest changes.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

_TOKEN_RE = re.compile(r"\{([^{}]+)\}")
_EXT_TOKEN_RE = re.compile(r"^ext\.([A-Za-z][A-Za-z0-9_]{0,31})(?::([0-9]{1,3}):([0-9]{1,3}))?$")
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._~-]{0,127}$")
_CONTROL_OR_BIDI_RE = re.compile(r"[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]")
_HTML_ANGLE_RE = re.compile(r"[<>]")
_INT_LABEL_RE = re.compile(r"^(?:0[xX][0-9a-fA-F]+|0[0-7]*|[0-9]+)$")
_BLOCKED_HOST_SUFFIXES = (
    ".localhost",
    ".local",
    ".localdomain",
    ".internal",
    ".home.arpa",
    ".lan",
)
_MAX_URL_LENGTH = 2048
_RESERVED_SEGMENTS = frozenset({"__proto__", "constructor", "prototype"})


def _is_safe_https_url(url: str, *, forbid_onnx: bool = True) -> bool:
    if not isinstance(url, str) or not url or len(url) > _MAX_URL_LENGTH:
        return False
    if url != url.strip() or "\\" in url:
        return False
    if _CONTROL_OR_BIDI_RE.search(url) or _HTML_ANGLE_RE.search(url):
        return False
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        return False
    if parsed.scheme.lower() != "https":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if not parsed.netloc or not parsed.hostname:
        return False
    netloc_host = parsed.netloc.split("@", 1)[-1]
    if netloc_host.startswith("[") or ":" in parsed.hostname:
        return False
    host = parsed.hostname.lower().rstrip(".")
    if not host:
        return False
    try:
        ipaddress.ip_address(host)
        return False
    except ValueError:
        pass
    parts = host.split(".")
    if 1 <= len(parts) <= 4 and all(bool(_INT_LABEL_RE.match(p)) for p in parts):
        return False
    if host == "localhost" or "." not in host or any(host.endswith(s) for s in _BLOCKED_HOST_SUFFIXES):
        return False
    raw_path = parsed.path or ""
    if "%" in raw_path:
        lower_path = raw_path.lower()
        if "%2f" in lower_path or "%5c" in lower_path:
            return False
    for seg in raw_path.split("/"):
        if not seg:
            continue
        decoded_dots = re.sub(r"%2e", ".", seg, flags=re.IGNORECASE)
        if decoded_dots in (".", ".."):
            return False
    if forbid_onnx and raw_path.lower().endswith(".onnx"):
        return False
    _ = port
    return True


def _origin_of(url: str) -> str | None:
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        return None
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        return None
    host = parsed.hostname.lower().rstrip(".")
    if port is not None and port != 443:
        return f"https://{host}:{port}"
    return f"https://{host}"


def _clean_segment(value: str) -> str | None:
    if not value or value in (".", "..") or value.lower() in _RESERVED_SEGMENTS:
        return None
    if not _SAFE_SEGMENT_RE.fullmatch(value):
        return None
    if ".." in value:
        return None
    return value


def _clean_attribution(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > 200:
        return None
    if _CONTROL_OR_BIDI_RE.search(text) or _HTML_ANGLE_RE.search(text):
        return None
    return text


def _validated_template_origin(art_cfg: Mapping[str, Any] | None) -> tuple[str, str] | None:
    if not isinstance(art_cfg, Mapping) or art_cfg.get("mode") != "template":
        return None
    template = art_cfg.get("urlTemplate")
    if not isinstance(template, str) or not template:
        return None
    scheme_sep = template.find("://")
    if scheme_sep < 0:
        return None
    slash_after_host = template.find("/", scheme_sep + 3)
    if slash_after_host < 0:
        return None
    # Tokens are strictly forbidden inside the scheme or authority prefix.
    if "{" in template[:slash_after_host] or "}" in template[:slash_after_host]:
        return None
    probe = _TOKEN_RE.sub("x", template)
    if not _is_safe_https_url(probe):
        return None
    origin = _origin_of(probe)
    if origin is None:
        return None
    return template, origin


def art_origin(art_cfg: Mapping[str, Any] | None) -> str | None:
    """Return the exact ``https://host[:port]`` origin of a valid template art config, else ``None``."""
    validated = _validated_template_origin(art_cfg)
    return validated[1] if validated is not None else None


def validate_art_url(url: Any, allowed_origin: str | None) -> str | None:
    """Validate an explicit ``artUrl`` against HTTPS safety and the loaded pack's art origin."""
    if url is None:
        return None
    if not isinstance(url, str):
        raise ValueError("artUrl must be a string or null")
    if not allowed_origin:
        raise ValueError("artUrl is only allowed when the loaded pack configures an art origin")
    if not _is_safe_https_url(url):
        raise ValueError("artUrl must be a safe https:// URL")
    if _origin_of(url) != allowed_origin:
        raise ValueError(f"artUrl origin must match configured pack art origin {allowed_origin}")
    return url


def _resolve_art_url(
    art_cfg: Mapping[str, Any] | None,
    card_id: str,
    external_ids: Mapping[str, str] | None = None,
) -> str | None:
    """Expand a Pack v1 ``art.mode = "template"`` URL template with safe segments and origin invariance.

    Supports ``{cardId}``, ``{ext.<key>}``, and ``{ext.<key>:start:end}``. Returns ``None`` for
    ``namesOnly`` packs, missing external keys, unsafe segments, or any origin mismatch.
    """
    validated = _validated_template_origin(art_cfg)
    if validated is None:
        return None
    template, expected_origin = validated

    ext_map = external_ids or {}
    failed = False

    def _replace(match: re.Match[str]) -> str:
        nonlocal failed
        expr = match.group(1)
        if expr == "cardId":
            seg = _clean_segment(str(card_id))
            if seg is None:
                failed = True
                return ""
            return seg
        ext_match = _EXT_TOKEN_RE.fullmatch(expr)
        if ext_match is None:
            failed = True
            return ""
        key, start_raw, end_raw = ext_match.groups()
        if key.lower() in _RESERVED_SEGMENTS:
            failed = True
            return ""
        raw_val = ext_map.get(key)
        if not isinstance(raw_val, str) or not raw_val:
            failed = True
            return ""
        if start_raw is not None and end_raw is not None:
            start = int(start_raw)
            end = int(end_raw)
            if start >= end or end > 128 or len(raw_val) < end:
                failed = True
                return ""
            raw_val = raw_val[start:end]
        seg = _clean_segment(raw_val)
        if seg is None:
            failed = True
            return ""
        return seg

    resolved = _TOKEN_RE.sub(_replace, template)
    if failed or "{" in resolved or "}" in resolved:
        return None
    if not _is_safe_https_url(resolved):
        return None
    if _origin_of(resolved) != expected_origin:
        return None
    return resolved


def resolve_card_art(
    art_cfg: Mapping[str, Any] | None,
    card_id: str,
    external_ids: Mapping[str, str] | None = None,
) -> tuple[str | None, str | None, str | None]:
    """Return ``(art_url, attribution, attribution_url)`` for one card."""
    url = _resolve_art_url(art_cfg, card_id, external_ids)
    if url is None or not isinstance(art_cfg, Mapping):
        return None, None, None
    attribution = _clean_attribution(art_cfg.get("attribution"))
    raw_attr_url = art_cfg.get("attributionUrl")
    attribution_url = (
        raw_attr_url
        if isinstance(raw_attr_url, str) and _is_safe_https_url(raw_attr_url, forbid_onnx=False)
        else None
    )
    return url, attribution, attribution_url
