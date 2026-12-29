# SPDX-License-Identifier: Apache-2.0
"""Pack v1 template art URL resolver for ``tabletopcv bridge``.

Delegates URL template validation, origin extraction, and card URL resolution directly to
``cardvision.pack.schema`` so ``tabletopcv bridge`` stays 100% consistent with Pack v1.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from cardvision.pack.schema import (
    _normalized_https_origin,
    pack_art_origin,
    resolve_pack_card_art_url,
    validate_pack_https_url,
)

_CONTROL_OR_BIDI_RE = re.compile(r"[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]")
_HTML_ANGLE_RE = re.compile(r"[<>]")
_RESERVED_CARD_IDS = frozenset({"__proto__", "constructor", "prototype"})


def _clean_attribution(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > 200:
        return None
    if _CONTROL_OR_BIDI_RE.search(text) or _HTML_ANGLE_RE.search(text):
        return None
    return text


def art_origin(art_cfg: Mapping[str, Any] | None) -> str | None:
    """Return the exact ``https://host[:port]`` origin of a valid template art config, else ``None``."""
    if not isinstance(art_cfg, Mapping):
        return None
    return pack_art_origin({"art": art_cfg})


def validate_art_url(url: Any, allowed_origin: str | None) -> str | None:
    """Validate an explicit ``artUrl`` against HTTPS safety and the loaded pack's art origin."""
    if url is None:
        return None
    if not isinstance(url, str):
        raise ValueError("artUrl must be a string or null")
    if not allowed_origin:
        raise ValueError("artUrl is only allowed when the loaded pack configures an art origin")
    if validate_pack_https_url(url, path="artUrl") is not None:
        raise ValueError("artUrl must be a safe https:// URL")
    if _normalized_https_origin(url) != allowed_origin:
        raise ValueError(f"artUrl origin must match configured pack art origin {allowed_origin}")
    return url


def _resolve_art_url(
    art_cfg: Mapping[str, Any] | None,
    card_id: str,
    external_ids: Mapping[str, str] | None = None,
) -> str | None:
    """Expand a Pack v1 ``art.mode = "template"`` URL template with safe segments and origin invariance."""
    if not isinstance(card_id, str) or card_id.lower() in _RESERVED_CARD_IDS:
        return None
    return resolve_pack_card_art_url(art_cfg, card_id, external_ids)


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
        if isinstance(raw_attr_url, str)
        and validate_pack_https_url(raw_attr_url, path="art.attributionUrl", forbid_onnx=False) is None
        else None
    )
    return url, attribution, attribution_url
