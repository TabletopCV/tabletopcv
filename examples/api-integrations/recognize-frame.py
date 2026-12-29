# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency client for ``POST /v1/recognize`` on ``tabletopcv serve``.

Usage:
    python3 recognize-frame.py <image> [--url http://127.0.0.1:8787] [--game NAME]
                                       [--deck deck.txt] [--allowlist-mode boost|filter]
                                       [--allowlist-boost FLOAT] [--top-k N] [--json]
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_URL = "http://127.0.0.1:8787"
_QTY_PREFIX_RE = re.compile(r"^\d+[xX]?\s+")
_SAFE_SEG_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_SUFFIX_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


def validate_base_url(url: str) -> str:
    """Ensure ``url`` uses ``http`` or ``https`` with a host and no query, fragment, or credentials."""
    cleaned = url.strip().rstrip("/")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"invalid --url {url!r}: expected http(s)://host[:port]")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"invalid --url {url!r}: credentials in URL are not allowed")
    if parsed.query or parsed.fragment or "?" in cleaned or "#" in cleaned:
        raise ValueError(f"invalid --url {url!r}: query strings and fragments are not allowed")
    return cleaned


def sniff_image_content_type(raw: bytes, path: Path) -> str:
    """Detect JPEG, PNG, or WebP from magic bytes with suffix fallback."""
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    by_suffix = _SUFFIX_TYPES.get(path.suffix.lower())
    if by_suffix is not None:
        return by_suffix
    raise ValueError(f"unsupported image format for {path} (expected JPEG, PNG, or WebP)")


def read_deck_prior(path: Path) -> list[str]:
    """Read card IDs or names from a UTF-8 decklist file (ignores blank lines and # comments)."""
    items: list[str] = []
    seen: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        cleaned = _QTY_PREFIX_RE.sub("", line, count=1).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            items.append(cleaned)
    return items


def _safe_single_id(value: str) -> str | None:
    stripped = value.strip()
    if not stripped or stripped in (".", "..") or _CONTROL_RE.search(stripped):
        return None
    if not _SAFE_SEG_RE.fullmatch(stripped):
        return None
    return urllib.parse.quote(stripped, safe="")


def _safe_tcgdex_path(value: str) -> str | None:
    if _CONTROL_RE.search(value):
        return None
    parts = value.split("/")
    if not (1 <= len(parts) <= 6):
        return None
    for part in parts:
        if part in (".", "..") or not _SAFE_SEG_RE.fullmatch(part):
            return None
    return "/".join(urllib.parse.quote(part, safe="") for part in parts)


def format_external_links(card_id: str, external_ids: dict[str, Any] | None) -> list[str]:
    """Resolve known external database IDs into reference API or art URLs."""
    if not isinstance(external_ids, dict) or not external_ids:
        return [card_id]
    links: list[str] = []
    scryfall_id = external_ids.get("scryfallId")
    if isinstance(scryfall_id, str):
        safe_id = _safe_single_id(scryfall_id)
        if safe_id is not None:
            links.append(f"https://api.scryfall.com/cards/{safe_id}")
    tcgdex_path = external_ids.get("tcgdexPath")
    if isinstance(tcgdex_path, str):
        safe_path = _safe_tcgdex_path(tcgdex_path.strip())
        if safe_path is not None:
            links.append(f"https://assets.tcgdex.net/en/{safe_path}/high.webp")
    tcgdex_id = external_ids.get("tcgdexId")
    if isinstance(tcgdex_id, str):
        safe_id = _safe_single_id(tcgdex_id)
        if safe_id is not None:
            links.append(f"https://api.tcgdex.net/v2/en/cards/{safe_id}")
    lorcast_id = external_ids.get("lorcastId")
    if isinstance(lorcast_id, str):
        safe_id = _safe_single_id(lorcast_id)
        if safe_id is not None:
            links.append(f"https://api.lorcast.com/v0/cards/{safe_id}")
    handled = {"scryfallId", "tcgdexPath", "tcgdexId", "lorcastId"}
    for key in sorted(external_ids):
        if key not in handled:
            clean_key = _CONTROL_RE.sub("", str(key))
            clean_val = _CONTROL_RE.sub("", str(external_ids[key]))
            links.append(f"{clean_key}={clean_val}")
    return links or [card_id]


def call_recognize(
    base_url: str,
    image_path: Path,
    *,
    game: str | None = None,
    deck_prior: list[str] | None = None,
    allowlist_mode: str = "boost",
    allowlist_boost: float | None = None,
    top_k: int = 3,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Send an image to ``POST /v1/recognize`` and return the parsed JSON response."""
    raw = image_path.read_bytes()
    content_type = sniff_image_content_type(raw, image_path)

    if deck_prior is not None:
        payload: dict[str, Any] = {
            "imageBase64": base64.b64encode(raw).decode("ascii"),
            "deckPrior": deck_prior,
            "allowlistMode": allowlist_mode,
            "topK": top_k,
        }
        if game is not None:
            payload["game"] = game
        if allowlist_boost is not None:
            payload["allowlistBoost"] = allowlist_boost
        body = json.dumps(payload).encode("utf-8")
        req_url = f"{base_url}/v1/recognize"
        headers = {"Content-Type": "application/json"}
    else:
        params: dict[str, str] = {"topK": str(top_k)}
        if game is not None:
            params["game"] = game
        if allowlist_boost is not None:
            params["allowlistBoost"] = str(allowlist_boost)
        req_url = f"{base_url}/v1/recognize?{urllib.parse.urlencode(params)}"
        body = raw
        headers = {"Content-Type": content_type}

    req = urllib.request.Request(req_url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()
        try:
            err_doc = json.loads(detail)
            if isinstance(err_doc, dict) and isinstance(err_doc.get("error"), dict):
                err = err_doc["error"]
                detail = f"{err.get('code', 'HTTP_ERROR')}: {err.get('message', detail)}"
        except json.JSONDecodeError:
            pass
        raise RuntimeError(f"server returned HTTP {exc.code}: {detail}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"cannot reach {base_url}: {exc.reason}") from None


def _format_quad(quad: Any) -> str:
    if not isinstance(quad, list):
        return "[]"
    return "[" + ", ".join(f"({pt[0]:.1f}, {pt[1]:.1f})" for pt in quad if isinstance(pt, list) and len(pt) == 2) + "]"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recognize cards in a single image via tabletopcv serve (POST /v1/recognize)."
    )
    parser.add_argument("image", type=Path, help="Path to a JPEG, PNG, or WebP image.")
    parser.add_argument("--url", default=DEFAULT_URL, help=f"Base URL of tabletopcv serve (default: {DEFAULT_URL}).")
    parser.add_argument("--game", default=None, help="Game slug (required when the server loads multiple games).")
    parser.add_argument("--deck", type=Path, default=None, help="Optional decklist text file for soft prior or filter.")
    parser.add_argument(
        "--allowlist-mode",
        choices=("boost", "filter"),
        default="boost",
        help="How --deck is applied (default: boost).",
    )
    parser.add_argument(
        "--allowlist-boost",
        type=float,
        default=None,
        help="Optional cosine boost for --deck in boost mode (0.0 to 0.5).",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Number of ranked candidates to request (1 to 20).")
    parser.add_argument("--timeout", type=float, default=60.0, help="HTTP request timeout in seconds (default: 60).")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print the raw JSON response.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        base_url = validate_base_url(args.url)
        if not args.image.is_file():
            raise ValueError(f"image file not found: {args.image}")
        if not (1 <= args.top_k <= 20):
            raise ValueError(f"--top-k must be between 1 and 20, got {args.top_k}")
        if args.allowlist_boost is not None and (
            not math.isfinite(args.allowlist_boost) or not (0.0 <= args.allowlist_boost <= 0.5)
        ):
            raise ValueError("--allowlist-boost must be a finite number between 0.0 and 0.5")
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("--timeout must be > 0")
        deck_prior: list[str] | None = None
        if args.deck is not None:
            if not args.deck.is_file():
                raise ValueError(f"deck file not found: {args.deck}")
            deck_prior = read_deck_prior(args.deck)

        result = call_recognize(
            base_url,
            args.image,
            game=args.game,
            deck_prior=deck_prior,
            allowlist_mode=args.allowlist_mode,
            allowlist_boost=args.allowlist_boost,
            top_k=args.top_k,
            timeout=args.timeout,
        )
    except (OSError, UnicodeDecodeError, ValueError, RuntimeError) as exc:
        print(f"recognize-frame: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    cards = result.get("cards", [])
    hands = result.get("hands", [])
    rejected = result.get("rejectedCount", 0)
    print(
        f"game={result.get('game')} size={result.get('width')}x{result.get('height')} "
        f"accepted={len(cards)} hands={len(hands)} rejected={rejected} elapsed={result.get('elapsedMs')}ms"
    )
    for idx, card in enumerate(cards, start=1):
        card_id = str(card.get("cardId", ""))
        name = card.get("name") or card_id
        score = float(card.get("score", 0.0))
        margin = float(card.get("margin", 0.0))
        angle = float(card.get("angleDeg", 0.0))
        quad = _format_quad(card.get("quad"))
        links = format_external_links(card_id, card.get("externalIds"))
        print(f"{idx}. {name} ({card_id}) score={score:.4f} margin={margin:.4f} angle={angle:.1f}deg")
        print(f"   quad: {quad}")
        print(f"   refs: {', '.join(links)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
