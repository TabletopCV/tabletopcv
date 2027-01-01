# SPDX-License-Identifier: Apache-2.0
"""Tests for OBS ``/desk`` local clip/photo rehearsal, CSP, and session YouTube chapters."""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from cardvision.bridge import BridgeConfig, BridgeState, create_bridge_server
from cardvision.bridge.state import MAX_CHAPTER_ENTRIES, ChapterAppearance, format_bridge_chapters
from cardvision.bridge.ui import DESK_CSS, DESK_JS, render_desk_html
from tests.test_bridge import (
    _http_request,
    _make_card,
    _make_hand,
    _make_slot,
    _png_bytes,
    _ScriptedPipeline,
    _sharp_frame,
)


def _start_server(state: BridgeState) -> tuple[Any, str]:
    server, _app = create_bridge_server(state, host="127.0.0.1", port=0, quiet=True)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def test_format_bridge_chapters_ordering_merging_and_hours() -> None:
    assert format_bridge_chapters([]) == ""

    after_zero = [
        ChapterAppearance("C-002", "Cobalt Ridge", 3.1, 4.0, sightings=2, best_score=0.88),
        ChapterAppearance("C-001", "Amber Kite", 3.4, 3.4, sightings=1, best_score=0.92),
        ChapterAppearance("C-003", "Amber Kite", 3.4, 3.4, sightings=1, best_score=0.85),
        ChapterAppearance("C-004", "Dusk Lantern", 3661.0, 3661.0, sightings=1, best_score=0.91),
    ]
    assert format_bridge_chapters(after_zero) == (
        "0:00 Match start\n"
        "0:03 Cobalt Ridge, Amber Kite\n"
        "1:01:01 Dusk Lantern"
    )

    opening = [
        ChapterAppearance("C-001", "Amber Kite", 0.4, 2.0, sightings=2, best_score=0.91),
        ChapterAppearance("C-002", "Cobalt Ridge", 3.2, 3.2, sightings=1, best_score=0.87),
        ChapterAppearance("C-003", "Sun Shard", 3.6, 3.6, sightings=1, best_score=0.84),
    ]
    text = format_bridge_chapters(opening)
    assert text == (
        "0:00 Match start, Amber Kite\n"
        "0:03 Cobalt Ridge\n"
        "0:04 Sun Shard"
    )
    assert sum(1 for line in text.splitlines() if line.startswith("0:00 ")) == 1


def test_chapters_tracking_suppression_cap_and_reset_http() -> None:
    pipe = _ScriptedPipeline()
    state = BridgeState(_make_slot(pipe), config=BridgeConfig(fps=2.0, layout="2p_lr"))
    server, base_url = _start_server(state)
    rgb = _sharp_frame()
    png = _png_bytes(rgb)

    try:
        # Empty state
        st, _h, body = _http_request(base_url, "/v1/chapters")
        assert st == 200
        empty = json.loads(body)
        assert empty == {
            "schemaVersion": 1,
            "game": "demo",
            "count": 0,
            "chaptersText": "",
            "appearances": [],
        }

        # Wrong HTTP methods
        st, _h, _b = _http_request(base_url, "/v1/chapters", method="POST", body=b"{}")
        assert st == 405
        st, _h, _b = _http_request(base_url, "/v1/operator/chapters/reset", method="GET")
        assert st == 405

        # Cross-origin reset rejected
        st, _h, body = _http_request(
            base_url,
            "/v1/operator/chapters/reset",
            method="POST",
            body=b"{}",
            headers={"Origin": "https://evil.example.org"},
        )
        assert st == 403 and json.loads(body)["error"]["code"] == "CROSS_ORIGIN_FORBIDDEN"

        # Frame 1 with two copies of C-001 counts as one sighting with max score.
        pipe.next_cards = (
            _make_card(0, "C-001", "Amber Kite", box=(80.0, 60.0, 110.0, 150.0), sim=0.86),
            _make_card(1, "C-001", "Amber Kite", box=(240.0, 60.0, 110.0, 150.0), sim=0.94),
        )
        st, _h, _b = _http_request(
            base_url,
            "/v1/frame?tSec=0.50",
            method="POST",
            body=png,
            headers={"Content-Type": "image/png"},
        )
        assert st == 200

        # Frame 2 with C-001 occluded by a hand must not inflate sightings or tLastSec.
        pipe.next_cards = (
            _make_card(0, "C-001", "Amber Kite", box=(80.0, 60.0, 110.0, 150.0), accepted=False, sim=0.40, margin=0.01),
            _make_hand(1, (70.0, 50.0, 130.0, 170.0)),
        )
        st, _h, _b = _http_request(
            base_url,
            "/v1/frame?tSec=2.00",
            method="POST",
            body=png,
            headers={"Content-Type": "image/png"},
        )
        assert st == 200

        # Frame 3 brings C-002 and C-003 at 3.2s; C-001 needs one more clean frame to exit OCCLUDED_BY.
        pipe.next_cards = (
            _make_card(0, "C-001", "Amber Kite", box=(80.0, 60.0, 110.0, 150.0), sim=0.90),
            _make_card(1, "C-002", "Cobalt Ridge", box=(360.0, 60.0, 110.0, 150.0), sim=0.88),
            _make_card(2, "C-003", "Sun Shard", box=(500.0, 60.0, 110.0, 150.0), sim=0.91),
        )
        st, _h, _b = _http_request(
            base_url,
            "/v1/frame?tSec=3.20",
            method="POST",
            body=png,
            headers={"Content-Type": "image/png"},
        )
        assert st == 200

        # Frame 4 settles C-001 back to VISIBLE at 3.7s, incrementing sightings to 2.
        st, _h, _b = _http_request(
            base_url,
            "/v1/frame?tSec=3.70",
            method="POST",
            body=png,
            headers={"Content-Type": "image/png"},
        )
        assert st == 200

        st, _h, body = _http_request(base_url, "/v1/chapters")
        assert st == 200
        doc = json.loads(body)
        assert doc["count"] == 3
        assert doc["chaptersText"] == "0:00 Match start, Amber Kite\n0:03 Cobalt Ridge, Sun Shard"
        by_id = {a["cardId"]: a for a in doc["appearances"]}
        assert by_id["C-001"] == {
            "cardId": "C-001",
            "name": "Amber Kite",
            "tFirstSec": 0.5,
            "tLastSec": 3.7,
            "sightings": 2,
            "bestScore": 0.94,
        }

        # Suppress C-002 -> excluded from count, appearances, and chaptersText.
        state.set_suppressed("C-002", True)
        doc_sup = json.loads(_http_request(base_url, "/v1/chapters")[2])
        assert doc_sup["count"] == 2
        assert "C-002" not in {a["cardId"] for a in doc_sup["appearances"]}
        assert "Cobalt Ridge" not in doc_sup["chaptersText"]
        assert "0:03 Sun Shard" in doc_sup["chaptersText"]

        # Unsuppress C-002 -> reappears cleanly.
        state.set_suppressed("C-002", False)
        doc_unsup = json.loads(_http_request(base_url, "/v1/chapters")[2])
        assert doc_unsup["count"] == 3
        assert "0:03 Cobalt Ridge, Sun Shard" in doc_unsup["chaptersText"]

        # Suppress C-004 before sighting, then unsuppress -> reappears after unsuppress.
        state.set_suppressed("C-004", True)
        pipe.next_cards = (_make_card(0, "C-004", "Dusk Lantern", box=(80.0, 60.0, 110.0, 150.0), sim=0.92),)
        _http_request(
            base_url,
            "/v1/frame?tSec=5.10",
            method="POST",
            body=png,
            headers={"Content-Type": "image/png"},
        )
        assert "C-004" not in {a["cardId"] for a in json.loads(_http_request(base_url, "/v1/chapters")[2])["appearances"]}
        state.set_suppressed("C-004", False)
        doc_late = json.loads(_http_request(base_url, "/v1/chapters")[2])
        assert "C-004" in {a["cardId"] for a in doc_late["appearances"]}
        assert doc_late["chaptersText"].endswith("0:05 Dusk Lantern")

        # Reset chapters clears timeline and keeps live table tracks untouched.
        live_before = state.snapshot_event().payload["cards"]
        st, _h, body = _http_request(base_url, "/v1/operator/chapters/reset", method="POST", body=b"{}")
        assert st == 200
        assert json.loads(body) == {
            "schemaVersion": 1,
            "reset": True,
            "count": 0,
            "chaptersText": "",
            "appearances": [],
        }
        assert len(state.snapshot_event().payload["cards"]) == len(live_before)
        assert json.loads(_http_request(base_url, "/v1/chapters")[2])["count"] == 0
    finally:
        server.shutdown()
        server.server_close()


def test_chapters_live_clock_baseline_and_entry_cap() -> None:
    pipe = _ScriptedPipeline()
    state = BridgeState(_make_slot(pipe), config=BridgeConfig(fps=2.0))
    rgb = _sharp_frame()

    # Wait briefly before first live frame; first frame without tSec still starts at 0.0.
    time.sleep(0.08)
    pipe.next_cards = (_make_card(0, "C-001", "Amber Kite", box=(80.0, 60.0, 110.0, 150.0)),)
    state.process_frame(rgb)
    time.sleep(0.12)
    pipe.next_cards = (_make_card(0, "C-002", "Cobalt Ridge", box=(360.0, 60.0, 110.0, 150.0)),)
    state.process_frame(rgb)

    live_doc = state.chapters_payload()
    by_id = {a["cardId"]: a for a in live_doc["appearances"]}
    assert by_id["C-001"]["tFirstSec"] == 0.0
    assert by_id["C-002"]["tFirstSec"] >= 0.08

    # Resetting chapters clears the live baseline so the next live frame starts at 0.0 again.
    state.reset_chapters()
    pipe.next_cards = (_make_card(0, "C-003", "Sun Shard", box=(180.0, 60.0, 110.0, 150.0)),)
    state.process_frame(rgb)
    after_reset = state.chapters_payload()
    assert len(after_reset["appearances"]) == 1
    assert after_reset["appearances"][0]["tFirstSec"] == 0.0

    # Pre-fill to MAX_CHAPTER_ENTRIES and confirm new unique cards do not exceed the cap.
    state._chapter_entries.clear()
    for i in range(MAX_CHAPTER_ENTRIES):
        cid = f"CAP-{i:04d}"
        state._chapter_entries[cid] = ChapterAppearance(cid, f"Card {i}", float(i), float(i))
    pipe.next_cards = (_make_card(0, "OVERFLOW-1", "Too Many", box=(120.0, 80.0, 110.0, 150.0)),)
    state.process_frame(np.asarray(rgb, dtype=np.uint8), t_sec=999.0)
    assert len(state._chapter_entries) == MAX_CHAPTER_ENTRIES
    assert "OVERFLOW-1" not in state._chapter_entries


def test_chapters_backward_seek_updates_t_first_sec_and_preserves_t_last_sec() -> None:
    pipe = _ScriptedPipeline()
    state = BridgeState(_make_slot(pipe), config=BridgeConfig(fps=2.0))
    rgb = _sharp_frame()

    pipe.next_cards = (_make_card(0, "C-001", "Alpha Blade", box=(80.0, 60.0, 110.0, 150.0)),)
    state.process_frame(rgb, t_sec=10.0)
    # Loop / backward seek to an earlier timestamp should lower tFirstSec while keeping tLastSec.
    state.process_frame(rgb, t_sec=2.0)

    doc = state.chapters_payload()
    assert doc["count"] == 1
    app = doc["appearances"][0]
    assert app["tFirstSec"] == 2.0
    assert app["tLastSec"] == 10.0
    assert app["sightings"] == 2


def test_reset_chapters_ignores_inflight_pre_reset_frame() -> None:
    entered = threading.Event()
    release = threading.Event()

    class _SlowPipeline(_ScriptedPipeline):
        def analyze(self, *args: Any, **kwargs: Any) -> Any:
            entered.set()
            assert release.wait(timeout=5.0)
            return super().analyze(*args, **kwargs)

    pipe = _SlowPipeline()
    pipe.next_cards = (_make_card(0, "OLD-001", "Old Card", box=(80.0, 60.0, 110.0, 150.0)),)
    state = BridgeState(_make_slot(pipe), config=BridgeConfig(fps=2.0))
    rgb = _sharp_frame()

    errors: list[BaseException] = []

    def _run_frame() -> None:
        try:
            state.process_frame(rgb, t_sec=42.5)
        except BaseException as exc:  # pragma: no cover - test diagnostic
            errors.append(exc)

    worker = threading.Thread(target=_run_frame, daemon=True)
    worker.start()
    assert entered.wait(timeout=5.0)

    reset_doc = state.reset_chapters()
    assert reset_doc["count"] == 0

    release.set()
    worker.join(timeout=5.0)
    assert not errors

    after = state.chapters_payload()
    assert after["count"] == 0
    assert after["appearances"] == []
    assert after["chaptersText"] == ""


def test_desk_media_drop_and_chapters_markup_and_csp() -> None:
    pipe = _ScriptedPipeline()
    state = BridgeState(_make_slot(pipe), config=BridgeConfig(fps=2.0))
    server, base_url = _start_server(state)
    try:
        st_d, hdrs_d, _ = _http_request(base_url, "/desk")
        st_o, hdrs_o, _ = _http_request(base_url, "/overlay")
        assert st_d == 200 and st_o == 200

        desk_csp = hdrs_d["content-security-policy"]
        overlay_csp = hdrs_o["content-security-policy"]
        assert "img-src 'self' data: blob:" in desk_csp
        assert "media-src 'self' blob: mediastream:" in desk_csp
        assert "https://*" not in desk_csp and " *" not in desk_csp
        assert "img-src 'self' data:" in overlay_csp
        assert "blob:" not in overlay_csp
        assert "media-src" not in overlay_csp
    finally:
        server.shutdown()
        server.server_close()

    desk_html = render_desk_html("Demo TCG")
    assert re.search(r"<script(?![^>]*\bsrc=)", desk_html, flags=re.IGNORECASE) is None
    assert re.search(r"\bon[a-z]+\s*=", desk_html, flags=re.IGNORECASE) is None
    assert re.search(r"\bstyle\s*=", desk_html, flags=re.IGNORECASE) is None

    for html_token in (
        'id="media-file-btn"',
        'id="media-file-input"',
        'accept="video/*,image/*"',
        'id="clip-video"',
        'id="clip-controls"',
        'id="clip-play-btn"',
        'id="clip-loop-toggle"',
        'id="clip-stop-btn"',
        'id="chapters-count"',
        'id="chapters-preview"',
        'id="refresh-chapters-btn"',
        'id="copy-chapters-btn"',
        'id="download-chapters-btn"',
        'id="reset-chapters-btn"',
    ):
        assert html_token in desk_html, html_token

    for js_token in (
        "URL.revokeObjectURL",
        "stopLocalClip()",
        "stopBrowserCamera()",
        "/v1/frame?tSec=",
        "/v1/chapters",
        "/v1/operator/chapters/reset",
        "Analyzed photo ",
        "is-drag-over",
        "clipSeekPushPending",
    ):
        assert js_token in DESK_JS, js_token

    for forbidden in ("innerHTML", "outerHTML", "document.write"):
        assert forbidden not in DESK_JS

    combined = "\n".join([desk_html, DESK_CSS, DESK_JS])
    assert "\u2014" not in combined
    for forbidden_color in ("green", "emerald", "lime", "teal", "#22c55e", "#10b981", "#4ade80", "#0f0", "#00ff00"):
        assert re.search(forbidden_color, combined, flags=re.IGNORECASE) is None, forbidden_color

    doc_path = Path(__file__).resolve().parents[1] / "docs" / "bridge.md"
    assert "\u2014" not in doc_path.read_text(encoding="utf-8")
