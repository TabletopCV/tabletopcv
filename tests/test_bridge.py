# SPDX-License-Identifier: Apache-2.0
"""Tests for ``tabletopcv bridge`` (art resolver, state machine, HTTP/SSE server, framing, and UIs)."""

from __future__ import annotations

import base64
import io
import json
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from cardvision import cli
from cardvision.bridge import (
    BridgeConfig,
    BridgeState,
    art_origin,
    clamp_fps,
    create_bridge_server,
    resolve_card_art,
    validate_art_url,
)
from cardvision.bridge.art import _resolve_art_url
from cardvision.bridge.state import parse_decklist_file, parse_decklist_lines, validate_exclude_rects
from cardvision.bridge.ui import DESK_CSS, DESK_JS, OVERLAY_CSS, OVERLAY_JS, render_desk_html, render_overlay_html
from cardvision.core.catalog import parse_catalog
from cardvision.core.constants import DETECTOR_FACE_CLASS, DETECTOR_HAND_CLASS
from cardvision.infer.pipeline import Card as DetectedCard
from cardvision.infer.pipeline import FrameResult
from cardvision.recognize.recognizer import Candidate, Recognition
from cardvision.serve.loader import GameSlot


def _sharp_frame(width: int = 640, height: int = 360) -> np.ndarray:
    """Deterministic textured RGB frame that satisfies BoardGraph sharpness and haze checks."""
    rng = np.random.default_rng(7)
    arr = rng.integers(30, 200, size=(height, width, 3), dtype=np.uint8)
    # Paint a checkerboard inside the typical card zone for high Laplacian variance and contrast.
    yy, xx = np.indices((height, width))
    checker = ((xx // 8) + (yy // 8)) % 2
    arr[40:300, 80:560] = np.where(checker[40:300, 80:560, None] == 0, 25, 205).astype(np.uint8)
    return arr


def _png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def _http_request(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(base_url + path, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        err_body = exc.read()
        err_headers = {k.lower(): v for k, v in exc.headers.items()}
        exc.close()
        return exc.code, err_headers, err_body


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _raw_http(host: str, port: int, payload: bytes) -> tuple[int, dict[str, Any]]:
    with socket.create_connection((host, port), timeout=5) as sock:
        sock.sendall(payload)
        chunks: list[bytes] = []
        while True:
            piece = sock.recv(4096)
            if not piece:
                break
            chunks.append(piece)
    raw = b"".join(chunks)
    head, _, body = raw.partition(b"\r\n\r\n")
    status_line = head.split(b"\r\n", 1)[0].decode("ascii")
    code = int(status_line.split(" ", 2)[1])
    return code, json.loads(body.decode("utf-8"))


class _ScriptedPipeline:
    """Pipeline double driven by a caller-supplied list of ``DetectedCard`` tuples per frame."""

    def __init__(self, *, tau: float = 0.62, delta: float = 0.05) -> None:
        self.tau = tau
        self.delta = delta
        self.next_cards: tuple[DetectedCard, ...] = ()
        self.last_kwargs: dict[str, Any] = {}

        class _Rule:
            def __init__(inner_self) -> None:
                inner_self.tau = tau
                inner_self.delta = delta

            def to_json(inner_self) -> dict[str, Any]:
                return {"tau": tau, "delta": delta, "rotationRetry": True}

        class _Rec:
            rule = _Rule()

        self.recognizer = _Rec()

    def analyze(self, rgb: np.ndarray, **kwargs: Any) -> FrameResult:
        self.last_kwargs = dict(kwargs)
        h, w = rgb.shape[:2]
        return FrameResult(
            name="bridge-frame",
            source="test",
            t=0.0,
            frame_width=w,
            frame_height=h,
            analysis_width=w,
            analysis_height=h,
            cards=self.next_cards,
            ms=1.5,
        )


def _make_card(
    index: int,
    card_id: str,
    name: str,
    *,
    box: tuple[float, float, float, float] = (80.0, 50.0, 140.0, 200.0),
    quad: tuple[tuple[float, float], ...] | None = None,
    sim: float = 0.91,
    margin: float = 0.24,
    look: int = 0,
    accepted: bool = True,
) -> DetectedCard:
    x, y, w, h = box
    q = quad or ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
    rec = Recognition(
        name=name if accepted else None,
        card_id=card_id if accepted else None,
        top_id=card_id,
        top_name=name,
        similarity=sim,
        margin=margin,
        look=look,
        retried=look != 0,
        tau_passed=sim >= 0.62,
        accepted=accepted,
        top_k=(
            Candidate(card_id=card_id, name=name, similarity=sim, margin=margin),
            Candidate(card_id="C-999", name="Other Card", similarity=max(0.0, sim - margin), margin=0.0),
        ),
    )
    return DetectedCard(
        index=index,
        box=box,
        score=0.95,
        cls=DETECTOR_FACE_CLASS,
        recognition=rec,
        quad=q,  # type: ignore[arg-type]
    )


def _make_hand(index: int, box: tuple[float, float, float, float]) -> DetectedCard:
    x, y, w, h = box
    return DetectedCard(
        index=index,
        box=box,
        score=0.88,
        cls=DETECTOR_HAND_CLASS,
        label="hand",
        quad=((x, y), (x + w, y), (x + w, y + h), (x, y + h)),
    )


def _make_slot(pipeline: _ScriptedPipeline) -> GameSlot:
    catalog = parse_catalog(
        {
            "game": "demo",
            "locale": "en",
            "kinds": {"landscape": ["battlefield"]},
            "cards": [
                {
                    "id": "C-001",
                    "name": "Amber Kite",
                    "kind": "unit",
                    "art": None,
                    "externalIds": {"scryfallId": "abc12345-6789", "tcgId": "42"},
                },
                {
                    "id": "C-002",
                    "name": "Cobalt Ridge",
                    "kind": "battlefield",
                    "art": None,
                    "externalIds": {"scryfallId": "def98765-4321"},
                },
                {
                    "id": "C-003",
                    "name": "Noisy Spark",
                    "kind": "spell",
                    "art": None,
                },
            ],
        },
        source="demo.json",
    )
    return GameSlot(
        game="demo",
        display_name="Demo TCG",
        source_kind="pack",
        catalog=catalog,
        pipeline=pipeline,  # type: ignore[arg-type]
        lock=threading.Lock(),
        detector_name="det.onnx",
        recognizer_name="rec.onnx",
    )


def _template_art_cfg() -> dict[str, Any]:
    return {
        "mode": "template",
        "urlTemplate": "https://cards.example.com/art/{ext.scryfallId:0:1}/{ext.scryfallId}.jpg",
        "attribution": "Art by Example",
        "attributionUrl": "https://example.com/credits",
    }


def _read_sse_event(sock_file: Any) -> tuple[str, int, dict[str, Any]]:
    event_name = ""
    event_id = 0
    data_lines: list[str] = []
    while True:
        line = sock_file.readline()
        if not line:
            raise EOFError("SSE stream closed")
        text = line.decode("utf-8").rstrip("\r\n")
        if text.startswith(":"):
            continue
        if text == "":
            if data_lines:
                return event_name, event_id, json.loads("\n".join(data_lines))
            continue
        if text.startswith("event:"):
            event_name = text[6:].strip()
        elif text.startswith("id:"):
            event_id = int(text[3:].strip())
        elif text.startswith("data:"):
            data_lines.append(text[5:].strip())


def test_art_template_resolution_and_origin_safety() -> None:
    cfg = _template_art_cfg()
    assert art_origin(cfg) == "https://cards.example.com"
    assert (
        _resolve_art_url(cfg, "C-001", {"scryfallId": "abc12345"})
        == "https://cards.example.com/art/a/abc12345.jpg"
    )
    assert resolve_card_art(cfg, "C-001", {"scryfallId": "abc12345"}) == (
        "https://cards.example.com/art/a/abc12345.jpg",
        "Art by Example",
        "https://example.com/credits",
    )

    # Missing external ID or namesOnly pack returns None cleanly.
    assert _resolve_art_url(cfg, "C-001", {}) is None
    assert resolve_card_art({"mode": "namesOnly"}, "C-001", {"scryfallId": "abc"}) == (None, None, None)

    # {cardId} token works when safe.
    by_id = {"mode": "template", "urlTemplate": "https://cards.example.com/id/{cardId}.webp"}
    assert _resolve_art_url(by_id, "OGN-001", None) == "https://cards.example.com/id/OGN-001.webp"

    # Unsafe segments, traversal, origin changes, http, localhost, and .onnx are rejected.
    assert _resolve_art_url(by_id, "../secret", None) is None
    assert _resolve_art_url(by_id, "a/b", None) is None
    assert _resolve_art_url(by_id, "a?x=1", None) is None
    assert _resolve_art_url({"mode": "template", "urlTemplate": "http://cards.example.com/{cardId}.jpg"}, "A-1") is None
    assert _resolve_art_url({"mode": "template", "urlTemplate": "https://localhost/{cardId}.jpg"}, "A-1") is None
    assert _resolve_art_url({"mode": "template", "urlTemplate": "https://{cardId}.example.com/a.jpg"}, "evil") is None
    assert _resolve_art_url({"mode": "template", "urlTemplate": "https://cards.example.com/{cardId}.onnx"}, "A-1") is None

    # Slice bounds check.
    assert _resolve_art_url(cfg, "C-001", {"scryfallId": ""}) is None
    bad_slice = {"mode": "template", "urlTemplate": "https://cards.example.com/{ext.scryfallId:2:1}.jpg"}
    assert _resolve_art_url(bad_slice, "C-001", {"scryfallId": "abcd"}) is None

    # Explicit operator artUrl validation enforces matching origin.
    assert validate_art_url("https://cards.example.com/art/a/x.jpg", "https://cards.example.com")
    with pytest.raises(ValueError):
        validate_art_url("https://evil.example.org/x.jpg", "https://cards.example.com")
    with pytest.raises(ValueError):
        validate_art_url("javascript:alert(1)", "https://cards.example.com")
    with pytest.raises(ValueError):
        validate_art_url("https://cards.example.com/x.jpg", None)


def test_state_machine_lifecycle_held_tapped_debounce_and_controls(tmp_path: Path) -> None:
    pipe = _ScriptedPipeline()
    slot = _make_slot(pipe)
    deck_file = tmp_path / "deck.txt"
    deck_file.write_text("# comment\n3x Amber Kite\nC-002\n", encoding="utf-8")
    deck_ids = parse_decklist_file(deck_file, slot.catalog)
    assert deck_ids == ["C-001", "C-002"]
    assert parse_decklist_lines(["  ", "# skip", "2 Cobalt Ridge"], slot.catalog) == ["C-002"]

    state = BridgeState(
        slot,
        art_cfg=_template_art_cfg(),
        config=BridgeConfig(fps=2.0, empty_remove_sec=1.5, auto_spotlight=False),
        deck_prior=deck_ids,
    )
    sub_q = state.subscribe()
    rgb = _sharp_frame()

    # 1. Clean single frame locks C-001 immediately with artUrl and externalIds.
    pipe.next_cards = (_make_card(0, "C-001", "Amber Kite"),)
    snap = state.process_frame(rgb, t_sec=0.0, source="test")
    assert pipe.last_kwargs["allowlist"] == ("C-001", "C-002")
    assert pipe.last_kwargs["allowlist_mode"] == "boost"
    assert len(snap.payload["cards"]) == 1
    card = snap.payload["cards"][0]
    assert card["cardId"] == "C-001"
    assert card["held"] is False
    assert card["tapped"] is False
    assert card["artUrl"] == "https://cards.example.com/art/a/abc12345-6789.jpg"
    assert card["externalIds"] == {"scryfallId": "abc12345-6789", "tcgId": "42"}

    ev1 = sub_q.get_nowait()
    ev2 = sub_q.get_nowait()
    assert ev1 is not None and ev1.kind == "card.entered" and ev1.payload["cardId"] == "C-001"
    assert ev2 is not None and ev2.kind == "table.snapshot"
    assert ev1.seq < ev2.seq

    # 2. Occluding hand keeps card retained as held=True.
    pipe.next_cards = (
        _make_card(0, "C-001", "Amber Kite", accepted=False, sim=0.45, margin=0.02),
        _make_hand(1, (70.0, 40.0, 160.0, 220.0)),
    )
    snap = state.process_frame(rgb, t_sec=0.5)
    assert len(snap.payload["cards"]) == 1
    assert snap.payload["cards"][0]["held"] is True
    assert len(snap.payload["hands"]) == 1

    # 3. Rotating a card out of hand occlusion passes through MOVING; committed angleDeg and tapped
    #    stay frozen until the track re-settles and confirms the new pose across two clean frames.
    #    Landscape card (short edge on the east side, look=3) initializes at 0 deg and tapped=False.
    pipe.next_cards = (
        _make_card(0, "C-001", "Amber Kite", box=(80.0, 80.0, 200.0, 140.0), look=0),
        _make_card(1, "C-002", "Cobalt Ridge", box=(360.0, 80.0, 200.0, 140.0), look=3),
    )
    snap = state.process_frame(rgb, t_sec=1.0)
    by_id = {c["cardId"]: c for c in snap.payload["cards"]}
    assert by_id["C-001"]["held"] is True
    assert by_id["C-001"]["tapped"] is False
    assert by_id["C-001"]["angleDeg"] == 0.0
    assert by_id["C-002"]["tapped"] is False
    assert by_id["C-002"]["angleDeg"] == 0.0

    # 4. Noisy single-frame blip stays unconfirmed (debounced).
    pipe.next_cards = (
        _make_card(0, "C-001", "Amber Kite", box=(80.0, 80.0, 200.0, 140.0), look=0),
        _make_card(1, "C-002", "Cobalt Ridge", box=(360.0, 80.0, 200.0, 140.0), look=3),
        _make_card(2, "C-003", "Noisy Spark", box=(240.0, 200.0, 90.0, 130.0), sim=0.58, margin=0.06, accepted=False),
    )
    snap = state.process_frame(rgb, t_sec=1.5)
    assert "C-003" not in {c["cardId"] for c in snap.payload["cards"]}

    # Two more consistent sightings lock C-003 via consensus and settle C-001's 90 deg turn.
    state.process_frame(rgb, t_sec=2.0)
    snap = state.process_frame(rgb, t_sec=2.5)
    by_id = {c["cardId"]: c for c in snap.payload["cards"]}
    assert "C-003" in by_id
    assert by_id["C-001"]["tapped"] is True
    assert by_id["C-001"]["angleDeg"] == 90.0

    # 5. Blink retention keeps cards as MISSING when pixels stay unchanged briefly;
    #    a cleared table frame removes cards and emits card.left after empty_remove_sec.
    cleared_rgb = np.full_like(rgb, 20)
    pipe.next_cards = ()
    snap_blink = state.process_frame(rgb, t_sec=3.0)
    assert len(snap_blink.payload["cards"]) == 3
    assert all(c["held"] is True for c in snap_blink.payload["cards"])
    state.process_frame(cleared_rgb, t_sec=3.5)
    state.process_frame(cleared_rgb, t_sec=5.0)
    snap = state.process_frame(cleared_rgb, t_sec=7.0)
    assert snap.payload["cards"] == []
    drained: list[str] = []
    while not sub_q.empty():
        ev = sub_q.get_nowait()
        if ev is not None:
            drained.append(ev.kind)
    assert "card.left" in drained

    # 6. Spotlight with TTL, auto-spotlight, suppression, and excludeRects.
    spot_snap = state.spotlight("C-001", ttl_sec=0.05)
    assert spot_snap.payload["spotlight"]["cardId"] == "C-001"
    assert spot_snap.payload["spotlight"]["artUrl"] == "https://cards.example.com/art/a/abc12345-6789.jpg"
    time.sleep(0.08)
    expired_events = state.check_expirations()
    assert any(ev.kind == "card.spotlight" and ev.payload["spotlight"] is None for ev in expired_events)

    state.suppress("C-001")
    state.set_auto_spotlight(True, ttl_sec=6.0, cooldown_sec=0.0)
    state.set_exclude_rects([(0.78, 0.0, 0.22, 0.28)])
    pipe.next_cards = (_make_card(0, "C-001", "Amber Kite"),)
    snap = state.process_frame(rgb, t_sec=8.0)
    assert pipe.last_kwargs["exclude_rects"] == ((0.78, 0.0, 0.22, 0.28),)
    assert snap.payload["spotlight"] is None  # suppressed card blocked from auto-spotlight

    state.unsuppress("C-001")
    pipe.next_cards = (_make_card(0, "C-002", "Cobalt Ridge", box=(360.0, 80.0, 200.0, 140.0)),)
    snap = state.process_frame(rgb, t_sec=8.5)
    assert snap.payload["spotlight"] is not None
    assert snap.payload["spotlight"]["cardId"] == "C-002"
    assert snap.payload["spotlight"]["source"] == "auto"

    cleared = state.clear_spotlight()
    assert cleared.payload["spotlight"] is None
    state.unsubscribe(sub_q)


def test_slow_sse_subscriber_queue_stays_bounded() -> None:
    pipe = _ScriptedPipeline()
    state = BridgeState(_make_slot(pipe), config=BridgeConfig(subscriber_queue_size=4))
    slow_q = state.subscribe()
    for i in range(20):
        state.spotlight(f"C-{i:03d}", name=f"Card {i}")
    assert slow_q.qsize() <= 4
    state.unsubscribe(slow_q)


def test_exclude_rects_validation_and_fps_clamping() -> None:
    assert clamp_fps(0.01) == 0.25
    assert clamp_fps(99.0) == 10.0
    assert clamp_fps(3.5) == 3.5
    with pytest.raises(ValueError):
        clamp_fps(float("nan"))

    assert validate_exclude_rects([[0.75, 0.0, 0.25, 0.25]]) == ((0.75, 0.0, 0.25, 0.25),)
    for bad in ([[0.0, 0.0, 0.0, 0.2]], [[1.1, 0.0, 0.2, 0.2]], [[0.0, 0.0, 0.5]]):
        with pytest.raises(ValueError):
            validate_exclude_rects(bad)


def test_http_server_endpoints_sse_framing_and_security() -> None:
    pipe = _ScriptedPipeline()
    pipe.next_cards = (_make_card(0, "C-001", "Amber Kite"),)
    state = BridgeState(_make_slot(pipe), art_cfg=_template_art_cfg(), config=BridgeConfig(fps=2.0))
    server, _app = create_bridge_server(state, host="127.0.0.1", port=0, max_image_bytes=1_000_000, quiet=True)
    host, port = server.server_address[:2]
    base_url = f"http://{host}:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # 1. Health and initial state
        st, hdrs, body = _http_request(base_url, "/v1/health")
        assert st == 200 and hdrs["x-content-type-options"] == "nosniff"
        health = json.loads(body)
        assert health["status"] == "ok" and health["game"] == "demo" and health["artOrigin"] == "https://cards.example.com"

        st, _hdrs, body = _http_request(base_url, "/v1/state")
        assert st == 200
        init_ev = json.loads(body)
        assert init_ev["schemaVersion"] == 1 and init_ev["kind"] == "table.snapshot"

        # 2. Root redirects to /desk
        opener = urllib.request.build_opener(_NoRedirectHandler())
        with pytest.raises(urllib.error.HTTPError) as redir:
            opener.open(base_url + "/", timeout=5)
        assert redir.value.code == 302 and redir.value.headers["Location"] == "/desk"
        redir.value.close()

        # 3. Connect SSE client and verify immediate snapshot + live frame + spotlight + disconnect cleanup
        sse_sock = socket.create_connection((host, port), timeout=5)
        sse_sock.sendall(f"GET /events HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n".encode("ascii"))
        sse_file = sse_sock.makefile("rb")
        status_line = sse_file.readline().decode("ascii")
        assert "200" in status_line
        sse_headers: dict[str, str] = {}
        while True:
            hline = sse_file.readline().decode("ascii").strip()
            if not hline:
                break
            k, _, v = hline.partition(":")
            sse_headers[k.lower()] = v.strip()
        assert "text/event-stream" in sse_headers["content-type"]

        ev_name, ev_seq, ev_doc = _read_sse_event(sse_file)
        assert ev_name == "table.snapshot" and ev_seq >= 1 and ev_doc["schemaVersion"] == 1
        assert state.subscriber_count == 1

        # Push raw PNG frame
        png = _png_bytes(_sharp_frame())
        st, _hdrs, body = _http_request(
            base_url,
            "/v1/frame?tSec=1.0",
            method="POST",
            body=png,
            headers={"Content-Type": "image/png"},
        )
        assert st == 200
        frame_snap = json.loads(body)
        assert frame_snap["payload"]["frameCount"] == 1
        assert frame_snap["payload"]["cards"][0]["cardId"] == "C-001"

        sse_ev1, _, sse_doc1 = _read_sse_event(sse_file)
        sse_ev2, _, _sse_doc2 = _read_sse_event(sse_file)
        assert sse_ev1 == "card.entered" and sse_doc1["payload"]["cardId"] == "C-001"
        assert sse_ev2 == "table.snapshot"

        # Push JSON base64 frame
        b64 = base64.b64encode(png).decode("ascii")
        st, _hdrs, body = _http_request(
            base_url,
            "/v1/frame",
            method="POST",
            body=json.dumps({"imageBase64": b64, "tSec": 1.5}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st == 200 and json.loads(body)["payload"]["frameCount"] == 2
        assert _read_sse_event(sse_file)[0] == "table.snapshot"

        # Operator spotlight + suppress + config + clear
        st, _hdrs, body = _http_request(
            base_url,
            "/v1/operator/spotlight",
            method="POST",
            body=json.dumps({"cardId": "C-001", "ttlSec": 10}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st == 200 and json.loads(body)["payload"]["spotlight"]["cardId"] == "C-001"
        assert _read_sse_event(sse_file)[0] == "card.spotlight"
        assert _read_sse_event(sse_file)[0] == "table.snapshot"

        st, _hdrs, body = _http_request(
            base_url,
            "/v1/operator/suppress",
            method="POST",
            body=json.dumps({"cardId": "C-001", "suppressed": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st == 200 and "C-001" in json.loads(body)["payload"]["suppressed"]

        st, _hdrs, body = _http_request(
            base_url,
            "/v1/operator/config",
            method="POST",
            body=json.dumps({
                "autoSpotlight": True,
                "deckPrior": ["C-001"],
                "excludeRects": [[0.78, 0.0, 0.22, 0.28]],
                "layout": "2p_lr",
                "tableRoi": [0.0, 0.0, 0.8, 1.0],
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st == 200
        cfg_payload = json.loads(body)["payload"]
        assert cfg_payload["autoSpotlight"] is True and cfg_payload["deckPrior"] == ["C-001"]
        assert cfg_payload["layout"] == "2p_lr" and cfg_payload["tableRoi"] == [0.0, 0.0, 0.8, 1.0]

        # Omitting tableRoi leaves it unchanged; explicit null clears it.
        st, _hdrs, body = _http_request(
            base_url,
            "/v1/operator/config",
            method="POST",
            body=json.dumps({"autoSpotlight": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st == 200 and json.loads(body)["payload"]["tableRoi"] == [0.0, 0.0, 0.8, 1.0]

        st, _hdrs, body = _http_request(
            base_url,
            "/v1/operator/config",
            method="POST",
            body=json.dumps({"tableRoi": None}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st == 200 and json.loads(body)["payload"]["tableRoi"] is None

        st, _hdrs, body = _http_request(
            base_url,
            "/v1/operator/config",
            method="POST",
            body=json.dumps({"layout": "bad_layout"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st == 400

        st, _hdrs, body = _http_request(base_url, "/v1/operator/clear", method="POST", body=b"{}")
        assert st == 200 and json.loads(body)["payload"]["spotlight"] is None

        sse_file.close()
        sse_sock.close()
        # Trigger write or short wait so server unsubscribes on disconnect.
        deadline = time.monotonic() + 2.0
        while state.subscriber_count > 0 and time.monotonic() < deadline:
            state.clear_spotlight()
            time.sleep(0.05)
        assert state.subscriber_count == 0

        # 4. Cross-origin POST rejected with 403
        st, _hdrs, body = _http_request(
            base_url,
            "/v1/operator/clear",
            method="POST",
            body=b"{}",
            headers={"Origin": "https://evil.example.org"},
        )
        assert st == 403 and json.loads(body)["error"]["code"] == "CROSS_ORIGIN_FORBIDDEN"

        # 5. Built-in /overlay, /desk, and static assets CSP checks
        for route, expected_ancestors, expected_img_src in (
            ("/overlay", "'self'", "img-src 'self' data: https://cards.example.com"),
            ("/desk", "'none'", "img-src 'self' data: blob: https://cards.example.com"),
        ):
            st, hdrs, html_bytes = _http_request(base_url, route)
            assert st == 200 and "text/html" in hdrs["content-type"]
            csp = hdrs["content-security-policy"]
            assert "script-src 'self'" in csp and "style-src 'self'" in csp
            assert "'unsafe-inline'" not in csp
            assert expected_img_src in csp
            if route == "/overlay":
                assert "blob:" not in csp
                assert "media-src" not in csp
            else:
                assert "media-src 'self' blob: mediastream:" in csp
            assert f"frame-ancestors {expected_ancestors}" in csp
            assert html_bytes

        for asset_name in ("overlay.css", "overlay.js", "desk.css", "desk.js"):
            st, _hdrs, data = _http_request(base_url, f"/assets/{asset_name}")
            assert st == 200 and len(data) > 50

        st, _hdrs, _ = _http_request(base_url, "/assets/missing.js")
        assert st == 404

        # 6. HTTP/1.1 framing rejection
        code, doc = _raw_http(
            host,
            port,
            b"POST /v1/frame HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
        )
        assert code == 501 and doc["error"]["code"] == "TRANSFER_ENCODING_NOT_SUPPORTED"

        code, doc = _raw_http(
            host,
            port,
            b"POST /v1/frame HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n{}",
        )
        assert code == 400 and doc["error"]["code"] == "INVALID_FRAMING"

        code, doc = _raw_http(
            host,
            port,
            b"POST /v1/frame HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}",
        )
        assert code == 400 and doc["error"]["code"] == "INVALID_CONTENT_LENGTH"

        for bad_cl in (b"2, 2", b"1_0", b"+2"):
            code, doc = _raw_http(
                host,
                port,
                b"POST /v1/frame HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + bad_cl + b"\r\n\r\n{}",
            )
            assert code == 400 and doc["error"]["code"] == "INVALID_CONTENT_LENGTH"

        # 7. Body size cap, invalid image, unsupported media type, wrong methods
        code, doc = _raw_http(
            host,
            port,
            b"POST /v1/frame HTTP/1.1\r\nHost: localhost\r\nContent-Type: image/png\r\nContent-Length: 1000001\r\n\r\n",
        )
        assert code == 413 and doc["error"]["code"] == "PAYLOAD_TOO_LARGE"

        bmp_buf = io.BytesIO()
        Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(bmp_buf, format="BMP")
        st, _hdrs, body = _http_request(
            base_url,
            "/v1/frame",
            method="POST",
            body=bmp_buf.getvalue(),
            headers={"Content-Type": "image/png"},
        )
        assert st == 400 and json.loads(body)["error"]["code"] == "INVALID_IMAGE"

        st, _hdrs, body = _http_request(
            base_url,
            "/v1/frame",
            method="POST",
            body=b"hello",
            headers={"Content-Type": "text/plain"},
        )
        assert st == 415 and json.loads(body)["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"

        for bad_method_path in ("/v1/health", "/events", "/overlay", "/desk"):
            st, _hdrs, _ = _http_request(base_url, bad_method_path, method="POST", body=b"{}")
            assert st == 405
    finally:
        server.shutdown()
        server.server_close()


def test_ui_palette_security_and_copy_invariants() -> None:
    overlay_html = render_overlay_html("Demo <TCG>")
    desk_html = render_desk_html("Demo <TCG>")
    assert "Demo &lt;TCG&gt;" in overlay_html
    assert "Demo &lt;TCG&gt;" in desk_html

    for js_src in (OVERLAY_JS, DESK_JS):
        assert "innerHTML" not in js_src
        assert "outerHTML" not in js_src
        assert "document.write" not in js_src

    all_ui_text = "\n".join([overlay_html, desk_html, OVERLAY_CSS, DESK_CSS, OVERLAY_JS, DESK_JS])
    assert "\u2014" not in all_ui_text
    for forbidden in ("green", "emerald", "lime", "teal", "#22c55e", "#10b981", "#4ade80", "#0f0", "#00ff00"):
        assert re.search(forbidden, all_ui_text, flags=re.IGNORECASE) is None, forbidden

    doc_path = Path(__file__).resolve().parents[1] / "docs" / "bridge.md"
    assert "\u2014" not in doc_path.read_text(encoding="utf-8")


def test_bridge_cli_validation(capsys) -> None:
    assert cli.main(["bridge", "--release", "missing", "--port", "99999"]) == 1
    assert "--port" in capsys.readouterr().err

    assert cli.main(["bridge", "--release", "missing", "--fps", "nan"]) == 1
    assert "--fps" in capsys.readouterr().err

    assert cli.main(["bridge", "--release", "missing", "--allowlist-boost", "0.9"]) == 1
    assert "--allowlist-boost" in capsys.readouterr().err

    assert cli.main(["bridge", "--release", "missing", "--loop"]) == 1
    assert "--loop" in capsys.readouterr().err

    assert cli.main(["bridge", "--release", "missing", "--camera", "-1"]) == 1
    assert "--camera" in capsys.readouterr().err


def _raw_http_bytes(host: str, port: int, payload: bytes, *, timeout: float = 5.0) -> tuple[int, bytes]:
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(payload)
        chunks: list[bytes] = []
        while True:
            piece = sock.recv(4096)
            if not piece:
                break
            chunks.append(piece)
    raw = b"".join(chunks)
    head, _, body = raw.partition(b"\r\n\r\n")
    status_line = head.split(b"\r\n", 1)[0].decode("ascii")
    return int(status_line.split(" ", 2)[1]), body


def test_dns_rebinding_host_and_origin_enforcement() -> None:
    pipe = _ScriptedPipeline()
    state = BridgeState(_make_slot(pipe), config=BridgeConfig(fps=2.0))
    server, _app = create_bridge_server(state, host="127.0.0.1", port=0, quiet=True)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Allowed loopback hosts with matching port succeed.
        for ok_host in (f"127.0.0.1:{port}", f"localhost:{port}"):
            code, _ = _raw_http_bytes(
                host,
                port,
                f"GET /v1/health HTTP/1.1\r\nHost: {ok_host}\r\n\r\n".encode("ascii"),
            )
            assert code == 200, ok_host

        # Foreign Host (DNS rebinding) rejected on GET, /desk, /events, and POST.
        for bad_req in (
            f"GET /v1/health HTTP/1.1\r\nHost: evil-rebind.example:{port}\r\n\r\n",
            f"GET /desk HTTP/1.1\r\nHost: evil-rebind.example:{port}\r\n\r\n",
            f"GET /events HTTP/1.1\r\nHost: evil-rebind.example:{port}\r\n\r\n",
            f"GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1:9999\r\n\r\n",
            f"POST /v1/operator/clear HTTP/1.1\r\nHost: evil-rebind.example:{port}\r\nContent-Length: 2\r\n\r\n{{}}",
        ):
            code, _ = _raw_http_bytes(host, port, bad_req.encode("ascii"))
            assert code == 403, (bad_req, code)

        # Duplicate Host or Origin headers are rejected.
        code, _ = _raw_http_bytes(
            host,
            port,
            f"GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode("ascii"),
        )
        assert code in (400, 403)
        code, _ = _raw_http_bytes(
            host,
            port,
            (
                f"POST /v1/operator/clear HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                f"Origin: http://127.0.0.1:{port}\r\nOrigin: https://evil.example\r\n"
                "Content-Length: 2\r\n\r\n{}"
            ).encode("ascii"),
        )
        assert code in (400, 403)

        # Origin scheme mismatch (https vs plaintext http) rejected; exact http match allowed.
        code, _ = _raw_http_bytes(
            host,
            port,
            (
                f"POST /v1/operator/clear HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                f"Origin: https://127.0.0.1:{port}\r\nContent-Length: 2\r\n\r\n{{}}"
            ).encode("ascii"),
        )
        assert code == 403
        code, _ = _raw_http_bytes(
            host,
            port,
            (
                f"POST /v1/operator/clear HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                f"Origin: http://127.0.0.1:{port}\r\nContent-Length: 2\r\n\r\n{{}}"
            ).encode("ascii"),
        )
        assert code == 200
    finally:
        server.shutdown()
        server.server_close()


def test_art_origin_rejects_tokens_in_authority_and_proto_names() -> None:
    assert art_origin({"mode": "template", "urlTemplate": "https://{ext.host}/card/{cardId}.jpg"}) is None
    assert art_origin({"mode": "template", "urlTemplate": "https://{cardId}.example.com/a.jpg"}) is None
    assert art_origin({"mode": "template", "urlTemplate": "https://cards.example.com?id={cardId}"}) is None

    by_id = {"mode": "template", "urlTemplate": "https://cards.example.com/id/{cardId}.jpg"}
    for reserved in ("__proto__", "constructor", "prototype"):
        assert _resolve_art_url(by_id, reserved, None) is None


def test_bridge_angle_and_tapped_for_quad_and_aabb_fallback() -> None:
    from cardvision.bridge.state import _fold_angle_deg

    # quad=None preserves AABB quarter-turn fallback in (-180, 180].
    assert [_fold_angle_deg(None, k) for k in range(4)] == [0.0, 90.0, 180.0, -90.0]

    pipe = _ScriptedPipeline()
    state = BridgeState(_make_slot(pipe), config=BridgeConfig(fps=2.0, empty_remove_sec=1.5))
    rgb = _sharp_frame()

    # Tapped portrait (+90 deg with look=0, -90 deg with look=2), upside-down portrait (180 deg),
    # and horizontal landscape (0 deg with look=3).
    pipe.next_cards = (
        _make_card(0, "C-001", "Amber Kite", box=(40.0, 40.0, 200.0, 140.0), look=0),
        _make_card(1, "C-002", "Cobalt Ridge", box=(340.0, 40.0, 200.0, 140.0), look=3),
    )
    snap = state.process_frame(rgb, t_sec=0.0)
    by_id = {c["cardId"]: c for c in snap.payload["cards"]}
    assert by_id["C-001"]["angleDeg"] == 90.0 and by_id["C-001"]["tapped"] is True
    assert by_id["C-002"]["angleDeg"] == 0.0 and by_id["C-002"]["tapped"] is False

    # Single-frame look=2 polarity flip is held at +90 deg until a second agreeing frame confirms -90 deg.
    pipe.next_cards = (
        _make_card(0, "C-001", "Amber Kite", box=(40.0, 40.0, 200.0, 140.0), look=2),
        _make_card(1, "C-003", "Noisy Spark", box=(340.0, 180.0, 140.0, 200.0), look=2),
    )
    snap = state.process_frame(rgb, t_sec=0.5)
    by_id = {c["cardId"]: c for c in snap.payload["cards"]}
    assert by_id["C-001"]["angleDeg"] == 90.0 and by_id["C-001"]["tapped"] is True
    assert by_id["C-003"]["angleDeg"] == 180.0 and by_id["C-003"]["tapped"] is False

    snap = state.process_frame(rgb, t_sec=1.0)
    by_id = {c["cardId"]: c for c in snap.payload["cards"]}
    assert by_id["C-001"]["angleDeg"] == -90.0 and by_id["C-001"]["tapped"] is True
    assert by_id["C-003"]["angleDeg"] == 180.0 and by_id["C-003"]["tapped"] is False


def test_bridge_lr_layout_pose_freeze_roi_identity_swap_and_spatial_flag() -> None:
    pipe = _ScriptedPipeline()
    state = BridgeState(
        _make_slot(pipe),
        config=BridgeConfig(fps=2.0, empty_remove_sec=1.5, layout="2p_lr", table_roi=(0.0, 0.0, 0.80, 1.0)),
    )
    rgb = _sharp_frame()  # 640 x 360

    # Left seat (+90 upright -> tapped=False), right seat (-90 upright -> tapped=False),
    # and a HUD card outside table_roi (x_center > 0.80 * 640 = 512).
    pipe.next_cards = (
        _make_card(0, "C-001", "Amber Kite", box=(60.0, 100.0, 140.0, 100.0), look=0),    # +90 deg
        _make_card(1, "C-002", "Cobalt Ridge", box=(330.0, 100.0, 140.0, 100.0), look=2),  # -90 deg
        _make_card(2, "C-003", "Noisy Spark", box=(520.0, 100.0, 100.0, 140.0), look=0),   # outside ROI
    )
    snap = state.process_frame(rgb, t_sec=0.0)
    by_id = {c["cardId"]: c for c in snap.payload["cards"]}
    assert set(by_id) == {"C-001", "C-002"}
    assert by_id["C-001"]["angleDeg"] == 90.0 and by_id["C-001"]["tapped"] is False
    assert by_id["C-002"]["angleDeg"] == -90.0 and by_id["C-002"]["tapped"] is False
    c1_track_id = by_id["C-001"]["trackId"]
    assert snap.payload["layout"] == "2p_lr"
    assert snap.payload["tableRoi"] == [0.0, 0.0, 0.8, 1.0]

    # Identity mismatch (accepted=False, different top1) freezes angleDeg and tapped.
    pipe.next_cards = (
        _make_card(0, "C-003", "Noisy Spark", box=(60.0, 100.0, 140.0, 100.0), look=1, sim=0.45, margin=0.01, accepted=False),
        _make_card(1, "C-002", "Cobalt Ridge", box=(330.0, 100.0, 140.0, 100.0), look=2),
    )
    snap = state.process_frame(rgb, t_sec=0.5)
    by_id = {c["cardId"]: c for c in snap.payload["cards"]}
    assert by_id["C-001"]["angleDeg"] == 90.0 and by_id["C-001"]["tapped"] is False

    # Sustained challenger swap on the same track (raw_accepted=False avoids Z-stack split)
    # resets firstSeenSec from 0.0 to the swap timestamp 2.0.
    for t in (1.0, 1.5, 2.0):
        pipe.next_cards = (
            _make_card(0, "C-003", "Noisy Spark", box=(60.0, 100.0, 140.0, 100.0), look=1, sim=0.70, margin=0.12, accepted=False),
            _make_card(1, "C-002", "Cobalt Ridge", box=(330.0, 100.0, 140.0, 100.0), look=2),
        )
        snap = state.process_frame(rgb, t_sec=t)
    by_id = {c["cardId"]: c for c in snap.payload["cards"]}
    assert by_id["C-003"]["trackId"] == c1_track_id
    assert by_id["C-003"]["firstSeenSec"] == 2.0

    # _build_observation populates used_spatial_escalation when rec.geometric is present.
    card_geo = _make_card(0, "C-001", "Amber Kite")
    object.__setattr__(card_geo.recognition, "geometric", object())
    obs_geo = state._build_observation(card_geo)
    assert obs_geo.used_spatial_escalation is True
    obs_plain = state._build_observation(_make_card(0, "C-001", "Amber Kite"))
    assert obs_plain.used_spatial_escalation is False


def test_bridge_pose_commits_only_with_angle_consensus() -> None:
    pipe = _ScriptedPipeline()
    state = BridgeState(_make_slot(pipe), config=BridgeConfig(fps=2.0, layout="2p_lr"))
    rgb = _sharp_frame()  # 640 x 360

    def quad_at(cx: float, cy: float, deg: float) -> tuple[tuple[float, float], ...]:
        import math

        rad = math.radians(deg)
        ca, sa = math.cos(rad), math.sin(rad)
        hw, hh = 32.0, 44.0
        return tuple((cx + x * ca - y * sa, cy + x * sa + y * ca) for x, y in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)))

    def card_deg(deg: float) -> DetectedCard:
        q = quad_at(160.0, 180.0, deg)
        xs = [p[0] for p in q]
        ys = [p[1] for p in q]
        return _make_card(0, "C-001", "Amber Kite", box=(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)), quad=q, look=0)

    # Settle upright (+90 deg -> parallel, tapped=False) in left seat.
    pipe.next_cards = (card_deg(90.0),)
    snap = state.process_frame(rgb, t_sec=0.0)
    c = snap.payload["cards"][0]
    assert c["angleDeg"] == 90.0 and c["tapped"] is False

    # Walk into the sideways zone without exceeding the 18 deg axis_rot threshold,
    # keeping consecutive angle deltas > 10 deg so pending_angles stays length 1.
    for idx, deg in enumerate((106.0, 122.0, 138.0, 152.0, 164.0), start=1):
        pipe.next_cards = (card_deg(deg),)
        snap = state.process_frame(rgb, t_sec=idx * 0.5)
    c = snap.payload["cards"][0]
    assert c["angleDeg"] == 90.0 and c["tapped"] is False


def test_bridge_update_config_prunes_roi_and_recomputes_tapped() -> None:
    pipe = _ScriptedPipeline()
    state = BridgeState(_make_slot(pipe), config=BridgeConfig(fps=2.0, layout="2p_tb"))
    rgb = _sharp_frame()  # 640 x 360
    sub_q = state.subscribe()

    # Left seat card upright for 2p_lr (+90 deg): tapped=True under 2p_tb, tapped=False under 2p_lr.
    # Right edge card at x_center = 570/640 = 0.89: outside table_roi=(0, 0, 0.80, 1.0).
    pipe.next_cards = (
        _make_card(0, "C-001", "Amber Kite", box=(60.0, 100.0, 140.0, 100.0), look=0),
        _make_card(1, "C-002", "Cobalt Ridge", box=(520.0, 100.0, 100.0, 140.0), look=0),
    )
    snap0 = state.process_frame(rgb, t_sec=0.0)
    by_id0 = {c["cardId"]: c for c in snap0.payload["cards"]}
    assert set(by_id0) == {"C-001", "C-002"}
    assert by_id0["C-001"]["tapped"] is True

    snap1 = state.update_config(layout="2p_lr", table_roi=(0.0, 0.0, 0.80, 1.0))
    by_id1 = {c["cardId"]: c for c in snap1.payload["cards"]}
    assert set(by_id1) == {"C-001"}
    assert by_id1["C-001"]["tapped"] is False

    emitted = []
    while not sub_q.empty():
        ev = sub_q.get_nowait()
        if ev is not None:
            emitted.append(ev)
    assert any(ev.kind == "card.left" and ev.payload["cardId"] == "C-002" for ev in emitted)


def test_bridge_update_config_rejects_invalid_layout_and_roi() -> None:
    pipe = _ScriptedPipeline()
    state = BridgeState(_make_slot(pipe))
    for kwargs in (
        {"layout": "4p_quadrants"},
        {"layout": "diagonal"},
        {"table_roi": (0.5, 0.5, 0.0, 0.2)},
        {"table_roi": (float("nan"), 0.0, 0.5, 0.5)},
    ):
        with pytest.raises(ValueError):
            state.update_config(**kwargs)


def test_concurrent_sse_seq_strictly_monotonic() -> None:
    pipe = _ScriptedPipeline()
    state = BridgeState(_make_slot(pipe), config=BridgeConfig(subscriber_queue_size=64))
    sub_q = state.subscribe()

    # Deterministic hook: pause the first caller right after it releases state._lock
    # so a second caller runs to completion before an out-of-lock publish executes.
    real_lock = state._lock
    t1_id = threading.get_ident()
    first_paused = threading.Event()
    t2_done = threading.Event()
    triggered = False

    class _SpyLock:
        def __enter__(self) -> None:
            real_lock.acquire()

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            nonlocal triggered
            real_lock.release()
            if not triggered and threading.get_ident() == t1_id:
                triggered = True
                first_paused.set()
                t2_done.wait(timeout=0.3)

    state._lock = _SpyLock()  # type: ignore[assignment]

    def _caller2() -> None:
        assert first_paused.wait(timeout=0.5)
        state.clear_spotlight()
        t2_done.set()

    t2 = threading.Thread(target=_caller2)
    t2.start()
    state.spotlight("C-001", name="Amber Kite")
    t2.join(timeout=1.0)

    seqs: list[int] = []
    while not sub_q.empty():
        ev = sub_q.get_nowait()
        if ev is not None:
            seqs.append(ev.seq)
    assert len(seqs) == 4
    assert seqs == sorted(seqs), f"out-of-order SSE seqs: {seqs}"
    state.unsubscribe(sub_q)

    assert "lastSeq" in OVERLAY_JS
    assert "lastSeq" in DESK_JS


def test_sse_handler_exits_promptly_on_shutdown() -> None:
    pipe = _ScriptedPipeline()
    state = BridgeState(_make_slot(pipe), config=BridgeConfig(fps=2.0))
    server, _app = create_bridge_server(state, host="127.0.0.1", port=0, quiet=True)
    host, port = server.server_address[:2]
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    sse_sock = socket.create_connection((host, port), timeout=3)
    sse_sock.settimeout(1.5)
    # Explicit HTTP/1.1 connection without Connection: close (matches EventSource keep-alive).
    sse_sock.sendall(
        f"GET /events HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: keep-alive\r\n\r\n".encode("ascii")
    )
    sf = sse_sock.makefile("rb")
    try:
        assert b"200" in sf.readline()
        while sf.readline().strip():
            pass
        ev_name, _, _ = _read_sse_event(sf)
        assert ev_name == "table.snapshot"
        assert state.subscriber_count == 1

        server.shutdown()
        # After shutdown, server must close the SSE socket promptly so the handler thread exits.
        eof = sf.read(1)
        assert eof == b"", f"expected EOF after shutdown, got {eof!r}"
        assert state.subscriber_count == 0
    finally:
        sf.close()
        sse_sock.close()
        server.server_close()


def test_update_config_rejects_string_and_non_list_types_and_huge_tsec() -> None:
    pipe = _ScriptedPipeline()
    state = BridgeState(_make_slot(pipe), config=BridgeConfig(fps=2.0))
    server, _app = create_bridge_server(state, host="127.0.0.1", port=0, quiet=True)
    host, port = server.server_address[:2]
    base_url = f"http://{host}:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(ValueError):
            parse_decklist_lines("Amber Kite")
        with pytest.raises(ValueError):
            parse_decklist_lines(b"Amber Kite")  # type: ignore[arg-type]

        for bad_payload in (
            {"deckPrior": "Amber Kite"},
            {"deckPrior": 123},
            {"excludeRects": "0,0,0.5,0.5"},
            {"excludeRects": 123},
        ):
            st, _hdrs, body = _http_request(
                base_url,
                "/v1/operator/config",
                method="POST",
                body=json.dumps(bad_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            assert st == 400 and json.loads(body)["error"]["code"] == "INVALID_REQUEST", (bad_payload, st, body)

        png = _png_bytes(_sharp_frame())
        st, _hdrs, body = _http_request(
            base_url,
            "/v1/frame?tSec=1e308",
            method="POST",
            body=png,
            headers={"Content-Type": "image/png"},
        )
        assert st == 400 and json.loads(body)["error"]["code"] == "INVALID_REQUEST"
    finally:
        server.shutdown()
        server.server_close()


def test_enforce_loopback_host_on_wildcard_bind() -> None:
    pipe = _ScriptedPipeline()
    state = BridgeState(_make_slot(pipe), config=BridgeConfig(fps=2.0))
    server, _app = create_bridge_server(
        state,
        host="0.0.0.0",
        port=0,
        quiet=True,
        enforce_loopback_host=True,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        st_get_evil, body_get_evil = _raw_http(
            "127.0.0.1",
            port,
            f"GET /v1/state HTTP/1.1\r\nHost: evil.example:{port}\r\nConnection: close\r\n\r\n".encode("ascii"),
        )
        assert st_get_evil == 403 and body_get_evil["error"]["code"] == "FORBIDDEN_HOST"

        payload = b'{"cardId":"C-001"}'
        st_post_evil, body_post_evil = _raw_http(
            "127.0.0.1",
            port,
            (
                f"POST /v1/operator/spotlight HTTP/1.1\r\n"
                f"Host: evil.example:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(payload)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii")
            + payload,
        )
        assert st_post_evil == 403 and body_post_evil["error"]["code"] == "FORBIDDEN_HOST"

        st_get_ok, body_get_ok = _raw_http(
            "127.0.0.1",
            port,
            f"GET /v1/state HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n".encode("ascii"),
        )
        assert st_get_ok == 200 and body_get_ok["kind"] == "table.snapshot"

        st_post_ok, body_post_ok = _raw_http(
            "127.0.0.1",
            port,
            (
                f"POST /v1/operator/spotlight HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(payload)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii")
            + payload,
        )
        assert st_post_ok == 200 and body_post_ok["payload"]["spotlight"]["cardId"] == "C-001"
    finally:
        server.shutdown()
        server.server_close()

    parser = cli.build_parser()
    parsed = parser.parse_args(
        ["bridge", "--pack", "/data/pack", "--weights", "/data/weights", "--host", "0.0.0.0", "--enforce-loopback-host"]
    )
    assert parsed.enforce_loopback_host is True


def test_bridge_cli_layout_roi_and_exclude_flags(capsys) -> None:
    parser = cli.build_parser()
    parsed = parser.parse_args(
        [
            "bridge",
            "--release",
            "/data/rel",
            "--layout",
            "2p_lr",
            "--table-roi",
            "0.14,0.02,0.72,0.96",
            "--exclude-rect",
            "0.78,0.0,0.22,0.28",
        ]
    )
    assert parsed.layout == "2p_lr"
    assert parsed.table_roi == "0.14,0.02,0.72,0.96"
    assert parsed.exclude_rect == ["0.78,0.0,0.22,0.28"]

    assert cli.main(["bridge", "--release", "missing", "--table-roi", "0.5,0.2,0.6,0.5"]) == 1
    assert "--table-roi" in capsys.readouterr().err
    assert cli.main(["bridge", "--release", "missing", "--exclude-rect", "0.0,0.0,1.2,0.5"]) == 1
    assert "--exclude-rect" in capsys.readouterr().err


def test_v2_state_sse_replay_eviction_and_reset() -> None:
    pipe = _ScriptedPipeline()
    pipe.next_cards = (_make_card(0, "C-001", "Amber Kite", box=(80.0, 50.0, 140.0, 200.0)),)
    state = BridgeState(_make_slot(pipe), art_cfg=_template_art_cfg(), config=BridgeConfig(fps=2.0, layout="2p_lr"))
    server, _app = create_bridge_server(state, host="127.0.0.1", port=0, quiet=True)
    host, port = server.server_address[:2]
    base_url = f"http://{host}:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def _open_v2_sse(last_event_id: str | None = None) -> tuple[socket.socket, Any]:
        sock = socket.create_connection((host, port), timeout=5)
        sock.settimeout(2.0)
        extra = f"Last-Event-ID: {last_event_id}\r\n" if last_event_id is not None else ""
        sock.sendall(f"GET /v2/events HTTP/1.1\r\nHost: {host}:{port}\r\n{extra}\r\n".encode("ascii"))
        sf = sock.makefile("rb")
        assert b"200" in sf.readline()
        while sf.readline().strip():
            pass
        return sock, sf

    try:
        # GET /v2/state does not burn a published seq.
        st1, _h1, b1 = _http_request(base_url, "/v2/state")
        st2, _h2, b2 = _http_request(base_url, "/v2/state")
        assert st1 == 200 and st2 == 200
        s1 = json.loads(b1)
        s2 = json.loads(b2)
        assert s1["schemaVersion"] == 2 and s1["kind"] == "table.snapshot"
        assert s1["seq"] == 0 and s2["seq"] == 0
        for key in (
            "cards",
            "layout",
            "tableRoi",
            "excludeRects",
            "layoutSuggestion",
            "suspectOverlays",
            "suppressedCardIds",
            "suppressedInstanceIds",
            "tMs",
            "tSec",
        ):
            assert key in s1["payload"], key

        # Fresh /v2/events stream sends initial table.snapshot (seq=0) then live events.
        sock, sf = _open_v2_sse()
        ev_name, ev_seq, ev_doc = _read_sse_event(sf)
        assert ev_name == "table.snapshot" and ev_seq == 0 and ev_doc["schemaVersion"] == 2

        png = _png_bytes(_sharp_frame())
        st, _h, _b = _http_request(
            base_url, "/v1/frame?tSec=0.5", method="POST", body=png, headers={"Content-Type": "image/png"}
        )
        assert st == 200

        seen: list[tuple[str, int, dict[str, Any]]] = []
        for _ in range(2):
            seen.append(_read_sse_event(sf))
        assert [k for k, _, _ in seen] == ["table.layout", "card.entered"]
        assert seen[0][1] == 1 and seen[1][1] == 2
        assert seen[1][2]["tMs"] == 500 and seen[1][2]["tSec"] == 0.5
        sf.close()
        sock.close()

        # Reconnect with Last-Event-ID=1 replays event 2 exactly without a duplicate table.snapshot.
        state.update_config(table_roi=(0.0, 0.0, 0.9, 1.0))
        sock_r, sf_r = _open_v2_sse(last_event_id="1")
        replayed = [_read_sse_event(sf_r), _read_sse_event(sf_r), _read_sse_event(sf_r)]
        assert replayed[0][0] == "card.entered" and replayed[0][1] == 2
        assert replayed[1][0] == "table.layout" and replayed[1][1] == 3
        assert replayed[2][0] == "table.snapshot" and replayed[2][1] == 4
        sf_r.close()
        sock_r.close()

        # Invalid Last-Event-ID falls back to fresh table.snapshot.
        sock_bad, sf_bad = _open_v2_sse(last_event_id="not-a-number")
        b_name, b_seq, _ = _read_sse_event(sf_bad)
        assert b_name == "table.snapshot" and b_seq == 4
        sf_bad.close()
        sock_bad.close()

        # Discontinuity (backward tSec jump) emits table.reset with NO fake mass card.left.
        before_reset_seq = json.loads(_http_request(base_url, "/v2/state")[2])["seq"]
        pipe.next_cards = (_make_card(0, "C-002", "Cobalt Ridge", box=(360.0, 50.0, 140.0, 200.0)),)
        st, _h, _b = _http_request(
            base_url, "/v1/frame?tSec=0.1", method="POST", body=png, headers={"Content-Type": "image/png"}
        )
        assert st == 200
        sock_d, sf_d = _open_v2_sse(last_event_id=str(before_reset_seq))
        d_ev1 = _read_sse_event(sf_d)
        d_ev2 = _read_sse_event(sf_d)
        assert d_ev1[0] == "table.reset" and d_ev1[2]["payload"]["newEpoch"] >= 2
        assert d_ev2[0] == "card.entered" and d_ev2[2]["payload"]["cardId"] == "C-002"
        sf_d.close()
        sock_d.close()

        # Explicit reset_tracking emits table.reset without card.left and clears suppressed instances.
        before_explicit = json.loads(_http_request(base_url, "/v2/state")[2])["seq"]
        state.reset_tracking(reason="loop")
        sock_x, sf_x = _open_v2_sse(last_event_id=str(before_explicit))
        x_ev1 = _read_sse_event(sf_x)
        x_ev2 = _read_sse_event(sf_x)
        assert x_ev1[0] == "table.reset" and x_ev1[2]["payload"]["reason"] == "loop"
        assert x_ev2[0] == "table.snapshot" and x_ev2[2]["payload"]["cards"] == []
        sf_x.close()
        sock_x.close()

        # Overflow ring buffer (> 512 events) so Last-Event-ID=1 triggers evicted snapshot fallback.
        for i in range(520):
            state.set_suppressed("C-001", bool(i % 2))
        newest_seq = json.loads(_http_request(base_url, "/v2/state")[2])["seq"]
        oldest_seq = newest_seq - 511

        # Exact oldest_seq - 1 replays all 512 buffered events with no snapshot;
        # oldest_seq - 2 is evicted and falls back to fresh table.snapshot.
        sock_edge_ok, sf_edge_ok = _open_v2_sse(last_event_id=str(oldest_seq - 1))
        _, first_ok_seq, _ = _read_sse_event(sf_edge_ok)
        assert first_ok_seq == oldest_seq
        sf_edge_ok.close()
        sock_edge_ok.close()

        sock_ev, sf_ev = _open_v2_sse(last_event_id=str(oldest_seq - 2))
        ev_fb_name, ev_fb_seq, _ = _read_sse_event(sf_ev)
        assert ev_fb_name == "table.snapshot" and ev_fb_seq == newest_seq
        sf_ev.close()
        sock_ev.close()

        # Edge cases: 0 (evicted), -1 (invalid), and 99999 (future seq) all send fresh table.snapshot.
        for edge_id in ("0", "-1", "99999"):
            sock_e, sf_e = _open_v2_sse(last_event_id=edge_id)
            e_name, e_seq, _ = _read_sse_event(sf_e)
            assert e_name == "table.snapshot" and e_seq == newest_seq, (edge_id, e_name, e_seq)
            sf_e.close()
            sock_e.close()

        # Method and Host guards on /v2/events and /v2/state.
        assert _http_request(base_url, "/v2/events", method="POST", body=b"{}")[0] == 405
        assert _http_request(base_url, "/v2/state", method="POST", body=b"{}")[0] == 405
        bad_code, _ = _raw_http_bytes(
            host, port, f"GET /v2/events HTTP/1.1\r\nHost: evil.example:{port}\r\n\r\n".encode("ascii")
        )
        assert bad_code == 403
    finally:
        server.shutdown()
        server.server_close()

    assert state.subscriber_count == 0


def test_instance_and_track_suppression_preserves_second_copy_and_spotlight() -> None:
    pipe = _ScriptedPipeline()
    state = BridgeState(
        _make_slot(pipe),
        config=BridgeConfig(fps=2.0, auto_spotlight=True, auto_spotlight_ttl_sec=6.0, auto_spotlight_cooldown_sec=0.0),
    )
    server, _app = create_bridge_server(state, host="127.0.0.1", port=0, quiet=True)
    host, port = server.server_address[:2]
    base_url = f"http://{host}:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        rgb = _sharp_frame()
        # Two copies of C-001: HUD-like copy on the far right, tabletop copy on the left.
        pipe.next_cards = (
            _make_card(0, "C-001", "Amber Kite", box=(530.0, 200.0, 100.0, 140.0), sim=0.95),
            _make_card(1, "C-001", "Amber Kite", box=(100.0, 100.0, 70.0, 100.0), sim=0.90),
        )
        snap = state.process_frame(rgb, t_sec=0.0)
        assert len(snap.payload["cards"]) == 2
        hud_card = max(snap.payload["cards"], key=lambda c: c["center"][0])
        table_card = min(snap.payload["cards"], key=lambda c: c["center"][0])
        assert hud_card["instanceId"] != table_card["instanceId"]

        # Suppress ONLY the HUD copy by instanceId.
        st, _h, body = _http_request(
            base_url,
            "/v1/operator/suppress",
            method="POST",
            body=json.dumps({"instanceId": hud_card["instanceId"], "suppressed": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st == 200
        v1_snap = json.loads(body)["payload"]
        assert v1_snap["suppressed"] == []
        assert v1_snap["suppressedInstances"] == [hud_card["instanceId"]]
        v1_by_inst = {c["instanceId"]: c for c in v1_snap["cards"]}
        assert v1_by_inst[hud_card["instanceId"]]["suppressed"] is True
        assert v1_by_inst[table_card["instanceId"]]["suppressed"] is False

        v2_snap = json.loads(_http_request(base_url, "/v2/state")[2])["payload"]
        assert v2_snap["suppressedCardIds"] == []
        assert v2_snap["suppressedInstanceIds"] == [hud_card["instanceId"]]
        v2_by_inst = {c["instanceId"]: c for c in v2_snap["cards"]}
        assert v2_by_inst[hud_card["instanceId"]]["suppressed"] is True
        assert v2_by_inst[table_card["instanceId"]]["suppressed"] is False

        # Clear spotlight, introduce a third copy of C-001 -> auto-spotlight still fires because
        # suppression is scoped to hud_card's instanceId only.
        state.clear_spotlight()
        pipe.next_cards = (
            _make_card(0, "C-001", "Amber Kite", box=(530.0, 200.0, 100.0, 140.0), sim=0.95),
            _make_card(1, "C-001", "Amber Kite", box=(100.0, 100.0, 70.0, 100.0), sim=0.90),
            _make_card(2, "C-001", "Amber Kite", box=(280.0, 120.0, 70.0, 100.0), sim=0.88),
        )
        snap2 = state.process_frame(rgb, t_sec=0.5)
        assert snap2.payload["spotlight"] is not None
        assert snap2.payload["spotlight"]["cardId"] == "C-001"
        assert snap2.payload["spotlight"]["source"] == "auto"

        # Restore by lowercase trackId and suppress by integer trackId (live tracks are uppercase "T<id>").
        hud_tid = str(hud_card["trackId"])
        hud_tnum = int(hud_tid[1:])
        st, _h, body = _http_request(
            base_url,
            "/v1/operator/suppress",
            method="POST",
            body=json.dumps({"trackId": hud_tid.lower(), "suppressed": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st == 200 and json.loads(body)["payload"]["suppressedInstances"] == []
        st_int, _h, body_int = _http_request(
            base_url,
            "/v1/operator/suppress",
            method="POST",
            body=json.dumps({"trackId": hud_tnum, "suppressed": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st_int == 200 and json.loads(body_int)["payload"]["suppressedInstances"] == [hud_card["instanceId"]]
        st_restore, _h, body_restore = _http_request(
            base_url,
            "/v1/operator/suppress",
            method="POST",
            body=json.dumps({"trackId": hud_tid, "suppressed": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st_restore == 200 and json.loads(body_restore)["payload"]["suppressedInstances"] == []
        st_missing, _h, _b = _http_request(
            base_url,
            "/v1/operator/suppress",
            method="POST",
            body=json.dumps({"trackId": "T999", "suppressed": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st_missing == 400
    finally:
        server.shutdown()
        server.server_close()


def test_reset_tracking_waits_for_in_flight_process_frame() -> None:
    pipe = _ScriptedPipeline()
    pipe.next_cards = (_make_card(0, "C-001", "Amber Kite", box=(80.0, 50.0, 140.0, 200.0)),)
    in_analyze = threading.Event()
    release_analyze = threading.Event()
    reset_done = threading.Event()
    orig_analyze = pipe.analyze

    def _blocking_analyze(rgb: np.ndarray, **kwargs: Any) -> FrameResult:
        in_analyze.set()
        assert release_analyze.wait(timeout=2.0)
        return orig_analyze(rgb, **kwargs)

    pipe.analyze = _blocking_analyze  # type: ignore[method-assign]
    state = BridgeState(_make_slot(pipe), config=BridgeConfig(fps=2.0, layout="2p_lr"))
    rgb = _sharp_frame()

    t_frame = threading.Thread(target=lambda: state.process_frame(rgb, t_sec=0.5))
    t_frame.start()
    assert in_analyze.wait(timeout=1.0)

    def _run_reset() -> None:
        state.reset_tracking(reason="loop")
        reset_done.set()

    t_reset = threading.Thread(target=_run_reset)
    t_reset.start()
    # reset_tracking must block on _frame_lock until process_frame finishes.
    assert not reset_done.wait(timeout=0.15), "reset_tracking bypassed _frame_lock during in-flight process_frame"

    release_analyze.set()
    t_frame.join(timeout=2.0)
    t_reset.join(timeout=2.0)
    assert reset_done.is_set()
    assert state.snapshot_event().payload["cards"] == []
    assert state.v2_snapshot_event()["payload"]["cards"] == []


def test_desk_layout_roi_controls_and_strict_csp_markup() -> None:
    desk_html = render_desk_html("Demo TCG")
    overlay_html = render_overlay_html("Demo TCG")
    for html in (desk_html, overlay_html):
        assert re.search(r"<script(?![^>]*\bsrc=)", html, flags=re.IGNORECASE) is None
        assert re.search(r"\bon[a-z]+\s*=", html, flags=re.IGNORECASE) is None
        assert re.search(r"\bstyle\s*=", html, flags=re.IGNORECASE) is None

    for token in (
        'data-layout="2p_lr"',
        'data-layout="2p_lr_upright"',
        'data-layout="2p_tb"',
        'data-layout="solo"',
        'data-layout="unset"',
        'id="draw-roi-btn"',
        'id="clear-roi-btn"',
        'id="layout-suggestion-bar"',
        'id="apply-suggestion-btn"',
    ):
        assert token in desk_html, token
    for js_token in ("Hide instance", "SUSPECT HUD", "tableRoi", "layoutSuggestion", 'activeLayout === "2p_lr" || activeLayout === "2p_lr_upright"'):
        assert js_token in DESK_JS, js_token
    assert "z-index: 5;" in DESK_CSS
    assert "ev.button !== 0" in DESK_JS


def test_update_config_layout_and_exclude_rects_sync_v1_and_v2() -> None:
    pipe = _ScriptedPipeline()
    state = BridgeState(_make_slot(pipe), config=BridgeConfig(fps=2.0, layout="2p_lr"))
    rgb = _sharp_frame()
    pipe.next_cards = (
        _make_card(0, "C-001", "Amber Kite", box=(80.0, 100.0, 140.0, 100.0), look=0),
        _make_card(1, "C-002", "Cobalt Ridge", box=(480.0, 100.0, 100.0, 140.0), look=0),
    )
    state.process_frame(rgb, t_sec=0.0)
    state.process_frame(rgb, t_sec=0.5)
    pre_v2 = state.v2_snapshot_event()["payload"]["cards"]
    assert len(pre_v2) == 2 and all(c["settled"] for c in pre_v2)

    sub_q = state.subscribe()
    v1_snap = state.update_config(layout="2p_tb", exclude_rects=[(0.70, 0.0, 0.30, 1.0)])
    assert [c["cardId"] for c in v1_snap.payload["cards"]] == ["C-001"]

    v2_snap = state.v2_snapshot_event()["payload"]
    assert [c["cardId"] for c in v2_snap["cards"]] == ["C-001"]
    v2_c1 = v2_snap["cards"][0]
    assert v2_c1["pose"] == "unknown"
    assert v2_c1["tapped"] is None
    assert v2_c1["seat"] is None
    assert v2_c1["relativeAngleDeg"] is None
    assert v2_c1["settled"] is False

    emitted = []
    while not sub_q.empty():
        ev = sub_q.get_nowait()
        if ev is not None:
            emitted.append(ev)
    assert any(ev.kind == "card.left" and ev.payload["cardId"] == "C-002" for ev in emitted)
    state.unsubscribe(sub_q)


def test_bridge_2p_lr_upright_layout_flips_pose_axis() -> None:
    pipe = _ScriptedPipeline()
    state = BridgeState(_make_slot(pipe), config=BridgeConfig(fps=2.0, layout="2p_lr"))
    rgb = _sharp_frame()
    pipe.next_cards = (
        _make_card(0, "C-001", "Amber Kite", box=(80.0, 100.0, 140.0, 100.0), look=0),
        _make_card(1, "C-002", "Cobalt Ridge", box=(480.0, 100.0, 100.0, 140.0), look=0),
    )
    state.process_frame(rgb, t_sec=0.0)
    state.process_frame(rgb, t_sec=0.5)
    by_id_lr = {c["cardId"]: c for c in state.v2_snapshot_event()["payload"]["cards"]}
    assert by_id_lr["C-001"]["seat"] == "A" and by_id_lr["C-001"]["pose"] == "parallel"
    assert by_id_lr["C-002"]["seat"] == "B" and by_id_lr["C-002"]["pose"] == "sideways"

    # Switching to 2p_lr_upright immediately flips V1 tapped flags and re-settles V2 with vertical upright axis.
    v1_lru = state.update_config(layout="2p_lr_upright")
    v1_by_id = {c["cardId"]: c for c in v1_lru.payload["cards"]}
    assert v1_by_id["C-001"]["tapped"] is True and v1_by_id["C-002"]["tapped"] is False
    state.process_frame(rgb, t_sec=1.0)
    state.process_frame(rgb, t_sec=1.5)
    by_id_lru = {c["cardId"]: c for c in state.v2_snapshot_event()["payload"]["cards"]}
    assert by_id_lru["C-001"]["seat"] == "A" and by_id_lru["C-001"]["pose"] == "sideways" and by_id_lru["C-001"]["tapped"] is True
    assert by_id_lru["C-002"]["seat"] == "B" and by_id_lru["C-002"]["pose"] == "parallel" and by_id_lru["C-002"]["tapped"] is False
