# SPDX-License-Identifier: Apache-2.0
"""Tests for ``tabletopcv events`` deterministic JSONL CLI."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cardvision import cli
from cardvision.core.catalog import parse_catalog
from cardvision.core.constants import DETECTOR_BACK_CLASS, DETECTOR_FACE_CLASS, DETECTOR_HAND_CLASS
from cardvision.infer import events_cli
from cardvision.infer.frames import Frame, VideoSupportMissing
from cardvision.infer.pipeline import Card as DetectedCard
from cardvision.infer.pipeline import FrameResult
from cardvision.recognize.recognizer import Candidate, Recognition
from cardvision.serve.loader import GameSlot, ServeRegistry


def _sharp_frame(width: int = 640, height: int = 360) -> np.ndarray:
    rng = np.random.default_rng(11)
    arr = rng.integers(30, 200, size=(height, width, 3), dtype=np.uint8)
    yy, xx = np.indices((height, width))
    checker = ((xx // 8) + (yy // 8)) % 2
    arr[40:300, 80:560] = np.where(checker[40:300, 80:560, None] == 0, 25, 205).astype(np.uint8)
    return arr


def _make_card(
    index: int,
    card_id: str,
    name: str,
    *,
    box: tuple[float, float, float, float],
    look: int = 0,
    sim: float = 0.92,
    margin: float = 0.25,
) -> DetectedCard:
    x, y, w, h = box
    quad = ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
    rec = Recognition(
        name=name,
        card_id=card_id,
        top_id=card_id,
        top_name=name,
        similarity=sim,
        margin=margin,
        look=look,
        retried=look != 0,
        tau_passed=True,
        accepted=True,
        top_k=(
            Candidate(card_id=card_id, name=name, similarity=sim, margin=margin),
            Candidate(card_id="C-999", name="Other", similarity=max(0.0, sim - margin), margin=0.0),
        ),
    )
    return DetectedCard(index=index, box=box, score=0.95, cls=DETECTOR_FACE_CLASS, recognition=rec, quad=quad)


def _make_back(index: int, box: tuple[float, float, float, float]) -> DetectedCard:
    x, y, w, h = box
    quad = ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
    return DetectedCard(index=index, box=box, score=0.9, cls=DETECTOR_BACK_CLASS, label="back", quad=quad)


def _make_hand(index: int, box: tuple[float, float, float, float]) -> DetectedCard:
    x, y, w, h = box
    quad = ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
    return DetectedCard(index=index, box=box, score=0.88, cls=DETECTOR_HAND_CLASS, label="hand", quad=quad)


class _ScriptedEventsPipeline:
    def __init__(self, frames_cards: list[tuple[DetectedCard, ...]]) -> None:
        self._frames_cards = frames_cards
        self._idx = 0
        self.calls: list[dict[str, Any]] = []

        class _Rule:
            tau = 0.62
            delta = 0.05

            def to_json(self) -> dict[str, Any]:
                return {"tau": 0.62, "delta": 0.05, "rotationRetry": True}

        class _Rec:
            rule = _Rule()

        self.recognizer = _Rec()

    def analyze(self, rgb: np.ndarray, **kwargs: Any) -> FrameResult:
        self.calls.append(dict(kwargs))
        cards = self._frames_cards[min(self._idx, len(self._frames_cards) - 1)]
        self._idx += 1
        h, w = rgb.shape[:2]
        return FrameResult(
            name=str(kwargs.get("name", "")),
            source=str(kwargs.get("source", "")),
            t=float(kwargs.get("t", 0.0)),
            frame_width=w,
            frame_height=h,
            analysis_width=w,
            analysis_height=h,
            cards=cards,
            ms=1.0,
        )


def _make_registry(pipeline: _ScriptedEventsPipeline) -> ServeRegistry:
    catalog = parse_catalog(
        {
            "game": "demo",
            "locale": "en",
            "kinds": {"landscape": []},
            "cards": [
                {"id": "C-001", "name": "Amber Kite", "kind": "unit", "art": None},
                {"id": "C-002", "name": "Cobalt Ridge", "kind": "unit", "art": None},
                {"id": "C-003", "name": "HUD Preview", "kind": "unit", "art": None},
            ],
        },
        source="demo.json",
    )
    slot = GameSlot(
        game="demo",
        display_name="Demo TCG",
        source_kind="pack",
        catalog=catalog,
        pipeline=pipeline,  # type: ignore[arg-type]
        lock=threading.Lock(),
        detector_name="det.onnx",
        recognizer_name="rec.onnx",
    )
    return ServeRegistry([slot])


def test_parse_xywh_rect_and_validation() -> None:
    assert events_cli.parse_xywh_rect("0.14,0.02,0.72,0.96", field_name="--table-roi") == pytest.approx(
        (0.14, 0.02, 0.72, 0.96)
    )
    neg_zero = events_cli.parse_xywh_rect("-0.0,-0.0,0.5,0.5", field_name="--table-roi")
    assert neg_zero == (0.0, 0.0, 0.5, 0.5)
    assert math.copysign(1.0, neg_zero[0]) == 1.0
    assert math.copysign(1.0, neg_zero[1]) == 1.0
    for bad in (
        "0.1,0.2,0.3",
        "0.0,0.0,0.0,0.5",
        "0.0,0.0,0.5,-0.1",
        "0.5,0.0,0.6,0.5",
        "0.0,0.5,0.5,0.6",
        "-0.1,0.0,0.5,0.5",
        "0.0,0.0,1.2,0.5",
        "nan,0,0.5,0.5",
        "inf,0,0.5,0.5",
        "a,b,c,d",
    ):
        with pytest.raises(ValueError):
            events_cli.parse_xywh_rect(bad, field_name="--table-roi")


def test_events_cli_argument_validation(tmp_path: Path, capsys) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")

    assert cli.main(["events", str(video), "--release", "x", "--fps", "0.1"]) == 1
    assert "--fps" in capsys.readouterr().err

    assert cli.main(["events", str(video), "--release", "x", "--fps", "12"]) == 1
    assert "--fps" in capsys.readouterr().err

    assert cli.main(["events", str(video), "--release", "x", "--allowlist-boost", "0.9"]) == 1
    assert "--allowlist-boost" in capsys.readouterr().err

    assert cli.main(["events", str(video), "--release", "x", "--max-frames", "0"]) == 1
    assert "--max-frames" in capsys.readouterr().err

    assert cli.main(["events", str(video), "--release", "x", "--table-roi", "0.5,0.2,0.6,0.5"]) == 1
    assert "--table-roi" in capsys.readouterr().err

    assert cli.main(["events", str(video), "--release", "x", "--exclude-rect", "0.0,0.0,1.5,0.2"]) == 1
    assert "--exclude-rect" in capsys.readouterr().err

    assert cli.main(["events", str(video), "--pack", str(tmp_path / "pack")]) == 1
    assert "--weights" in capsys.readouterr().err

    assert cli.main(["events", str(tmp_path / "missing.mp4"), "--release", "x"]) == 1
    assert "not found" in capsys.readouterr().err


def test_events_cli_missing_opencv(monkeypatch, tmp_path: Path, capsys) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    pipe = _ScriptedEventsPipeline([])
    monkeypatch.setattr(events_cli, "load_registry", lambda **kwargs: _make_registry(pipe))

    def _missing_cv2(path, every=1.0, image_format="jpg"):
        raise VideoSupportMissing("OpenCV is missing")
        yield  # pragma: no cover

    monkeypatch.setattr(events_cli, "read_video", _missing_cv2)
    assert cli.main(["events", str(video), "--release", "demo"]) == 1
    assert "OpenCV is missing" in capsys.readouterr().err


def test_events_cli_deterministic_jsonl_roi_decklist_summary_and_stdout(monkeypatch, tmp_path: Path, capsys) -> None:
    video = tmp_path / "sample.mp4"
    video.write_bytes(b"")
    deck = tmp_path / "deck.txt"
    deck.write_text("Amber Kite\nC-002\n", encoding="utf-8")
    rgb = _sharp_frame(640, 360)

    # Frame 0: left seat C-001 (+90 deg upright for 2p_lr), right seat C-002 (-90 deg upright),
    #          plus HUD card C-003 at x_center=0.92 (outside ROI 0.14..0.86) and one hand box.
    # Frame 1: same cards to settle pose.
    # Frame 2..3: C-002 flips face-down for 2 consecutive frames (confirming face_hidden cleanly).
    scripted_frames = [
        (
            _make_card(0, "C-001", "Amber Kite", box=(110.0, 110.0, 120.0, 80.0), look=0),
            _make_card(1, "C-002", "Cobalt Ridge", box=(360.0, 110.0, 120.0, 80.0), look=2),
            _make_card(2, "C-003", "HUD Preview", box=(555.0, 120.0, 70.0, 100.0), look=0),
            _make_hand(3, (10.0, 140.0, 40.0, 80.0)),
        ),
        (
            _make_card(0, "C-001", "Amber Kite", box=(110.0, 110.0, 120.0, 80.0), look=0),
            _make_card(1, "C-002", "Cobalt Ridge", box=(360.0, 110.0, 120.0, 80.0), look=2),
            _make_card(2, "C-003", "HUD Preview", box=(555.0, 120.0, 70.0, 100.0), look=0),
        ),
        (
            _make_card(0, "C-001", "Amber Kite", box=(110.0, 110.0, 120.0, 80.0), look=0),
            _make_back(1, (360.0, 110.0, 120.0, 80.0)),
        ),
        (
            _make_card(0, "C-001", "Amber Kite", box=(110.0, 110.0, 120.0, 80.0), look=0),
            _make_back(1, (360.0, 110.0, 120.0, 80.0)),
        ),
    ]

    def _fake_read_video(path, every=1.0, image_format="jpg"):
        for idx in range(len(scripted_frames)):
            yield Frame(name=f"sample-f{idx + 1:05d}.jpg", source=str(path), t=idx * every, rgb=rgb)

    pipes: list[_ScriptedEventsPipeline] = []

    def _fake_load_registry(**kwargs):
        p = _ScriptedEventsPipeline(scripted_frames)
        pipes.append(p)
        return _make_registry(p)

    monkeypatch.setattr(events_cli, "read_video", _fake_read_video)
    monkeypatch.setattr(events_cli, "load_registry", _fake_load_registry)

    out1 = tmp_path / "run1.jsonl"
    out2 = tmp_path / "run2.jsonl"
    sum1 = tmp_path / "summary.json"
    base_args = [
        "events",
        str(video),
        "--release",
        "demo",
        "--layout",
        "2p_lr",
        "--table-roi",
        "0.14,0.02,0.72,0.96",
        "--exclude-rect",
        "0.0,0.0,0.1,0.15",
        "--fps",
        "2.0",
        "--decklist",
        str(deck),
        "--allowlist-boost",
        "0.08",
        "--include-backs",
    ]
    assert cli.main([*base_args, "--out", str(out1), "--summary", str(sum1)]) == 0
    assert cli.main([*base_args, "--out", str(out2)]) == 0

    bytes1 = out1.read_bytes()
    bytes2 = out2.read_bytes()
    assert bytes1 == bytes2
    assert hashlib.sha256(bytes1).hexdigest() == hashlib.sha256(bytes2).hexdigest()

    # Check stdout mode matches --out byte-for-byte and --summary - writes JSON to stderr.
    assert cli.main([*base_args, "--summary", "-"]) == 0
    captured = capsys.readouterr()
    assert captured.out.encode("utf-8") == bytes1
    stderr_summary = json.loads(captured.err)

    # Check JSONL events exclude HUD C-003 and close C-002 on face-to-back flip.
    events = [json.loads(line) for line in bytes1.decode("utf-8").splitlines()]
    assert all(ev["schemaVersion"] == 2 for ev in events)
    entered_ids = [ev["payload"]["cardId"] for ev in events if ev["kind"] == "card.entered"]
    assert set(entered_ids) == {"C-001", "C-002"}
    assert "C-003" not in entered_ids
    left_events = [ev for ev in events if ev["kind"] == "card.left"]
    assert any(
        ev["payload"]["cardId"] == "C-002"
        and ev["payload"]["reason"] == "face_hidden"
        and ev["frame"] == 3
        for ev in left_events
    )
    assert not any(ev["payload"]["cardId"] == "C-002" and ev["frame"] == 2 for ev in left_events)

    # Verify decklist prior and exclude_rects were passed to pipeline.analyze.
    call0 = pipes[0].calls[0]
    assert call0["allowlist"] == ("C-001", "C-002")
    assert call0["allowlist_mode"] == "boost"
    assert call0["allowlist_boost"] == pytest.approx(0.08)
    assert call0["exclude_rects"] == ((0.0, 0.0, 0.1, 0.15),)

    summary = json.loads(sum1.read_text(encoding="utf-8"))
    assert summary == stderr_summary
    assert summary["video"] == "sample.mp4"
    assert summary["frames"] == 4
    assert summary["events"] == len(events)
    assert summary["uniqueCards"] == 2
    assert summary["relinkedMoves"] == 0
    assert summary["layout"] == "2p_lr"
    assert summary["tableRoi"] == [0.14, 0.02, 0.72, 0.96]
    assert summary["excludeRects"] == [[0.0, 0.0, 0.1, 0.15]]
    assert summary["suspectOverlays"] == 0
    assert "layoutSuggestion" in summary

    # --max-frames caps processed frames cleanly.
    out_cap = tmp_path / "cap.jsonl"
    sum_cap = tmp_path / "cap-summary.json"
    assert cli.main([*base_args, "--max-frames", "1", "--out", str(out_cap), "--summary", str(sum_cap)]) == 0
    assert json.loads(sum_cap.read_text(encoding="utf-8"))["frames"] == 1


def test_events_cli_summary_counts_relinked_moves(monkeypatch, tmp_path: Path) -> None:
    video = tmp_path / "relink.mp4"
    video.write_bytes(b"")
    rgb = _sharp_frame(640, 360)
    rgb_blank = np.zeros_like(rgb)
    # C-001 appears on left, clears across empty_remove_sec (t=1.0..2.5), then reappears and locks on right.
    frame_specs: list[tuple[float, np.ndarray, tuple[DetectedCard, ...]]] = [
        (0.0, rgb, (_make_card(0, "C-001", "Amber Kite", box=(100.0, 120.0, 63.0, 88.0), look=0),)),
        (0.5, rgb_blank, ()),
        (1.0, rgb_blank, ()),
        (2.5, rgb_blank, ()),
        (3.0, rgb, (_make_card(0, "C-001", "Amber Kite", box=(460.0, 120.0, 63.0, 88.0), look=0),)),
        (3.5, rgb, (_make_card(0, "C-001", "Amber Kite", box=(460.0, 120.0, 63.0, 88.0), look=0),)),
    ]

    def _fake_read_video(path, every=1.0, image_format="jpg"):
        for idx, (t_sec, frame_rgb, _) in enumerate(frame_specs):
            yield Frame(name=f"relink-f{idx + 1:05d}.jpg", source=str(path), t=t_sec, rgb=frame_rgb)

    pipe = _ScriptedEventsPipeline([cards for _, _, cards in frame_specs])
    monkeypatch.setattr(events_cli, "read_video", _fake_read_video)
    monkeypatch.setattr(events_cli, "load_registry", lambda **kwargs: _make_registry(pipe))

    out_path = tmp_path / "relink.jsonl"
    sum_path = tmp_path / "relink-summary.json"
    assert (
        cli.main(
            [
                "events",
                str(video),
                "--release",
                "demo",
                "--layout",
                "2p_lr",
                "--no-track-gate",
                "--out",
                str(out_path),
                "--summary",
                str(sum_path),
            ]
        )
        == 0
    )
    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    assert summary["relinkedMoves"] == 1
    events = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    moved = [ev for ev in events if ev["kind"] == "card.moved"]
    assert len(moved) == 1 and moved[0]["payload"]["relinked"] is True
    assert moved[0]["payload"]["transition"] == "board_to_board"
