# SPDX-License-Identifier: Apache-2.0
"""Tests for opt-in BoardGraph integration in CardAppearanceScanner, infer CLI, and HTTP /v1/timeline."""

from __future__ import annotations

import base64
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cardvision import cli
from cardvision.core.catalog import parse_catalog
from cardvision.core.constants import DETECTOR_FACE_CLASS, DETECTOR_HAND_CLASS
from cardvision.detect.detector import Detection
from cardvision.infer.board_graph import BoardGraph, BoardGraphConfig
from cardvision.infer.pipeline import Card as DetectedCard
from cardvision.infer.pipeline import FrameResult, Pipeline
from cardvision.infer.scanner import CardAppearanceScanner, ScannerOptions
from cardvision.recognize.accept import AcceptRule
from cardvision.recognize.recognizer import Candidate, Recognition, Recognizer
from cardvision.serve import GameSlot, ServeApp, ServeRegistry


def _unit(*vals: float) -> np.ndarray:
    arr = np.array(vals, dtype=np.float32)
    return arr / np.linalg.norm(arr)


def _textured_card_frame(
    width: int = 160,
    height: int = 120,
    *,
    card_box: tuple[int, int, int, int] = (20, 20, 40, 60),
    hand_box: tuple[int, int, int, int] | None = None,
    show_card: bool = True,
    bg: int = 20,
) -> np.ndarray:
    """High-contrast deterministic checkerboard frame so image-quality checks pass cleanly."""
    rgb = np.full((height, width, 3), bg, dtype=np.uint8)
    if show_card:
        x, y, w, h = card_box
        yy, xx = np.indices((h, w))
        checker = ((xx // 4 + yy // 4) % 2) == 0
        rgb[y : y + h, x : x + w] = np.where(checker[..., None], 190, 40).astype(np.uint8)
    if hand_box is not None:
        hx, hy, hw, hh = hand_box
        rgb[hy : hy + hh, hx : hx + hw] = np.array([180, 130, 100], dtype=np.uint8)
    return rgb


class _ScheduledSession:
    """Fake ORT session returning pre-scheduled 4-dim unit embeddings per batch call."""

    def __init__(self, schedule: list[np.ndarray]) -> None:
        self.schedule = schedule
        self.calls = 0

    def get_inputs(self):
        return [type("I", (), {"name": "image", "shape": [None, 3, 4, 4]})()]

    def get_outputs(self):
        return [type("O", (), {"name": "embeddings", "shape": [None, 4]})()]

    def run(self, _names, feeds):
        batch = next(iter(feeds.values()))
        vec = self.schedule[min(self.calls, len(self.schedule) - 1)]
        self.calls += 1
        return [np.stack([vec for _ in range(len(batch))], axis=0).astype(np.float32)]


class _ScheduledDetector:
    def __init__(self, schedule: list[list[Detection]]) -> None:
        self.schedule = schedule
        self.calls = 0

    def detect(self, _rgb: np.ndarray) -> list[Detection]:
        idx = self.calls
        self.calls += 1
        return self.schedule[min(idx, len(self.schedule) - 1)]


def _fake_preprocess(_crop: np.ndarray) -> np.ndarray:
    return np.zeros((3, 4, 4), dtype=np.float32)


def _make_pipeline(det_schedule: list[list[Detection]], emb_schedule: list[np.ndarray]) -> tuple[Pipeline, _ScheduledDetector]:
    ids = ["CARD-A", "CARD-A-P", "CARD-B", "CARD-C"]
    rows = np.stack(
        [
            _unit(1.0, 0.0, 0.0, 0.0),
            _unit(0.95, 0.3122499, 0.0, 0.0),
            _unit(0.0, 1.0, 0.0, 0.0),
            _unit(0.0, 0.0, 1.0, 0.0),
        ],
        axis=0,
    )
    names = {"CARD-A": "Alpha", "CARD-A-P": "Alpha", "CARD-B": "Beta", "CARD-C": "Gamma"}
    identities = {"CARD-A": "CARD-A", "CARD-A-P": "CARD-A", "CARD-B": "CARD-B", "CARD-C": "CARD-C"}
    rec = Recognizer(
        _ScheduledSession(emb_schedule),
        ids,
        rows,
        names,
        AcceptRule(tau=0.62, delta=0.05, rotation_retry=False),
        preprocess=_fake_preprocess,
        identities=identities,
    )
    det = _ScheduledDetector(det_schedule)
    return Pipeline(det, rec, min_width=160, max_width=160, min_crop_px=20), det


# Shared cross-runtime parity fixture (mirrored verbatim in browser/test/scanner.test.ts):
#   cos(q, CARD-A) = 0.58, cos(q, CARD-A-P) = 0.551, cos(q, CARD-C) = 0.45 -> raw_accepted=False
_BORDERLINE_A = _unit(0.58, 0.0, 0.45, float(np.sqrt(1.0 - 0.58**2 - 0.45**2)))
_STRONG_A = _unit(0.92, 0.10, 0.0, float(np.sqrt(1.0 - 0.92**2 - 0.10**2)))
_AMBIG_B_SINGLE = _unit(0.0, 0.59, 0.54, float(np.sqrt(1.0 - 0.59**2 - 0.54**2)))
_AMBIG_B_FLIP_C = _unit(0.0, 0.56, 0.562, float(np.sqrt(1.0 - 0.56**2 - 0.562**2)))
_CLEAN_C = _unit(0.0, 0.10, 0.92, float(np.sqrt(1.0 - 0.92**2 - 0.10**2)))
_DET_CARD = Detection(x=20.0, y=20.0, width=40.0, height=60.0, score=0.95, cls=DETECTOR_FACE_CLASS)
_DET_HAND = Detection(x=15.0, y=15.0, width=50.0, height=70.0, score=0.92, cls=DETECTOR_HAND_CLASS)


def test_board_graph_consensus_locks_borderline_and_blocks_static_skip_until_locked() -> None:
    frame = _textured_card_frame()

    # Baseline (use_board_graph=False): 3 borderline frames (sim=0.58) never confirm.
    pipe_off, _ = _make_pipeline([[_DET_CARD]], [_BORDERLINE_A])
    scan_off = CardAppearanceScanner(pipe_off, ScannerOptions(confirm_frames=1, tile_mad_threshold=3.0))
    for i in range(4):
        step = scan_off.push(frame, float(i))
        assert step.board_step is None
        assert step.active == ()
    assert scan_off.finish() == ()

    # With use_board_graph=True: static frames MUST NOT skip while track is unlocked,
    # then lock on frame 2 (3rd obs), then static-skip cleanly on frame 3!
    pipe_on, det_on = _make_pipeline([[_DET_CARD]], [_BORDERLINE_A])
    scan_on = CardAppearanceScanner(pipe_on, ScannerOptions(confirm_frames=1, tile_mad_threshold=3.0, use_board_graph=True))

    s0 = scan_on.push(frame, 0.0)
    assert s0.static_skipped is False
    assert s0.board_step is not None and s0.board_step.tracks[0].confirmed is False
    assert s0.active == ()

    s1 = scan_on.push(frame, 1.0)
    assert s1.static_skipped is False  # blocked by unlocked track
    assert det_on.calls == 2
    assert s1.board_step is not None and s1.board_step.tracks[0].confirmed is False
    assert s1.active == ()

    s2 = scan_on.push(frame, 2.0)
    assert s2.static_skipped is False  # blocked by unlocked track until this step locks it
    assert det_on.calls == 3
    assert s2.board_step is not None and s2.board_step.tracks[0].confirmed is True
    assert s2.board_step.tracks[0].locked_card_id == "CARD-A"
    assert [e.kind for e in s2.events] == ["appear"]
    assert s2.active[0].card_id == "CARD-A"
    assert s2.active[0].best_score == pytest.approx(0.58, abs=1e-4)

    s3 = scan_on.push(frame, 3.0)
    assert s3.static_skipped is True  # all tracks locked and settled -> static skip resumes!
    assert det_on.calls == 3
    assert s3.board_step is None
    assert s3.active[0].t_last_sec == 3.0

    # Long static-skipped span (> default 5s discontinuity_forward_sec) must NOT wipe locked tracks!
    for t in (4.0, 5.0, 6.0, 7.0, 8.0, 9.0):
        assert scan_on.push(frame, t).static_skipped is True
    shifted = _textured_card_frame(bg=80)
    s10 = scan_on.push(shifted, 10.0)
    assert s10.static_skipped is False
    assert s10.board_step is not None and s10.board_step.discontinuity is False
    assert s10.board_step.tracks[0].track_id == "T1"
    assert [a.card_id for a in s10.active] == ["CARD-A"]

    # Backward seek (-0.5s < -0.25s) resets BoardGraph cleanly and flags discontinuity=True.
    s_back = scan_on.push(shifted, 9.5)
    assert s_back.board_step is not None and s_back.board_step.discontinuity is True
    assert any(e.kind == "disappear" and e.appearance.card_id == "CARD-A" for e in s_back.events)

    # Injected board_graph= instance works identically and preserves tracks across long static spans.
    injected = BoardGraph()
    pipe_inj, _ = _make_pipeline([[_DET_CARD]], [_BORDERLINE_A])
    scan_inj = CardAppearanceScanner(pipe_inj, ScannerOptions(confirm_frames=1, tile_mad_threshold=3.0, board_graph=injected))
    scan_inj.push(frame, 0.0)
    scan_inj.push(frame, 1.0)
    assert scan_inj.push(frame, 2.0).active[0].card_id == "CARD-A"
    for t in (3.0, 4.0, 5.0, 6.0, 7.0, 8.0):
        assert scan_inj.push(frame, t).static_skipped is True
    s_after = scan_inj.push(shifted, 9.0)
    assert s_after.board_step is not None and s_after.board_step.discontinuity is False
    assert s_after.board_step.tracks[0].track_id == "T1"


def test_injected_board_graph_defers_discontinuity_and_jitter_to_scanner() -> None:
    frame = _textured_card_frame()
    injected = BoardGraph()  # default discontinuity_forward_sec=5.0
    pipe, _ = _make_pipeline([[_DET_CARD]], [_STRONG_A])
    scanner = CardAppearanceScanner(
        pipe,
        ScannerOptions(
            confirm_frames=1,
            tile_mad_threshold=0.0,
            discontinuity_forward_sec=10.0,
            board_graph=injected,
        ),
    )

    s0 = scanner.push(frame, 0.0)
    assert s0.board_step is not None and s0.board_step.tracks[0].track_id == "T1"

    # Forward gap 6.0s exceeds BoardGraph's 5.0s default but is within scanner's 10.0s threshold.
    s6 = scanner.push(frame, 6.0)
    assert s6.board_step is not None and s6.board_step.discontinuity is False
    assert s6.board_step.tracks[0].track_id == "T1"
    assert [a.card_id for a in s6.active] == ["CARD-A"]

    # Negative PTS jitter (-0.1s) is inside scanner's -0.25s threshold and must not reset tracks.
    s7 = scanner.push(frame, 7.0)
    assert s7.board_step is not None and s7.board_step.tracks[0].track_id == "T1"
    s_jit = scanner.push(frame, 6.9)
    assert s_jit.board_step is not None and s_jit.board_step.discontinuity is False
    assert s_jit.board_step.tracks[0].track_id == "T1"
    assert [a.card_id for a in s_jit.active] == ["CARD-A"]


def test_board_graph_hand_occlusion_carry_and_pending_clear_removal() -> None:
    card_frame = _textured_card_frame(show_card=True)
    hand_frame = _textured_card_frame(show_card=True, hand_box=(15, 15, 50, 70))
    empty_frame = _textured_card_frame(show_card=False)

    pipe, _ = _make_pipeline(
        [
            [_DET_CARD],       # t=0.0: CARD-A locks cleanly
            [_DET_HAND],       # t=0.5: hand covers card
            [_DET_HAND],       # t=1.5: hand still covers card (> disappear_after_sec=1.0)
            [_DET_CARD],       # t=2.0: hand leaves (motion debounce -> MOVING, still alive)
            [_DET_CARD],       # t=2.5: settled streak 1/2
            [_DET_CARD],       # t=3.0: settled streak 2/2 -> VISIBLE again, SAME single interval!
            [],                # t=4.0: card swept away (pixel delta -> MISSING/MOTION)
            [],                # t=4.5: empty still spot -> PENDING_CLEAR (not seen, ticks expiry)
            [],                # t=5.0: >= disappear_after_sec (1.0s) since t=4.0 -> disappear!
        ],
        [_STRONG_A],
    )
    scanner = CardAppearanceScanner(
        pipe,
        ScannerOptions(
            confirm_frames=1,
            disappear_after_sec=1.0,
            tile_mad_threshold=0.0,
            use_board_graph=True,
            board_graph_config=BoardGraphConfig(max_hand_occluded_sec=5.0, empty_remove_sec=1.4),
        ),
    )

    s0 = scanner.push(card_frame, 0.0)
    assert [e.kind for e in s0.events] == ["appear"]

    s1 = scanner.push(hand_frame, 0.5)
    assert s1.board_step is not None and s1.board_step.tracks[0].state == "OCCLUDED_BY"
    assert [a.card_id for a in s1.active] == ["CARD-A"]

    s2 = scanner.push(hand_frame, 1.5)
    assert s2.board_step is not None and s2.board_step.tracks[0].state == "OCCLUDED_BY"
    assert [a.card_id for a in s2.active] == ["CARD-A"]
    assert all(e.kind != "disappear" for e in s2.events)

    s3 = scanner.push(card_frame, 2.0)
    assert s3.board_step is not None and s3.board_step.tracks[0].state == "MOVING"
    assert all(e.kind != "appear" for e in s3.events)  # did NOT split into a second interval

    s3b = scanner.push(card_frame, 2.5)
    assert s3b.board_step is not None and s3b.board_step.tracks[0].state == "MOVING"
    assert all(e.kind != "appear" for e in s3b.events)

    s3c = scanner.push(card_frame, 3.0)
    assert s3c.board_step is not None and s3c.board_step.tracks[0].state == "VISIBLE"
    assert all(e.kind != "appear" for e in s3c.events)

    # First empty frame detects motion of card leaving; next empty frame enters PENDING_CLEAR.
    s4 = scanner.push(empty_frame, 4.0)
    assert s4.board_step is not None and s4.board_step.tracks[0].state == "MISSING"
    assert "MOTION" in s4.board_step.tracks[0].occlusion_reasons
    assert [a.card_id for a in s4.active] == ["CARD-A"]

    s5 = scanner.push(empty_frame, 4.5)
    assert s5.board_step is not None and s5.board_step.tracks[0].state == "MISSING"
    assert "PENDING_CLEAR" in s5.board_step.tracks[0].occlusion_reasons
    assert [a.card_id for a in s5.active] == ["CARD-A"]  # 0.5s < disappear_after_sec=1.0

    s6 = scanner.push(empty_frame, 5.0)
    assert [e.kind for e in s6.events] == ["disappear"]
    assert s6.active == ()

    apps = scanner.finish()
    assert len(apps) == 1
    assert apps[0].card_id == "CARD-A"
    assert apps[0].t_first_sec == 0.0
    assert apps[0].t_last_sec == 4.0


def test_board_graph_boost_allowlist_syncs_decklist_prior_and_is_ambiguity_gated() -> None:
    frame = _textured_card_frame()

    # 1. Ambiguous observation (Beta=0.59, Gamma=0.54, raw_accepted=False) with allowlist_boost=0.03:
    #    locks cleanly at 0.59 + 0.03 = 0.62 (NOT double-boosted to 0.65).
    pipe_single, _ = _make_pipeline([[_DET_CARD]], [_AMBIG_B_SINGLE])
    scanner_single = CardAppearanceScanner(
        pipe_single,
        ScannerOptions(
            allowlist=("CARD-B",),
            allowlist_mode="boost",
            allowlist_boost=0.03,
            confirm_frames=1,
            tile_mad_threshold=0.0,
            use_board_graph=True,
        ),
    )
    scanner_single.push(frame, 0.0)
    scanner_single.push(frame, 1.0)
    s_single = scanner_single.push(frame, 2.0)
    assert s_single.board_step is not None
    assert s_single.board_step.tracks[0].locked_card_id == "CARD-B"
    assert s_single.board_step.tracks[0].lock_confidence == pytest.approx(0.62, abs=1e-4)

    # 2. Ambiguous near-tie (Beta=0.56, Gamma=0.562) with boost=0.06 flips winner to Beta (0.62 vs 0.562).
    pipe, _ = _make_pipeline([[_DET_CARD]], [_AMBIG_B_FLIP_C])
    scanner = CardAppearanceScanner(
        pipe,
        ScannerOptions(
            allowlist=("CARD-B",),
            allowlist_mode="boost",
            allowlist_boost=0.06,
            confirm_frames=1,
            tile_mad_threshold=0.0,
            use_board_graph=True,
        ),
    )
    scanner.push(frame, 0.0)
    scanner.push(frame, 1.0)
    s2 = scanner.push(frame, 2.0)
    assert s2.board_step is not None
    assert s2.board_step.tracks[0].locked_card_id == "CARD-B"
    assert s2.board_step.tracks[0].lock_confidence == pytest.approx(0.62, abs=1e-4)

    # Clean off-list CARD-C with CARD-B decklist boost is NOT hijacked.
    pipe_clean, _ = _make_pipeline([[_DET_CARD]], [_CLEAN_C])
    scanner_clean = CardAppearanceScanner(
        pipe_clean,
        ScannerOptions(
            allowlist=("CARD-B",),
            allowlist_mode="boost",
            allowlist_boost=0.06,
            confirm_frames=1,
            tile_mad_threshold=0.0,
            use_board_graph=True,
        ),
    )
    sc = scanner_clean.push(frame, 0.0)
    assert sc.board_step is not None
    assert sc.board_step.tracks[0].locked_card_id == "CARD-C"

    # set_allowlist(mode="filter") clears scanner-owned boost prior (not a pre-existing BoardGraph prior).
    scanner_clean.set_allowlist(["CARD-B"], allowlist_mode="filter")
    assert scanner_clean._board_graph is not None
    assert scanner_clean._board_graph._decklist_identities == frozenset()

    # 3. Alt-printing ID CARD-A-P expands to identity CARD-A when syncing to BoardGraph.
    pipe_alt, _ = _make_pipeline(
        [[_DET_CARD]],
        [_unit(0.56, 0.0, 0.562, float(np.sqrt(1.0 - 0.56**2 - 0.562**2)))],
    )
    scanner_alt = CardAppearanceScanner(
        pipe_alt,
        ScannerOptions(
            allowlist=("CARD-A-P",),
            allowlist_mode="boost",
            allowlist_boost=0.06,
            confirm_frames=1,
            tile_mad_threshold=0.0,
            use_board_graph=True,
        ),
    )
    scanner_alt.push(frame, 0.0)
    scanner_alt.push(frame, 1.0)
    s_alt = scanner_alt.push(frame, 2.0)
    assert s_alt.board_step is not None
    assert s_alt.board_step.tracks[0].locked_card_id == "CARD-A"
    assert s_alt.board_step.tracks[0].lock_confidence == pytest.approx(0.62, abs=1e-4)

    # 4. allowlist_mode="filter" must NOT clobber a pre-existing BoardGraph decklist prior.
    pipe_keep, _ = _make_pipeline([[_DET_CARD]], [_AMBIG_B_FLIP_C])
    scanner_keep = CardAppearanceScanner(
        pipe_keep,
        ScannerOptions(
            allowlist=("CARD-A", "CARD-B", "CARD-C"),
            allowlist_mode="filter",
            confirm_frames=1,
            tile_mad_threshold=0.0,
            use_board_graph=True,
            board_graph_config=BoardGraphConfig(
                decklist_identities=frozenset({"CARD-B"}),
                decklist_boost=0.06,
            ),
        ),
    )
    scanner_keep.push(frame, 0.0)
    scanner_keep.push(frame, 1.0)
    s_keep = scanner_keep.push(frame, 2.0)
    assert s_keep.board_step is not None
    assert s_keep.board_step.tracks[0].locked_card_id == "CARD-B"
    assert s_keep.board_step.tracks[0].lock_confidence == pytest.approx(0.62, abs=1e-4)


def test_board_graph_passes_pool_top_k_and_deduplicates_duplicate_tracks() -> None:
    observed_top_ks: list[int | None] = []
    det_a = Detection(x=20.0, y=20.0, width=40.0, height=60.0, score=0.95, cls=0)
    det_b = Detection(x=90.0, y=20.0, width=40.0, height=60.0, score=0.95, cls=0)

    class _SpyPipeline:
        def __init__(self) -> None:
            self.recognizer = type("R", (), {"ids": ["CARD-A"], "_identity_keys": ["CARD-A"]})()

        def analyze(self, rgb: np.ndarray, **kwargs: Any) -> FrameResult:
            observed_top_ks.append(kwargs.get("top_k"))
            h, w = rgb.shape[:2]
            cands = (Candidate(card_id="CARD-A", name="Alpha", similarity=0.88, margin=0.25),)
            rec1 = Recognition(
                name="Alpha", card_id="CARD-A", top_id="CARD-A", top_name="Alpha",
                similarity=0.88, margin=0.25, look=0, retried=False, tau_passed=True, accepted=True, top_k=cands,
            )
            cands2 = (Candidate(card_id="CARD-A", name="Alpha", similarity=0.93, margin=0.30),)
            rec2 = Recognition(
                name="Alpha", card_id="CARD-A", top_id="CARD-A", top_name="Alpha",
                similarity=0.93, margin=0.30, look=0, retried=False, tau_passed=True, accepted=True, top_k=cands2,
            )
            cards = (
                DetectedCard(index=0, box=(det_a.x, det_a.y, det_a.width, det_a.height), score=0.95, cls=0, recognition=rec1),
                DetectedCard(index=1, box=(det_b.x, det_b.y, det_b.width, det_b.height), score=0.95, cls=0, recognition=rec2),
            )
            return FrameResult("f", "s", kwargs.get("t", 0.0), w, h, w, h, cards, 1.0)

    scanner = CardAppearanceScanner(
        _SpyPipeline(),  # type: ignore[arg-type]
        ScannerOptions(
            top_k=3,
            confirm_frames=1,
            tile_mad_threshold=0.0,
            use_board_graph=True,
            board_graph_config=BoardGraphConfig(pool_top_k=12),
        ),
    )
    # Paint checkerboard inside both card boxes so both pass image-quality checks and lock.
    two_cards = _textured_card_frame()
    two_cards[20:80, 90:130] = two_cards[20:80, 20:60]
    step = scanner.push(two_cards, 0.0)
    assert observed_top_ks == [12]
    assert len(step.active) == 1
    assert step.active[0].card_id == "CARD-A"
    assert step.active[0].best_score == pytest.approx(0.93, abs=1e-4)


def test_serve_timeline_board_graph_param_and_validation(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")

    class _BorderlineStubPipeline:
        def __init__(self) -> None:
            class _Rule:
                def to_json(self) -> dict[str, Any]:
                    return {"tau": 0.62, "delta": 0.05, "rotationRetry": False}

            class _Rec:
                rule = _Rule()
                ids = ["C-001", "C-002"]
                _identity_keys = ["C-001", "C-002"]

            self.recognizer = _Rec()

        def analyze(self, rgb: np.ndarray, **kwargs: Any) -> FrameResult:
            h, w = rgb.shape[:2]
            rec = Recognition(
                name=None,
                card_id=None,
                top_id="C-001",
                top_name="Amber Kite",
                similarity=0.58,
                margin=0.13,
                look=0,
                retried=False,
                tau_passed=False,
                accepted=False,
                top_k=(
                    Candidate(card_id="C-001", name="Amber Kite", similarity=0.58, margin=0.13),
                    Candidate(card_id="C-002", name="Coral Ring", similarity=0.45, margin=0.0),
                ),
            )
            card = DetectedCard(index=0, box=(20.0, 20.0, 40.0, 60.0), score=0.95, cls=0, recognition=rec)
            return FrameResult("f", "http", kwargs.get("t", 0.0), w, h, w, h, (card,), 1.0)

    cat = parse_catalog(
        {"game": "stub", "locale": "en", "cards": [{"id": "C-001", "name": "Amber Kite", "art": None}, {"id": "C-002", "name": "Coral Ring", "art": None}]}
    )
    app = ServeApp(
        ServeRegistry(
            [GameSlot("demo", "Demo", "pack", cat, _BorderlineStubPipeline(), threading.Lock(), "d.onnx", "r.onnx")]  # type: ignore[arg-type]
        )
    )

    vid_path = tmp_path / "borderline.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (160, 120))
    assert writer.isOpened()
    frame_rgb = _textured_card_frame()
    frame_bgr = frame_rgb[..., ::-1].copy()
    for _ in range(8):
        writer.write(frame_bgr)
    writer.release()
    video_bytes = vid_path.read_bytes()

    # Default (boardGraph=false): borderline 0.58 never appears.
    resp_off = app.dispatch("POST", "/v1/timeline?every=0.5", {"Content-Type": "video/mp4"}, video_bytes)
    assert resp_off.status == 200
    assert json.loads(resp_off.body)["appearances"] == []

    # Query ?boardGraph=true defaults confirmFrames=1 and locks consensus appearance cleanly.
    resp_bin = app.dispatch("POST", "/v1/timeline?every=0.5&boardGraph=true", {"Content-Type": "video/mp4"}, video_bytes)
    assert resp_bin.status == 200, resp_bin.body
    apps_bin = json.loads(resp_bin.body)["appearances"]
    assert len(apps_bin) == 1 and apps_bin[0]["cardId"] == "C-001"

    # JSON "boardGraph": true works identically; explicit confirmFrames=3 is honored.
    resp_json = app.dispatch(
        "POST",
        "/v1/timeline",
        {"Content-Type": "application/json"},
        json.dumps({"videoBase64": base64.b64encode(video_bytes).decode("ascii"), "every": 0.5, "boardGraph": True}).encode("utf-8"),
    )
    assert resp_json.status == 200, resp_json.body
    assert len(json.loads(resp_json.body)["appearances"]) == 1

    resp_explicit = app.dispatch(
        "POST",
        "/v1/timeline?every=0.5&boardGraph=true&confirmFrames=3",
        {"Content-Type": "video/mp4"},
        video_bytes,
    )
    assert resp_explicit.status == 200
    # 4 sampled frames (0.0, 0.5, 1.0, 1.5): locks on frame 2 -> only 2 confirmed sightings (< 3)!
    assert json.loads(resp_explicit.body)["appearances"] == []

    # Non-boolean boardGraph values return 400; query boardGraph=false is accepted cleanly.
    resp_false_qs = app.dispatch("POST", "/v1/timeline?every=0.5&boardGraph=false", {"Content-Type": "video/mp4"}, video_bytes)
    assert resp_false_qs.status == 200
    assert json.loads(resp_false_qs.body)["appearances"] == []

    for bad_qs in ("boardGraph=0", "boardGraph=1", "boardGraph=yes", "boardGraph=maybe"):
        r = app.dispatch("POST", f"/v1/timeline?{bad_qs}", {"Content-Type": "video/mp4"}, video_bytes)
        assert r.status == 400 and json.loads(r.body)["error"]["code"] == "INVALID_REQUEST", bad_qs
    for bad_val in ("true", 0, 1, None, []):
        r = app.dispatch(
            "POST",
            "/v1/timeline",
            {"Content-Type": "application/json"},
            json.dumps({"videoBase64": base64.b64encode(video_bytes).decode("ascii"), "boardGraph": bad_val}).encode("utf-8"),
        )
        assert r.status == 400 and json.loads(r.body)["error"]["code"] == "INVALID_REQUEST", bad_val


def test_cli_infer_scan_with_board_graph_end_to_end(tmp_path: Path, capsys) -> None:
    import test_browser_fixtures

    demo_dir = tmp_path / "demo"
    test_browser_fixtures.write_demo(demo_dir)
    capsys.readouterr()

    release_json = demo_dir / "release" / "release.json"
    img_path = demo_dir / "table.png"
    deck_path = tmp_path / "deck.json"
    deck_path.write_text(json.dumps(["CARD-1"]), encoding="utf-8")

    # --scan --board-graph succeeds end-to-end with --board-decklist.
    code = cli.main(
        [
            "infer",
            str(img_path),
            "--release",
            str(release_json),
            "--scan",
            "--board-graph",
            "--board-decklist",
            str(deck_path),
        ]
    )
    io = capsys.readouterr()
    assert code == 0, io.err
    assert "scan: 1 frame(s)" in io.err

    # OpenAPI schema documents optional boardGraph boolean on /v1/timeline.
    from cardvision.serve import build_openapi_spec

    spec = build_openapi_spec("0.23.0", ["demo"])
    tl_params = {p["name"]: p["schema"] for p in spec["paths"]["/v1/timeline"]["post"]["parameters"]}
    assert tl_params["boardGraph"] == {"type": "boolean", "default": False}
    assert spec["components"]["schemas"]["TimelineRequest"]["properties"]["boardGraph"]["type"] == "boolean"
    assert spec["components"]["schemas"]["TimelineRequest"]["properties"]["boardGraph"]["default"] is False

    # --scan --board-graph --bidirectional is rejected with exit code 2.
    bad_code = cli.main(["infer", str(img_path), "--release", str(release_json), "--scan", "--board-graph", "--bidirectional"])
    assert bad_code == 2
    assert "--bidirectional cannot be combined with --scan" in capsys.readouterr().err

    # --board-decklist combined with --allowlist --allowlist-mode boost is rejected with exit code 2.
    conflict_code = cli.main(
        [
            "infer",
            str(img_path),
            "--release",
            str(release_json),
            "--scan",
            "--board-graph",
            "--board-decklist",
            str(deck_path),
            "--allowlist",
            str(deck_path),
            "--allowlist-mode",
            "boost",
        ]
    )
    assert conflict_code == 2
    assert "--board-decklist" in capsys.readouterr().err
