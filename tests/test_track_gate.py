# SPDX-License-Identifier: Apache-2.0
"""Tests for split detect/recognize, all-looks recognition, embeddings, and ``TrackGate`` CPU skip."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Mapping, Sequence
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cardvision import cli
from cardvision.bridge import BridgeConfig, BridgeState
from cardvision.core.bank import load_bank
from cardvision.core.catalog import load_catalog, parse_catalog
from cardvision.core.constants import DETECTOR_FACE_CLASS, DETECTOR_HAND_CLASS
from cardvision.core.images import load_rgb
from cardvision.core.onnx import create_session
from cardvision.detect import Detection, Quad, card_up_angle_deg, preferred_look_for_angle
from cardvision.infer import (
    DetectedFrame,
    FrameResult,
    Pipeline,
    TableLayout,
    TableStateConfig,
    TableStateV2,
    TrackGate,
    TrackGateConfig,
    analyze_tracked_frame,
    events_cli,
    events_to_jsonl,
)
from cardvision.infer.board_graph import BoardGraph, BoardGraphConfig, TrackGateView, _box_motion_luma, _rgb_to_luma
from cardvision.infer.frames import Frame
from cardvision.infer.pipeline import Card as DetectedCard
from cardvision.recognize import AcceptRule, Look, Recognizer, choose_among, choose_look, load_accept
from cardvision.recognize.recognizer import Candidate, Recognition
from cardvision.serve.loader import GameSlot, ServeRegistry
from test_infer_toy_models import ToySetup, build_bank, build_recognizer


def _rotated_quad(cx: float, cy: float, w: float, h: float, deg: float) -> Quad:
    rad = math.radians(deg)
    ca, sa = math.cos(rad), math.sin(rad)
    hw, hh = w * 0.5, h * 0.5
    local = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    pts = [(cx + x * ca - y * sa, cy + x * sa + y * ca) for x, y in local]
    return (pts[0], pts[1], pts[2], pts[3])


def _aabb(quad: Quad) -> tuple[float, float, float, float]:
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    return (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))


def _textured_frame(width: int = 640, height: int = 360, *, seed: int = 19) -> np.ndarray:
    del seed
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    yy, xx = np.indices((height, width))
    # High-contrast checkerboard with asymmetric top/bottom & left/right color bands so
    # BoardGraph fast-lock sharpness/haze pass cleanly AND 180-degree flips/swaps change patches sharply.
    checker = ((xx // 6) + (yy // 6)) % 2
    hi = (checker == 1)
    # Top half: warm amber/crimson checkerboard (no glare >= 225); bottom half: deep cyan/indigo checkerboard.
    top = yy < (height // 2)
    arr[:, :, 0] = np.where(top, np.where(hi, 210, 25), np.where(hi, 45, 20)).astype(np.uint8)
    arr[:, :, 1] = np.where(top, np.where(hi, 120, 20), np.where(hi, 195, 30)).astype(np.uint8)
    arr[:, :, 2] = np.where(top, np.where(hi, 40, 15), np.where(hi, 215, 35)).astype(np.uint8)
    # Add horizontal asymmetry so left/right flips also diverge strongly.
    right = xx >= (width // 2)
    arr[:, :, 0] = np.where(right, np.clip(arr[:, :, 0].astype(np.int16) - 20, 10, 215), arr[:, :, 0]).astype(np.uint8)
    return arr


def _make_rec(
    card_id: str | None,
    name: str | None,
    *,
    top_id: str | None = None,
    top_name: str | None = None,
    look: int = 0,
    sim: float = 0.92,
    margin: float = 0.25,
    accepted: bool = True,
    emb_axis: int = 0,
) -> Recognition:
    tid = top_id or card_id or "UNK-1"
    tname = top_name or name or "Unknown"
    vec = np.zeros(8, dtype=np.float32)
    vec[emb_axis % 8] = 1.0
    return Recognition(
        name=name if accepted else None,
        card_id=card_id if accepted else None,
        top_id=tid,
        top_name=tname,
        similarity=sim,
        margin=margin,
        look=look,
        retried=True,
        tau_passed=sim >= 0.62,
        accepted=accepted,
        top_k=(
            Candidate(card_id=tid, name=tname, similarity=sim, margin=margin),
            Candidate(card_id="RIVAL-9", name="Rival", similarity=max(0.0, sim - margin), margin=0.0),
        ),
        embedding=vec,
    )


class _SplitScriptedPipeline:
    """Split-capable pipeline double recording exact recognized indices per frame."""

    def __init__(
        self,
        *,
        tau: float = 0.62,
        delta: float = 0.05,
        has_spatial: bool = False,
        has_geometric: bool = False,
    ) -> None:
        self.frames: list[tuple[tuple[DetectedCard, ...], dict[int, Recognition]]] = []
        self._idx = 0
        self.recognized_history: list[tuple[int, ...]] = []
        self.all_looks_calls: list[bool] = []
        self.analyze_calls = 0

        class _Rule:
            def __init__(inner_self) -> None:
                inner_self.tau = tau
                inner_self.delta = delta
                inner_self.rotation_retry = True

            def to_json(inner_self) -> dict[str, Any]:
                return {"tau": tau, "delta": delta, "rotationRetry": True}

        class _Rec:
            def __init__(inner_self) -> None:
                inner_self.rule = _Rule()
                inner_self.spatial = object() if has_spatial else None
                inner_self.geometric = object() if has_geometric else None

        self.recognizer = _Rec()

    def push_frame(self, cards: Sequence[DetectedCard], recs: Mapping[int, Recognition]) -> None:
        # Store raw (unrecognized) detection cards plus their recognitions separately.
        raw_cards = tuple(
            DetectedCard(
                index=c.index,
                box=c.box,
                score=c.score,
                cls=c.cls,
                recognition=None,
                crop=None,
                quad=c.quad,
                label=c.label,
            )
            for c in cards
        )
        self.frames.append((raw_cards, dict(recs)))

    def detect_frame(
        self,
        rgb: np.ndarray,
        name: str = "",
        source: str = "",
        t: float = 0.0,
        *,
        exclude_rects: Any = None,
        exclude_overlap: float = 0.5,
        include_dropped_boxes: bool = False,
    ) -> DetectedFrame:
        idx = min(self._idx, len(self.frames) - 1)
        raw_cards, _ = self.frames[idx]
        self._cur_idx = idx
        self._idx += 1
        h, w = rgb.shape[:2]
        return DetectedFrame(
            name=name,
            source=source,
            t=t,
            frame_width=w,
            frame_height=h,
            analysis_width=w,
            analysis_height=h,
            cards=raw_cards,
            detect_ms=1.0,
        )

    def recognize_detections(
        self,
        detected: DetectedFrame,
        *,
        indices: Any = None,
        all_looks: bool = False,
        **kwargs: Any,
    ) -> FrameResult:
        _, recs = self.frames[self._cur_idx]
        selected = (
            tuple(c.index for c in detected.cards if c.cls == DETECTOR_FACE_CLASS)
            if indices is None
            else tuple(sorted(int(i) for i in indices))
        )
        self.recognized_history.append(selected)
        self.all_looks_calls.append(bool(all_looks))
        sel_set = set(selected)
        out_cards = tuple(
            DetectedCard(
                index=c.index,
                box=c.box,
                score=c.score,
                cls=c.cls,
                recognition=recs.get(c.index) if c.index in sel_set else None,
                crop=None,
                quad=c.quad,
                label=c.label,
            )
            for c in detected.cards
        )
        return FrameResult(
            name=detected.name,
            source=detected.source,
            t=detected.t,
            frame_width=detected.frame_width,
            frame_height=detected.frame_height,
            analysis_width=detected.analysis_width,
            analysis_height=detected.analysis_height,
            cards=out_cards,
            ms=1.5,
        )

    def analyze(self, rgb: np.ndarray, **kwargs: Any) -> FrameResult:
        self.analyze_calls += 1
        det = self.detect_frame(
            rgb,
            name=str(kwargs.get("name", "")),
            source=str(kwargs.get("source", "")),
            t=float(kwargs.get("t", 0.0)),
        )
        return self.recognize_detections(det, indices=None, all_looks=bool(kwargs.get("all_looks", False)))


class _CountingSession:
    def __init__(self, session: Any) -> None:
        self._session = session
        self.batches: list[int] = []

    def get_inputs(self):
        return self._session.get_inputs()

    def get_outputs(self):
        return self._session.get_outputs()

    def run(self, outputs, feed):
        self.batches.append(len(next(iter(feed.values()))))
        return self._session.run(outputs, feed)


def _demo_catalog():
    return parse_catalog(
        {
            "game": "demo",
            "locale": "en",
            "kinds": {"landscape": []},
            "cards": [
                {"id": "C-1", "name": "Amber Kite", "kind": "unit", "art": None},
                {"id": "C-2", "name": "Cobalt Ridge", "kind": "unit", "art": None},
                {"id": "C-3", "name": "Emerald Spire", "kind": "unit", "art": None},
                {"id": "C-4", "name": "HUD Banner", "kind": "unit", "art": None},
                {"id": "UNK-1", "name": "Unknown", "kind": "unit", "art": None},
            ],
        },
        source="demo.json",
    )


# ----------------------------------------------------------------------------- geometry & all-looks


def test_preferred_look_for_angle_survives_corner_rolls_and_reversal() -> None:
    base = _rotated_quad(200.0, 200.0, 63.0, 88.0, 90.0)
    target = card_up_angle_deg(base, 0)
    assert target == pytest.approx(90.0, abs=1e-4)

    # Rolling vertices by 0, 1, 2, 3 steps or reversing winding must always recover +90 deg with ~0 err.
    for roll in range(4):
        rolled = tuple(base[(i + roll) % 4] for i in range(4))
        lk, err = preferred_look_for_angle(rolled, target)
        assert err < 1e-4
        assert card_up_angle_deg(rolled, lk) == pytest.approx(target, abs=1e-4)
        rev = tuple(reversed(rolled))
        lk_rev, err_rev = preferred_look_for_angle(rev, target)
        assert err_rev < 1e-4
        assert card_up_angle_deg(rev, lk_rev) == pytest.approx(target, abs=1e-4)


def test_choose_look_all_looks_prevents_early_exit_on_upright_hit() -> None:
    rule = AcceptRule(tau=0.62, delta=0.05, rotation_retry=True)
    upright = Look(top=0, score=0.66, margin=0.08)
    turned = [
        Look(top=0, score=0.92, margin=0.31),
        Look(top=2, score=0.41, margin=0.02),
        Look(top=3, score=0.45, margin=0.03),
    ]
    called = 0

    def _rot():
        nonlocal called
        called += 1
        return turned

    early = choose_look(upright, _rot, rule, all_looks=False)
    assert early.orientation == 0 and early.retried is False and called == 0

    full = choose_look(upright, _rot, rule, all_looks=True)
    assert full.orientation == 1 and full.retried is True and full.look.score == pytest.approx(0.92)
    assert called == 1

    # choose_among forwards all_looks; rotation_retry=False still stays on look 0.
    assert choose_among([upright, *turned], rule, all_looks=True).orientation == 1
    no_retry = AcceptRule(tau=0.62, delta=0.05, rotation_retry=False)
    assert choose_among([upright, *turned], no_retry, all_looks=True).orientation == 0


def test_recognizer_all_looks_single_batch_and_unit_embedding(tmp_path: Path, toy) -> None:
    catalog_path, art_dir = toy
    model = build_recognizer(tmp_path / "recognizer.onnx")
    bank = build_bank(tmp_path / "bank.json", model, catalog_path, art_dir)
    catalog = load_catalog(catalog_path)
    ids, rows, _ = load_bank(bank)
    session = _CountingSession(create_session(model))
    rec = Recognizer(session, ids, rows, catalog.names(), AcceptRule(tau=0.5, delta=0.01, rotation_retry=True))

    crops = [
        load_rgb(art_dir / "TOY-001.png"),
        np.ascontiguousarray(np.rot90(load_rgb(art_dir / "TOY-003.png"), 1)),
    ]
    # all_looks=True runs ONE single 4*N batch and populates unit-normalized embeddings.
    out_all = rec.recognize(crops, all_looks=True)
    assert session.batches == [8]
    assert len(out_all) == 2
    assert all(r.retried is True for r in out_all)
    assert out_all[0].card_id == "TOY-001" and out_all[0].look == 0
    assert out_all[1].card_id == "TOY-003" and out_all[1].look == 3
    for r in out_all:
        assert r.embedding is not None
        assert r.embedding.dtype == np.float32
        assert float(np.linalg.norm(r.embedding)) == pytest.approx(1.0, abs=1e-5)

    # Default all_looks=False still early-exits upright cards and populates embeddings too.
    session.batches.clear()
    out_early = rec.recognize(crops, all_looks=False)
    assert session.batches[0] == 2
    for r in out_early:
        assert r.embedding is not None
        assert float(np.linalg.norm(r.embedding)) == pytest.approx(1.0, abs=1e-5)

    # rotation_retry=False with all_looks=True runs only 1*N upright batch.
    session.batches.clear()
    rec_no_rot = Recognizer(session, ids, rows, catalog.names(), AcceptRule(tau=0.5, delta=0.01, rotation_retry=False))
    out_no_rot = rec_no_rot.recognize(crops, all_looks=True)
    assert session.batches == [2]
    assert all(r.retried is False and r.embedding is not None for r in out_no_rot)


def test_pipeline_detect_frame_and_recognize_detections_parity_and_subset(tmp_path: Path, toy) -> None:
    toy_dir = tmp_path / "toy-pipe"
    toy_dir.mkdir()
    setup = ToySetup(toy_dir, *toy)
    catalog = load_catalog(setup.catalog)
    rule = load_accept(setup.accept)
    det = Pipeline.open(setup.detector, setup.recognizer, setup.bank, catalog, rule, intra_op_threads=1).detector
    ids, rows, _ = load_bank(setup.bank)
    counting_sess = _CountingSession(create_session(setup.recognizer, intra_op_threads=1))
    rec = Recognizer(counting_sess, ids, rows, catalog.names(), rule)
    pipe = Pipeline(det, rec)

    full = pipe.analyze(setup.frame, name="scene.png", source="mem", t=1.25, include_dropped_boxes=True)
    counting_sess.batches.clear()

    detected = pipe.detect_frame(setup.frame, name="scene.png", source="mem", t=1.25, include_dropped_boxes=True)
    assert counting_sess.batches == []  # detect_frame never runs recognizer
    assert len(detected.cards) == len(full.cards)
    assert all(c.recognition is None and c.crop is None for c in detected.cards)

    # Full indices=None matches analyze() exactly.
    split_full = pipe.recognize_detections(detected)
    assert [(c.box, c.cls, c.recognition) for c in split_full.cards] == [
        (c.box, c.cls, c.recognition) for c in full.cards
    ]
    assert split_full.dropped_boxes == full.dropped_boxes

    # Empty indices runs ZERO recognizer calls and crops nothing.
    counting_sess.batches.clear()
    empty = pipe.recognize_detections(detected, indices=())
    assert counting_sess.batches == []
    assert all(c.recognition is None and c.crop is None for c in empty.cards)

    # Subset indices recognizes ONLY requested face index.
    counting_sess.batches.clear()
    subset = pipe.recognize_detections(detected, indices=(0,), all_looks=True)
    assert counting_sess.batches == [4]
    assert subset.cards[0].recognition is not None and subset.cards[0].recognition.card_id == "TOY-001"
    assert all(c.recognition is None for c in subset.cards[1:])

    # Verify _cut preserves unscaled dropped boxes on a 2560x1440 resized frame (no double-scaling).
    wide = np.zeros((1440, 2560, 3), dtype=np.uint8)
    tiny_det = Detection(10.0, 20.0, 10.0, 10.0, 0.9, 0)  # too_small (< 24 px)

    class _OneDet:
        def look(self, _rgb):
            return [tiny_det], 0.9

    wide_pipe = Pipeline(_OneDet(), rec)  # type: ignore[arg-type]
    cut = wide_pipe._cut(wide, include_dropped_boxes=True)
    res_cut = cut.result({}, {}, "w", "s", 0.0, 0.0)
    res_an = wide_pipe.analyze(wide, name="w", source="s", t=0.0, include_dropped_boxes=True)
    assert res_cut.dropped_boxes == res_an.dropped_boxes
    assert res_cut.dropped_boxes[0].box[0] == pytest.approx(10.0 * (2560 / 1920), abs=1e-4)


# ----------------------------------------------------------------------------- TrackGate core invariants


def test_track_gate_skips_stationary_locked_survives_180_quad_roll_and_matches_ungated() -> None:
    rgb = _textured_frame()
    q_left = _rotated_quad(180.0, 180.0, 63.0, 88.0, 90.0)
    q_left_rolled = (q_left[2], q_left[3], q_left[0], q_left[1])  # 180-deg vertex roll!
    q_right = _rotated_quad(460.0, 180.0, 63.0, 88.0, -90.0)

    def _run(gated: bool) -> tuple[str, _SplitScriptedPipeline, TrackGate, list[int | None]]:
        pipe = _SplitScriptedPipeline()
        for f in range(6):
            rolled = f in (2, 3, 4)
            ql = q_left_rolled if rolled else q_left
            c0 = DetectedCard(index=0, box=_aabb(ql), score=0.95, cls=0, quad=ql)
            c1 = DetectedCard(index=1, box=_aabb(q_right), score=0.95, cls=0, quad=q_right)
            # When quad vertices roll 180 deg, true look flips 0 -> 2 so physical angle stays +90 deg.
            r0 = _make_rec("C-1", "Amber Kite", look=2 if rolled else 0, emb_axis=1)
            r1 = _make_rec("C-2", "Cobalt Ridge", look=0, emb_axis=2)
            pipe.push_frame((c0, c1), {0: r0, 1: r1})

        bcfg = BoardGraphConfig(tau_single=0.62, delta_single=0.05)
        board = BoardGraph(bcfg)
        gate = TrackGate(TrackGateConfig(enabled=gated, all_looks=True))
        state = TableStateV2(TableLayout.preset("2p_lr"), config=TableStateConfig(session_id="parity", emit_snapshots=False))
        evs = []
        left_orientations: list[int | None] = []
        for f in range(6):
            t_sec = f * 0.5
            tracked = analyze_tracked_frame(
                pipe,
                rgb,
                t_sec=t_sec,
                live_tracks=board.live_track_views(),
                board_config=bcfg,
                gate=gate,
                all_looks=True,
            )
            left_orientations.append(tracked.observations[0].orientation)
            bs = board.step(t_sec, tracked.observations, frame_rgb=rgb, frame_size=(640, 360))
            gate.observe_step(
                bs,
                tracked.observations,
                t_sec=t_sec,
                rgb=rgb,
                recognized_indices=tracked.recognized_indices,
                frame_stats=tracked.stats,
            )
            evs.extend(state.step(bs, frame_size=(640, 360)).events)
        return events_to_jsonl(evs), pipe, gate, left_orientations

    ref_jsonl, ref_pipe, _, ref_orients = _run(False)
    gated_jsonl, gated_pipe, gate, gated_orients = _run(True)

    assert gated_jsonl == ref_jsonl
    # Carried observations recover look=2 geometrically across multi-frame 180-deg corner rolls.
    assert gated_orients == [0, 0, 2, 2, 2, 0]
    assert gated_orients == ref_orients
    # Frame 0 embeds both cards; frames 1..5 skip both cards completely (including rolled frames 2..4!).
    assert gated_pipe.recognized_history == [(0, 1), (), (), (), (), ()]
    assert gated_pipe.all_looks_calls == [True, True, True, True, True, True]
    assert ref_pipe.analyze_calls == 6
    st = gate.stats()
    assert st.faces_detected == 12
    assert st.faces_embedded == 2
    assert st.faces_skipped_locked == 10
    assert st.skip_rate == pytest.approx(10 / 12, abs=1e-4)


def test_track_gate_reembeds_on_patch_change_180_flip_rotation_drift_and_flat_swap() -> None:
    rgb_base = _textured_frame()
    q0 = _rotated_quad(200.0, 180.0, 63.0, 88.0, 0.0)
    b0 = _aabb(q0)
    x0, y0, bw, bh = (int(b0[0]), int(b0[1]), int(b0[2]), int(b0[3]))

    # 1. Exact same box with 180-deg flipped pixels -> patch MAD/NCC forces immediate re-embed.
    rgb_flip = rgb_base.copy()
    rgb_flip[y0 : y0 + bh, x0 : x0 + bw] = np.rot90(rgb_base[y0 : y0 + bh, x0 : x0 + bw], 2)

    # 2. Exact same box painted solid uniform color (flat replacement) -> ncc=0 forces re-embed.
    rgb_flat = rgb_base.copy()
    mean_col = rgb_base[y0 : y0 + bh, x0 : x0 + bw].mean(axis=(0, 1)).astype(np.uint8)
    rgb_flat[y0 : y0 + bh, x0 : x0 + bw] = mean_col

    bcfg = BoardGraphConfig(tau_single=0.62, delta_single=0.05)
    board = BoardGraph(bcfg)
    gate = TrackGate(TrackGateConfig(enabled=True, all_looks=True))
    pipe = _SplitScriptedPipeline()

    # Frame 0: initial lock
    # Frame 1: unchanged -> skip
    # Frame 2: 180-deg pixel flip in place -> MUST re-embed
    # Frame 3: back to rgb_base with 20-deg rotation -> MUST re-embed
    # Frame 4: back to rgb_base steady at q0 -> locks fresh anchor at q0
    # Frame 5: flat color swap -> MUST re-embed
    q_rot20 = _rotated_quad(200.0, 180.0, 63.0, 88.0, 20.0)
    seq = [
        (0.0, rgb_base, q0),
        (0.5, rgb_base, q0),
        (1.0, rgb_flip, q0),
        (1.5, rgb_base, q_rot20),
        (2.0, rgb_base, q0),
        (2.5, rgb_base, q0),
        (3.0, rgb_flat, q0),
    ]
    for _t, _img, q in seq:
        pipe.push_frame((DetectedCard(index=0, box=_aabb(q), score=0.95, cls=0, quad=q),), {0: _make_rec("C-1", "Amber Kite")})

    for t_sec, img, _q in seq:
        tracked = analyze_tracked_frame(
            pipe,
            img,
            t_sec=t_sec,
            live_tracks=board.live_track_views(),
            board_config=bcfg,
            gate=gate,
        )
        bs = board.step(t_sec, tracked.observations, frame_rgb=img, frame_size=(640, 360))
        gate.observe_step(
            bs,
            tracked.observations,
            t_sec=t_sec,
            rgb=img,
            recognized_indices=tracked.recognized_indices,
            frame_stats=tracked.stats,
        )

    assert pipe.recognized_history[0] == (0,)  # initial
    assert pipe.recognized_history[1] == ()    # stationary skip
    assert pipe.recognized_history[2] == (0,)  # 180-deg pixel flip caught!
    assert pipe.recognized_history[3] == (0,)  # 20-deg rotation caught!
    assert pipe.recognized_history[6] == (0,)  # flat texture swap caught!

    # Cumulative drift check: tiny 2.5 px steps (frame-to-frame IoU ~0.94 > 0.90) eventually drop below 0.90 vs anchor.
    board2 = BoardGraph(bcfg)
    gate2 = TrackGate(TrackGateConfig(enabled=True, min_quad_iou=0.90, max_patch_mad=255.0, min_patch_ncc=-1.0))
    pipe2 = _SplitScriptedPipeline()
    for step_i in range(6):
        q_step = _rotated_quad(200.0 + step_i * 2.5, 180.0, 63.0, 88.0, 0.0)
        pipe2.push_frame((DetectedCard(index=0, box=_aabb(q_step), score=0.95, cls=0, quad=q_step),), {0: _make_rec("C-1", "Amber Kite")})
    for step_i in range(6):
        t_sec = step_i * 0.5
        tracked = analyze_tracked_frame(
            pipe2,
            rgb_base,
            t_sec=t_sec,
            live_tracks=board2.live_track_views(),
            board_config=bcfg,
            gate=gate2,
        )
        bs = board2.step(t_sec, tracked.observations, frame_rgb=rgb_base, frame_size=(640, 360))
        gate2.observe_step(
            bs,
            tracked.observations,
            t_sec=t_sec,
            rgb=rgb_base,
            recognized_indices=tracked.recognized_indices,
            frame_stats=tracked.stats,
        )
    # Frame 0 embeds; frame 1 skips (shift 2.5px -> IoU ~0.92); by frame 2/3 cumulative shift exceeds anchor IoU 0.90!
    assert pipe2.recognized_history[0] == (0,)
    assert pipe2.recognized_history[1] == ()
    assert any(h == (0,) for h in pipe2.recognized_history[2:])


def test_track_gate_challenger_invalidates_anchor_and_allows_lock_break() -> None:
    rgb = _textured_frame()
    q = _rotated_quad(200.0, 180.0, 63.0, 88.0, 0.0)
    bcfg = BoardGraphConfig(tau_single=0.62, delta_single=0.05)
    board = BoardGraph(bcfg)
    gate = TrackGate(TrackGateConfig(enabled=True, heartbeat_sec=1.0, hard_heartbeat_sec=2.0))
    pipe = _SplitScriptedPipeline()

    # Use a similar embedding (cos ~ 0.70 >= 0.56) so BoardGraph's Z-Stack gate does NOT split
    # into a new track; instead track 1 enters challenger_streak 1 -> 2 -> 3 and breaks in place.
    v1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.70, 0.7141428, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    rec_c1 = _make_rec("C-1", "Amber Kite")
    rec_c1 = Recognition(
        name=rec_c1.name, card_id=rec_c1.card_id, top_id=rec_c1.top_id, top_name=rec_c1.top_name,
        similarity=rec_c1.similarity, margin=rec_c1.margin, look=0, retried=True,
        tau_passed=True, accepted=True, top_k=rec_c1.top_k, embedding=v1,
    )
    rec_c2 = _make_rec("C-2", "Cobalt Ridge")
    rec_c2 = Recognition(
        name=rec_c2.name, card_id=rec_c2.card_id, top_id=rec_c2.top_id, top_name=rec_c2.top_name,
        similarity=rec_c2.similarity, margin=rec_c2.margin, look=0, retried=True,
        tau_passed=True, accepted=True, top_k=rec_c2.top_k, embedding=v2,
    )

    # Frame 0 (t=0.0): locks track 1 -> C-1.
    # Frame 1 (t=0.5): skips.
    # Frame 2 (t=1.2): heartbeat runs, sees C-2 (challenger_streak=1) -> MUST invalidate anchor!
    # Frame 3 (t=1.5): MUST NOT skip (challenger_streak=2).
    # Frame 4 (t=1.8): MUST NOT skip (challenger_streak=3, dt=0.6 >= 0.4 -> breaks track 1 lock to C-2!).
    # Frame 5 (t=2.1): track 1 now locked to C-2 with fresh anchor -> skips cleanly!
    times = [0.0, 0.5, 1.2, 1.5, 1.8, 2.1]
    recs = [rec_c1, rec_c1, rec_c2, rec_c2, rec_c2, rec_c2]
    for r in recs:
        pipe.push_frame((DetectedCard(index=0, box=_aabb(q), score=0.95, cls=0, quad=q),), {0: r})

    first_track_id: str | None = None
    last_step = None
    for t_sec in times:
        tracked = analyze_tracked_frame(
            pipe,
            rgb,
            t_sec=t_sec,
            live_tracks=board.live_track_views(),
            board_config=bcfg,
            gate=gate,
        )
        last_step = board.step(t_sec, tracked.observations, frame_rgb=rgb, frame_size=(640, 360))
        if first_track_id is None:
            first_track_id = last_step.tracks[0].track_id
        gate.observe_step(
            last_step,
            tracked.observations,
            t_sec=t_sec,
            rgb=rgb,
            recognized_indices=tracked.recognized_indices,
            frame_stats=tracked.stats,
        )

    assert pipe.recognized_history == [(0,), (), (0,), (0,), (0,), ()]
    assert last_step is not None
    assert len(last_step.tracks) == 1
    assert last_step.tracks[0].track_id == first_track_id
    assert last_step.tracks[0].locked_card_id == "C-2"


def test_track_gate_staggered_heartbeat_and_hard_ceiling() -> None:
    rgb = _textured_frame()
    quads = [
        _rotated_quad(120.0, 180.0, 63.0, 88.0, 0.0),
        _rotated_quad(300.0, 180.0, 63.0, 88.0, 0.0),
        _rotated_quad(480.0, 180.0, 63.0, 88.0, 0.0),
    ]
    bcfg = BoardGraphConfig(tau_single=0.62, delta_single=0.05)
    board = BoardGraph(bcfg)
    gate = TrackGate(
        TrackGateConfig(
            enabled=True,
            heartbeat_sec=4.0,
            hard_heartbeat_sec=10.0,
            max_heartbeats_per_frame=1,
        )
    )
    pipe = _SplitScriptedPipeline()

    # Times: 0.0 (cold start, all 3), 2.0 (skip all), 4.5 (staggered #0), 5.0 (staggered #1),
    #        5.5 (staggered #2), 6.0 (all fresh, skip all).
    # Note: keep dt <= discontinuity_forward_sec (5.0s) so tracks don't reset.
    times = [0.0, 2.0, 4.5, 5.0, 5.5, 6.0]
    for _ in times:
        cards = tuple(DetectedCard(index=i, box=_aabb(quads[i]), score=0.95, cls=0, quad=quads[i]) for i in range(3))
        recs = {i: _make_rec(f"C-{i + 1}", f"Card {i + 1}", emb_axis=i) for i in range(3)}
        pipe.push_frame(cards, recs)

    hb_counts = []
    for t_sec in times:
        tracked = analyze_tracked_frame(
            pipe,
            rgb,
            t_sec=t_sec,
            live_tracks=board.live_track_views(),
            board_config=bcfg,
            gate=gate,
        )
        hb_counts.append(tracked.stats.heartbeats_run)
        bs = board.step(t_sec, tracked.observations, frame_rgb=rgb, frame_size=(640, 360))
        gate.observe_step(
            bs,
            tracked.observations,
            t_sec=t_sec,
            rgb=rgb,
            recognized_indices=tracked.recognized_indices,
            frame_stats=tracked.stats,
        )

    assert pipe.recognized_history == [(0, 1, 2), (), (0,), (1,), (2,), ()]
    assert hb_counts == [0, 0, 1, 1, 1, 0]
    assert gate.stats().heartbeats_run == 3


def test_track_gate_discontinuity_hand_reemerge_unmatched_overlap_and_roi_skip() -> None:
    rgb = _textured_frame()
    q_tbl = _rotated_quad(180.0, 180.0, 63.0, 88.0, 0.0)
    q_hud = _rotated_quad(590.0, 180.0, 63.0, 88.0, 0.0)  # strictly outside table_roi x <= 0.80 (512 px)
    q_hand = _rotated_quad(180.0, 180.0, 110.0, 120.0, 0.0)  # covers q_tbl
    q_new = _rotated_quad(195.0, 185.0, 63.0, 88.0, 0.0)  # unmatched detection overlapping q_tbl

    bcfg = BoardGraphConfig(tau_single=0.62, delta_single=0.05, discontinuity_forward_sec=5.0)
    board = BoardGraph(bcfg)
    gate = TrackGate(TrackGateConfig(enabled=True))
    pipe = _SplitScriptedPipeline()

    # Frame 0 (t=0.0): table card + outside-ROI HUD card -> embeds table card ONLY, skips HUD!
    # Frame 1 (t=0.5): hand covers table card -> skips locked occluded card!
    # Frame 2 (t=1.0): hand leaves, untouched RGB -> skips re-emerge cleanly!
    # Frame 3 (t=1.5): hand covers again -> skips locked occluded!
    # Frame 4 (t=2.0): hand leaves, card pixels swapped -> MUST re-embed!
    # Frame 5 (t=2.5): unmatched overlapping card lands on table card -> MUST re-embed BOTH!
    # Frame 6 (t=20.0): forward discontinuity -> clears anchors and MUST re-embed table card!
    rgb_swapped = rgb.copy()
    bx, by, bw, bh = (int(v) for v in _aabb(q_tbl))
    rgb_swapped[by : by + bh, bx : bx + bw] = 255 - rgb[by : by + bh, bx : bx + bw]

    frames_spec = [
        (
            0.0,
            rgb,
            (
                DetectedCard(index=0, box=_aabb(q_tbl), score=0.95, cls=0, quad=q_tbl),
                DetectedCard(index=1, box=_aabb(q_hud), score=0.95, cls=0, quad=q_hud),
            ),
            {0: _make_rec("C-1", "Amber Kite"), 1: _make_rec("C-4", "HUD Banner")},
        ),
        (
            0.5,
            rgb,
            (
                DetectedCard(index=0, box=_aabb(q_tbl), score=0.95, cls=0, quad=q_tbl),
                DetectedCard(index=1, box=_aabb(q_hand), score=0.92, cls=DETECTOR_HAND_CLASS, quad=q_hand),
            ),
            {0: _make_rec("C-1", "Amber Kite")},
        ),
        (
            1.0,
            rgb,
            (DetectedCard(index=0, box=_aabb(q_tbl), score=0.95, cls=0, quad=q_tbl),),
            {0: _make_rec("C-1", "Amber Kite")},
        ),
        (
            1.5,
            rgb,
            (
                DetectedCard(index=0, box=_aabb(q_tbl), score=0.95, cls=0, quad=q_tbl),
                DetectedCard(index=1, box=_aabb(q_hand), score=0.92, cls=DETECTOR_HAND_CLASS, quad=q_hand),
            ),
            {0: _make_rec("C-1", "Amber Kite")},
        ),
        (
            2.0,
            rgb_swapped,
            (DetectedCard(index=0, box=_aabb(q_tbl), score=0.95, cls=0, quad=q_tbl),),
            {0: _make_rec("C-1", "Amber Kite")},
        ),
        (
            2.5,
            rgb_swapped,
            (
                DetectedCard(index=0, box=_aabb(q_tbl), score=0.95, cls=0, quad=q_tbl),
                DetectedCard(index=1, box=_aabb(q_new), score=0.95, cls=0, quad=q_new),
            ),
            {0: _make_rec("C-1", "Amber Kite"), 1: _make_rec("C-2", "Cobalt Ridge", emb_axis=2)},
        ),
        (
            20.0,
            rgb_swapped,
            (DetectedCard(index=0, box=_aabb(q_tbl), score=0.95, cls=0, quad=q_tbl),),
            {0: _make_rec("C-1", "Amber Kite")},
        ),
    ]
    for _t, _img, cards, recs in frames_spec:
        pipe.push_frame(cards, recs)

    roi = (0.0, 0.0, 0.80, 1.0)
    for t_sec, img, _cards, _recs in frames_spec:
        tracked = analyze_tracked_frame(
            pipe,
            img,
            t_sec=t_sec,
            live_tracks=board.live_track_views(),
            board_config=bcfg,
            gate=gate,
            table_roi=roi,
        )
        bs = board.step(t_sec, tracked.observations, frame_rgb=img, frame_size=(640, 360))
        gate.observe_step(
            bs,
            tracked.observations,
            t_sec=t_sec,
            rgb=img,
            recognized_indices=tracked.recognized_indices,
            frame_stats=tracked.stats,
        )

    assert pipe.recognized_history[0] == (0,)      # HUD index 1 skipped by ROI
    assert pipe.recognized_history[1] == ()        # hand-covered locked track skipped
    assert pipe.recognized_history[2] == ()        # untouched hand re-emerge skipped
    assert pipe.recognized_history[3] == ()        # hand-covered again
    assert pipe.recognized_history[4] == (0,)      # swapped pixels on re-emerge caught!
    assert pipe.recognized_history[5] == (0, 1)    # unmatched overlapping detection blocks skip on both!
    assert pipe.recognized_history[6] == (0,)      # discontinuity forces fresh embed!
    assert gate.stats().faces_skipped_roi == 1


def test_track_gate_unlocked_cooldown_and_config_validation() -> None:
    rgb = _textured_frame()
    q = _rotated_quad(200.0, 180.0, 63.0, 88.0, 0.0)
    bcfg = BoardGraphConfig(tau_single=0.62, delta_single=0.05)
    board = BoardGraph(bcfg)
    gate = TrackGate(
        TrackGateConfig(
            enabled=True,
            min_embeds_before_unlocked_cooldown=3,
            unlocked_retry_sec=5.0,
        )
    )
    pipe = _SplitScriptedPipeline()
    unlk_rec = _make_rec(None, None, top_id="UNK-1", top_name="Unknown", sim=0.42, margin=0.01, accepted=False)
    for _ in range(6):
        pipe.push_frame((DetectedCard(index=0, box=_aabb(q), score=0.95, cls=0, quad=q),), {0: unlk_rec})

    for f in range(6):
        if f == 4:
            gate.invalidate_unlocked()
        t_sec = f * 0.5
        tracked = analyze_tracked_frame(
            pipe,
            rgb,
            t_sec=t_sec,
            live_tracks=board.live_track_views(),
            board_config=bcfg,
            gate=gate,
        )
        bs = board.step(t_sec, tracked.observations, frame_rgb=rgb, frame_size=(640, 360))
        gate.observe_step(
            bs,
            tracked.observations,
            t_sec=t_sec,
            rgb=rgb,
            recognized_indices=tracked.recognized_indices,
            frame_stats=tracked.stats,
        )

    # Frames 0, 1, 2 embed (count reaches 3); Frame 3 enters cooldown (skip);
    # invalidate_unlocked() forces Frame 4 to re-embed; Frame 5 continues counting from 1.
    assert pipe.recognized_history[:5] == [(0,), (0,), (0,), (), (0,)]
    assert gate.stats().faces_skipped_unlocked == 1

    # Config validation rejects bad values.
    for kwargs in (
        {"min_quad_iou": float("nan")},
        {"match_min_iou": 0.0},
        {"min_quad_iou": 0.80, "match_min_iou": 0.85},
        {"reemerge_min_quad_iou": 0.85, "min_quad_iou": 0.90},
        {"max_axis_diff_deg": 0.0},
        {"reemerge_max_axis_diff_deg": 20.0, "max_axis_diff_deg": 15.0},
        {"heartbeat_sec": 0.0},
        {"heartbeat_sec": 10.0, "hard_heartbeat_sec": 5.0},
        {"max_heartbeats_per_frame": -1},
        {"min_embeds_before_unlocked_cooldown": 0},
        {"unlocked_retry_sec": 0.0},
    ):
        with pytest.raises(ValueError):
            TrackGateConfig(**kwargs)


# ----------------------------------------------------------------------------- CLI & Bridge integration


def test_events_cli_track_gate_and_threads_flags_and_deterministic_summary(monkeypatch, tmp_path: Path, capsys) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    rgb = _textured_frame()
    q_left = _rotated_quad(180.0, 180.0, 63.0, 88.0, 90.0)
    q_right = _rotated_quad(460.0, 180.0, 63.0, 88.0, -90.0)

    # Invalid --threads fails fast.
    assert cli.main(["events", str(video), "--release", "demo", "--threads", "0"]) == 1
    assert "--threads" in capsys.readouterr().err
    assert cli.main(["events", str(video), "--release", "demo", "--threads", "99"]) == 1
    assert "--threads" in capsys.readouterr().err

    def _fake_read_video(path, every=1.0, image_format="jpg"):
        for idx in range(4):
            yield Frame(name=f"f{idx}.jpg", source=str(path), t=idx * every, rgb=rgb)

    captured_threads: list[int] = []
    created_pipes: list[_SplitScriptedPipeline] = []

    def _fake_load_registry(**kwargs):
        captured_threads.append(int(kwargs.get("intra_op_threads", -1)))
        p = _SplitScriptedPipeline()
        for _ in range(4):
            p.push_frame(
                (
                    DetectedCard(index=0, box=_aabb(q_left), score=0.95, cls=0, quad=q_left),
                    DetectedCard(index=1, box=_aabb(q_right), score=0.95, cls=0, quad=q_right),
                ),
                {0: _make_rec("C-1", "Amber Kite", emb_axis=1), 1: _make_rec("C-2", "Cobalt Ridge", emb_axis=2)},
            )
        created_pipes.append(p)
        slot = GameSlot(
            game="demo",
            display_name="Demo TCG",
            source_kind="pack",
            catalog=_demo_catalog(),
            pipeline=p,  # type: ignore[arg-type]
            lock=threading.Lock(),
            detector_name="det.onnx",
            recognizer_name="rec.onnx",
        )
        return ServeRegistry([slot])

    monkeypatch.setattr(events_cli, "read_video", _fake_read_video)
    monkeypatch.setattr(events_cli, "load_registry", _fake_load_registry)

    out_gated = tmp_path / "gated.jsonl"
    sum_gated = tmp_path / "gated-summary.json"
    out_ungated = tmp_path / "ungated.jsonl"
    sum_ungated = tmp_path / "ungated-summary.json"

    assert cli.main(["events", str(video), "--release", "demo", "--layout", "2p_lr", "--threads", "4", "--out", str(out_gated), "--summary", str(sum_gated)]) == 0
    assert cli.main(["events", str(video), "--release", "demo", "--layout", "2p_lr", "--threads", "2", "--no-track-gate", "--out", str(out_ungated), "--summary", str(sum_ungated)]) == 0

    assert captured_threads == [4, 2]
    assert hashlib.sha256(out_gated.read_bytes()).hexdigest() == hashlib.sha256(out_ungated.read_bytes()).hexdigest()
    assert created_pipes[0].recognized_history == [(0, 1), (), (), ()]
    assert created_pipes[1].analyze_calls == 4

    sg = json.loads(sum_gated.read_text(encoding="utf-8"))
    su = json.loads(sum_ungated.read_text(encoding="utf-8"))
    assert sg["trackGate"]["enabled"] is True
    assert sg["trackGate"]["facesDetected"] == 8
    assert sg["trackGate"]["facesEmbedded"] == 2
    assert sg["trackGate"]["facesSkippedLocked"] == 6
    assert su["trackGate"]["enabled"] is False
    assert su["trackGate"]["facesEmbedded"] == 8
    assert su["trackGate"]["facesSkipped"] == 0


def test_bridge_state_track_gate_skip_reset_config_invalidation_and_cli_threads(capsys) -> None:
    # Bridge CLI rejects bad --threads.
    assert cli.main(["bridge", "--release", "demo", "--threads", "0"]) == 1
    assert "--threads" in capsys.readouterr().err

    rgb = _textured_frame()
    q1 = _rotated_quad(180.0, 180.0, 63.0, 88.0, 90.0)
    q2 = _rotated_quad(460.0, 180.0, 63.0, 88.0, -90.0)

    pipe = _SplitScriptedPipeline()
    unlk = _make_rec(None, None, top_id="UNK-1", top_name="Unknown", sim=0.40, margin=0.01, accepted=False)
    for _ in range(7):
        pipe.push_frame(
            (
                DetectedCard(index=0, box=_aabb(q1), score=0.95, cls=0, quad=q1),
                DetectedCard(index=1, box=_aabb(q2), score=0.95, cls=0, quad=q2),
            ),
            {0: _make_rec("C-1", "Amber Kite", emb_axis=1), 1: unlk},
        )
    slot = GameSlot(
        game="demo",
        display_name="Demo TCG",
        source_kind="pack",
        catalog=_demo_catalog(),
        pipeline=pipe,  # type: ignore[arg-type]
        lock=threading.Lock(),
        detector_name="det.onnx",
        recognizer_name="rec.onnx",
    )
    state = BridgeState(
        slot,
        config=BridgeConfig(
            layout="2p_lr",
            min_consensus_obs=2,
            track_gate=True,
            track_gate_config=TrackGateConfig(min_embeds_before_unlocked_cooldown=2),
        ),
    )

    state.process_frame(rgb, t_sec=0.0)  # embeds both (0, 1)
    state.process_frame(rgb, t_sec=0.5)  # skips locked 0, embeds unlocked 1 (count=2)
    state.process_frame(rgb, t_sec=1.0)  # skips BOTH (0 locked, 1 unlocked cooldown)!
    assert pipe.recognized_history == [(0, 1), (1,), ()]

    # Updating deck_prior invalidates unlocked cooldown without touching locked anchor.
    state.update_config(deck_prior=["C-2"])
    state.process_frame(rgb, t_sec=1.5)  # skips locked 0, re-embeds unlocked 1!
    assert pipe.recognized_history[-1] == (1,)

    # reset_tracking() clears anchors so next frame re-embeds everything.
    state.reset_tracking()
    state.process_frame(rgb, t_sec=2.0)
    assert pipe.recognized_history[-1] == (0, 1)

    health = state.health()
    assert health["trackGate"]["enabled"] is True
    assert health["trackGate"]["allLooks"] is True
    assert health["trackGate"]["facesSkipped"] >= 4
    assert health["trackGate"]["meanFrameMs"] >= 0.0


def _isoluminant_color_swap(rgb: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    """Swap R and B inside ``box`` while adjusting G to hold BT.601 luma nearly constant."""
    out = rgb.copy()
    x0, y0, bw, bh = (int(v) for v in box)
    roi = out[y0 : y0 + bh, x0 : x0 + bw].astype(np.float32)
    r, g, b = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    # Keep 0.299*R' + 0.587*G' + 0.114*B' == 0.299*R + 0.587*G + 0.114*B with R'=B, B'=R.
    g_new = np.clip(g + ((0.299 - 0.114) * (r - b)) / 0.587, 0.0, 255.0)
    out[y0 : y0 + bh, x0 : x0 + bw, 0] = np.clip(b, 0.0, 255.0).astype(np.uint8)
    out[y0 : y0 + bh, x0 : x0 + bw, 1] = g_new.astype(np.uint8)
    out[y0 : y0 + bh, x0 : x0 + bw, 2] = np.clip(r, 0.0, 255.0).astype(np.uint8)
    return out


def test_track_gate_visible_patch_check_catches_isoluminant_color_swap() -> None:
    rgb_base = _textured_frame()
    q0 = _rotated_quad(200.0, 180.0, 63.0, 88.0, 0.0)
    b0 = _aabb(q0)
    rgb_iso = _isoluminant_color_swap(rgb_base, b0)

    bcfg = BoardGraphConfig(tau_single=0.62, delta_single=0.05)
    # Prove luma motion stays well below motion_hand_thresh so only the VISIBLE RGB patch guard fires.
    motion = _box_motion_luma(b0, _rgb_to_luma(rgb_base), _rgb_to_luma(rgb_iso))
    assert motion < bcfg.motion_hand_thresh * 0.5

    board = BoardGraph(bcfg)
    gate = TrackGate(TrackGateConfig(enabled=True))
    pipe = _SplitScriptedPipeline()
    for _ in range(3):
        pipe.push_frame((DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),), {0: _make_rec("C-1", "Amber Kite")})

    for idx, img in enumerate((rgb_base, rgb_base, rgb_iso)):
        t_sec = idx * 0.5
        tracked = analyze_tracked_frame(
            pipe,
            img,
            t_sec=t_sec,
            live_tracks=board.live_track_views(),
            board_config=bcfg,
            gate=gate,
        )
        bs = board.step(t_sec, tracked.observations, frame_rgb=img, frame_size=(640, 360))
        gate.observe_step(
            bs,
            tracked.observations,
            t_sec=t_sec,
            rgb=img,
            recognized_indices=tracked.recognized_indices,
            frame_stats=tracked.stats,
        )

    assert pipe.recognized_history == [(0,), (), (0,)]


def test_track_gate_weak_challenger_pops_anchor_even_with_zero_streak() -> None:
    rgb_base = _textured_frame()
    q0 = _rotated_quad(200.0, 180.0, 63.0, 88.0, 0.0)
    b0 = _aabb(q0)
    rgb_iso = _isoluminant_color_swap(rgb_base, b0)

    bcfg = BoardGraphConfig(tau_single=0.62, delta_single=0.05)
    board = BoardGraph(bcfg)
    gate = TrackGate(TrackGateConfig(enabled=True, heartbeat_sec=10.0, hard_heartbeat_sec=20.0))
    pipe = _SplitScriptedPipeline()

    # Frame 0: clean lock C-1 on rgb_base.
    # Frame 1: isoluminant RGB change triggers VISIBLE embed returning weak mismatch C-2
    #          (below challenger thresholds so challenger_streak stays 0, yet observed_matches_lock=False).
    # Frame 2: returns to original rgb_base well below heartbeat_sec -> MUST still re-embed because
    #          Frame 1 popped the stale anchor.
    weak_mismatch = _make_rec(None, None, top_id="C-2", top_name="Cobalt Ridge", sim=0.45, margin=0.01, accepted=False)
    pipe.push_frame((DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),), {0: _make_rec("C-1", "Amber Kite")})
    pipe.push_frame((DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),), {0: weak_mismatch})
    pipe.push_frame((DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),), {0: _make_rec("C-1", "Amber Kite")})

    for idx, img in enumerate((rgb_base, rgb_iso, rgb_base)):
        t_sec = idx * 0.5
        tracked = analyze_tracked_frame(
            pipe,
            img,
            t_sec=t_sec,
            live_tracks=board.live_track_views(),
            board_config=bcfg,
            gate=gate,
        )
        bs = board.step(t_sec, tracked.observations, frame_rgb=img, frame_size=(640, 360))
        if idx == 1:
            assert bs.tracks[0].observed_matches_lock is False
            assert board.live_track_views()[0].challenger_streak == 0
        gate.observe_step(
            bs,
            tracked.observations,
            t_sec=t_sec,
            rgb=img,
            recognized_indices=tracked.recognized_indices,
            frame_stats=tracked.stats,
        )

    assert pipe.recognized_history == [(0,), (0,), (0,)]


def test_track_gate_backward_seek_discontinuity_below_heartbeat_clears_anchors() -> None:
    rgb = _textured_frame()
    q0 = _rotated_quad(200.0, 180.0, 63.0, 88.0, 0.0)
    b0 = _aabb(q0)
    bcfg = BoardGraphConfig(tau_single=0.62, delta_single=0.05)
    board = BoardGraph(bcfg)
    gate = TrackGate(TrackGateConfig(enabled=True, heartbeat_sec=8.0, hard_heartbeat_sec=20.0))
    pipe = _SplitScriptedPipeline()
    for _ in range(3):
        pipe.push_frame((DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),), {0: _make_rec("C-1", "Amber Kite")})

    for t_sec in (1.0, 1.5):
        tracked = analyze_tracked_frame(
            pipe,
            rgb,
            t_sec=t_sec,
            live_tracks=board.live_track_views(),
            board_config=bcfg,
            gate=gate,
        )
        bs = board.step(t_sec, tracked.observations, frame_rgb=rgb, frame_size=(640, 360))
        gate.observe_step(
            bs,
            tracked.observations,
            t_sec=t_sec,
            rgb=rgb,
            recognized_indices=tracked.recognized_indices,
            frame_stats=tracked.stats,
        )

    assert pipe.recognized_history == [(0,), ()]
    # Backward seek to t=0.5 (age=0.0 << heartbeat_sec=8.0) must clear anchors inside select_for_recognition.
    det = DetectedFrame(
        name="seek",
        source="mem",
        t=0.5,
        frame_width=640,
        frame_height=360,
        analysis_width=640,
        analysis_height=360,
        cards=(DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),),
        detect_ms=1.0,
    )
    decision = gate.select_for_recognition(
        det,
        t_sec=0.5,
        rgb=rgb,
        live_tracks=board.live_track_views(),
        board_config=bcfg,
    )
    assert decision.recognize_indices == (0,)
    assert decision.carried_observations == {}


def test_track_gate_unmatched_overlap_blocks_skip_on_unchanged_rgb() -> None:
    rgb = _textured_frame()
    q_tbl = _rotated_quad(200.0, 180.0, 63.0, 88.0, 0.0)
    q_new = _rotated_quad(215.0, 185.0, 63.0, 88.0, 0.0)  # overlaps q_tbl >= 0.30, unmatched detection
    bcfg = BoardGraphConfig(tau_single=0.62, delta_single=0.05)
    board = BoardGraph(bcfg)
    gate = TrackGate(TrackGateConfig(enabled=True))
    pipe = _SplitScriptedPipeline()

    pipe.push_frame((DetectedCard(index=0, box=_aabb(q_tbl), score=0.95, cls=0, quad=q_tbl),), {0: _make_rec("C-1", "Amber Kite")})
    pipe.push_frame((DetectedCard(index=0, box=_aabb(q_tbl), score=0.95, cls=0, quad=q_tbl),), {0: _make_rec("C-1", "Amber Kite")})
    pipe.push_frame(
        (
            DetectedCard(index=0, box=_aabb(q_tbl), score=0.95, cls=0, quad=q_tbl),
            DetectedCard(index=1, box=_aabb(q_new), score=0.95, cls=0, quad=q_new),
        ),
        {0: _make_rec("C-1", "Amber Kite"), 1: _make_rec("C-2", "Cobalt Ridge", emb_axis=2)},
    )

    for idx in range(3):
        t_sec = idx * 0.5
        tracked = analyze_tracked_frame(
            pipe,
            rgb,
            t_sec=t_sec,
            live_tracks=board.live_track_views(),
            board_config=bcfg,
            gate=gate,
        )
        bs = board.step(t_sec, tracked.observations, frame_rgb=rgb, frame_size=(640, 360))
        gate.observe_step(
            bs,
            tracked.observations,
            t_sec=t_sec,
            rgb=rgb,
            recognized_indices=tracked.recognized_indices,
            frame_stats=tracked.stats,
        )

    # Identical rgb on frame 2; only the unmatched overlap guard prevents index 0 from skipping.
    assert pipe.recognized_history == [(0,), (), (0, 1)]


def test_track_gate_from_visible_false_refused_on_visible_overlap_and_hand_cover() -> None:
    rgb = _textured_frame()
    q0 = _rotated_quad(200.0, 180.0, 63.0, 88.0, 0.0)
    q_nbr = _rotated_quad(240.0, 180.0, 63.0, 88.0, 0.0)  # covers ~36% of q0 (>= partial_occ_thresh)
    q_hand = _rotated_quad(200.0, 180.0, 110.0, 120.0, 0.0)

    # Use spatial consensus below tau_single so clean stacked-top promotion does not fire:
    # frames 0 & 1 lock track 1 via spatial consensus while staying OCCLUDED_BY, storing
    # an anchor with from_visible=False.
    bcfg = BoardGraphConfig(tau_single=0.62, delta_single=0.05, tau_consensus=0.56, min_consensus_obs=1, min_pool_weight=0.001)
    board = BoardGraph(bcfg)
    gate = TrackGate(TrackGateConfig(enabled=True))
    pipe = _SplitScriptedPipeline(has_spatial=True)

    rec_spatial = _make_rec(None, None, top_id="C-1", top_name="Amber Kite", sim=0.58, margin=0.12, accepted=False)
    object.__setattr__(rec_spatial, "geometric", object())
    rec_nbr = _make_rec("C-2", "Cobalt Ridge", emb_axis=2)

    for _ in range(2):
        pipe.push_frame(
            (
                DetectedCard(index=0, box=_aabb(q0), score=0.95, cls=0, quad=q0),
                DetectedCard(index=1, box=_aabb(q_nbr), score=0.95, cls=0, quad=q_nbr),
            ),
            {0: rec_spatial, 1: rec_nbr},
        )
    for idx in range(2):
        t_sec = idx * 0.5
        tracked = analyze_tracked_frame(
            pipe,
            rgb,
            t_sec=t_sec,
            live_tracks=board.live_track_views(),
            board_config=bcfg,
            gate=gate,
        )
        bs = board.step(t_sec, tracked.observations, frame_rgb=rgb, frame_size=(640, 360))
        gate.observe_step(
            bs,
            tracked.observations,
            t_sec=t_sec,
            rgb=rgb,
            recognized_indices=tracked.recognized_indices,
            frame_stats=tracked.stats,
        )

    views = board.live_track_views()
    primary_view = next(v for v in views if v.locked_identity == "C-1")
    assert primary_view.confirmed and primary_view.state == "OCCLUDED_BY"
    assert gate._anchors[primary_view.track_id].from_visible is False

    # 1. Still heavily overlapped: from_visible=False anchor MUST NOT skip or carry occluded candidates.
    det_occ = DetectedFrame(
        name="occ",
        source="mem",
        t=1.0,
        frame_width=640,
        frame_height=360,
        analysis_width=640,
        analysis_height=360,
        cards=(
            DetectedCard(index=0, box=_aabb(q0), score=0.95, cls=0, quad=q0),
            DetectedCard(index=1, box=_aabb(q_nbr), score=0.95, cls=0, quad=q_nbr),
        ),
        detect_ms=1.0,
    )
    dec_occ = gate.select_for_recognition(det_occ, t_sec=1.0, rgb=rgb, live_tracks=views, board_config=bcfg, has_spatial=True)
    assert 0 in dec_occ.recognize_indices

    # 2. Hand-covered: may skip DINOv2, but MUST emit unrecognized obs (no occluded-born candidates/embedding).
    det_hand = DetectedFrame(
        name="hand",
        source="mem",
        t=1.0,
        frame_width=640,
        frame_height=360,
        analysis_width=640,
        analysis_height=360,
        cards=(
            DetectedCard(index=0, box=_aabb(q0), score=0.95, cls=0, quad=q0),
            DetectedCard(index=1, box=_aabb(q_hand), score=0.92, cls=DETECTOR_HAND_CLASS, quad=q_hand),
        ),
        detect_ms=1.0,
    )
    dec_hand = gate.select_for_recognition(det_hand, t_sec=1.0, rgb=rgb, live_tracks=views, board_config=bcfg, has_spatial=True)
    assert 0 not in dec_hand.recognize_indices
    assert dec_hand.carried_observations[0].top_candidates == ()
    assert dec_hand.carried_observations[0].embedding is None

    # 3. VISIBLE track with a from_visible=False anchor MUST NOT skip (requires a clean VISIBLE embed).
    vis_view = dc_replace(primary_view, state="VISIBLE", settled_streak=2)
    det_vis = DetectedFrame(
        name="vis",
        source="mem",
        t=1.0,
        frame_width=640,
        frame_height=360,
        analysis_width=640,
        analysis_height=360,
        cards=(DetectedCard(index=0, box=_aabb(q0), score=0.95, cls=0, quad=q0),),
        detect_ms=1.0,
    )
    dec_vis = gate.select_for_recognition(det_vis, t_sec=1.0, rgb=rgb, live_tracks=(vis_view,), board_config=bcfg)
    assert dec_vis.recognize_indices == (0,)


def test_track_gate_rgb_none_refuses_patch_gated_skips() -> None:
    rgb = _textured_frame()
    q0 = _rotated_quad(200.0, 180.0, 63.0, 88.0, 0.0)
    q_nbr = _rotated_quad(220.0, 180.0, 63.0, 88.0, 0.0)
    q_unlk = _rotated_quad(460.0, 180.0, 63.0, 88.0, 0.0)

    bcfg = BoardGraphConfig(tau_single=0.62, delta_single=0.05, min_consensus_obs=1)
    board = BoardGraph(bcfg)
    gate = TrackGate(TrackGateConfig(enabled=True, min_embeds_before_unlocked_cooldown=1))
    pipe = _SplitScriptedPipeline()
    unlk_rec = _make_rec(None, None, top_id="UNK-1", top_name="Unknown", sim=0.40, margin=0.01, accepted=False)
    pipe.push_frame(
        (
            DetectedCard(index=0, box=_aabb(q0), score=0.95, cls=0, quad=q0),
            DetectedCard(index=1, box=_aabb(q_unlk), score=0.95, cls=0, quad=q_unlk),
        ),
        {0: _make_rec("C-1", "Amber Kite"), 1: unlk_rec},
    )
    tracked = analyze_tracked_frame(pipe, rgb, t_sec=0.0, live_tracks=board.live_track_views(), board_config=bcfg, gate=gate)
    bs = board.step(0.0, tracked.observations, frame_rgb=rgb, frame_size=(640, 360))
    gate.observe_step(bs, tracked.observations, t_sec=0.0, rgb=rgb, recognized_indices=tracked.recognized_indices, frame_stats=tracked.stats)
    views = board.live_track_views()

    # 1. VISIBLE locked + unlocked cooldown: with rgb=rgb both skip; with rgb=None BOTH must embed.
    det_plain = DetectedFrame(
        name="plain",
        source="mem",
        t=0.5,
        frame_width=640,
        frame_height=360,
        analysis_width=640,
        analysis_height=360,
        cards=(
            DetectedCard(index=0, box=_aabb(q0), score=0.95, cls=0, quad=q0),
            DetectedCard(index=1, box=_aabb(q_unlk), score=0.95, cls=0, quad=q_unlk),
        ),
        detect_ms=1.0,
    )
    assert gate.select_for_recognition(det_plain, t_sec=0.5, rgb=rgb, live_tracks=views, board_config=bcfg).recognize_indices == ()
    assert gate.select_for_recognition(det_plain, t_sec=0.5, rgb=None, live_tracks=views, board_config=bcfg).recognize_indices == (0, 1)

    # 2. Heavy overlap on locked track: rgb=None must refuse skipping (both with and without anchor).
    primary_view = next(v for v in views if v.locked_identity == "C-1")
    det_heavy = DetectedFrame(
        name="heavy",
        source="mem",
        t=0.5,
        frame_width=640,
        frame_height=360,
        analysis_width=640,
        analysis_height=360,
        cards=(
            DetectedCard(index=0, box=_aabb(q0), score=0.95, cls=0, quad=q0),
            DetectedCard(index=1, box=_aabb(q_nbr), score=0.95, cls=0, quad=q_nbr),
        ),
        detect_ms=1.0,
    )
    # Give the neighbor detection a matching track view at q_nbr so unmatched overlap doesn't block index 0.
    nbr_view = dc_replace(
        primary_view,
        track_id="neighbor-9",
        num_id=9,
        state="VISIBLE",
        box=_aabb(q_nbr),
        settled_box=_aabb(q_nbr),
        quad=q_nbr,
        settled_quad=q_nbr,
        locked_identity="C-2",
        locked_card_id="C-2",
    )
    assert 0 in gate.select_for_recognition(det_heavy, t_sec=0.5, rgb=None, live_tracks=(primary_view, nbr_view), board_config=bcfg).recognize_indices

    # Without an anchor on an OCCLUDED_BY locked track, rgb=None must also refuse skipping.
    gate._anchors.pop(primary_view.track_id, None)
    primary_occ = dc_replace(primary_view, state="OCCLUDED_BY", settled_streak=0)
    assert 0 in gate.select_for_recognition(det_heavy, t_sec=0.5, rgb=None, live_tracks=(primary_occ, nbr_view), board_config=bcfg).recognize_indices


def test_track_gate_all_looks_disabled_heartbeat_zero_and_geometric_stage() -> None:
    rgb = _textured_frame()
    q0 = _rotated_quad(200.0, 180.0, 63.0, 88.0, 0.0)
    q_hand = _rotated_quad(200.0, 180.0, 110.0, 120.0, 0.0)
    bcfg = BoardGraphConfig(tau_single=0.62, delta_single=0.05)

    # 1. TrackGateConfig(enabled=False, all_looks=False) must pass all_looks=False on ungated path.
    pipe_off = _SplitScriptedPipeline()
    pipe_off.push_frame((DetectedCard(index=0, box=_aabb(q0), score=0.95, cls=0, quad=q0),), {0: _make_rec("C-1", "Amber Kite")})
    gate_off = TrackGate(TrackGateConfig(enabled=False, all_looks=False))
    analyze_tracked_frame(pipe_off, rgb, t_sec=0.0, live_tracks=(), board_config=bcfg, gate=gate_off, all_looks=True)
    assert pipe_off.all_looks_calls == [False]

    # 2. max_heartbeats_per_frame=0 disables heartbeats even past hard_heartbeat_sec.
    board_hb = BoardGraph(bcfg)
    gate_hb = TrackGate(TrackGateConfig(enabled=True, heartbeat_sec=1.0, hard_heartbeat_sec=2.0, max_heartbeats_per_frame=0))
    pipe_hb = _SplitScriptedPipeline()
    for _ in range(2):
        pipe_hb.push_frame((DetectedCard(index=0, box=_aabb(q0), score=0.95, cls=0, quad=q0),), {0: _make_rec("C-1", "Amber Kite")})
    for t_sec in (0.0, 3.0):
        tracked = analyze_tracked_frame(pipe_hb, rgb, t_sec=t_sec, live_tracks=board_hb.live_track_views(), board_config=bcfg, gate=gate_hb)
        bs = board_hb.step(t_sec, tracked.observations, frame_rgb=rgb, frame_size=(640, 360))
        gate_hb.observe_step(bs, tracked.observations, t_sec=t_sec, rgb=rgb, recognized_indices=tracked.recognized_indices, frame_stats=tracked.stats)
    assert pipe_hb.recognized_history == [(0,), ()]
    assert gate_hb.stats().heartbeats_run == 0

    # 3. Recognizer with geometric stage (and spatial=None) must NOT skip occluded unlocked tracks.
    board_geo = BoardGraph(bcfg)
    gate_geo = TrackGate(TrackGateConfig(enabled=True, skip_occluded_without_spatial=True))
    pipe_geo = _SplitScriptedPipeline(has_spatial=False, has_geometric=True)
    unlk = _make_rec(None, None, top_id="UNK-1", top_name="Unknown", sim=0.40, margin=0.01, accepted=False)
    pipe_geo.push_frame((DetectedCard(index=0, box=_aabb(q0), score=0.95, cls=0, quad=q0),), {0: unlk})
    pipe_geo.push_frame(
        (
            DetectedCard(index=0, box=_aabb(q0), score=0.95, cls=0, quad=q0),
            DetectedCard(index=1, box=_aabb(q_hand), score=0.92, cls=DETECTOR_HAND_CLASS, quad=q_hand),
        ),
        {0: unlk},
    )
    for t_sec in (0.0, 0.5):
        tracked = analyze_tracked_frame(pipe_geo, rgb, t_sec=t_sec, live_tracks=board_geo.live_track_views(), board_config=bcfg, gate=gate_geo)
        bs = board_geo.step(t_sec, tracked.observations, frame_rgb=rgb, frame_size=(640, 360))
        gate_geo.observe_step(bs, tracked.observations, t_sec=t_sec, rgb=rgb, recognized_indices=tracked.recognized_indices, frame_stats=tracked.stats)
    assert pipe_geo.recognized_history == [(0,), (0,)]


def test_track_gate_unlocked_raw_accepted_does_not_cooldown_starve() -> None:
    # Add glare across ~15% of the card box so BoardGraph blocks single-frame fast lock
    # while keeping patch NCC/MAD stable across frames.
    rgb = _textured_frame()
    q0 = _rotated_quad(200.0, 180.0, 63.0, 88.0, 0.0)
    b0 = _aabb(q0)
    bx, by, bw, bh = (int(v) for v in b0)
    rgb[by + 4 : by + 18, bx + 4 : bx + bw - 4] = 240

    bcfg = BoardGraphConfig(tau_single=0.62, delta_single=0.05, min_consensus_obs=5, min_pool_weight=0.05)
    board = BoardGraph(bcfg)
    gate = TrackGate(
        TrackGateConfig(
            enabled=True,
            min_embeds_before_unlocked_cooldown=3,
            unlocked_retry_sec=10.0,
        )
    )
    pipe = _SplitScriptedPipeline()

    # Frames 0..4 rejected -> enters 10s cooldown (max(3, min_consensus_obs=5) = 5 tries).
    # Retry at t=12.5 returns raw_accepted=True -> must drop unlocked cooldown so t=13.0 embeds immediately.
    weak = _make_rec(None, None, top_id="C-1", top_name="Amber Kite", sim=0.45, margin=0.01, accepted=False)
    strong = _make_rec("C-1", "Amber Kite", sim=0.78, margin=0.20, accepted=True)
    # Keep frame gaps <= discontinuity_forward_sec (5.0s) so the track stays alive during cooldown.
    times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 5.5, 9.0, 12.5, 13.0, 13.5, 14.0, 14.5]
    recs = [weak] * 8 + [strong] * 5
    for rec in recs:
        pipe.push_frame((DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),), {0: rec})

    for t_sec in times:
        tracked = analyze_tracked_frame(pipe, rgb, t_sec=t_sec, live_tracks=board.live_track_views(), board_config=bcfg, gate=gate)
        bs = board.step(t_sec, tracked.observations, frame_rgb=rgb, frame_size=(640, 360))
        gate.observe_step(bs, tracked.observations, t_sec=t_sec, rgb=rgb, recognized_indices=tracked.recognized_indices, frame_stats=tracked.stats)

    # First 5 frames embed, frames at 2.5/5.5/9.0 skip during cooldown, retry at 12.5 accepts and
    # must NOT reset a 10s sleep: frame at 13.0 embeds immediately and track locks cleanly.
    assert pipe.recognized_history[:9] == [(0,), (0,), (0,), (0,), (0,), (), (), (), (0,)]
    assert pipe.recognized_history[9] == (0,)
    assert any(v.confirmed and v.locked_identity == "C-1" for v in board.live_track_views())

    # Cooldown threshold must also respect board_config.min_consensus_obs when larger than config.
    board2 = BoardGraph(BoardGraphConfig(tau_single=0.62, delta_single=0.05, min_consensus_obs=3))
    gate2 = TrackGate(TrackGateConfig(enabled=True, min_embeds_before_unlocked_cooldown=1, unlocked_retry_sec=5.0))
    pipe2 = _SplitScriptedPipeline()
    for _ in range(4):
        pipe2.push_frame((DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),), {0: weak})
    for idx in range(4):
        t_sec = idx * 0.5
        tracked = analyze_tracked_frame(pipe2, rgb, t_sec=t_sec, live_tracks=board2.live_track_views(), board_config=board2.config, gate=gate2)
        bs = board2.step(t_sec, tracked.observations, frame_rgb=rgb, frame_size=(640, 360))
        gate2.observe_step(bs, tracked.observations, t_sec=t_sec, rgb=rgb, recognized_indices=tracked.recognized_indices, frame_stats=tracked.stats)
    assert pipe2.recognized_history == [(0,), (0,), (0,), ()]


def test_track_gate_occluded_unlocked_spatial_keeps_embedding_until_lock() -> None:
    rgb = _textured_frame()
    q_buried = _rotated_quad(200.0, 180.0, 63.0, 88.0, 0.0)
    q_top = _rotated_quad(240.0, 180.0, 63.0, 88.0, 0.0)  # covers >= partial_occ_thresh of q_buried
    b_buried = _aabb(q_buried)
    b_top = _aabb(q_top)

    def _run_spatial_case(
        buried_rec: Recognition,
        *,
        img: np.ndarray = rgb,
        steps: int = 6,
    ) -> tuple[list[tuple[int, ...]], BoardGraph, TrackGate]:
        bcfg = BoardGraphConfig(tau_single=0.62, delta_single=0.05, tau_consensus=0.56, min_consensus_obs=4, min_pool_weight=0.001)
        board = BoardGraph(bcfg)
        gate = TrackGate(
            TrackGateConfig(
                enabled=True,
                min_embeds_before_occluded_cooldown=3,
                unlocked_retry_sec=10.0,
            )
        )
        pipe = _SplitScriptedPipeline(has_spatial=True)
        top_rec = _make_rec("C-2", "Cobalt Ridge", emb_axis=2)
        for _ in range(steps):
            pipe.push_frame(
                (
                    DetectedCard(index=0, box=b_buried, score=0.95, cls=0, quad=q_buried),
                    DetectedCard(index=1, box=b_top, score=0.95, cls=0, quad=q_top),
                ),
                {0: buried_rec, 1: top_rec},
            )
        for idx in range(steps):
            t_sec = idx * 0.5
            tracked = analyze_tracked_frame(pipe, img, t_sec=t_sec, live_tracks=board.live_track_views(), board_config=bcfg, gate=gate)
            bs = board.step(t_sec, tracked.observations, frame_rgb=img, frame_size=(640, 360))
            gate.observe_step(bs, tracked.observations, t_sec=t_sec, rgb=img, recognized_indices=tracked.recognized_indices, frame_stats=tracked.stats)
        return pipe.recognized_history, board, gate

    # 1. Spatial-escalated result at or above tau_consensus keeps embedding until consensus lock.
    rec_sp_ok = _make_rec(None, None, top_id="C-1", top_name="Amber Kite", sim=0.58, margin=0.12, accepted=False)
    object.__setattr__(rec_sp_ok, "geometric", object())
    hist_ok, board_ok, _ = _run_spatial_case(rec_sp_ok, steps=6)
    assert all(0 in h for h in hist_ok[:5])
    assert any(v.confirmed and v.locked_identity == "C-1" for v in board_ok.live_track_views())

    # 2a. Glare blocks clean stacked-top promotion, so spatial-escalated raw accept locks while
    #     staying OCCLUDED_BY (from_visible=False) and keeps embedding past lock.
    rgb_glare = rgb.copy()
    bx, by, bw, _bh = (int(v) for v in b_buried)
    rgb_glare[by + 4 : by + 20, bx + 4 : bx + bw - 4] = 240
    rec_raw_ok = _make_rec("C-1", "Amber Kite", sim=0.72, margin=0.18, accepted=True)
    object.__setattr__(rec_raw_ok, "geometric", object())
    hist_raw_occ, board_raw_occ, gate_raw_occ = _run_spatial_case(rec_raw_ok, img=rgb_glare, steps=6)
    assert all(0 in h for h in hist_raw_occ[:5])
    occ_view = next(v for v in board_raw_occ.live_track_views() if v.locked_identity == "C-1")
    assert occ_view.confirmed and occ_view.state == "OCCLUDED_BY"
    assert gate_raw_occ._anchors[occ_view.track_id].from_visible is False

    # 2b. Clean stacked-top raw accept updates belief from spawn, locks in min_consensus_obs frames,
    #     promotes to VISIBLE (from_visible=True), and skips subsequent unchanged frames.
    hist_raw_clean, board_raw_clean, gate_raw_clean = _run_spatial_case(rec_raw_ok, img=rgb, steps=6)
    assert [0 in h for h in hist_raw_clean] == [True, True, True, True, False, False]
    clean_view = next(v for v in board_raw_clean.live_track_views() if v.locked_identity == "C-1")
    assert clean_view.confirmed and clean_view.state == "VISIBLE"
    assert gate_raw_clean._anchors[clean_view.track_id].from_visible is True

    # 3. Genuinely unreadable buried track (below tau_consensus) still cools down after max(3, min_consensus_obs).
    #    Frame 0 spawns TENTATIVE (was_occluded=False); frames 1..4 are OCCLUDED_BY (count=1..4); frame 5 skips.
    rec_sp_low = _make_rec(None, None, top_id="UNK-1", top_name="Unknown", sim=0.42, margin=0.01, accepted=False)
    object.__setattr__(rec_sp_low, "geometric", object())
    hist_low, _, _ = _run_spatial_case(rec_sp_low, steps=6)
    assert [0 in h for h in hist_low] == [True, True, True, True, True, False]


def test_track_gate_unmatched_high_motion_preserves_embedding_in_assoc_radius() -> None:
    rgb = _textured_frame()
    q0 = _rotated_quad(200.0, 180.0, 63.0, 88.0, 0.0)
    b0 = _aabb(q0)
    # Near moved box: center shift 80px / short side 63px = 1.27 (<= 1.6), zero overlap with q0.
    q_near = _rotated_quad(280.0, 180.0, 63.0, 88.0, 0.0)
    b_near = _aabb(q_near)
    # Far box: center shift 300px / 63px = 4.76 (> 1.6), zero overlap with q0.
    q_far = _rotated_quad(500.0, 180.0, 63.0, 88.0, 0.0)
    b_far = _aabb(q_far)

    bcfg = BoardGraphConfig(tau_single=0.62, delta_single=0.05)
    board = BoardGraph(bcfg)
    gate = TrackGate(TrackGateConfig(enabled=True))
    pipe = _SplitScriptedPipeline()
    pipe.push_frame((DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),), {0: _make_rec("C-1", "Amber Kite")})
    tracked0 = analyze_tracked_frame(pipe, rgb, t_sec=0.0, live_tracks=board.live_track_views(), board_config=bcfg, gate=gate)
    bs0 = board.step(0.0, tracked0.observations, frame_rgb=rgb, frame_size=(640, 360))
    gate.observe_step(bs0, tracked0.observations, t_sec=0.0, rgb=rgb, recognized_indices=tracked0.recognized_indices, frame_stats=tracked0.stats)
    views = board.live_track_views()
    assert views[0].confirmed

    # Create high local luma motion at both unmatched boxes.
    rgb_motion = rgb.copy()
    for bx_t in (b_near, b_far):
        x0, y0, bw, bh = (int(v) for v in bx_t)
        rgb_motion[y0 : y0 + bh, x0 : x0 + bw] = 255

    det = DetectedFrame(
        name="move",
        source="mem",
        t=0.5,
        frame_width=640,
        frame_height=360,
        analysis_width=640,
        analysis_height=360,
        cards=(
            DetectedCard(index=0, box=b_near, score=0.95, cls=0, quad=q_near),
            DetectedCard(index=1, box=b_far, score=0.95, cls=0, quad=q_far),
        ),
        detect_ms=1.0,
    )
    dec = gate.select_for_recognition(det, t_sec=0.5, rgb=rgb_motion, live_tracks=views, board_config=bcfg)
    assert 0 in dec.recognize_indices
    assert 1 not in dec.recognize_indices

    # Verify settled_box also qualifies even when live box has drifted away.
    shifted_view = dc_replace(views[0], box=b_far, quad=q_far, settled_box=b0, settled_quad=q0)
    det_near_only = DetectedFrame(
        name="move-settled",
        source="mem",
        t=0.5,
        frame_width=640,
        frame_height=360,
        analysis_width=640,
        analysis_height=360,
        cards=(DetectedCard(index=0, box=b_near, score=0.95, cls=0, quad=q_near),),
        detect_ms=1.0,
    )
    dec_settled = gate.select_for_recognition(det_near_only, t_sec=0.5, rgb=rgb_motion, live_tracks=(shifted_view,), board_config=bcfg)
    assert dec_settled.recognize_indices == (0,)


def test_track_gate_no_spatial_heavy_overlap_probes_and_visible_overlap_heartbeat() -> None:
    rgb = _textured_frame()
    q0 = _rotated_quad(200.0, 180.0, 63.0, 88.0, 0.0)
    q_nbr = _rotated_quad(240.0, 180.0, 63.0, 88.0, 0.0)
    q_hand = _rotated_quad(200.0, 180.0, 110.0, 120.0, 0.0)
    b0, b_nbr, b_hand = _aabb(q0), _aabb(q_nbr), _aabb(q_hand)

    # 1. Without spatial stage, heavy card overlap on an unlocked track still probes up to
    #    max(min_embeds_before_occluded_cooldown, min_consensus_obs) before cooling down, while
    #    hand cover still skips immediately.
    bcfg = BoardGraphConfig(tau_single=0.62, delta_single=0.05, min_consensus_obs=3)
    board = BoardGraph(bcfg)
    gate = TrackGate(TrackGateConfig(enabled=True, skip_occluded_without_spatial=True, min_embeds_before_occluded_cooldown=3))
    pipe = _SplitScriptedPipeline(has_spatial=False)
    weak = _make_rec(None, None, top_id="UNK-1", top_name="Unknown", sim=0.42, margin=0.01, accepted=False)
    top_rec = _make_rec("C-2", "Cobalt Ridge", emb_axis=2)
    for _ in range(5):
        pipe.push_frame(
            (
                DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),
                DetectedCard(index=1, box=b_nbr, score=0.95, cls=0, quad=q_nbr),
            ),
            {0: weak, 1: top_rec},
        )
    for idx in range(5):
        t_sec = idx * 0.5
        tracked = analyze_tracked_frame(pipe, rgb, t_sec=t_sec, live_tracks=board.live_track_views(), board_config=bcfg, gate=gate)
        bs = board.step(t_sec, tracked.observations, frame_rgb=rgb, frame_size=(640, 360))
        gate.observe_step(bs, tracked.observations, t_sec=t_sec, rgb=rgb, recognized_indices=tracked.recognized_indices, frame_stats=tracked.stats)
    # Frame 0 spawn is TENTATIVE (count=1, was_occluded=False); frames 1..3 are OCCLUDED_BY (count=1..3); frame 4 skips.
    assert [0 in h for h in pipe.recognized_history] == [True, True, True, True, False]

    # Hand-covered unlocked track on no-spatial pipeline still skips immediately.
    views_hand = board.live_track_views()
    det_hand = DetectedFrame(
        name="hand",
        source="mem",
        t=2.5,
        frame_width=640,
        frame_height=360,
        analysis_width=640,
        analysis_height=360,
        cards=(
            DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),
            DetectedCard(index=1, box=b_hand, score=0.92, cls=DETECTOR_HAND_CLASS, quad=q_hand),
        ),
        detect_ms=1.0,
    )
    dec_hand = gate.select_for_recognition(det_hand, t_sec=2.5, rgb=rgb, live_tracks=views_hand, board_config=bcfg, has_spatial=False)
    assert 0 not in dec_hand.recognize_indices

    # 2. On no-spatial pipeline, raw_accepted rejected by the neighbor-bleed guard on an OCCLUDED_BY
    #    unlocked track still cools down (does not loop forever or falsely lock).
    board_ns = BoardGraph(bcfg)
    gate_ns = TrackGate(TrackGateConfig(enabled=True, skip_occluded_without_spatial=True, min_embeds_before_occluded_cooldown=3))
    pipe_ns = _SplitScriptedPipeline(has_spatial=False)
    raw_ok = _make_rec("C-1", "Amber Kite", sim=0.75, margin=0.20, accepted=True)
    top_bleed = _make_rec("C-1", "Amber Kite", sim=0.92, margin=0.25, accepted=True)
    for _ in range(5):
        pipe_ns.push_frame(
            (
                DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),
                DetectedCard(index=1, box=b_nbr, score=0.95, cls=0, quad=q_nbr),
            ),
            {0: raw_ok, 1: top_bleed},
        )
    for idx in range(5):
        t_sec = idx * 0.5
        tracked = analyze_tracked_frame(pipe_ns, rgb, t_sec=t_sec, live_tracks=board_ns.live_track_views(), board_config=bcfg, gate=gate_ns)
        bs = board_ns.step(t_sec, tracked.observations, frame_rgb=rgb, frame_size=(640, 360))
        gate_ns.observe_step(bs, tracked.observations, t_sec=t_sec, rgb=rgb, recognized_indices=tracked.recognized_indices, frame_stats=tracked.stats)
    assert [0 in h for h in pipe_ns.recognized_history] == [True, True, True, True, False]
    bleed_view = next(v for v in board_ns.live_track_views() if v.box == b0)
    assert not bleed_view.confirmed and bleed_view.state == "OCCLUDED_BY" and bleed_view.settled_obs_count == 0

    # 3. Locked VISIBLE card under heavy overlap still schedules periodic heartbeats;
    #    locked OCCLUDED_BY card under heavy overlap does not.
    bcfg_hb = BoardGraphConfig(tau_single=0.62, delta_single=0.05, min_consensus_obs=3, discontinuity_forward_sec=30.0)
    board_hb = BoardGraph(bcfg_hb)
    gate_hb = TrackGate(TrackGateConfig(enabled=True, heartbeat_sec=8.0, hard_heartbeat_sec=20.0, max_heartbeats_per_frame=1))
    pipe_hb = _SplitScriptedPipeline()
    pipe_hb.push_frame((DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),), {0: raw_ok})
    tracked_hb = analyze_tracked_frame(pipe_hb, rgb, t_sec=0.0, live_tracks=board_hb.live_track_views(), board_config=bcfg_hb, gate=gate_hb)
    bs_hb = board_hb.step(0.0, tracked_hb.observations, frame_rgb=rgb, frame_size=(640, 360))
    gate_hb.observe_step(bs_hb, tracked_hb.observations, t_sec=0.0, rgb=rgb, recognized_indices=tracked_hb.recognized_indices, frame_stats=tracked_hb.stats)

    primary_vis = board_hb.live_track_views()[0]
    nbr_view = dc_replace(
        primary_vis,
        track_id="neighbor-9",
        num_id=9,
        state="VISIBLE",
        box=b_nbr,
        settled_box=b_nbr,
        quad=q_nbr,
        settled_quad=q_nbr,
        locked_identity="C-2",
        locked_card_id="C-2",
    )
    det_ov = DetectedFrame(
        name="ov-hb",
        source="mem",
        t=9.0,
        frame_width=640,
        frame_height=360,
        analysis_width=640,
        analysis_height=360,
        cards=(
            DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),
            DetectedCard(index=1, box=b_nbr, score=0.95, cls=0, quad=q_nbr),
        ),
        detect_ms=1.0,
    )
    dec_vis_ov = gate_hb.select_for_recognition(det_ov, t_sec=9.0, rgb=rgb, live_tracks=(primary_vis, nbr_view), board_config=bcfg_hb)
    assert 0 in dec_vis_ov.recognize_indices
    assert dec_vis_ov.stats.heartbeats_run == 1

    primary_occ = dc_replace(primary_vis, state="OCCLUDED_BY", settled_streak=0)
    dec_occ_ov = gate_hb.select_for_recognition(det_ov, t_sec=9.0, rgb=rgb, live_tracks=(primary_occ, nbr_view), board_config=bcfg_hb)
    assert 0 not in dec_occ_ov.recognize_indices
    assert dec_occ_ov.stats.heartbeats_run == 0


def test_track_gate_stagnant_occluded_raw_accepted_cools_down() -> None:
    rgb = _textured_frame()
    q_buried = _rotated_quad(200.0, 180.0, 63.0, 88.0, 0.0)
    q_top = _rotated_quad(240.0, 180.0, 63.0, 88.0, 0.0)
    b_buried, b_top = _aabb(q_buried), _aabb(q_top)
    # Glare (>12% of card box) blocks clean stacked-top promotion so BoardGraph ignores non-spatial
    # OCCLUDED_BY belief updates and settled_obs_count never advances.
    rgb_glare = rgb.copy()
    bx, by, bw, _bh = (int(v) for v in b_buried)
    rgb_glare[by + 4 : by + 20, bx + 4 : bx + bw - 4] = 240

    bcfg = BoardGraphConfig(tau_single=0.62, delta_single=0.05, tau_consensus=0.56, min_consensus_obs=3, min_pool_weight=0.001)
    board = BoardGraph(bcfg)
    gate = TrackGate(TrackGateConfig(enabled=True, min_embeds_before_occluded_cooldown=3, unlocked_retry_sec=10.0))
    pipe = _SplitScriptedPipeline(has_spatial=True)

    # raw_accepted=True without spatial escalation: with glare blocking stacked-top pooling,
    # TrackGate must cool down after min_tries instead of spinning.
    raw_ok = _make_rec("C-1", "Amber Kite", sim=0.75, margin=0.20, accepted=True)
    top_rec = _make_rec("C-2", "Cobalt Ridge", emb_axis=2)
    steps = 10
    for _ in range(steps):
        pipe.push_frame(
            (
                DetectedCard(index=0, box=b_buried, score=0.95, cls=0, quad=q_buried),
                DetectedCard(index=1, box=b_top, score=0.95, cls=0, quad=q_top),
            ),
            {0: raw_ok, 1: top_rec},
        )
    for idx in range(steps):
        t_sec = idx * 0.5
        tracked = analyze_tracked_frame(pipe, rgb_glare, t_sec=t_sec, live_tracks=board.live_track_views(), board_config=bcfg, gate=gate)
        bs = board.step(t_sec, tracked.observations, frame_rgb=rgb_glare, frame_size=(640, 360))
        gate.observe_step(bs, tracked.observations, t_sec=t_sec, rgb=rgb_glare, recognized_indices=tracked.recognized_indices, frame_stats=tracked.stats)

    # Frame 0 spawns TENTATIVE (was_occluded=False); frames 1..3 are OCCLUDED_BY (count=1..3); frames 4..9 skip.
    buried_embedded = [0 in h for h in pipe.recognized_history]
    assert buried_embedded == [True, True, True, True, False, False, False, False, False, False]
    buried_view = next(v for v in board.live_track_views() if v.box == b_buried)
    assert not buried_view.confirmed and buried_view.state == "OCCLUDED_BY" and buried_view.settled_obs_count == 0


def test_track_gate_progressing_occluded_spatial_caps_retries() -> None:
    rgb = _textured_frame()
    q_buried = _rotated_quad(200.0, 180.0, 63.0, 88.0, 0.0)
    q_top = _rotated_quad(240.0, 180.0, 63.0, 88.0, 0.0)
    b_buried, b_top = _aabb(q_buried), _aabb(q_top)

    # Unreachable min_pool_weight simulates low-weight buried spatial stacks whose settled_obs_count
    # advances each frame without ever locking.
    bcfg = BoardGraphConfig(tau_single=0.62, delta_single=0.05, tau_consensus=0.56, min_consensus_obs=3, min_pool_weight=100.0)
    board = BoardGraph(bcfg)
    gate = TrackGate(TrackGateConfig(enabled=True, min_embeds_before_occluded_cooldown=3, unlocked_retry_sec=10.0))
    pipe = _SplitScriptedPipeline(has_spatial=True)

    sp_ok = _make_rec(None, None, top_id="C-1", top_name="Amber Kite", sim=0.58, margin=0.12, accepted=False)
    object.__setattr__(sp_ok, "geometric", object())
    top_rec = _make_rec("C-2", "Cobalt Ridge", emb_axis=2)
    steps = 10
    for _ in range(steps):
        pipe.push_frame(
            (
                DetectedCard(index=0, box=b_buried, score=0.95, cls=0, quad=q_buried),
                DetectedCard(index=1, box=b_top, score=0.95, cls=0, quad=q_top),
            ),
            {0: sp_ok, 1: top_rec},
        )
    for idx in range(steps):
        t_sec = idx * 0.5
        tracked = analyze_tracked_frame(pipe, rgb, t_sec=t_sec, live_tracks=board.live_track_views(), board_config=bcfg, gate=gate)
        bs = board.step(t_sec, tracked.observations, frame_rgb=rgb, frame_size=(640, 360))
        gate.observe_step(bs, tracked.observations, t_sec=t_sec, rgb=rgb, recognized_indices=tracked.recognized_indices, frame_stats=tracked.stats)

    # Frame 0 spawns TENTATIVE (was_occluded=False); frames 1..6 are OCCLUDED_BY (count=1..6, cap=min_tries+3=6);
    # frames 7..9 enter cooldown instead of spinning forever.
    buried_embedded = [0 in h for h in pipe.recognized_history]
    assert buried_embedded == [True, True, True, True, True, True, True, False, False, False]


def test_track_gate_stacked_top_promotion_upgrades_anchor_and_heartbeats() -> None:
    rgb = _textured_frame()
    q0 = _rotated_quad(200.0, 180.0, 63.0, 88.0, 0.0)
    q_nbr = _rotated_quad(240.0, 180.0, 63.0, 88.0, 0.0)
    b0, b_nbr = _aabb(q0), _aabb(q_nbr)

    bcfg = BoardGraphConfig(
        tau_single=0.62,
        delta_single=0.05,
        tau_consensus=0.56,
        min_consensus_obs=1,
        min_pool_weight=0.001,
        discontinuity_forward_sec=20.0,
    )
    board = BoardGraph(bcfg)
    gate = TrackGate(TrackGateConfig(enabled=True, heartbeat_sec=8.0, hard_heartbeat_sec=20.0, max_heartbeats_per_frame=1))
    pipe = _SplitScriptedPipeline(has_spatial=True)

    # Frames 0 & 1: spatial-consensus-only recognition locks C-1 while OCCLUDED_BY (from_visible=False).
    rec_sp_cons = _make_rec(None, None, top_id="C-1", top_name="Amber Kite", sim=0.58, margin=0.12, accepted=False)
    object.__setattr__(rec_sp_cons, "geometric", object())
    # Frames 2..5: clean raw accept promotes the heavily overlapped stacked top card to VISIBLE.
    rec_clean = _make_rec("C-1", "Amber Kite", sim=0.92, margin=0.25, accepted=True)
    rec_nbr = _make_rec("C-2", "Cobalt Ridge", emb_axis=2)

    frames = [
        (0.0, rec_sp_cons),
        (0.5, rec_sp_cons),
        (1.0, rec_clean),
        (1.5, rec_clean),
        (10.0, rec_clean),
        (10.5, rec_clean),
    ]
    for _t, r0 in frames:
        pipe.push_frame(
            (
                DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),
                DetectedCard(index=1, box=b_nbr, score=0.95, cls=0, quad=q_nbr),
            ),
            {0: r0, 1: rec_nbr},
        )

    hb_runs: list[int] = []
    for idx, (t_sec, _r0) in enumerate(frames):
        tracked = analyze_tracked_frame(pipe, rgb, t_sec=t_sec, live_tracks=board.live_track_views(), board_config=bcfg, gate=gate)
        hb_runs.append(tracked.stats.heartbeats_run)
        bs = board.step(t_sec, tracked.observations, frame_rgb=rgb, frame_size=(640, 360))
        gate.observe_step(bs, tracked.observations, t_sec=t_sec, rgb=rgb, recognized_indices=tracked.recognized_indices, frame_stats=tracked.stats)
        v0 = next(v for v in board.live_track_views() if v.locked_identity == "C-1")
        if idx == 1:
            assert v0.state == "OCCLUDED_BY"
            assert gate._anchors[v0.track_id].from_visible is False
        elif idx == 2:
            assert v0.state == "VISIBLE"
            assert gate._anchors[v0.track_id].from_visible is True

    # Frame 1 re-embeds because anchor is absent (TENTATIVE); frame 2 re-embeds because
    # from_visible=False and promotes to VISIBLE (from_visible=True); frame 3 skips both
    # stationary overlapped top cards; frame 4 (t=10.0) runs heartbeat for index 1 (embedded at
    # t=0.0); frame 5 (t=10.5, age=9.5 >= 8.0) runs staggered heartbeat for promoted index 0.
    assert pipe.recognized_history == [(0, 1), (0,), (0,), (), (1,), (0,)]
    assert hb_runs == [0, 0, 0, 0, 1, 1]


def test_track_gate_stacked_top_demotion_refreshes_anchor_without_oscillation() -> None:
    rgb = _textured_frame()
    q0 = _rotated_quad(200.0, 180.0, 63.0, 88.0, 0.0)
    q_nbr = _rotated_quad(240.0, 180.0, 63.0, 88.0, 0.0)
    b0, b_nbr = _aabb(q0), _aabb(q_nbr)
    bcfg = BoardGraphConfig(
        tau_single=0.62,
        delta_single=0.05,
        min_consensus_obs=1,
        min_pool_weight=0.001,
        discontinuity_forward_sec=20.0,
    )

    # Variant A: heartbeat on a clean stacked-top VISIBLE track returns raw_accepted=False for the
    # same identity, demoting it to OCCLUDED_BY. TrackGate must refresh observation fields +
    # last_embed_t (while preserving the clean VISIBLE geometry/patch/from_visible) so subsequent
    # skips do not replay stale raw_accepted=True, oscillate VISIBLE <-> OCCLUDED_BY, or storm heartbeats.
    board_a = BoardGraph(bcfg)
    gate_a = TrackGate(TrackGateConfig(enabled=True, heartbeat_sec=8.0, hard_heartbeat_sec=20.0, max_heartbeats_per_frame=1))
    pipe_a = _SplitScriptedPipeline(has_spatial=False)
    rec_c1_hi = _make_rec("C-1", "Amber Kite", sim=0.92, margin=0.25, accepted=True)
    rec_c1_weak = _make_rec(None, None, top_id="C-1", top_name="Amber Kite", sim=0.65, margin=0.02, accepted=False)
    rec_c2 = _make_rec("C-2", "Cobalt Ridge", emb_axis=2)
    times_a = [0.0, 0.5, 9.0, 9.5, 10.0, 10.5, 11.0, 11.5]
    for t_sec in times_a:
        pipe_a.push_frame(
            (
                DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),
                DetectedCard(index=1, box=b_nbr, score=0.95, cls=0, quad=q_nbr),
            ),
            {0: rec_c1_hi if t_sec < 9.0 else rec_c1_weak, 1: rec_c2},
        )
    states_a: list[str] = []
    hb_a: list[int] = []
    orig_patch_a: np.ndarray | None = None
    orig_box_a: tuple[float, float, float, float] | None = None
    for idx, t_sec in enumerate(times_a):
        tracked = analyze_tracked_frame(pipe_a, rgb, t_sec=t_sec, live_tracks=board_a.live_track_views(), board_config=bcfg, gate=gate_a)
        hb_a.append(tracked.stats.heartbeats_run)
        bs = board_a.step(t_sec, tracked.observations, frame_rgb=rgb, frame_size=(640, 360))
        gate_a.observe_step(bs, tracked.observations, t_sec=t_sec, rgb=rgb, recognized_indices=tracked.recognized_indices, frame_stats=tracked.stats)
        v0 = next(v for v in board_a.live_track_views() if v.locked_identity == "C-1")
        states_a.append(v0.state)
        if idx == 0:
            anc0 = gate_a._anchors[v0.track_id]
            orig_patch_a = anc0.patch.copy() if anc0.patch is not None else None
            orig_box_a = anc0.box
    t1_a = next(v for v in board_a.live_track_views() if v.locked_identity == "C-1")
    anc_a = gate_a._anchors[t1_a.track_id]
    assert states_a == ["VISIBLE", "VISIBLE", "OCCLUDED_BY", "OCCLUDED_BY", "OCCLUDED_BY", "OCCLUDED_BY", "OCCLUDED_BY", "OCCLUDED_BY"]
    assert hb_a == [0, 0, 1, 1, 0, 0, 0, 0]
    assert pipe_a.recognized_history == [(0, 1), (), (0,), (1,), (), (), (), ()]
    assert anc_a.from_visible is True
    assert anc_a.last_embed_t == pytest.approx(9.0)
    assert anc_a.raw_accepted is False
    assert anc_a.top1_sim == pytest.approx(0.65)
    assert anc_a.box == orig_box_a
    assert orig_patch_a is not None and anc_a.patch is not None and np.array_equal(anc_a.patch, orig_patch_a)

    # Variant B: both tracks locked to C-1 (neighbor at 0.85, primary at 0.92). At heartbeat primary drops to 0.72,
    # triggering neighbor bleed against neighbor's lock confidence (0.85) and demoting primary to OCCLUDED_BY.
    # Refreshed anchor prevents replaying stale 0.92 > 0.85 to re-promote and storm heartbeats.
    board_b = BoardGraph(bcfg)
    gate_b = TrackGate(TrackGateConfig(enabled=True, heartbeat_sec=8.0, hard_heartbeat_sec=20.0, max_heartbeats_per_frame=1))
    pipe_b = _SplitScriptedPipeline(has_spatial=False)
    rec_c1_85 = _make_rec("C-1", "Amber Kite", sim=0.85, margin=0.25, accepted=True)
    rec_c1_72 = _make_rec("C-1", "Amber Kite", sim=0.72, margin=0.20, accepted=True)
    # Frame 0 (t=0.0): neighbor spawns alone at q_nbr and locks C-1 (0.85).
    pipe_b.push_frame((DetectedCard(index=0, box=b_nbr, score=0.95, cls=0, quad=q_nbr),), {0: rec_c1_85})
    # Frame 1 (t=0.5): primary spawns at q0 with 0.92 > 0.85 (locks C-1 VISIBLE); neighbor carries
    # 0.85 (IoU ~0.22 < unmatched_overlap_iou 0.30) and demotes to OCCLUDED_BY via neighbor bleed.
    times_b_pair = [0.5, 1.0, 9.0, 9.5, 10.0, 10.5, 11.0, 11.5]
    for t_sec in times_b_pair:
        pipe_b.push_frame(
            (
                DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),
                DetectedCard(index=1, box=b_nbr, score=0.95, cls=0, quad=q_nbr),
            ),
            {0: rec_c1_hi if t_sec < 9.0 else rec_c1_72, 1: rec_c1_85},
        )
    all_times_b = [0.0, *times_b_pair]
    t1_id: str | None = None
    states_b: list[str] = []
    hb_b: list[int] = []
    for idx, t_sec in enumerate(all_times_b):
        tracked = analyze_tracked_frame(pipe_b, rgb, t_sec=t_sec, live_tracks=board_b.live_track_views(), board_config=bcfg, gate=gate_b)
        hb_b.append(tracked.stats.heartbeats_run)
        bs = board_b.step(t_sec, tracked.observations, frame_rgb=rgb, frame_size=(640, 360))
        gate_b.observe_step(bs, tracked.observations, t_sec=t_sec, rgb=rgb, recognized_indices=tracked.recognized_indices, frame_stats=tracked.stats)
        if idx == 1:
            t1_view = next(v for v in board_b.live_track_views() if v.box == b0)
            t1_id = t1_view.track_id
            assert t1_view.confirmed and t1_view.locked_identity == "C-1" and t1_view.state == "VISIBLE"
        if t1_id is not None:
            v1 = next(v for v in board_b.live_track_views() if v.track_id == t1_id)
            states_b.append(v1.state)
    assert t1_id is not None
    anc_b = gate_b._anchors[t1_id]
    assert states_b == ["VISIBLE", "VISIBLE", "OCCLUDED_BY", "OCCLUDED_BY", "OCCLUDED_BY", "OCCLUDED_BY", "OCCLUDED_BY", "OCCLUDED_BY"]
    assert hb_b == [0, 0, 0, 1, 0, 0, 0, 0, 0]
    assert pipe_b.recognized_history == [(0,), (0,), (), (0,), (), (), (), (), ()]
    assert anc_b.from_visible is True
    assert anc_b.last_embed_t == pytest.approx(9.0)
    assert anc_b.top1_sim == pytest.approx(0.72)


def test_track_gate_light_corner_hand_patch_reembed_and_first_resettle() -> None:
    """Light corner hand cover (<40%) re-embeds on RGB divergence, embeds unmatched corner holds,
    and embeds unlocked tracks on their first clean stationary resettle frame."""
    rgb = _textured_frame()
    q0 = _rotated_quad(200.0, 180.0, 63.0, 88.0, 0.0)
    b0 = _aabb(q0)
    bx, by, bw, bh = b0
    # Light hand covers ~25% of top-left corner of b0; heavy hand covers ~75% of b0.
    q_light_hand = _rotated_quad(bx + bw * 0.25, by + bh * 0.25, bw * 0.5, bh * 0.5, 0.0)
    q_heavy_hand = _rotated_quad(200.0, 180.0, 100.0, 110.0, 0.0)

    bcfg = BoardGraphConfig(tau_single=0.62, delta_single=0.05, min_consensus_obs=3)

    # 1. Unmatched face under light corner hand cover (25%) embeds even with high motion;
    #    heavy hand cover (>= 40%) still skips.
    gate_u = TrackGate(TrackGateConfig(enabled=True))
    rgb_hi = rgb.copy()
    rgb_hi[int(by) : int(by + bh), int(bx) : int(bx + bw)] = 250
    det_light = DetectedFrame(
        name="u-light",
        source="mem",
        t=0.5,
        frame_width=640,
        frame_height=360,
        analysis_width=640,
        analysis_height=360,
        cards=(
            DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),
            DetectedCard(index=1, box=_aabb(q_light_hand), score=0.92, cls=DETECTOR_HAND_CLASS, quad=q_light_hand),
        ),
        detect_ms=1.0,
    )
    det_heavy = DetectedFrame(
        name="u-heavy",
        source="mem",
        t=0.5,
        frame_width=640,
        frame_height=360,
        analysis_width=640,
        analysis_height=360,
        cards=(
            DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),
            DetectedCard(index=1, box=_aabb(q_heavy_hand), score=0.92, cls=DETECTOR_HAND_CLASS, quad=q_heavy_hand),
        ),
        detect_ms=1.0,
    )
    dec_u_light = gate_u.select_for_recognition(det_light, t_sec=0.5, rgb=rgb_hi, live_tracks=(), board_config=bcfg)
    dec_u_heavy = gate_u.select_for_recognition(det_heavy, t_sec=0.5, rgb=rgb_hi, live_tracks=(), board_config=bcfg)
    assert 0 in dec_u_light.recognize_indices
    assert 0 not in dec_u_heavy.recognize_indices

    # 2. Locked track under 25% corner hand cover skips when RGB patch still matches anchor,
    #    and re-embeds when RGB patch diverges (card swapped underneath fingers).
    board_l = BoardGraph(bcfg)
    gate_l = TrackGate(TrackGateConfig(enabled=True))
    pipe_l = _SplitScriptedPipeline(has_spatial=False)
    pipe_l.push_frame((DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),), {0: _make_rec("C-1", "Amber Kite")})
    tr0 = analyze_tracked_frame(pipe_l, rgb, t_sec=0.0, live_tracks=(), board_config=bcfg, gate=gate_l)
    bs0 = board_l.step(0.0, tr0.observations, frame_rgb=rgb, frame_size=(640, 360))
    gate_l.observe_step(bs0, tr0.observations, t_sec=0.0, rgb=rgb, recognized_indices=tr0.recognized_indices, frame_stats=tr0.stats)
    views_l = board_l.live_track_views()
    assert views_l[0].confirmed

    # Unchanged RGB under light corner hand -> skips and carries locked anchor.
    dec_same = gate_l.select_for_recognition(det_light, t_sec=0.5, rgb=rgb, live_tracks=views_l, board_config=bcfg)
    assert 0 not in dec_same.recognize_indices
    assert dec_same.carried_observations[0].top_candidates[0].card_id == "C-1"

    # Diverged RGB (different card landed under 25% corner fingers) -> MUST re-embed for Z-Stack Gate.
    rgb_swapped = rgb.copy()
    rgb_swapped[int(by) : int(by + bh), int(bx) : int(bx + bw)] = 255 - rgb_swapped[int(by) : int(by + bh), int(bx) : int(bx + bw)]
    dec_div = gate_l.select_for_recognition(det_light, t_sec=0.5, rgb=rgb_swapped, live_tracks=views_l, board_config=bcfg)
    assert 0 in dec_div.recognize_indices

    # Diverged RGB under heavy hand cover (>= 40%) still skips cleanly.
    dec_heavy_l = gate_l.select_for_recognition(det_heavy, t_sec=0.5, rgb=rgb_swapped, live_tracks=views_l, board_config=bcfg)
    assert 0 not in dec_heavy_l.recognize_indices

    # 3. Unlocked MOVING track on its first still resettle frame (not high motion) embeds immediately,
    #    and an unlocked track under 25% corner hand cover embeds even without a spatial stage.
    moving_view = TrackGateView(
        track_id=f"T{9}",
        num_id=9,
        cls=0,
        state="MOVING",
        confirmed=False,
        locked_identity=None,
        locked_card_id=None,
        lock_confidence=0.0,
        box=b0,
        settled_box=b0,
        quad=q0,
        settled_quad=q0,
        settled_streak=0,
        settled_obs_count=0,
        challenger_streak=0,
    )
    gate_m = TrackGate(TrackGateConfig(enabled=True, skip_occluded_without_spatial=True))
    gate_m._prev_luma = _rgb_to_luma(rgb)
    det_still = DetectedFrame(
        name="still",
        source="mem",
        t=0.5,
        frame_width=640,
        frame_height=360,
        analysis_width=640,
        analysis_height=360,
        cards=(DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),),
        detect_ms=1.0,
    )
    dec_still = gate_m.select_for_recognition(det_still, t_sec=0.5, rgb=rgb, live_tracks=(moving_view,), board_config=bcfg, has_spatial=False)
    assert 0 in dec_still.recognize_indices

    dec_lh_unlk = gate_m.select_for_recognition(det_light, t_sec=0.5, rgb=rgb_hi, live_tracks=(moving_view,), board_config=bcfg, has_spatial=False)
    assert 0 in dec_lh_unlk.recognize_indices

    dec_hh_unlk = gate_m.select_for_recognition(det_heavy, t_sec=0.5, rgb=rgb, live_tracks=(moving_view,), board_config=bcfg, has_spatial=False)
    assert 0 not in dec_hh_unlk.recognize_indices

    # 4. Unmatched face with BOTH light corner hand cover AND heavy card overlap (>= 28%) must skip.
    q_nbr_ov = _rotated_quad(235.0, 180.0, 63.0, 88.0, 0.0)  # covers ~44% of b0
    det_lh_ov = DetectedFrame(
        name="u-lh-ov",
        source="mem",
        t=0.5,
        frame_width=640,
        frame_height=360,
        analysis_width=640,
        analysis_height=360,
        cards=(
            DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),
            DetectedCard(index=1, box=_aabb(q_nbr_ov), score=0.95, cls=0, quad=q_nbr_ov),
            DetectedCard(index=2, box=_aabb(q_light_hand), score=0.92, cls=DETECTOR_HAND_CLASS, quad=q_light_hand),
        ),
        detect_ms=1.0,
    )
    dec_lh_ov = gate_u.select_for_recognition(det_lh_ov, t_sec=0.5, rgb=rgb, live_tracks=(), board_config=bcfg)
    assert 0 not in dec_lh_ov.recognize_indices

    # 5. Moving unlocked card under 25% light corner hand cover with non-locking reads must enter
    #    cooldown after min_embeds_before_occluded_cooldown frames (observe_step is_occ parity).
    board_cd = BoardGraph(bcfg)
    gate_cd = TrackGate(
        TrackGateConfig(
            enabled=True,
            min_embeds_before_occluded_cooldown=3,
            unlocked_retry_sec=5.0,
        )
    )
    pipe_cd = _SplitScriptedPipeline(has_spatial=False)
    mod_rec = _make_rec("C-1", "Amber Kite", sim=0.66, margin=0.12, accepted=True)
    rgb_alt = np.clip(rgb.astype(np.int16) + 12, 0, 255).astype(np.uint8)
    for _ in range(7):
        pipe_cd.push_frame(
            (
                DetectedCard(index=0, box=b0, score=0.95, cls=0, quad=q0),
                DetectedCard(index=1, box=_aabb(q_light_hand), score=0.92, cls=DETECTOR_HAND_CLASS, quad=q_light_hand),
            ),
            {0: mod_rec},
        )
    embedded_flags: list[bool] = []
    for k in range(7):
        frame_rgb = rgb if (k % 2 == 0) else rgb_alt
        t_sec = k * 0.5
        tracked = analyze_tracked_frame(
            pipe_cd,
            frame_rgb,
            t_sec=t_sec,
            live_tracks=board_cd.live_track_views(),
            board_config=bcfg,
            gate=gate_cd,
        )
        embedded_flags.append(0 in tracked.recognized_indices)
        bs = board_cd.step(t_sec, tracked.observations, frame_rgb=frame_rgb, frame_size=(640, 360))
        gate_cd.observe_step(
            bs,
            tracked.observations,
            t_sec=t_sec,
            rgb=frame_rgb,
            recognized_indices=tracked.recognized_indices,
            frame_stats=tracked.stats,
        )
    assert embedded_flags[:3] == [True, True, True]
    assert embedded_flags[3:] == [False, False, False, False]
