# SPDX-License-Identifier: Apache-2.0
"""Tests for Level 2 ``TableStateV2`` reducer, ``BoardGraph`` upgrades, and ``BridgeState`` pose fixes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cardvision.detect.quad import Quad, fold_angle_deg, quad_axis_angle_deg
from cardvision.infer.board_graph import (
    DETECTOR_HAND_CLASS,
    BoardCandidate,
    BoardGraph,
    BoardGraphConfig,
    BoardObservation,
    BoardStepResult,
    TrackSnapshot,
)
from cardvision.infer.table_state import (
    SeatSpec,
    TableLayout,
    TableStateConfig,
    TableStateV2,
    circular_mean_deg,
    events_to_jsonl,
    suggest_layout,
)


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


def _make_snap(
    frame_index: int,
    t_sec: float,
    track_id: str,
    *,
    card_id: str = "OGN-001",
    name: str = "Alpha",
    identity: str | None = None,
    state: str = "VISIBLE",
    cx: float = 300.0,
    cy: float = 540.0,
    w: float = 63.0,
    h: float = 88.0,
    angle_deg: float = 0.0,
    look: int | None = 0,
    confirmed: bool = True,
    matches_lock: bool = True,
    quad: Quad | None = None,
    settled_quad: Quad | None = None,
    settled_cx: float | None = None,
    settled_cy: float | None = None,
    lock_confidence: float = 0.91,
) -> TrackSnapshot:
    q = quad if quad is not None else _rotated_quad(cx, cy, w, h, angle_deg)
    scx = cx if settled_cx is None else settled_cx
    scy = cy if settled_cy is None else settled_cy
    sq = settled_quad if settled_quad is not None else _rotated_quad(scx, scy, w, h, angle_deg)
    box = _aabb(q)
    sbox = _aabb(sq)
    ident = card_id if identity is None else identity
    return TrackSnapshot(
        frame_index=frame_index,
        t_sec=t_sec,
        track_id=track_id,
        state=state,  # type: ignore[arg-type]
        box=box,
        occluded_by=(),
        locked_card_id=card_id if confirmed else None,
        locked_name=name if confirmed else None,
        locked_identity=ident if confirmed else None,
        lock_confidence=lock_confidence,
        confirmed=confirmed,
        moving_debounced=(state == "MOVING"),
        raw_top_id=card_id if matches_lock else "OTHER-999",
        raw_top_name=name if matches_lock else "Other",
        raw_accepted=matches_lock,
        quality_score=0.95,
        overlap_frac=0.0,
        motion_score=0.0,
        det_index=0,
        cls=0,
        quad=q,
        settled_box=sbox,
        settled_quad=sq,
        observed_look=look,
        observed_matches_lock=matches_lock,
    )


def _step(
    frame_index: int,
    t_sec: float,
    snaps: list[TrackSnapshot],
    *,
    discontinuity: bool = False,
    removed_tracks: tuple = (),
) -> BoardStepResult:
    return BoardStepResult(
        frame_index=frame_index,
        t_sec=t_sec,
        discontinuity=discontinuity,
        tracks=tuple(snaps),
        by_det_index={},
        removed_tracks=removed_tracks,
    )


def test_quad_angle_helpers_fold_and_axis() -> None:
    assert [fold_angle_deg(None, k) for k in range(4)] == [0.0, 90.0, 180.0, -90.0]
    assert fold_angle_deg(None, -2) == 180.0
    z = fold_angle_deg(_rotated_quad(100.0, 100.0, 63.0, 88.0, 0.0), 0)
    assert z == 0.0 and math.copysign(1.0, z) > 0.0
    assert fold_angle_deg(_rotated_quad(100.0, 100.0, 63.0, 88.0, -180.0), 0) == 180.0

    # Long edge of upright portrait card runs vertically (90 deg axis); 180 deg flip keeps axis 90 deg.
    q0 = _rotated_quad(100.0, 100.0, 63.0, 88.0, 0.0)
    q180 = _rotated_quad(100.0, 100.0, 63.0, 88.0, 180.0)
    q90 = _rotated_quad(100.0, 100.0, 63.0, 88.0, 90.0)
    q25 = _rotated_quad(100.0, 100.0, 63.0, 88.0, 25.0)
    assert quad_axis_angle_deg(q0) == pytest.approx(90.0, abs=1e-4)
    assert quad_axis_angle_deg(q180) == pytest.approx(90.0, abs=1e-4)
    assert quad_axis_angle_deg(q90) == pytest.approx(0.0, abs=1e-4)
    assert quad_axis_angle_deg(q25) == pytest.approx(115.0, abs=1e-4)


def test_layouts_lr_tb_solo_unset_and_center_strip() -> None:
    fw, fh = 1920, 1080

    # 2p_lr: Seat A left (+90 upright), Seat B right (-90 upright), center strip neutral (tapped=None).
    lr = TableStateV2(TableLayout.preset("2p_lr"))
    snaps = [
        _make_snap(0, 0.0, "trk-1", cx=380.0, cy=540.0, angle_deg=90.0),    # A upright
        _make_snap(0, 0.0, "trk-2", cx=380.0, cy=740.0, angle_deg=0.0),     # A sideways (tapped)
        _make_snap(0, 0.0, "trk-3", cx=1500.0, cy=540.0, angle_deg=-90.0),  # B upright
        _make_snap(0, 0.0, "trk-4", cx=1500.0, cy=740.0, angle_deg=180.0),  # B sideways (tapped)
        _make_snap(0, 0.0, "trk-5", cx=960.0, cy=540.0, angle_deg=0.0),     # center strip
    ]
    lr.step(_step(0, 0.0, snaps), frame_size=(fw, fh))
    res = lr.step(_step(1, 0.5, [
        _make_snap(1, 0.5, "trk-1", cx=380.0, cy=540.0, angle_deg=90.0),
        _make_snap(1, 0.5, "trk-2", cx=380.0, cy=740.0, angle_deg=0.0),
        _make_snap(1, 0.5, "trk-3", cx=1500.0, cy=540.0, angle_deg=-90.0),
        _make_snap(1, 0.5, "trk-4", cx=1500.0, cy=740.0, angle_deg=180.0),
        _make_snap(1, 0.5, "trk-5", cx=960.0, cy=540.0, angle_deg=0.0),
    ]), frame_size=(fw, fh))
    by_t = {c.track_id: c for c in res.cards}
    assert by_t["trk-1"].seat == "A" and by_t["trk-1"].tapped is False and by_t["trk-1"].pose == "parallel"
    assert by_t["trk-2"].seat == "A" and by_t["trk-2"].tapped is True and by_t["trk-2"].pose == "sideways"
    assert by_t["trk-3"].seat == "B" and by_t["trk-3"].tapped is False and by_t["trk-3"].pose == "parallel"
    assert by_t["trk-4"].seat == "B" and by_t["trk-4"].tapped is True and by_t["trk-4"].pose == "sideways"
    assert by_t["trk-5"].seat is None and by_t["trk-5"].relative_angle_deg is None and by_t["trk-5"].tapped is None
    assert by_t["trk-5"].pose == "sideways"

    # 2p_lr_upright: Seat A left (0/180 upright), Seat B right (0/180 upright), center vertical.
    lru = TableStateV2(TableLayout.preset("2p_lr_upright"))
    lru_snaps = [
        _make_snap(0, 0.0, "trk-1", cx=380.0, cy=540.0, angle_deg=0.0),     # A vertical upright
        _make_snap(0, 0.0, "trk-2", cx=380.0, cy=740.0, angle_deg=90.0),    # A horizontal (tapped)
        _make_snap(0, 0.0, "trk-3", cx=1500.0, cy=540.0, angle_deg=180.0),  # B vertical upright (180 folded = 0)
        _make_snap(0, 0.0, "trk-4", cx=1500.0, cy=740.0, angle_deg=-90.0),  # B horizontal (tapped)
        _make_snap(0, 0.0, "trk-5", cx=960.0, cy=540.0, angle_deg=0.0),     # center vertical -> parallel
    ]
    lru.step(_step(0, 0.0, lru_snaps), frame_size=(fw, fh))
    res_lru = lru.step(_step(1, 0.5, [
        _make_snap(1, 0.5, "trk-1", cx=380.0, cy=540.0, angle_deg=0.0),
        _make_snap(1, 0.5, "trk-2", cx=380.0, cy=740.0, angle_deg=90.0),
        _make_snap(1, 0.5, "trk-3", cx=1500.0, cy=540.0, angle_deg=180.0),
        _make_snap(1, 0.5, "trk-4", cx=1500.0, cy=740.0, angle_deg=-90.0),
        _make_snap(1, 0.5, "trk-5", cx=960.0, cy=540.0, angle_deg=0.0),
    ]), frame_size=(fw, fh))
    by_lru = {c.track_id: c for c in res_lru.cards}
    assert by_lru["trk-1"].seat == "A" and by_lru["trk-1"].tapped is False and by_lru["trk-1"].pose == "parallel"
    assert by_lru["trk-2"].seat == "A" and by_lru["trk-2"].tapped is True and by_lru["trk-2"].pose == "sideways"
    assert by_lru["trk-3"].seat == "B" and by_lru["trk-3"].tapped is False and by_lru["trk-3"].pose == "parallel"
    assert by_lru["trk-4"].seat == "B" and by_lru["trk-4"].tapped is True and by_lru["trk-4"].pose == "sideways"
    assert by_lru["trk-5"].seat is None and by_lru["trk-5"].tapped is None and by_lru["trk-5"].pose == "parallel"

    # 2p_tb: Seat A top (180 upright), Seat B bottom (0 upright), center strip neutral.
    tb = TableStateV2(TableLayout.preset("2p_tb"))
    tb_snaps = [
        _make_snap(0, 0.0, "trk-1", cx=600.0, cy=200.0, angle_deg=180.0),
        _make_snap(0, 0.0, "trk-2", cx=800.0, cy=200.0, angle_deg=90.0),
        _make_snap(0, 0.0, "trk-3", cx=600.0, cy=880.0, angle_deg=0.0),
        _make_snap(0, 0.0, "trk-4", cx=800.0, cy=880.0, angle_deg=-90.0),
        _make_snap(0, 0.0, "trk-5", cx=960.0, cy=540.0, angle_deg=90.0),
    ]
    tb.step(_step(0, 0.0, tb_snaps), frame_size=(fw, fh))
    res_tb = tb.step(_step(1, 0.5, tb_snaps), frame_size=(fw, fh))
    by_tb = {c.track_id: c for c in res_tb.cards}
    assert by_tb["trk-1"].seat == "A" and by_tb["trk-1"].tapped is False
    assert by_tb["trk-2"].seat == "A" and by_tb["trk-2"].tapped is True
    assert by_tb["trk-3"].seat == "B" and by_tb["trk-3"].tapped is False
    assert by_tb["trk-4"].seat == "B" and by_tb["trk-4"].tapped is True
    assert by_tb["trk-5"].seat is None and by_tb["trk-5"].tapped is None and by_tb["trk-5"].pose == "sideways"

    # Solo with upright=0.0 and unset layout.
    solo = TableStateV2(TableLayout.preset("solo", solo_upright_deg=0.0))
    solo_s = [_make_snap(0, 0.0, "trk-1", cx=960.0, cy=540.0, angle_deg=0.0)]
    solo.step(_step(0, 0.0, solo_s), frame_size=(fw, fh))
    res_solo = solo.step(_step(1, 0.5, solo_s), frame_size=(fw, fh))
    assert res_solo.cards[0].seat == "A" and res_solo.cards[0].tapped is False

    unset = TableStateV2(TableLayout.preset("unset"))
    unset.step(_step(0, 0.0, solo_s), frame_size=(fw, fh))
    res_unset = unset.step(_step(1, 0.5, solo_s), frame_size=(fw, fh))
    assert res_unset.cards[0].seat is None
    assert res_unset.cards[0].relative_angle_deg is None
    assert res_unset.cards[0].pose == "unknown"
    assert res_unset.cards[0].tapped is None


def test_deadband_hysteresis_and_single_frame_glitch_rejection() -> None:
    reducer = TableStateV2(TableLayout.preset("solo"))
    fw, fh = 1280, 720
    all_events = []

    def push(idx: int, deg: float):
        res = reducer.step(_step(idx, idx * 0.5, [_make_snap(idx, idx * 0.5, "trk-1", angle_deg=deg)]), frame_size=(fw, fh))
        all_events.extend(res.events)
        return res.cards[0]

    # Settle upright (0 deg).
    c = push(0, 0.0)
    assert c.angle_deg is None and c.pose == "unknown" and c.tapped is None
    c = push(1, 0.0)
    assert c.angle_deg == 0.0 and c.pose == "parallel" and c.tapped is False

    # Single-frame 90 deg glitch must not flip tapped or emit card.turned.
    c = push(2, 90.0)
    assert c.angle_deg == 0.0 and c.pose == "parallel" and c.tapped is False
    c = push(3, 0.0)
    assert c.angle_deg == 0.0 and c.pose == "parallel" and c.tapped is False

    # Deadband (35, 55) retains parallel.
    c = push(4, 45.0)
    c = push(5, 45.0)
    assert c.angle_deg == 45.0 and c.pose == "parallel" and c.tapped is False

    # Two consecutive frames >= 55 emit exactly one card.turned.
    c = push(6, 88.0)
    assert c.pose == "parallel" and c.tapped is False
    c = push(7, 90.0)
    assert c.angle_deg == 89.0 and c.pose == "sideways" and c.tapped is True
    assert sum(1 for e in all_events if e.kind == "card.turned") == 1

    # Deadband (35, 55) coming back retains sideways.
    push(8, 45.0)
    c = push(9, 45.0)
    assert c.angle_deg == 45.0 and c.pose == "sideways" and c.tapped is True
    assert sum(1 for e in all_events if e.kind == "card.turned") == 1

    # Two consecutive frames <= 35 untap cleanly.
    push(10, 20.0)
    c = push(11, 20.0)
    assert c.angle_deg == 20.0 and c.pose == "parallel" and c.tapped is False
    assert sum(1 for e in all_events if e.kind == "card.turned") == 2


def test_zero_pose_pollution_during_moving_occluded_missing_and_mismatch() -> None:
    reducer = TableStateV2(TableLayout.preset("2p_lr"))
    fw, fh = 1920, 1080
    # Settle Seat A upright (+90).
    reducer.step(_step(0, 0.0, [_make_snap(0, 0.0, "trk-1", cx=380.0, cy=540.0, angle_deg=90.0)]), frame_size=(fw, fh))
    c0 = reducer.step(
        _step(1, 0.5, [_make_snap(1, 0.5, "trk-1", cx=380.0, cy=540.0, angle_deg=90.0)]),
        frame_size=(fw, fh),
    ).cards[0]
    assert c0.angle_deg == 90.0 and c0.seat == "A" and c0.tapped is False and c0.settled is True

    for idx, (state, matches, bad_angle) in enumerate(
        [
            ("MOVING", True, 0.0),
            ("OCCLUDED_BY", True, 180.0),
            ("MISSING", False, -45.0),
            ("VISIBLE", False, 0.0),
            ("VISIBLE", False, 0.0),
        ],
        start=2,
    ):
        c = reducer.step(
            _step(
                idx,
                idx * 0.5,
                [_make_snap(idx, idx * 0.5, "trk-1", cx=1500.0, cy=540.0, angle_deg=bad_angle, state=state, matches_lock=matches)],
            ),
            frame_size=(fw, fh),
        ).cards[0]
        assert c.angle_deg == 90.0
        assert c.relative_angle_deg == 0.0
        assert c.pose == "parallel"
        assert c.tapped is False
        assert c.seat == "A"
        assert c.settled is False
        assert c.held is True


def test_multicopy_and_non_reused_instance_ids_across_resets() -> None:
    reducer = TableStateV2(TableLayout.preset("2p_lr"))
    fw, fh = 1920, 1080
    copies = [
        _make_snap(0, 0.0, "trk-1", card_id="OGN-089", name="Mind Rune", cx=300.0, cy=300.0, angle_deg=90.0),
        _make_snap(0, 0.0, "trk-2", card_id="OGN-089", name="Mind Rune", cx=300.0, cy=500.0, angle_deg=90.0),
        _make_snap(0, 0.0, "trk-3", card_id="OGN-089", name="Mind Rune", cx=300.0, cy=700.0, angle_deg=90.0),
    ]
    r0 = reducer.step(_step(0, 0.0, copies), frame_size=(fw, fh))
    ids_ep1 = {c.instance_id for c in r0.cards}
    assert ids_ep1 == {"1:1", "1:2", "1:3"}

    # Discontinuity advances epoch and never reuses counter values.
    r1 = reducer.step(
        _step(1, 20.0, [_make_snap(1, 20.0, "trk-1", card_id="OGN-089", name="Mind Rune", cx=300.0, cy=300.0, angle_deg=90.0)], discontinuity=True),
        frame_size=(fw, fh),
    )
    assert r1.epoch == 2
    assert r1.cards[0].instance_id == "2:4"
    assert any(e.kind == "table.reset" for e in r1.events)
    assert {e.payload["instanceId"] for e in r1.events if e.kind == "card.left"} == ids_ep1

    # Explicit reset advances epoch again; counter keeps incrementing.
    reset_evs = reducer.reset(t_sec=21.0)
    assert reducer.epoch == 3
    assert any(e.kind == "table.reset" for e in reset_evs)
    r2 = reducer.step(
        _step(2, 21.5, [_make_snap(2, 21.5, "trk-1", card_id="OGN-089", name="Mind Rune", cx=300.0, cy=300.0, angle_deg=90.0)]),
        frame_size=(fw, fh),
    )
    assert r2.cards[0].instance_id == "3:5"
    seqs = [e.seq for e in (*r0.events, *r1.events, *reset_evs, *r2.events)]
    assert seqs == sorted(seqs) and len(seqs) == len(set(seqs))

    # Layout change increments epoch without faking card.left / card.entered.
    lay_ev = reducer.set_layout(TableLayout.preset("2p_tb"), t_sec=22.0)
    assert lay_ev.kind == "table.layout" and lay_ev.epoch == 4
    r3 = reducer.step(
        _step(3, 22.5, [_make_snap(3, 22.5, "trk-1", card_id="OGN-089", name="Mind Rune", cx=300.0, cy=300.0, angle_deg=180.0)]),
        frame_size=(fw, fh),
    )
    assert r3.cards[0].instance_id == "3:5"
    assert not any(e.kind in ("card.left", "card.entered") for e in r3.events)


def test_table_roi_admission_and_non_destructive_hud_flag() -> None:
    fw, fh = 1920, 1080
    # table_roi excludes right sidebar HUD card while keeping overlapping hands intact.
    layout_roi = TableLayout.preset("2p_lr", table_roi=(0.0, 0.0, 0.80, 1.0), min_roi_area_frac=0.70)
    r_roi = TableStateV2(layout_roi)
    snaps = [
        _make_snap(0, 0.0, "trk-1", card_id="HUD-1", name="Sidebar Highlight", cx=1750.0, cy=540.0, w=250.0, h=350.0),
        _make_snap(0, 0.0, "trk-2", card_id="TBL-1", name="Table Card", cx=500.0, cy=540.0, w=120.0, h=168.0),
    ]
    hand = (0.20, 0.40, 0.15, 0.20)
    res = r_roi.step(_step(0, 0.0, snaps), frame_size=(fw, fh), hands=(hand,))
    assert [c.card_id for c in res.cards] == ["TBL-1"]
    assert res.hands == (hand,)

    # Without table_roi, >= 4 tracks flag oversized border HUD cards non-destructively and exclude them from suggest_layout.
    r_auto = TableStateV2(TableLayout.preset("unset"))
    auto_snaps = [
        _make_snap(0, 0.0, "trk-1", card_id="A1", cx=300.0, cy=300.0, w=63.0, h=88.0, angle_deg=90.0),
        _make_snap(0, 0.0, "trk-2", card_id="A2", cx=300.0, cy=500.0, w=63.0, h=88.0, angle_deg=90.0),
        _make_snap(0, 0.0, "trk-3", card_id="A3", cx=300.0, cy=700.0, w=63.0, h=88.0, angle_deg=90.0),
        _make_snap(0, 0.0, "trk-4", card_id="B1", cx=1400.0, cy=300.0, w=63.0, h=88.0, angle_deg=-90.0),
        _make_snap(0, 0.0, "trk-5", card_id="B2", cx=1400.0, cy=500.0, w=63.0, h=88.0, angle_deg=-90.0),
        _make_snap(0, 0.0, "trk-6", card_id="B3", cx=1400.0, cy=700.0, w=63.0, h=88.0, angle_deg=-90.0),
        _make_snap(0, 0.0, "trk-7", card_id="HUD", cx=1760.0, cy=200.0, w=126.0, h=176.0, angle_deg=0.0),  # 4x area, border
    ]
    r_auto.step(_step(0, 0.0, auto_snaps), frame_size=(fw, fh))
    res_auto = r_auto.step(_step(1, 0.5, auto_snaps), frame_size=(fw, fh))
    by_cid = {c.card_id: c for c in res_auto.cards}
    assert by_cid["HUD"].suspect_overlay is True
    assert by_cid["A1"].suspect_overlay is False
    assert len(res_auto.cards) == 7  # non-destructive
    sugg = r_auto.suggest_layout(hands=((0.0, 0.4, 0.1, 0.2),))
    assert sugg is not None and sugg.layout == "2p_lr" and sugg.overall_purity == 1.0
    assert sugg.hand_border_cue == "2p_lr"


def test_in_track_card_moved_vs_inplace_rotation_and_jitter() -> None:
    reducer = TableStateV2(TableLayout.preset("2p_lr"))
    fw, fh = 1920, 1080
    evs = []

    def push(idx: int, cx: float, cy: float, angle: float = 90.0):
        res = reducer.step(
            _step(idx, idx * 0.5, [_make_snap(idx, idx * 0.5, "trk-1", cx=cx, cy=cy, w=63.0, h=88.0, angle_deg=angle)]),
            frame_size=(fw, fh),
        )
        evs.extend(res.events)

    push(0, 380.0, 540.0, 90.0)
    push(1, 380.0, 540.0, 90.0)
    # Jitter and in-place rotation must not emit card.moved.
    push(2, 384.0, 542.0, 90.0)
    push(3, 380.0, 540.0, 0.0)
    push(4, 380.0, 540.0, 0.0)
    assert not any(e.kind == "card.moved" for e in evs)

    # Displace >= 0.60 * 63 = 37.8 px (here 1120 px across to Seat B) and settle 2 frames.
    push(5, 1500.0, 540.0, -90.0)
    assert not any(e.kind == "card.moved" for e in evs)
    push(6, 1500.0, 540.0, -90.0)
    moved = [e for e in evs if e.kind == "card.moved"]
    assert len(moved) == 1
    assert moved[0].payload["fromSeat"] == "A"
    assert moved[0].payload["toSeat"] == "B"
    assert moved[0].payload["distShortEdges"] >= 0.60
    assert moved[0].payload["transition"] == "board_to_board"


def test_suggest_layout_rejects_low_voter_rested_and_ambiguous() -> None:
    def mk(i: int, cx: float, cy: float, ang: float, settled: bool = True):
        r = TableStateV2(TableLayout.preset("unset"))
        s = _make_snap(0, 0.0, f"trk-{i}", cx=cx * 1000, cy=cy * 1000, angle_deg=ang)
        r.step(_step(0, 0.0, [s]), frame_size=(1000, 1000))
        c = r.step(_step(1, 0.5, [s]), frame_size=(1000, 1000)).cards[0]
        if not settled:
            object.__setattr__(c, "settled", False)
        return c

    # Only 2 voters per side -> None.
    low = [mk(1, 0.2, 0.3, 90), mk(2, 0.2, 0.7, 90), mk(3, 0.8, 0.3, -90), mk(4, 0.8, 0.7, -90)]
    assert suggest_layout(low) is None

    # Rested-heavy (75% overall purity) -> None.
    rested = [
        mk(1, 0.2, 0.2, 90), mk(2, 0.2, 0.5, 90), mk(3, 0.2, 0.8, 0),
        mk(4, 0.8, 0.2, -90), mk(5, 0.8, 0.5, -90), mk(6, 0.8, 0.8, 180),
        mk(7, 0.3, 0.4, 90), mk(8, 0.7, 0.4, -90),
    ]
    assert suggest_layout(rested) is None

    # Ambiguous board (top/bottom also matches well, <20 pp lead) -> None.
    ambig = [
        mk(1, 0.2, 0.2, 90), mk(2, 0.2, 0.3, 180), mk(3, 0.2, 0.8, 90),
        mk(4, 0.8, 0.2, -90), mk(5, 0.8, 0.3, 180), mk(6, 0.8, 0.8, -90),
    ]
    assert suggest_layout(ambig) is None


def test_jsonl_determinism_across_independent_runs() -> None:
    def run_once() -> str:
        reducer = TableStateV2(TableLayout.preset("2p_lr"), config=TableStateConfig(session_id="det-test"))
        all_evs = []
        seq = [
            [_make_snap(0, 0.0, "trk-1", cx=380.0, cy=540.0, angle_deg=90.0), _make_snap(0, 0.0, "trk-2", cx=1500.0, cy=540.0, angle_deg=-90.0)],
            [_make_snap(1, 0.5, "trk-1", cx=380.0, cy=540.0, angle_deg=90.0), _make_snap(1, 0.5, "trk-2", cx=1500.0, cy=540.0, angle_deg=-90.0)],
            [_make_snap(2, 1.0, "trk-1", cx=380.0, cy=540.0, angle_deg=0.0, state="MOVING"), _make_snap(2, 1.0, "trk-2", cx=1500.0, cy=540.0, angle_deg=-90.0)],
            [_make_snap(3, 1.5, "trk-1", cx=380.0, cy=540.0, angle_deg=0.0), _make_snap(3, 1.5, "trk-2", cx=1500.0, cy=540.0, angle_deg=-90.0)],
            [_make_snap(4, 2.0, "trk-1", cx=380.0, cy=540.0, angle_deg=0.0), _make_snap(4, 2.0, "trk-2", cx=1500.0, cy=540.0, angle_deg=-90.0)],
        ]
        for idx, snaps in enumerate(seq):
            res = reducer.step(_step(idx, idx * 0.5, snaps), frame_size=(1920, 1080))
            all_evs.extend(res.events)
        return events_to_jsonl(all_evs)

    j1 = run_once()
    j2 = run_once()
    assert j1 == j2 and j1.endswith("\n")


def test_board_graph_axis_rotation_resettles_and_removal_reasons() -> None:
    g = BoardGraph(BoardGraphConfig(empty_remove_sec=1.0, replacement_clear_sec=0.5, settle_frames_needed=2))

    def obs(idx: int, cid: str, q: Quad, *, cls: int = 0, accepted: bool = True, look: int = 0) -> BoardObservation:
        return BoardObservation(
            det_index=idx,
            box=_aabb(q),
            det_score=0.95,
            cls=cls,
            quad=q,
            orientation=look,
            top_candidates=(BoardCandidate(identity=cid, card_id=cid, name=cid, similarity=0.9),),
            top1_sim=0.9,
            margin=0.25,
            raw_accepted=accepted,
            glare_frac=0.0,
            sharpness=0.9,
            haze_contrast=0.8,
            motion_score=0.0,
        )

    q_up = _rotated_quad(200.0, 200.0, 63.0, 88.0, 0.0)
    q_rot25 = _rotated_quad(200.0, 200.0, 63.0, 88.0, 25.0)
    s0 = g.step(0.0, [obs(0, "C1", q_up)])
    assert s0.tracks[0].state == "VISIBLE" and s0.tracks[0].observed_matches_lock is True
    assert s0.tracks[0].observed_look == 0 and s0.tracks[0].settled_quad == q_up

    # 25 deg quad rotation (>= 18 deg) triggers MOVING even when AABB aspect does not flip.
    s1 = g.step(0.5, [obs(0, "C1", q_rot25)])
    assert s1.tracks[0].state == "MOVING"
    assert s1.tracks[0].settled_quad == q_up

    # Steady at 25 deg re-settles cleanly after settle_frames_needed=2 without deadlocking.
    s2 = g.step(1.0, [obs(0, "C1", q_rot25)])
    assert s2.tracks[0].state == "MOVING"
    s3 = g.step(1.5, [obs(0, "C1", q_rot25)])
    assert s3.tracks[0].state == "VISIBLE"
    assert s3.tracks[0].settled_quad == q_rot25

    # Single-frame cls=back flicker holds the locked track without emitting face_hidden.
    s4_flicker = g.step(2.0, [obs(0, "C1", q_rot25, cls=1, accepted=False)])
    first_tid = s1.tracks[0].track_id
    assert not any(r.track_id == first_tid and r.reason == "face_hidden" for r in s4_flicker.removed_tracks)
    assert s4_flicker.tracks[0].state == "OCCLUDED_BY" and s4_flicker.tracks[0].locked_card_id == "C1"

    # Second consecutive cls=back frame confirms the flip and emits exact face_hidden reason.
    s4 = g.step(2.5, [obs(0, "C1", q_rot25, cls=1, accepted=False)])
    assert any(r.track_id == first_tid and r.reason == "face_hidden" for r in s4.removed_tracks)

    # Clear removal emits exact clear reason; discontinuity emits discontinuity.
    s5 = g.step(3.0, [obs(0, "C2", q_up)])
    g.step(3.5, [], frame_size=(640, 360), frame_rgb=np.zeros((360, 640, 3), dtype=np.uint8))
    s6 = g.step(4.7, [], frame_size=(640, 360), frame_rgb=np.zeros((360, 640, 3), dtype=np.uint8))
    second_tid = s5.tracks[0].track_id
    assert second_tid != first_tid
    assert any(r.track_id == second_tid and r.reason == "clear" for r in s6.removed_tracks)

    # Hand detection stays separate (no card track).
    s7 = g.step(5.0, [obs(0, "C3", q_up), BoardObservation(det_index=1, box=(0, 0, 10, 10), det_score=0.9, cls=DETECTOR_HAND_CLASS)])
    s8 = g.step(20.5, [])
    assert s8.discontinuity is True
    assert any(r.track_id == s7.tracks[0].track_id and r.reason == "discontinuity" for r in s8.removed_tracks)


def test_board_graph_cls_flip_resets_settled_geometry() -> None:
    g = BoardGraph(BoardGraphConfig(include_backs=True, settle_frames_needed=2))
    q0 = _rotated_quad(200.0, 200.0, 63.0, 88.0, 0.0)
    q1 = _rotated_quad(200.0, 200.0, 63.0, 88.0, 12.0)  # < 18 deg axis_rot, high IoU

    def obs(cid: str, q: Quad, *, cls: int, accepted: bool) -> BoardObservation:
        return BoardObservation(
            det_index=0,
            box=_aabb(q),
            det_score=0.95,
            cls=cls,
            quad=q,
            orientation=0,
            top_candidates=(BoardCandidate(identity=cid, card_id=cid, name=cid, similarity=0.9),),
            top1_sim=0.9,
            margin=0.25,
            raw_accepted=accepted,
            glare_frac=0.0,
            sharpness=0.9,
            haze_contrast=0.8,
            motion_score=0.0,
        )

    s0 = g.step(0.0, [obs("BACK", q0, cls=1, accepted=False)])
    assert s0.tracks[0].settled_quad == q0
    s1 = g.step(0.5, [obs("FACE-A", q1, cls=0, accepted=True)])
    assert s1.tracks[0].state == "VISIBLE"
    assert s1.tracks[0].settled_quad == q1
    assert s1.tracks[0].settled_box == _aabb(q1)


def test_table_state_include_backs_flip_emits_left_and_new_instance() -> None:
    reducer = TableStateV2(TableLayout.preset("solo"))
    fw, fh = 1280, 720
    r0 = reducer.step(_step(0, 0.0, [_make_snap(0, 0.0, "trk-1", card_id="C1", name="Card 1")]), frame_size=(fw, fh))
    assert r0.cards[0].instance_id == "1:1"

    # Flip face-down with include_backs=True: track stays in BoardStepResult with confirmed=False, cls=1.
    back_snap = TrackSnapshot(
        frame_index=1,
        t_sec=0.5,
        track_id="trk-1",
        state="VISIBLE",
        box=(100.0, 100.0, 63.0, 88.0),
        occluded_by=(),
        locked_card_id=None,
        locked_name=None,
        locked_identity=None,
        lock_confidence=0.0,
        confirmed=False,
        moving_debounced=False,
        raw_top_id=None,
        raw_top_name=None,
        raw_accepted=False,
        quality_score=0.9,
        overlap_frac=0.0,
        motion_score=0.0,
        cls=1,
        settled_box=(100.0, 100.0, 63.0, 88.0),
        settled_quad=_rotated_quad(131.5, 144.0, 63.0, 88.0, 0.0),
    )
    r1 = reducer.step(_step(1, 0.5, [back_snap]), frame_size=(fw, fh))
    left_evs = [e for e in r1.events if e.kind == "card.left"]
    assert len(left_evs) == 1
    assert left_evs[0].payload["instanceId"] == "1:1"
    assert left_evs[0].payload["reason"] == "face_hidden"

    # Flip back face-up as C2: must allocate a new instanceId and emit card.entered (not card.identified).
    r2 = reducer.step(_step(2, 1.0, [_make_snap(2, 1.0, "trk-1", card_id="C2", name="Card 2")]), frame_size=(fw, fh))
    assert r2.cards[0].instance_id == "1:2"
    assert any(e.kind == "card.entered" and e.payload["instanceId"] == "1:2" for e in r2.events)
    assert not any(e.kind == "card.identified" for e in r2.events)


def test_circular_wrap_exclude_rects_move_gate_and_non_finite_validation() -> None:
    assert circular_mean_deg([179.0, -179.0]) == pytest.approx(180.0, abs=1e-4)

    # 1. Circular wrap-around 179 -> -179 commits 180.0 cleanly inside TableStateV2.
    wrap_r = TableStateV2(TableLayout.preset("2p_tb"))
    wrap_r.step(_step(0, 0.0, [_make_snap(0, 0.0, "trk-1", cx=500.0, cy=200.0, angle_deg=179.0)]), frame_size=(1000, 1000))
    res_w = wrap_r.step(_step(1, 0.5, [_make_snap(1, 0.5, "trk-1", cx=500.0, cy=200.0, angle_deg=-179.0)]), frame_size=(1000, 1000))
    assert res_w.cards[0].angle_deg == 180.0
    assert res_w.cards[0].pose == "parallel" and res_w.cards[0].tapped is False

    # 2. exclude_rects filters interior PiP detections and emits roi_excluded when an entered card enters it.
    ex_r = TableStateV2(TableLayout.preset("solo", exclude_rects=((0.60, 0.60, 0.30, 0.30),)))
    r_in = ex_r.step(
        _step(0, 0.0, [
            _make_snap(0, 0.0, "trk-1", card_id="TBL", cx=200.0, cy=200.0),
            _make_snap(0, 0.0, "trk-2", card_id="PIP", cx=750.0, cy=750.0),
        ]),
        frame_size=(1000, 1000),
    )
    assert [c.card_id for c in r_in.cards] == ["TBL"]
    r_out = ex_r.step(
        _step(1, 0.5, [_make_snap(1, 0.5, "trk-1", card_id="TBL", cx=750.0, cy=750.0)]),
        frame_size=(1000, 1000),
    )
    assert r_out.cards == ()
    assert any(e.kind == "card.left" and e.payload["reason"] == "roi_excluded" for e in r_out.events)

    # 3. card.moved waits for angle consensus so toSeat matches CardStateV2.seat and settled=True on the same frame.
    mv_r = TableStateV2(TableLayout.preset("2p_lr"))
    mv_r.step(_step(0, 0.0, [_make_snap(0, 0.0, "trk-1", cx=200.0, cy=500.0, angle_deg=90.0)]), frame_size=(1000, 1000))
    mv_r.step(_step(1, 0.5, [_make_snap(1, 0.5, "trk-1", cx=200.0, cy=500.0, angle_deg=90.0)]), frame_size=(1000, 1000))
    mv_r.step(_step(2, 1.0, [_make_snap(2, 1.0, "trk-1", cx=800.0, cy=500.0, angle_deg=-90.0)]), frame_size=(1000, 1000))
    r_unsettled = mv_r.step(_step(3, 1.5, [_make_snap(3, 1.5, "trk-1", cx=800.0, cy=500.0, angle_deg=-70.0)]), frame_size=(1000, 1000))
    assert not any(e.kind == "card.moved" for e in r_unsettled.events)
    assert r_unsettled.cards[0].seat == "A" and r_unsettled.cards[0].settled is False
    r_settled = mv_r.step(_step(4, 2.0, [_make_snap(4, 2.0, "trk-1", cx=800.0, cy=500.0, angle_deg=-70.0)]), frame_size=(1000, 1000))
    mv_evs = [e for e in r_settled.events if e.kind == "card.moved"]
    assert len(mv_evs) == 1
    assert mv_evs[0].payload["toSeat"] == r_settled.cards[0].seat == "B"
    assert r_settled.cards[0].settled is True

    # 4. Non-finite floats rejected cleanly.
    with pytest.raises(ValueError):
        SeatSpec("A", float("nan"), (0.0, 0.0, 0.5, 1.0))
    for kwargs in (
        {"angle_agree_deg": float("inf")},
        {"move_dist_short_edges": float("nan")},
        {"move_agree_short_edges": float("inf")},
        {"hud_border_frac": float("nan")},
        {"hud_border_area_mult": 1.0},
        {"hud_global_area_mult": float("inf")},
        {"hud_min_tracks": 0},
    ):
        with pytest.raises(ValueError):
            TableStateConfig(**kwargs)


def test_set_layout_refreshes_current_cards_and_drops_out_of_roi() -> None:
    reducer = TableStateV2(TableLayout.preset("2p_lr"))
    snaps = [
        _make_snap(0, 0.0, "trk-1", card_id="IN", cx=250.0, cy=500.0, angle_deg=90.0),
        _make_snap(0, 0.0, "trk-2", card_id="OUT", cx=880.0, cy=500.0, angle_deg=-90.0),
    ]
    reducer.step(_step(0, 0.0, snaps), frame_size=(1000, 1000))
    snaps1 = [
        _make_snap(1, 0.5, "trk-1", card_id="IN", cx=250.0, cy=500.0, angle_deg=90.0),
        _make_snap(1, 0.5, "trk-2", card_id="OUT", cx=880.0, cy=500.0, angle_deg=-90.0),
    ]
    r1 = reducer.step(_step(1, 0.5, snaps1), frame_size=(1000, 1000))
    assert len(r1.cards) == 2
    assert all(c.settled and c.seat is not None and c.pose == "parallel" and c.tapped is False for c in r1.cards)

    prev_epoch = reducer.epoch
    ev = reducer.set_layout(
        TableLayout.preset("2p_tb", table_roi=(0.10, 0.0, 0.55, 1.0), exclude_rects=((0.0, 0.0, 0.05, 0.2),)),
        t_sec=1.0,
    )
    assert ev.kind == "table.layout" and ev.epoch == prev_epoch + 1
    assert [c.card_id for c in reducer.cards] == ["IN"]
    in_card = reducer.cards[0]
    assert in_card.pose == "unknown"
    assert in_card.tapped is None
    assert in_card.seat is None
    assert in_card.relative_angle_deg is None
    assert in_card.settled is False


def test_cross_track_reid_fast_drag_and_same_frame_break() -> None:
    from cardvision.infer.board_graph import RemovedTrackRecord

    fw, fh = 1920, 1080
    reducer = TableStateV2(TableLayout.preset("2p_lr"))

    # Settle trk_1 in Seat A.
    reducer.step(
        _step(0, 0.0, [_make_snap(0, 0.0, "trk_1", card_id="OGN-001", name="Alpha", cx=380.0, cy=540.0, angle_deg=90.0)]),
        frame_size=(fw, fh),
    )
    reducer.step(
        _step(1, 0.5, [_make_snap(1, 0.5, "trk_1", card_id="OGN-001", name="Alpha", cx=380.0, cy=540.0, angle_deg=90.0)]),
        frame_size=(fw, fh),
    )

    # Fast drag breaks trk_1 (removed with reason="clear") and spawns trk_2 in Seat B on a later frame.
    r_left = reducer.step(
        _step(
            2,
            1.0,
            [],
            removed_tracks=(RemovedTrackRecord(track_id="trk_1", reason="clear", last_seen_t=0.5, locked_card_id="OGN-001"),),
        ),
        frame_size=(fw, fh),
    )
    left_evs = [e for e in r_left.events if e.kind == "card.left"]
    assert len(left_evs) == 1 and left_evs[0].payload["instanceId"] == "1:1"
    assert "transition" not in left_evs[0].payload

    r_relink = reducer.step(
        _step(3, 2.5, [_make_snap(3, 2.5, "trk_2", card_id="OGN-001", name="Alpha", cx=1500.0, cy=540.0, angle_deg=-90.0)]),
        frame_size=(fw, fh),
    )
    entered = [e for e in r_relink.events if e.kind == "card.entered"]
    moved = [e for e in r_relink.events if e.kind == "card.moved"]
    assert len(entered) == 1 and len(moved) == 1
    assert entered[0].payload["instanceId"] == "1:2"
    assert entered[0].payload["relinked"] is True
    assert entered[0].payload["fromTrackId"] == "trk_1"
    assert entered[0].payload["previousInstanceId"] == "1:1"
    assert entered[0].payload["gapMs"] == 1500
    assert entered[0].payload["transition"] == "board_to_board"
    assert entered[0].seq < moved[0].seq
    assert moved[0].payload["instanceId"] == "1:2"
    assert moved[0].payload["trackId"] == "trk_2"
    assert moved[0].payload["fromTrackId"] == "trk_1"
    assert moved[0].payload["previousInstanceId"] == "1:1"
    assert moved[0].payload["relinked"] is True
    assert moved[0].payload["fromSeat"] == "A"
    assert moved[0].payload["toSeat"] == "B"
    assert moved[0].payload["gapMs"] == 1500
    assert moved[0].payload["transition"] == "board_to_board"
    assert moved[0].payload["distShortEdges"] > 10.0

    # Settling trk_2 at its new location must not emit a duplicate intra-track card.moved.
    r_settle = reducer.step(
        _step(4, 3.0, [_make_snap(4, 3.0, "trk_2", card_id="OGN-001", name="Alpha", cx=1500.0, cy=540.0, angle_deg=-90.0)]),
        frame_size=(fw, fh),
    )
    assert not any(e.kind == "card.moved" for e in r_settle.events)

    # Same-frame break (trk_2 removed and trk_3 spawned on the same step) chains monotonically to 1:3.
    r_same = reducer.step(
        _step(
            5,
            3.5,
            [_make_snap(5, 3.5, "trk_3", card_id="OGN-001", name="Alpha", cx=380.0, cy=300.0, angle_deg=90.0)],
            removed_tracks=(RemovedTrackRecord(track_id="trk_2", reason="clear", last_seen_t=3.0, locked_card_id="OGN-001"),),
        ),
        frame_size=(fw, fh),
    )
    same_moved = [e for e in r_same.events if e.kind == "card.moved"]
    assert len(same_moved) == 1
    assert same_moved[0].payload["instanceId"] == "1:3"
    assert same_moved[0].payload["previousInstanceId"] == "1:2"
    assert same_moved[0].payload["fromTrackId"] == "trk_2"
    assert same_moved[0].payload["gapMs"] == 0


def test_cross_track_reid_hand_occlusion_timeout_in_place() -> None:
    from cardvision.infer.board_graph import RemovedTrackRecord

    fw, fh = 1920, 1080
    reducer = TableStateV2(TableLayout.preset("solo"))
    reducer.step(_step(0, 0.0, [_make_snap(0, 0.0, "trk_1", card_id="C1", cx=600.0, cy=500.0)]), frame_size=(fw, fh))
    hand = (0.28, 0.40, 0.10, 0.15)
    r_left = reducer.step(
        _step(
            1,
            5.5,
            [],
            removed_tracks=(RemovedTrackRecord(track_id="trk_1", reason="timeout", last_seen_t=0.0, locked_card_id="C1"),),
        ),
        frame_size=(fw, fh),
        hands=(hand,),
    )
    left = [e for e in r_left.events if e.kind == "card.left"][0]
    assert left.payload["reason"] == "timeout"
    assert left.payload["transition"] == "hand_pickup"

    # Reappears at the same spot within reid_max_age_sec: relinks cleanly without claiming board_to_board.
    r_back = reducer.step(
        _step(2, 7.0, [_make_snap(2, 7.0, "trk_2", card_id="C1", cx=602.0, cy=501.0)]),
        frame_size=(fw, fh),
    )
    entered = [e for e in r_back.events if e.kind == "card.entered"][0]
    moved = [e for e in r_back.events if e.kind == "card.moved"][0]
    assert entered.payload["relinked"] is True
    assert entered.payload["previousInstanceId"] == "1:1"
    assert "transition" not in entered.payload
    assert moved.payload["relinked"] is True
    assert moved.payload["distShortEdges"] < 0.60
    assert "transition" not in moved.payload


def test_cross_track_reid_duplicate_copies_and_ambiguity_safety() -> None:
    from cardvision.infer.board_graph import RemovedTrackRecord

    fw, fh = 1000, 1000
    reducer = TableStateV2(TableLayout.preset("2p_lr"))

    # Two live copies of the same card simultaneously.
    reducer.step(
        _step(
            0,
            0.0,
            [
                _make_snap(0, 0.0, "dup_1", card_id="DUP", name="Rune", cx=200.0, cy=300.0, angle_deg=90.0),
                _make_snap(0, 0.0, "dup_2", card_id="DUP", name="Rune", cx=200.0, cy=700.0, angle_deg=90.0),
            ],
        ),
        frame_size=(fw, fh),
    )
    # Only dup_2 departs; dup_1 remains live.
    reducer.step(
        _step(
            1,
            0.5,
            [_make_snap(1, 0.5, "dup_1", card_id="DUP", name="Rune", cx=200.0, cy=300.0, angle_deg=90.0)],
            removed_tracks=(RemovedTrackRecord(track_id="dup_2", reason="clear", last_seen_t=0.0, locked_card_id="DUP"),),
        ),
        frame_size=(fw, fh),
    )
    # dup_3 appears on the right: must relink ONLY to retired 1:2 (dup_2), never touching live 1:1 (dup_1).
    r_dup = reducer.step(
        _step(
            2,
            1.0,
            [
                _make_snap(2, 1.0, "dup_1", card_id="DUP", name="Rune", cx=200.0, cy=300.0, angle_deg=90.0),
                _make_snap(2, 1.0, "dup_3", card_id="DUP", name="Rune", cx=800.0, cy=700.0, angle_deg=-90.0),
            ],
        ),
        frame_size=(fw, fh),
    )
    by_tid = {c.track_id: c for c in r_dup.cards}
    assert by_tid["dup_1"].instance_id == "1:1"
    assert by_tid["dup_3"].instance_id == "1:3"
    mv = [e for e in r_dup.events if e.kind == "card.moved"]
    assert len(mv) == 1 and mv[0].payload["previousInstanceId"] == "1:2" and mv[0].payload["fromTrackId"] == "dup_2"

    # Two retired copies at equidistant positions: arriving equidistant track must refuse to guess.
    ambig = TableStateV2(TableLayout.preset("solo"))
    ambig.step(
        _step(
            0,
            0.0,
            [
                _make_snap(0, 0.0, "ambig_1", card_id="DUP", cx=200.0, cy=500.0),
                _make_snap(0, 0.0, "ambig_2", card_id="DUP", cx=800.0, cy=500.0),
            ],
        ),
        frame_size=(fw, fh),
    )
    ambig.step(
        _step(
            1,
            0.5,
            [],
            removed_tracks=(
                RemovedTrackRecord(track_id="ambig_1", reason="clear", last_seen_t=0.0, locked_card_id="DUP"),
                RemovedTrackRecord(track_id="ambig_2", reason="clear", last_seen_t=0.0, locked_card_id="DUP"),
            ),
        ),
        frame_size=(fw, fh),
    )
    r_tie = ambig.step(
        _step(2, 1.0, [_make_snap(2, 1.0, "ambig_3", card_id="DUP", cx=500.0, cy=500.0)]),
        frame_size=(fw, fh),
    )
    assert not any(e.kind == "card.moved" for e in r_tie.events)
    assert "relinked" not in [e for e in r_tie.events if e.kind == "card.entered"][0].payload

    # Same two retired copies, unambiguous arrival right next to ambig_1 (0.02 vs 0.58) relinks to ambig_1.
    r_clear = ambig.step(
        _step(3, 1.5, [_make_snap(3, 1.5, "ambig_4", card_id="DUP", cx=220.0, cy=500.0)]),
        frame_size=(fw, fh),
    )
    clear_mv = [e for e in r_clear.events if e.kind == "card.moved"]
    assert len(clear_mv) == 1 and clear_mv[0].payload["fromTrackId"] == "ambig_1"

    # Ratio passes (0.0 <= 0.02) but margin fails (0.04 < 0.05): must refuse to guess.
    margin_guard = TableStateV2(TableLayout.preset("solo"))
    margin_guard.step(
        _step(
            0,
            0.0,
            [
                _make_snap(0, 0.0, "margin_1", card_id="DUP", cx=200.0, cy=500.0),
                _make_snap(0, 0.0, "margin_2", card_id="DUP", cx=240.0, cy=500.0),
            ],
        ),
        frame_size=(fw, fh),
    )
    margin_guard.step(
        _step(
            1,
            0.5,
            [],
            removed_tracks=(
                RemovedTrackRecord(track_id="margin_1", reason="clear", last_seen_t=0.0, locked_card_id="DUP"),
                RemovedTrackRecord(track_id="margin_2", reason="clear", last_seen_t=0.0, locked_card_id="DUP"),
            ),
        ),
        frame_size=(fw, fh),
    )
    r_margin = margin_guard.step(
        _step(2, 1.0, [_make_snap(2, 1.0, "margin_3", card_id="DUP", cx=200.0, cy=500.0)]),
        frame_size=(fw, fh),
    )
    assert not any(e.kind == "card.moved" for e in r_margin.events)

    # Margin passes (0.10 >= 0.05) but ratio fails (0.25 > 0.5 * 0.35 = 0.175): must refuse to guess.
    ratio_guard = TableStateV2(TableLayout.preset("solo"))
    ratio_guard.step(
        _step(
            0,
            0.0,
            [
                _make_snap(0, 0.0, "ratio_1", card_id="DUP", cx=250.0, cy=500.0),
                _make_snap(0, 0.0, "ratio_2", card_id="DUP", cx=150.0, cy=500.0),
            ],
        ),
        frame_size=(fw, fh),
    )
    ratio_guard.step(
        _step(
            1,
            0.5,
            [],
            removed_tracks=(
                RemovedTrackRecord(track_id="ratio_1", reason="clear", last_seen_t=0.0, locked_card_id="DUP"),
                RemovedTrackRecord(track_id="ratio_2", reason="clear", last_seen_t=0.0, locked_card_id="DUP"),
            ),
        ),
        frame_size=(fw, fh),
    )
    r_ratio = ratio_guard.step(
        _step(2, 1.0, [_make_snap(2, 1.0, "ratio_3", card_id="DUP", cx=500.0, cy=500.0)]),
        frame_size=(fw, fh),
    )
    assert not any(e.kind == "card.moved" for e in r_ratio.events)

    # Two simultaneous arrivals competing for a single retired copy must both refuse to guess.
    comp = TableStateV2(TableLayout.preset("solo"))
    comp.step(_step(0, 0.0, [_make_snap(0, 0.0, "comp_1", card_id="DUP", cx=200.0, cy=500.0)]), frame_size=(fw, fh))
    comp.step(
        _step(1, 0.5, [], removed_tracks=(RemovedTrackRecord(track_id="comp_1", reason="clear", last_seen_t=0.0, locked_card_id="DUP"),)),
        frame_size=(fw, fh),
    )
    r_comp = comp.step(
        _step(
            2,
            1.0,
            [
                _make_snap(2, 1.0, "comp_2", card_id="DUP", cx=220.0, cy=500.0),
                _make_snap(2, 1.0, "comp_3", card_id="DUP", cx=780.0, cy=500.0),
            ],
        ),
        frame_size=(fw, fh),
    )
    assert not any(e.kind == "card.moved" for e in r_comp.events)


def test_cross_track_reid_rejects_replaced_discard_face_hidden_roi_ttl_and_opt_out() -> None:
    from cardvision.infer.board_graph import RemovedTrackRecord

    fw, fh = 1000, 1000

    # 1. Replaced card does not enter re-ID pool; repeated distinct replacements detect discard spot.
    disc = TableStateV2(TableLayout.preset("solo"))
    disc.step(_step(0, 0.0, [_make_snap(0, 0.0, "disc_1", card_id="CARD-A", cx=850.0, cy=700.0)]), frame_size=(fw, fh))
    r_rep1 = disc.step(
        _step(
            1,
            3.5,
            [_make_snap(1, 3.5, "disc_2", card_id="CARD-B", cx=852.0, cy=702.0)],
            removed_tracks=(RemovedTrackRecord(track_id="disc_1", reason="replaced", last_seen_t=0.0, locked_card_id="CARD-A"),),
        ),
        frame_size=(fw, fh),
    )
    left1 = [e for e in r_rep1.events if e.kind == "card.left"][0]
    assert left1.payload["reason"] == "replaced"
    assert "transition" not in left1.payload  # first replacement alone is not yet a discard pile

    # Fresh CARD-A played elsewhere must NOT relink to buried CARD-A.
    r_fresh_a = disc.step(
        _step(
            2,
            4.0,
            [
                _make_snap(2, 4.0, "disc_2", card_id="CARD-B", cx=852.0, cy=702.0),
                _make_snap(2, 4.0, "disc_3", card_id="CARD-A", cx=300.0, cy=400.0),
            ],
        ),
        frame_size=(fw, fh),
    )
    assert not any(e.kind == "card.moved" for e in r_fresh_a.events)

    # Second distinct replacement at the same pile spot confirms discard spot and emits board_to_discard.
    r_rep2 = disc.step(
        _step(
            3,
            7.5,
            [
                _make_snap(3, 7.5, "disc_4", card_id="CARD-C", cx=851.0, cy=701.0),
                _make_snap(3, 7.5, "disc_3", card_id="CARD-A", cx=300.0, cy=400.0),
            ],
            removed_tracks=(RemovedTrackRecord(track_id="disc_2", reason="replaced", last_seen_t=4.0, locked_card_id="CARD-B"),),
        ),
        frame_size=(fw, fh),
    )
    left2 = [e for e in r_rep2.events if e.kind == "card.left"][0]
    assert left2.payload["reason"] == "replaced"
    assert left2.payload["transition"] == "board_to_discard"

    # Landing a fresh card on a confirmed discard spot under a hand suppresses hand_to_board.
    hand_on_disc = (0.80, 0.64, 0.10, 0.12)
    r_disc_hand = disc.step(
        _step(
            4,
            7.6,
            [
                _make_snap(4, 7.6, "disc_4", card_id="CARD-C", cx=851.0, cy=701.0),
                _make_snap(4, 7.6, "disc_3", card_id="CARD-A", cx=300.0, cy=400.0),
                _make_snap(4, 7.6, "disc_hand", card_id="CARD-H", cx=850.0, cy=700.0),
            ],
        ),
        frame_size=(fw, fh),
        hands=(hand_on_disc,),
    )
    disc_hand_entered = [e for e in r_disc_hand.events if e.kind == "card.entered"][0]
    assert disc_hand_entered.payload["cardId"] == "CARD-H"
    assert "transition" not in disc_hand_entered.payload

    # Moving disc_3 (via fast-drag break) onto the confirmed discard spot tags board_to_discard.
    disc.step(
        _step(
            5,
            8.0,
            [_make_snap(5, 8.0, "disc_4", card_id="CARD-C", cx=851.0, cy=701.0)],
            removed_tracks=(RemovedTrackRecord(track_id="disc_3", reason="clear", last_seen_t=7.5, locked_card_id="CARD-A"),),
        ),
        frame_size=(fw, fh),
    )
    r_to_disc = disc.step(
        _step(
            6,
            8.5,
            [
                _make_snap(6, 8.5, "disc_4", card_id="CARD-C", cx=851.0, cy=701.0),
                _make_snap(6, 8.5, "disc_5", card_id="CARD-A", cx=850.0, cy=700.0),
            ],
        ),
        frame_size=(fw, fh),
    )
    mv_disc = [e for e in r_to_disc.events if e.kind == "card.moved"][0]
    assert mv_disc.payload["relinked"] is True
    assert mv_disc.payload["transition"] == "board_to_discard"

    # In-place timeout relink on a confirmed discard spot must NOT falsely emit board_to_discard.
    disc.step(
        _step(
            7,
            13.5,
            [_make_snap(7, 13.5, "disc_5", card_id="CARD-A", cx=850.0, cy=700.0)],
            removed_tracks=(RemovedTrackRecord(track_id="disc_4", reason="timeout", last_seen_t=8.5, locked_card_id="CARD-C"),),
        ),
        frame_size=(fw, fh),
        hands=(hand_on_disc,),
    )
    r_disc_inplace = disc.step(
        _step(
            8,
            15.0,
            [
                _make_snap(8, 15.0, "disc_5", card_id="CARD-A", cx=850.0, cy=700.0),
                _make_snap(8, 15.0, "disc_6", card_id="CARD-C", cx=852.0, cy=701.0),
            ],
        ),
        frame_size=(fw, fh),
    )
    inplace_entered = [e for e in r_disc_inplace.events if e.kind == "card.entered"][0]
    inplace_moved = [e for e in r_disc_inplace.events if e.kind == "card.moved"][0]
    assert inplace_moved.payload["relinked"] is True
    assert inplace_moved.payload["distShortEdges"] < 0.60
    assert "transition" not in inplace_entered.payload
    assert "transition" not in inplace_moved.payload

    # Intra-track move of a live card onto the confirmed discard spot also tags board_to_discard.
    intra = TableStateV2(TableLayout.preset("solo"))
    intra.step(_step(0, 0.0, [_make_snap(0, 0.0, "intra_1", card_id="A", cx=850.0, cy=700.0)]), frame_size=(fw, fh))
    intra.step(
        _step(
            1,
            3.5,
            [_make_snap(1, 3.5, "intra_2", card_id="A", cx=850.0, cy=700.0)],
            removed_tracks=(RemovedTrackRecord(track_id="intra_1", reason="replaced", last_seen_t=0.0, locked_card_id="A"),),
        ),
        frame_size=(fw, fh),
    )
    # Replacing the same card_id twice must not confirm a discard spot yet.
    r_same_rep = intra.step(
        _step(
            2,
            7.0,
            [_make_snap(2, 7.0, "intra_3", card_id="C", cx=850.0, cy=700.0)],
            removed_tracks=(RemovedTrackRecord(track_id="intra_2", reason="replaced", last_seen_t=3.5, locked_card_id="A"),),
        ),
        frame_size=(fw, fh),
    )
    assert "transition" not in [e for e in r_same_rep.events if e.kind == "card.left"][0].payload
    # Replacing a distinct second card_id confirms the discard spot.
    r_dist_rep = intra.step(
        _step(
            3,
            10.5,
            [
                _make_snap(3, 10.5, "intra_4", card_id="D", cx=850.0, cy=700.0),
                _make_snap(3, 10.5, "move_1", card_id="MOVE", cx=200.0, cy=300.0),
            ],
            removed_tracks=(RemovedTrackRecord(track_id="intra_3", reason="replaced", last_seen_t=7.0, locked_card_id="C"),),
        ),
        frame_size=(fw, fh),
    )
    assert [e for e in r_dist_rep.events if e.kind == "card.left"][0].payload["transition"] == "board_to_discard"
    intra.step(
        _step(4, 11.0, [_make_snap(4, 11.0, "move_1", card_id="MOVE", cx=200.0, cy=300.0)]),
        frame_size=(fw, fh),
    )
    intra.step(
        _step(5, 11.5, [_make_snap(5, 11.5, "move_1", card_id="MOVE", cx=850.0, cy=700.0)]),
        frame_size=(fw, fh),
    )
    r_intra = intra.step(
        _step(6, 12.0, [_make_snap(6, 12.0, "move_1", card_id="MOVE", cx=850.0, cy=700.0)]),
        frame_size=(fw, fh),
    )
    intra_mv = [e for e in r_intra.events if e.kind == "card.moved"]
    assert len(intra_mv) == 1 and intra_mv[0].payload["transition"] == "board_to_discard"

    # 2. face_hidden and roi_excluded never enter the re-ID pool.
    excl = TableStateV2(TableLayout.preset("solo", exclude_rects=((0.60, 0.60, 0.30, 0.30),)))
    excl.step(
        _step(
            0,
            0.0,
            [
                _make_snap(0, 0.0, "face_1", card_id="FH", cx=200.0, cy=200.0),
                _make_snap(0, 0.0, "roi_1", card_id="EX", cx=200.0, cy=400.0),
            ],
        ),
        frame_size=(fw, fh),
    )
    excl.step(
        _step(
            1,
            0.5,
            [_make_snap(1, 0.5, "roi_1", card_id="EX", cx=750.0, cy=750.0)],
            removed_tracks=(RemovedTrackRecord(track_id="face_1", reason="face_hidden", last_seen_t=0.0, locked_card_id="FH"),),
        ),
        frame_size=(fw, fh),
    )
    r_no_relink = excl.step(
        _step(
            2,
            1.0,
            [
                _make_snap(2, 1.0, "face_2", card_id="FH", cx=220.0, cy=200.0),
                _make_snap(2, 1.0, "roi_2", card_id="EX", cx=220.0, cy=400.0),
            ],
        ),
        frame_size=(fw, fh),
    )
    assert not any(e.kind == "card.moved" for e in r_no_relink.events)

    # 3. TTL expiration strictly follows media clock t_ms.
    ttl = TableStateV2(TableLayout.preset("solo"), config=TableStateConfig(reid_max_age_sec=3.0))
    ttl.step(_step(0, 0.0, [_make_snap(0, 0.0, "ttl_1", card_id="C1", cx=200.0, cy=200.0)]), frame_size=(fw, fh))
    ttl.step(
        _step(1, 1.0, [], removed_tracks=(RemovedTrackRecord(track_id="ttl_1", reason="clear", last_seen_t=0.0, locked_card_id="C1"),)),
        frame_size=(fw, fh),
    )
    r_exp = ttl.step(_step(2, 4.001, [_make_snap(2, 4.001, "ttl_2", card_id="C1", cx=500.0, cy=500.0)]), frame_size=(fw, fh))
    assert not any(e.kind == "card.moved" for e in r_exp.events)

    # 4. reid_enabled=False disables cross-track re-ID completely.
    off = TableStateV2(TableLayout.preset("solo"), config=TableStateConfig(reid_enabled=False))
    off.step(_step(0, 0.0, [_make_snap(0, 0.0, "off_1", card_id="C1", cx=200.0, cy=200.0)]), frame_size=(fw, fh))
    off.step(
        _step(1, 0.5, [], removed_tracks=(RemovedTrackRecord(track_id="off_1", reason="clear", last_seen_t=0.0, locked_card_id="C1"),)),
        frame_size=(fw, fh),
    )
    r_off = off.step(_step(2, 1.0, [_make_snap(2, 1.0, "off_2", card_id="C1", cx=500.0, cy=500.0)]), frame_size=(fw, fh))
    assert not any(e.kind == "card.moved" for e in r_off.events)

    # 5. Bounded retirement pool evicts oldest entries cleanly.
    cap = TableStateV2(TableLayout.preset("solo"), config=TableStateConfig(reid_max_retired=1))
    cap.step(
        _step(
            0,
            0.0,
            [
                _make_snap(0, 0.0, "cap_1", card_id="OLD", cx=200.0, cy=200.0),
                _make_snap(0, 0.0, "cap_2", card_id="NEW", cx=400.0, cy=200.0),
            ],
        ),
        frame_size=(fw, fh),
    )
    cap.step(
        _step(
            1,
            0.5,
            [_make_snap(1, 0.5, "cap_2", card_id="NEW", cx=400.0, cy=200.0)],
            removed_tracks=(RemovedTrackRecord(track_id="cap_1", reason="clear", last_seen_t=0.0, locked_card_id="OLD"),),
        ),
        frame_size=(fw, fh),
    )
    cap.step(
        _step(
            2,
            1.0,
            [],
            removed_tracks=(RemovedTrackRecord(track_id="cap_2", reason="clear", last_seen_t=0.5, locked_card_id="NEW"),),
        ),
        frame_size=(fw, fh),
    )
    r_cap = cap.step(
        _step(
            3,
            1.5,
            [
                _make_snap(3, 1.5, "cap_3", card_id="OLD", cx=220.0, cy=200.0),
                _make_snap(3, 1.5, "cap_4", card_id="NEW", cx=420.0, cy=200.0),
            ],
        ),
        frame_size=(fw, fh),
    )
    cap_mv = [e for e in r_cap.events if e.kind == "card.moved"]
    assert len(cap_mv) == 1 and cap_mv[0].payload["cardId"] == "NEW"


def test_discard_spot_confirm_window_and_stale_decay() -> None:
    from cardvision.infer.board_graph import RemovedTrackRecord

    fw, fh = 1000, 1000
    hand_at_lane = (0.45, 0.44, 0.10, 0.12)
    reducer = TableStateV2(TableLayout.preset("solo"))

    # Two spaced-out Z-stack replacements > 90s apart in a normal play lane must NOT poison the lane.
    reducer.step(_step(0, 0.0, [_make_snap(0, 0.0, "lane_1", card_id="CARD-1", cx=500.0, cy=500.0)]), frame_size=(fw, fh))
    r_first = reducer.step(
        _step(
            1,
            3.5,
            [_make_snap(1, 3.5, "lane_2", card_id="CARD-2", cx=500.0, cy=500.0)],
            removed_tracks=(RemovedTrackRecord(track_id="lane_1", reason="replaced", last_seen_t=0.0, locked_card_id="CARD-1"),),
        ),
        frame_size=(fw, fh),
    )
    assert "transition" not in [e for e in r_first.events if e.kind == "card.left"][0].payload

    r_far_rep = reducer.step(
        _step(
            2,
            599.5,
            [_make_snap(2, 599.5, "lane_3", card_id="CARD-3", cx=500.0, cy=500.0)],
            removed_tracks=(RemovedTrackRecord(track_id="lane_2", reason="replaced", last_seen_t=3.5, locked_card_id="CARD-2"),),
        ),
        frame_size=(fw, fh),
    )
    assert "transition" not in [e for e in r_far_rep.events if e.kind == "card.left"][0].payload

    r_hand = reducer.step(
        _step(
            3,
            600.0,
            [
                _make_snap(3, 600.0, "lane_3", card_id="CARD-3", cx=500.0, cy=500.0),
                _make_snap(3, 600.0, "lane_hand", card_id="CARD-4", cx=500.0, cy=500.0),
            ],
        ),
        frame_size=(fw, fh),
        hands=(hand_at_lane,),
    )
    assert [e for e in r_hand.events if e.kind == "card.entered"][0].payload["transition"] == "hand_to_board"

    # A spot receiving distinct replacements within the window confirms and stays active while refreshed.
    r_conf = reducer.step(
        _step(
            4,
            620.0,
            [
                _make_snap(4, 620.0, "lane_hand", card_id="CARD-4", cx=500.0, cy=500.0),
                _make_snap(4, 620.0, "lane_5", card_id="CARD-5", cx=500.0, cy=500.0),
            ],
            removed_tracks=(RemovedTrackRecord(track_id="lane_3", reason="replaced", last_seen_t=600.0, locked_card_id="CARD-3"),),
        ),
        frame_size=(fw, fh),
    )
    assert [e for e in r_conf.events if e.kind == "card.left"][0].payload["transition"] == "board_to_discard"

    # Refreshing at t=800s (< 300s idle) keeps the confirmed discard spot active.
    r_keep = reducer.step(
        _step(
            5,
            800.0,
            [
                _make_snap(5, 800.0, "lane_5", card_id="CARD-5", cx=500.0, cy=500.0),
                _make_snap(5, 800.0, "lane_6", card_id="CARD-6", cx=500.0, cy=500.0),
            ],
            removed_tracks=(RemovedTrackRecord(track_id="lane_hand", reason="replaced", last_seen_t=620.0, locked_card_id="CARD-4"),),
        ),
        frame_size=(fw, fh),
    )
    assert [e for e in r_keep.events if e.kind == "card.left"][0].payload["transition"] == "board_to_discard"

    # After > 300s inactivity (t=1101s), the stale discard spot decays so hand_to_board is emitted again.
    r_stale = reducer.step(
        _step(
            6,
            1101.0,
            [
                _make_snap(6, 1101.0, "lane_5", card_id="CARD-5", cx=500.0, cy=500.0),
                _make_snap(6, 1101.0, "lane_6", card_id="CARD-6", cx=500.0, cy=500.0),
                _make_snap(6, 1101.0, "lane_after", card_id="CARD-7", cx=500.0, cy=500.0),
            ],
        ),
        frame_size=(fw, fh),
        hands=(hand_at_lane,),
    )
    assert [e for e in r_stale.events if e.kind == "card.entered"][0].payload["transition"] == "hand_to_board"


def test_cross_track_reid_epoch_purge_on_discontinuity_and_reset() -> None:
    from cardvision.infer.board_graph import RemovedTrackRecord

    fw, fh = 1000, 1000
    hand_at_disc = (0.80, 0.64, 0.10, 0.12)
    reducer = TableStateV2(TableLayout.preset("solo"))
    reducer.step(
        _step(
            0,
            0.0,
            [
                _make_snap(0, 0.0, "epoch_1", card_id="C1", cx=200.0, cy=200.0),
                _make_snap(0, 0.0, "dspot_1", card_id="DA", cx=850.0, cy=700.0),
            ],
        ),
        frame_size=(fw, fh),
    )
    reducer.step(
        _step(
            1,
            0.5,
            [_make_snap(1, 0.5, "dspot_2", card_id="DB", cx=850.0, cy=700.0)],
            removed_tracks=(
                RemovedTrackRecord(track_id="epoch_1", reason="clear", last_seen_t=0.0, locked_card_id="C1"),
                RemovedTrackRecord(track_id="dspot_1", reason="replaced", last_seen_t=0.0, locked_card_id="DA"),
            ),
        ),
        frame_size=(fw, fh),
    )
    reducer.step(
        _step(
            2,
            1.0,
            [_make_snap(2, 1.0, "dspot_3", card_id="DC", cx=850.0, cy=700.0)],
            removed_tracks=(RemovedTrackRecord(track_id="dspot_2", reason="replaced", last_seen_t=0.5, locked_card_id="DB"),),
        ),
        frame_size=(fw, fh),
    )
    r_disc = reducer.step(
        _step(
            3,
            1.5,
            [
                _make_snap(3, 1.5, "epoch_2", card_id="C1", cx=210.0, cy=200.0),
                _make_snap(3, 1.5, "dspot_4", card_id="DD", cx=850.0, cy=700.0),
            ],
            discontinuity=True,
        ),
        frame_size=(fw, fh),
        hands=(hand_at_disc,),
    )
    assert r_disc.epoch == 2
    assert not any(e.kind == "card.moved" for e in r_disc.events)
    disc_entered = {e.payload["cardId"]: e.payload for e in r_disc.events if e.kind == "card.entered"}
    assert disc_entered["DD"]["transition"] == "hand_to_board"

    # Also verify reset() and set_layout() clear retired records and confirmed discard spots.
    reducer.step(
        _step(
            4,
            2.0,
            [_make_snap(4, 2.0, "dspot_5", card_id="DE", cx=850.0, cy=700.0)],
            removed_tracks=(
                RemovedTrackRecord(track_id="epoch_2", reason="clear", last_seen_t=1.5, locked_card_id="C1"),
                RemovedTrackRecord(track_id="dspot_4", reason="replaced", last_seen_t=1.5, locked_card_id="DD"),
            ),
        ),
        frame_size=(fw, fh),
    )
    reducer.step(
        _step(
            5,
            2.5,
            [_make_snap(5, 2.5, "dspot_6", card_id="DF", cx=850.0, cy=700.0)],
            removed_tracks=(RemovedTrackRecord(track_id="dspot_5", reason="replaced", last_seen_t=2.0, locked_card_id="DE"),),
        ),
        frame_size=(fw, fh),
    )
    reducer.reset(t_sec=3.0)
    r_after_reset = reducer.step(
        _step(
            6,
            3.5,
            [
                _make_snap(6, 3.5, "epoch_3", card_id="C1", cx=210.0, cy=200.0),
                _make_snap(6, 3.5, "dspot_7", card_id="DG", cx=850.0, cy=700.0),
            ],
        ),
        frame_size=(fw, fh),
        hands=(hand_at_disc,),
    )
    assert r_after_reset.epoch == 3
    assert not any(e.kind == "card.moved" for e in r_after_reset.events)
    reset_entered = {e.payload["cardId"]: e.payload for e in r_after_reset.events if e.kind == "card.entered"}
    assert reset_entered["DG"]["transition"] == "hand_to_board"

    reducer.step(
        _step(
            7,
            4.0,
            [_make_snap(7, 4.0, "dspot_8", card_id="DH", cx=850.0, cy=700.0)],
            removed_tracks=(RemovedTrackRecord(track_id="dspot_7", reason="replaced", last_seen_t=3.5, locked_card_id="DG"),),
        ),
        frame_size=(fw, fh),
    )
    reducer.step(
        _step(
            8,
            4.5,
            [_make_snap(8, 4.5, "dspot_9", card_id="DI", cx=850.0, cy=700.0)],
            removed_tracks=(RemovedTrackRecord(track_id="dspot_8", reason="replaced", last_seen_t=4.0, locked_card_id="DH"),),
        ),
        frame_size=(fw, fh),
    )
    reducer.set_layout(TableLayout.preset("2p_lr"), t_sec=5.0)
    r_after_layout = reducer.step(
        _step(9, 5.5, [_make_snap(9, 5.5, "dspot_10", card_id="DJ", cx=850.0, cy=700.0)]),
        frame_size=(fw, fh),
        hands=(hand_at_disc,),
    )
    assert [e for e in r_after_layout.events if e.kind == "card.entered"][0].payload["transition"] == "hand_to_board"


def test_hand_to_board_and_hand_pickup_transitions_and_config_validation() -> None:
    from cardvision.infer.board_graph import RemovedTrackRecord

    fw, fh = 1000, 1000
    reducer = TableStateV2(TableLayout.preset("solo"))
    hand_near = (0.12, 0.42, 0.08, 0.16)

    # Arrival near hand emits transition="hand_to_board".
    r_in = reducer.step(
        _step(0, 0.0, [_make_snap(0, 0.0, "hand_1", card_id="C1", cx=250.0, cy=500.0, w=60.0, h=88.0)]),
        frame_size=(fw, fh),
        hands=(hand_near,),
    )
    assert [e for e in r_in.events if e.kind == "card.entered"][0].payload["transition"] == "hand_to_board"

    # Arrival far from hands omits transition instead of guessing.
    r_far = reducer.step(
        _step(
            1,
            0.5,
            [
                _make_snap(1, 0.5, "hand_1", card_id="C1", cx=250.0, cy=500.0, w=60.0, h=88.0),
                _make_snap(1, 0.5, "hand_2", card_id="C2", cx=800.0, cy=200.0, w=60.0, h=88.0),
            ],
        ),
        frame_size=(fw, fh),
        hands=(hand_near,),
    )
    assert "transition" not in [e for e in r_far.events if e.kind == "card.entered"][0].payload

    # Departure after recent hand proximity (within window, even if hand already withdrew) emits hand_pickup.
    r_out = reducer.step(
        _step(
            2,
            1.5,
            [_make_snap(2, 1.5, "hand_2", card_id="C2", cx=800.0, cy=200.0, w=60.0, h=88.0)],
            removed_tracks=(RemovedTrackRecord(track_id="hand_1", reason="clear", last_seen_t=0.5, locked_card_id="C1"),),
        ),
        frame_size=(fw, fh),
    )
    assert [e for e in r_out.events if e.kind == "card.left"][0].payload["transition"] == "hand_pickup"

    # Hand proximity past hand_proximity_window_sec (2.0s) must NOT emit hand_pickup.
    win = TableStateV2(TableLayout.preset("solo"))
    win.step(
        _step(0, 0.0, [_make_snap(0, 0.0, "win_1", card_id="C1", cx=250.0, cy=500.0, w=60.0, h=88.0)]),
        frame_size=(fw, fh),
        hands=(hand_near,),
    )
    r_win_out = win.step(
        _step(
            1,
            3.0,
            [],
            removed_tracks=(RemovedTrackRecord(track_id="win_1", reason="clear", last_seen_t=0.0, locked_card_id="C1"),),
        ),
        frame_size=(fw, fh),
    )
    assert "transition" not in [e for e in r_win_out.events if e.kind == "card.left"][0].payload

    # Config validation rejects bad re-ID / transition settings.
    for kwargs in (
        {"reid_enabled": "yes"},
        {"reid_max_age_sec": -0.1},
        {"reid_max_age_sec": float("nan")},
        {"reid_max_retired": -1},
        {"reid_max_retired": True},
        {"hand_proximity_margin": 0.6},
        {"hand_proximity_window_sec": -1.0},
        {"discard_spot_radius_short_edges": 0.0},
        {"discard_min_replacements": 1},
        {"discard_min_replacements": False},
        {"discard_confirm_window_sec": 0.0},
        {"discard_confirm_window_sec": float("nan")},
        {"discard_stale_sec": -1.0},
        {"discard_stale_sec": float("inf")},
    ):
        with pytest.raises(ValueError):
            TableStateConfig(**kwargs)


def test_board_graph_back_flicker_and_unstack_keep_table_state_stable() -> None:
    fw, fh = 1000, 1000
    g = BoardGraph(BoardGraphConfig(empty_remove_sec=1.0, replacement_clear_sec=3.0, settle_frames_needed=2))
    reducer = TableStateV2(TableLayout.preset("solo"))

    def obs(idx: int, cid: str, q: Quad, *, cls: int = 0, accepted: bool = True) -> BoardObservation:
        return BoardObservation(
            det_index=idx,
            box=_aabb(q),
            det_score=0.95,
            cls=cls,
            quad=q,
            orientation=0,
            top_candidates=(BoardCandidate(identity=cid, card_id=cid, name=cid, similarity=0.92),),
            top1_sim=0.92,
            margin=0.25,
            raw_accepted=accepted,
            glare_frac=0.0,
            sharpness=0.9,
            haze_contrast=0.8,
            motion_score=0.0,
        )

    q_a = _rotated_quad(300.0, 500.0, 63.0, 88.0, 0.0)
    q_b = _rotated_quad(302.0, 502.0, 63.0, 88.0, 0.0)
    all_evs = []
    for f, (t, oblist) in enumerate([
        (0.0, [obs(0, "CARD-A", q_a)]),
        (0.5, [obs(0, "CARD-A", q_a)]),
        # Single-frame cls=back flicker: must NOT trigger card.left or cross-track re-ID churn.
        (1.0, [obs(0, "CARD-A", q_a, cls=1, accepted=False)]),
        (1.5, [obs(0, "CARD-A", q_a)]),
        # Temporary Z-stack burial under CARD-B, then unstack back to CARD-A before replacement_clear_sec.
        (2.0, [obs(0, "CARD-B", q_b)]),
        (2.5, [obs(0, "CARD-B", q_b)]),
        (3.0, [obs(0, "CARD-A", q_a)]),
    ]):
        bs = g.step(t, oblist)
        ts = reducer.step(bs, frame_size=(fw, fh))
        all_evs.extend(ts.events)

    assert not any(e.kind == "card.left" and e.payload["cardId"] == "CARD-A" for e in all_evs)
    assert not any(e.kind == "card.moved" and e.payload.get("relinked") for e in all_evs)
    a_cards = [c for c in reducer.cards if c.card_id == "CARD-A"]
    assert len(a_cards) == 1 and a_cards[0].instance_id == "1:1"


@pytest.mark.parametrize(
    "bundle_rel",
    [
        "browser/dist/cardvision.js",
        "browser/dist/npm-core/dist/experimental.js",
    ],
)
def test_python_browser_table_state_parity(bundle_rel: str) -> None:
    import json
    import shutil
    import subprocess
    from pathlib import Path

    from cardvision.infer.board_graph import RemovedTrackRecord

    bundle = Path(__file__).resolve().parents[1] / bundle_rel
    if not shutil.which("node") or not bundle.is_file():
        pytest.skip(f"requires node and built {bundle_rel}")

    fw, fh = 1920, 1080
    hand_lane = (0.12, 0.42, 0.08, 0.16)
    hand_disc = (0.78, 0.64, 0.10, 0.12)

    def ser_snap(s: TrackSnapshot) -> dict:
        return {
            "frameIndex": s.frame_index,
            "tSec": s.t_sec,
            "trackId": s.track_id,
            "cls": s.cls,
            "state": s.state,
            "provenance": s.provenance,
            "box": list(s.box),
            "quad": [list(p) for p in s.quad] if s.quad is not None else None,
            "occludedBy": list(s.occluded_by),
            "occludedByTrackIds": list(s.occluded_by_track_ids),
            "occlusionReasons": list(s.occlusion_reasons),
            "lockedCardId": s.locked_card_id,
            "lockedName": s.locked_name,
            "lockedIdentity": s.locked_identity,
            "lockConfidence": s.lock_confidence,
            "rawConfidence": s.raw_confidence,
            "confirmed": s.confirmed,
            "movingDebounced": s.moving_debounced,
            "rawTopId": s.raw_top_id,
            "rawTopName": s.raw_top_name,
            "rawAccepted": s.raw_accepted,
            "qualityScore": s.quality_score,
            "overlapFrac": s.overlap_frac,
            "motionScore": s.motion_score,
            "propagatedBackward": s.propagated_backward,
            "detIndex": s.det_index,
            "settledBox": list(s.settled_box),
            "settledQuad": [list(p) for p in s.settled_quad] if s.settled_quad is not None else None,
            "observedLook": s.observed_look,
            "observedMatchesLock": s.observed_matches_lock,
        }

    def ser_removed(r: RemovedTrackRecord) -> dict:
        return {
            "trackId": r.track_id,
            "reason": r.reason,
            "lastSeenT": r.last_seen_t,
            "lockedCardId": r.locked_card_id,
            "lockedIdentity": r.locked_identity,
            "cls": r.cls,
        }

    ops: list[dict] = []
    py_events = []
    py_cards_by_step = []
    reducer = TableStateV2(
        TableLayout.preset("2p_lr_upright"),
        config=TableStateConfig(session_id="parity-v2"),
    )

    def run_step(
        frame_index: int,
        t_sec: float,
        snaps: list[TrackSnapshot],
        *,
        discontinuity: bool = False,
        removed_tracks: tuple[RemovedTrackRecord, ...] = (),
        hands: tuple = (),
    ) -> None:
        res = reducer.step(
            _step(frame_index, t_sec, snaps, discontinuity=discontinuity, removed_tracks=removed_tracks),
            frame_size=(fw, fh),
            hands=hands,
        )
        py_events.extend(res.events)
        py_cards_by_step.append([c.to_json() for c in res.cards])
        ops.append({
            "op": "step",
            "frameIndex": frame_index,
            "tSec": t_sec,
            "discontinuity": discontinuity,
            "tracks": [ser_snap(s) for s in snaps],
            "removedTracks": [ser_removed(r) for r in removed_tracks],
            "hands": [list(h) for h in hands],
        })

    # Frame 0-1: Settle hand-entered card, stationary card, and duplicate copies in 2p_lr_upright.
    run_step(
        0,
        0.0,
        [
            _make_snap(0, 0.0, "trk_drag", card_id="OGN-001", name="Alpha", cx=350.0, cy=540.0, angle_deg=0.0),
            _make_snap(0, 0.0, "disc_1", card_id="DISC-A", name="Disc A", cx=1600.0, cy=750.0, angle_deg=0.0),
            _make_snap(0, 0.0, "dup_1", card_id="DUP-1", name="Rune", cx=400.0, cy=250.0, angle_deg=0.0),
            _make_snap(0, 0.0, "dup_2", card_id="DUP-1", name="Rune", cx=400.0, cy=800.0, angle_deg=0.0),
        ],
        hands=(hand_lane,),
    )
    run_step(
        1,
        0.5,
        [
            _make_snap(1, 0.5, "trk_drag", card_id="OGN-001", name="Alpha", cx=350.0, cy=540.0, angle_deg=0.0),
            _make_snap(1, 0.5, "disc_1", card_id="DISC-A", name="Disc A", cx=1600.0, cy=750.0, angle_deg=0.0),
            _make_snap(1, 0.5, "dup_1", card_id="DUP-1", name="Rune", cx=400.0, cy=250.0, angle_deg=0.0),
            _make_snap(1, 0.5, "dup_2", card_id="DUP-1", name="Rune", cx=400.0, cy=800.0, angle_deg=0.0),
        ],
    )
    # Tap trk_drag (90 deg for 2 frames) while confirming discard spot (2 distinct replaced cards).
    run_step(
        2,
        1.0,
        [
            _make_snap(2, 1.0, "trk_drag", card_id="OGN-001", name="Alpha", cx=350.0, cy=540.0, angle_deg=90.0),
            _make_snap(2, 1.0, "disc_2", card_id="DISC-B", name="Disc B", cx=1602.0, cy=752.0, angle_deg=0.0),
            _make_snap(2, 1.0, "dup_1", card_id="DUP-1", name="Rune", cx=400.0, cy=250.0, angle_deg=0.0),
        ],
        removed_tracks=(
            RemovedTrackRecord(track_id="disc_1", reason="replaced", last_seen_t=0.5, locked_card_id="DISC-A"),
            RemovedTrackRecord(track_id="dup_2", reason="clear", last_seen_t=0.5, locked_card_id="DUP-1"),
        ),
    )
    run_step(
        3,
        1.5,
        [
            _make_snap(3, 1.5, "trk_drag", card_id="OGN-001", name="Alpha", cx=350.0, cy=540.0, angle_deg=90.0),
            _make_snap(3, 1.5, "disc_3", card_id="DISC-C", name="Disc C", cx=1601.0, cy=751.0, angle_deg=0.0),
            _make_snap(3, 1.5, "dup_1", card_id="DUP-1", name="Rune", cx=400.0, cy=250.0, angle_deg=0.0),
            # Unambiguous duplicate relink from dup_2 (1:2) -> dup_3 on the right side.
            _make_snap(3, 1.5, "dup_3", card_id="DUP-1", name="Rune", cx=1500.0, cy=800.0, angle_deg=180.0),
        ],
        removed_tracks=(RemovedTrackRecord(track_id="disc_2", reason="replaced", last_seen_t=1.0, locked_card_id="DISC-B"),),
    )
    # Cross-track relink of trk_drag directly onto confirmed discard spot.
    run_step(
        4,
        2.0,
        [
            _make_snap(4, 2.0, "disc_3", card_id="DISC-C", name="Disc C", cx=1601.0, cy=751.0, angle_deg=0.0),
            _make_snap(4, 2.0, "dup_1", card_id="DUP-1", name="Rune", cx=400.0, cy=250.0, angle_deg=0.0),
            _make_snap(4, 2.0, "dup_3", card_id="DUP-1", name="Rune", cx=1500.0, cy=800.0, angle_deg=180.0),
        ],
        removed_tracks=(RemovedTrackRecord(track_id="trk_drag", reason="clear", last_seen_t=1.5, locked_card_id="OGN-001"),),
    )
    run_step(
        5,
        3.0,
        [
            _make_snap(5, 3.0, "disc_3", card_id="DISC-C", name="Disc C", cx=1601.0, cy=751.0, angle_deg=0.0),
            _make_snap(5, 3.0, "dup_1", card_id="DUP-1", name="Rune", cx=400.0, cy=250.0, angle_deg=0.0),
            _make_snap(5, 3.0, "dup_3", card_id="DUP-1", name="Rune", cx=1500.0, cy=800.0, angle_deg=180.0),
            _make_snap(5, 3.0, "trk_drag_relink", card_id="OGN-001", name="Alpha", cx=1600.0, cy=750.0, angle_deg=0.0),
        ],
    )
    # setLayout purges discard spots and advances epoch.
    py_events.append(reducer.set_layout(TableLayout.preset("2p_lr"), t_sec=3.5))
    ops.append({"op": "setLayout", "layout": "2p_lr", "tSec": 3.5})
    run_step(
        6,
        4.0,
        [_make_snap(6, 4.0, "trk_after_lay", card_id="OGN-099", name="Fresh", cx=1600.0, cy=750.0, angle_deg=-90.0)],
        hands=(hand_disc,),
    )
    # Explicit reset advances epoch without reusing counters.
    py_events.extend(reducer.reset(t_sec=4.5, reason="manual"))
    ops.append({"op": "reset", "tSec": 4.5, "reason": "manual"})
    # Discontinuity on next step advances epoch again.
    run_step(
        7,
        12.0,
        [_make_snap(7, 12.0, "trk_post_disc", card_id="OGN-100", name="After", cx=350.0, cy=540.0, angle_deg=90.0)],
        discontinuity=True,
    )

    py_jsonl = events_to_jsonl(py_events)
    py_parsed = [json.loads(line) for line in py_jsonl.splitlines()]

    script = f"""
import {{ TableLayout, TableStateV2, cardStateV2ToJson, eventsToJsonl }} from {json.dumps(bundle.as_uri())};
const ops = {json.dumps(ops)};
const r = new TableStateV2(TableLayout.preset("2p_lr_upright"), {{ sessionId: "parity-v2" }});
const events = [];
const cardsByStep = [];
for (const op of ops) {{
  if (op.op === "setLayout") {{
    events.push(r.setLayout(TableLayout.preset(op.layout), {{ tSec: op.tSec }}));
  }} else if (op.op === "reset") {{
    events.push(...r.reset({{ tSec: op.tSec, reason: op.reason }}));
  }} else {{
    const res = r.step(
      {{
        frameIndex: op.frameIndex,
        tSec: op.tSec,
        discontinuity: op.discontinuity,
        tracks: op.tracks,
        byDetIndex: new Map(),
        removedTracks: op.removedTracks,
      }},
      {{ frameSize: [{fw}, {fh}], hands: op.hands }},
    );
    events.push(...res.events);
    cardsByStep.push(res.cards.map(cardStateV2ToJson));
  }}
}}
console.log(JSON.stringify({{ jsonl: eventsToJsonl(events), cardsByStep }}));
"""
    proc = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    ts_out = json.loads(proc.stdout)
    ts_lines = ts_out["jsonl"].splitlines()
    ts_parsed = [json.loads(line) for line in ts_lines]

    assert ts_out["jsonl"].endswith("\n")
    # Every serialized line has strictly sorted top-level keys and exact deep parity with Python.
    for line in ts_lines:
        parsed_line = json.loads(line)
        assert list(parsed_line.keys()) == sorted(parsed_line.keys())
    assert len(ts_parsed) == len(py_parsed)
    assert ts_parsed == py_parsed
    assert ts_out["cardsByStep"] == py_cards_by_step
    assert any(e["kind"] == "card.moved" and e["payload"].get("transition") == "board_to_discard" for e in py_parsed)
    assert any(e["kind"] == "card.entered" and e["payload"].get("transition") == "hand_to_board" for e in py_parsed)
    assert any(e["kind"] == "card.turned" for e in py_parsed)


def test_python_browser_half_tie_rounding_parity() -> None:
    import json
    import shutil
    import subprocess
    from pathlib import Path

    bundle = Path(__file__).resolve().parents[1] / "browser" / "dist" / "cardvision.js"
    if not shutil.which("node") or not bundle.is_file():
        pytest.skip("requires node and built browser/dist/cardvision.js")

    angle_cases = [
        (2.675, -1),
        (-2.675, 0),
        (0.145, 0),
        (-179.996, 0),
    ]
    quads = [
        {"quad": [list(p) for p in _rotated_quad(100.0, 100.0, 63.0, 88.0, deg)], "look": look}
        for deg, look in angle_cases
    ]
    py_angles = [fold_angle_deg(_rotated_quad(100.0, 100.0, 63.0, 88.0, deg), look) for deg, look in angle_cases]

    # Exercise exact half-tie rounding in CardStateV2.confidence (4 dp) and SeatSpec.uprightDeg (2 dp).
    tie_conf_values = [0.90055, 1.23465, 0.005, -0.005, 2.675, -2.675]
    py_seats = [SeatSpec(f"seat_{i}", v, (0.0, 0.0, 0.5, 1.0)).to_json()["uprightDeg"] for i, v in enumerate(tie_conf_values)]
    py_confs = [round(v, 4) for v in tie_conf_values]

    script = f"""
import {{ SeatSpec, TableLayout, TableStateV2, foldAngleDeg }} from {json.dumps(bundle.as_uri())};
const quads = {json.dumps(quads)};
const vals = {json.dumps(tie_conf_values)};
const angles = quads.map((c) => foldAngleDeg(c.quad, c.look));
const seats = vals.map((v, i) => new SeatSpec("seat_" + i, v, [0, 0, 0.5, 1]).toJson().uprightDeg);
const r = new TableStateV2(TableLayout.preset("solo"));
const confs = vals.map((v, i) => {{
  const res = r.step({{
    frameIndex: i,
    tSec: i * 0.5,
    discontinuity: false,
    tracks: [{{
      frameIndex: i,
      tSec: i * 0.5,
      trackId: "tie_trk_" + i,
      cls: 0,
      state: "VISIBLE",
      provenance: "observed",
      box: [100, 100, 63, 88],
      quad: quads[0].quad,
      occludedBy: [],
      occludedByTrackIds: [],
      occlusionReasons: [],
      lockedCardId: "TIE-" + i,
      lockedName: "Tie",
      lockedIdentity: "TIE-" + i,
      lockConfidence: v,
      rawConfidence: v,
      confirmed: true,
      movingDebounced: false,
      rawTopId: "TIE-" + i,
      rawTopName: "Tie",
      rawAccepted: true,
      qualityScore: 0.95,
      overlapFrac: 0,
      motionScore: 0,
      propagatedBackward: false,
      detIndex: 0,
      settledBox: [100, 100, 63, 88],
      settledQuad: quads[0].quad,
      observedLook: 0,
      observedMatchesLock: true,
    }}],
    byDetIndex: new Map(),
    removedTracks: [],
  }}, {{ frameSize: [1000, 1000] }});
  const entered = res.events.find((e) => e.kind === "card.entered");
  return entered.payload.confidence;
}});
console.log(JSON.stringify({{ angles, seats, confs }}));
"""
    proc = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    ts_out = json.loads(proc.stdout)
    assert ts_out["angles"] == py_angles
    assert ts_out["seats"] == py_seats
    assert ts_out["confs"] == py_confs
