# SPDX-License-Identifier: Apache-2.0
"""Tests for Layer-2 persistent tabletop ``BoardGraph`` (Python, CLI, and Python-Browser parity)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from cardvision import cli
from cardvision.infer.board_graph import (
    DETECTOR_HAND_CLASS,
    BoardCandidate,
    BoardGraph,
    BoardGraphConfig,
    BoardObservation,
    ZonePrior,
    solve_assignment,
    solve_gated_assignment,
)
from test_infer_cli import release, run, setup  # noqa: F401


def _unit_vec(axis: int, dim: int = 8) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[axis % dim] = 1.0
    return v


def _make_obs(
    det_index: int,
    box: tuple[float, float, float, float],
    *,
    card_id: str,
    name: str,
    sim: float,
    margin: float,
    accepted: bool | None = None,
    axis: int | None = None,
    motion: float | None = None,
    cls: int = 0,
) -> BoardObservation:
    raw_acc = (sim >= 0.56 and margin >= 0.055) if accepted is None else accepted
    return BoardObservation(
        det_index=det_index,
        box=box,
        det_score=0.95,
        cls=cls,
        top_candidates=(
            BoardCandidate(identity=card_id, card_id=card_id, name=name, similarity=sim),
            BoardCandidate(identity="RIVAL-X", card_id="RIVAL-X", name="Rival", similarity=sim - margin),
        ),
        top1_sim=sim,
        margin=margin,
        raw_accepted=raw_acc,
        embedding=_unit_vec(axis) if axis is not None else None,
        motion_score=motion,
    )


def test_solve_assignment_rectangular_and_transposed() -> None:
    assert solve_assignment([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0]]) == [(0, 1), (1, 0)]
    assert solve_assignment([[10.0, 2.0], [1.0, 10.0], [9.0, 9.0]]) == [(0, 1), (1, 0)]
    assert solve_assignment([]) == []
    # G4 regression: dummy unmatched columns prevent infeasible/high-cost rows from stealing or dropping feasible matches
    assert solve_gated_assignment([[0.0, 0.8], [0.8, 1.2]], max_cost=1.15) == [(0, 0)]
    assert solve_gated_assignment([[0.0, 1.379], [1.379, 1e6]], max_cost=1.15) == [(0, 0)]


def test_board_graph_lock_moving_zstack_burial_and_unstack_recovery() -> None:
    graph = BoardGraph(BoardGraphConfig(record_history=True))
    slot = (100.0, 100.0, 100.0, 140.0)

    s0 = graph.step(0.0, [_make_obs(0, slot, card_id="CARD-A", name="Alpha", sim=0.82, margin=0.20, axis=0)])
    assert len(s0.tracks) == 1
    assert s0.tracks[0].track_id == "T1" and s0.tracks[0].state == "VISIBLE" and s0.tracks[0].locked_card_id == "CARD-A"

    # Aspect flip (tap) + noisy misread -> MOVING, identity frozen.
    tapped = (80.0, 120.0, 140.0, 100.0)
    s1 = graph.step(0.2, [_make_obs(0, tapped, card_id="NOISY-Z", name="Noise", sim=0.48, margin=0.02, accepted=False, axis=0)])
    assert s1.tracks[0].state == "MOVING" and s1.tracks[0].moving_debounced is True
    assert s1.tracks[0].locked_card_id == "CARD-A"

    # Settle back upright (landscape -> portrait flips aspect on 0.4, then 2 settled frames -> VISIBLE)
    graph.step(0.4, [_make_obs(0, slot, card_id="CARD-A", name="Alpha", sim=0.80, margin=0.18, axis=0)])
    graph.step(0.6, [_make_obs(0, slot, card_id="CARD-A", name="Alpha", sim=0.81, margin=0.19, axis=0)])
    s4 = graph.step(0.8, [_make_obs(0, slot, card_id="CARD-A", name="Alpha", sim=0.81, margin=0.19, axis=0)])
    assert s4.tracks[0].state == "VISIBLE" and s4.tracks[0].locked_card_id == "CARD-A"

    # Z-Stack burial: Card B cleanly lands on Card A -> T1 OCCLUDED_BY(["T2"]), T2 VISIBLE (CARD-B).
    s5 = graph.step(1.0, [_make_obs(0, slot, card_id="CARD-B", name="Beta", sim=0.84, margin=0.22, accepted=True, axis=3)])
    by_tid = {t.track_id: t for t in s5.tracks}
    assert by_tid["T1"].state == "OCCLUDED_BY" and by_tid["T1"].occluded_by == ("T2",) and by_tid["T1"].locked_card_id == "CARD-A"
    assert by_tid["T2"].state == "VISIBLE" and by_tid["T2"].locked_card_id == "CARD-B"

    # Z-Unstack: Card B removed, Card A revealed -> T1 restored immediately to VISIBLE!
    s6 = graph.step(1.2, [_make_obs(0, slot, card_id="CARD-A", name="Alpha", sim=0.78, margin=0.16, axis=0)])
    by_tid6 = {t.track_id: t for t in s6.tracks}
    assert by_tid6["T1"].state == "VISIBLE" and by_tid6["T1"].occluded_by == () and by_tid6["T1"].locked_card_id == "CARD-A"
    assert s6.by_det_index[0].track_id == "T1"

    # After empty_remove_sec (1.4s), lifted Card B clears while T1 stays VISIBLE.
    s7 = graph.step(2.8, [_make_obs(0, slot, card_id="CARD-A", name="Alpha", sim=0.80, margin=0.18, axis=0)])
    assert [t.track_id for t in s7.tracks] == ["T1"]


def test_board_graph_discontinuity_bounded_memory_and_bidirectional_vod() -> None:
    live = BoardGraph(BoardGraphConfig(max_removed_tracks=2, empty_remove_sec=0.5))
    with pytest.raises(ValueError, match="record_history=True"):
        live.consolidate_bidirectional()

    # Seek discontinuity resets active tracks and prunes old removed tracks to max_removed_tracks.
    for k in range(5):
        step = live.step(float(k * 10), [_make_obs(0, (20.0 + k * 5, 20.0, 80.0, 110.0), card_id=f"C{k}", name=f"Card {k}", sim=0.8, margin=0.15, axis=k)])
        assert step.discontinuity is (k > 0)
        assert [t.locked_card_id for t in step.tracks] == [f"C{k}"]
    assert len(live._tracks) <= 3  # 1 active + at most max_removed_tracks (2)

    # Bidirectional VOD consolidation (within-track backward fill + pre-emergence buried stack).
    vod = BoardGraph(BoardGraphConfig(record_history=True))
    box = (100.0, 100.0, 100.0, 140.0)
    vod.step(0.0, [_make_obs(0, box, card_id="TOP", name="Top", sim=0.85, margin=0.20, axis=0)])
    vod.step(0.2, [_make_obs(0, box, card_id="TOP", name="Top", sim=0.85, margin=0.20, axis=0)])
    vod.step(0.4, [_make_obs(0, box, card_id="UNDER", name="Under", sim=0.49, margin=0.04, accepted=False, axis=4)])
    vod.step(0.6, [_make_obs(0, box, card_id="UNDER", name="Under", sim=0.83, margin=0.21, accepted=True, axis=4)])
    bidir = vod.consolidate_bidirectional()
    f0_under = next(s for s in bidir[0] if s.locked_card_id == "UNDER")
    assert f0_under.state == "OCCLUDED_BY" and f0_under.occluded_by == ("T1",) and f0_under.propagated_backward is True and f0_under.confirmed is False
    f2_under = next(s for s in bidir[2] if s.locked_card_id == "UNDER")
    assert f2_under.propagated_backward is True and f2_under.provenance == "backfilled" and f2_under.confirmed is False

    # Within-track backward fill on an observed tentative track marks confirmed=True & provenance="backfilled"
    vod2 = BoardGraph(BoardGraphConfig(record_history=True))
    vod2.step(0.0, [_make_obs(0, box, card_id="BLUR", name="Blur", sim=0.49, margin=0.04, accepted=False, axis=4)])
    vod2.step(0.2, [_make_obs(0, box, card_id="BLUR", name="Blur", sim=0.84, margin=0.22, accepted=True, axis=4)])
    b2 = vod2.consolidate_bidirectional()
    assert b2[0][0].locked_card_id == "BLUR" and b2[0][0].propagated_backward is True and b2[0][0].provenance == "backfilled" and b2[0][0].confirmed is True


def test_infer_cli_board_graph_flags_and_guards(setup, release, tmp_path, capsys) -> None:  # noqa: F811
    # Fail-fast guards (usage errors exit with code 2)
    assert cli.main(["infer", "a.png", "--bidirectional"]) == 2
    assert "--bidirectional requires --board-graph" in capsys.readouterr().err
    assert cli.main(["infer", "a.png", "--board-graph", "--scan", "--bidirectional"]) == 2
    assert "--bidirectional cannot be combined with --scan" in capsys.readouterr().err
    assert cli.main(["infer", "a.png", "--board-decklist", "deck.txt"]) == 2
    assert "--board-decklist and --board-zone-priors require --board-graph" in capsys.readouterr().err
    assert cli.main(["infer", "a.png", "--board-zone-priors", "zones.json"]) == 2
    assert "--board-decklist and --board-zone-priors require --board-graph" in capsys.readouterr().err

    # Causal --board-graph on toy release image
    code, records, err = run(capsys, str(setup.image), "--release", str(release / "release.json"), "--board-graph")
    assert code == 0, err
    assert len(records) == 1 and "boardGraph" in records[0]
    assert records[0]["boardGraph"]["frameIndex"] == 0
    assert isinstance(records[0]["boardGraph"]["tracks"], list)

    # Layer-3 --board-decklist and --board-zone-priors on toy release image
    deck_file = tmp_path / "deck.json"
    deck_file.write_text(json.dumps(["CARD-1"]), encoding="utf-8")
    zones_file = tmp_path / "zones.json"
    zones_file.write_text(
        json.dumps([{"name": "seat-a", "rect": [0.0, 0.5, 1.0, 1.0], "cards": ["CARD-1"], "boost": 0.06}]),
        encoding="utf-8",
    )
    code_p, records_p, err_p = run(
        capsys,
        str(setup.image),
        "--release",
        str(release / "release.json"),
        "--board-graph",
        "--board-decklist",
        str(deck_file),
        "--board-decklist-boost",
        "0.05",
        "--board-zone-priors",
        str(zones_file),
    )
    assert code_p == 0, err_p
    assert len(records_p) == 1 and "boardGraph" in records_p[0]

    # Bidirectional --board-graph --bidirectional on toy release image
    code_b, records_b, err_b = run(
        capsys, str(setup.image), "--release", str(release / "release.json"), "--board-graph", "--bidirectional"
    )
    assert code_b == 0, err_b
    assert len(records_b) == 1 and records_b[0]["boardGraph"]["bidirectional"] is True
    assert records_b[0]["boardGraph"]["discontinuity"] is False


def test_board_graph_hand_class_occlusion_and_stationary_persistence() -> None:
    graph = BoardGraph(BoardGraphConfig(max_hand_occluded_sec=2.0, empty_remove_sec=0.5))
    slot = (100.0, 100.0, 100.0, 140.0)
    hand_partial = (120.0, 140.0, 120.0, 100.0)  # covers ~57% of slot
    hand_full = (90.0, 90.0, 130.0, 160.0)  # covers 100% of slot

    # Frame 0: Card A + an unrelated hand elsewhere -> hand NEVER spawns a track!
    far_hand = BoardObservation(det_index=1, box=(400.0, 10.0, 90.0, 90.0), det_score=0.9, cls=DETECTOR_HAND_CLASS)
    s0 = graph.step(0.0, [_make_obs(0, slot, card_id="CARD-A", name="Alpha", sim=0.84, margin=0.20, axis=0), far_hand])
    assert len(s0.tracks) == 1
    assert s0.tracks[0].track_id == "T1" and s0.tracks[0].state == "VISIBLE" and s0.tracks[0].locked_card_id == "CARD-A"

    # Frame 1: Hand partially overlaps card while recognizer returns noisy misread -> OCCLUDED_BY(["HAND"]), belief frozen!
    hand_obs = BoardObservation(det_index=1, box=hand_partial, det_score=0.92, cls=DETECTOR_HAND_CLASS)
    s1 = graph.step(
        0.2,
        [
            _make_obs(0, slot, card_id="WRONG-Z", name="Wrong", sim=0.90, margin=0.30, accepted=True, axis=3, motion=0.0),
            hand_obs,
        ],
    )
    assert len(s1.tracks) == 1
    assert s1.tracks[0].state == "OCCLUDED_BY"
    assert s1.tracks[0].occluded_by == ("HAND",)
    assert s1.tracks[0].locked_card_id == "CARD-A"

    # Frames 2..3: Stationary hand completely hides card (card missing, local motion = 0) beyond empty_remove_sec (0.5s)
    # but within max_hand_occluded_sec (2.0s) -> stays OCCLUDED_BY(["HAND"])!
    s2 = graph.step(0.6, [BoardObservation(det_index=0, box=hand_full, det_score=0.93, cls=DETECTOR_HAND_CLASS)])
    assert len(s2.tracks) == 1 and s2.tracks[0].state == "OCCLUDED_BY" and s2.tracks[0].occluded_by == ("HAND",)
    s3 = graph.step(1.8, [], hand_boxes=[hand_full])
    assert len(s3.tracks) == 1 and s3.tracks[0].state == "OCCLUDED_BY" and s3.tracks[0].occluded_by == ("HAND",)

    # Frame 4: Hand lifts, card reappears -> settles back to VISIBLE with original T1 & CARD-A!
    graph.step(2.0, [_make_obs(0, slot, card_id="CARD-A", name="Alpha", sim=0.80, margin=0.18, axis=0)])
    s5 = graph.step(2.2, [_make_obs(0, slot, card_id="CARD-A", name="Alpha", sim=0.81, margin=0.19, axis=0)])
    assert len(s5.tracks) == 1 and s5.tracks[0].track_id == "T1" and s5.tracks[0].state == "VISIBLE"

    # Frame 5..6: Hand covers card longer than max_hand_occluded_sec -> cleanly REMOVED.
    graph.step(2.4, [], hand_boxes=[hand_full])
    s_exp = graph.step(4.6, [], hand_boxes=[hand_full])
    assert s_exp.tracks == ()


def test_board_graph_layer3_decklist_and_zone_soft_priors() -> None:
    with pytest.raises(ValueError, match="empty area"):
        ZonePrior(name="bad", rect=(0.5, 0.5, 0.5, 1.0), identities=frozenset({"A"}))

    # Ambiguous card: RIVAL-X is 0.57, DECK-1 is 0.55 (raw top1 is RIVAL-X with tiny margin 0.02).
    # With decklist soft prior (+0.08), DECK-1 becomes 0.63 vs 0.57 (margin 0.06 >= 0.055) -> locks DECK-1!
    ambig_box = (100.0, 500.0, 100.0, 140.0)
    ambig_obs = BoardObservation(
        det_index=0,
        box=ambig_box,
        det_score=0.95,
        cls=0,
        top_candidates=(
            BoardCandidate(identity="RIVAL-X", card_id="RIVAL-X", name="Rival", similarity=0.57),
            BoardCandidate(identity="DECK-1", card_id="DECK-1", name="Deck Card", similarity=0.55),
        ),
        top1_sim=0.57,
        margin=0.02,
        raw_accepted=False,
    )
    # High-confidence off-list card (e.g. token / sideboard surprise): 0.85 vs 0.55 -> NOT hard-blocked!
    offlist_box = (320.0, 500.0, 100.0, 140.0)
    offlist_obs = BoardObservation(
        det_index=1,
        box=offlist_box,
        det_score=0.95,
        cls=0,
        top_candidates=(
            BoardCandidate(identity="OFFLIST-TOK", card_id="OFFLIST-TOK", name="Surprise Token", similarity=0.85),
            BoardCandidate(identity="DECK-1", card_id="DECK-1", name="Deck Card", similarity=0.55),
        ),
        top1_sim=0.85,
        margin=0.30,
        raw_accepted=True,
    )

    graph = BoardGraph(BoardGraphConfig(decklist_identities=frozenset({"DECK-1"}), decklist_boost=0.08, max_total_prior_boost=0.08))
    s0 = graph.step(0.0, [ambig_obs, offlist_obs], frame_size=(1280, 720))
    by_det = s0.by_det_index
    assert by_det[0].locked_card_id == "DECK-1" and by_det[0].state == "VISIBLE"
    assert by_det[1].locked_card_id == "OFFLIST-TOK" and by_det[1].state == "VISIBLE"

    # Seat-specific ZonePrior: top half boosts SEAT-TOP, bottom half boosts SEAT-BOT.
    z_graph = BoardGraph(BoardGraphConfig(max_total_prior_boost=0.08))
    z_graph.set_decklist_prior(None)
    z_graph.set_zone_priors([
        ZonePrior(name="seat-top", rect=(0.0, 0.0, 1.0, 0.5), identities=frozenset({"SEAT-TOP"}), boost=0.08),
        ZonePrior(name="seat-bot", rect=(0.0, 0.5, 1.0, 1.0), identities=frozenset({"SEAT-BOT"}), boost=0.08),
    ])
    cands_pair = (
        BoardCandidate(identity="SEAT-TOP", card_id="SEAT-TOP", name="Top Card", similarity=0.56),
        BoardCandidate(identity="SEAT-BOT", card_id="SEAT-BOT", name="Bot Card", similarity=0.56),
    )
    top_obs = BoardObservation(det_index=0, box=(200.0, 80.0, 100.0, 140.0), det_score=0.95, top_candidates=cands_pair, top1_sim=0.56, margin=0.0)
    bot_obs = BoardObservation(det_index=1, box=(200.0, 480.0, 100.0, 140.0), det_score=0.95, top_candidates=cands_pair, top1_sim=0.56, margin=0.0)
    zs = z_graph.step(0.0, [top_obs, bot_obs], frame_size=(1280, 720))
    assert zs.by_det_index[0].locked_card_id == "SEAT-TOP"
    assert zs.by_det_index[1].locked_card_id == "SEAT-BOT"


def test_python_browser_board_graph_parity() -> None:
    bundle = Path(__file__).resolve().parents[1] / "browser" / "dist" / "cardvision.js"
    if not shutil.which("node") or not bundle.is_file():
        pytest.skip("requires node and built browser/dist/cardvision.js")

    slot = (100.0, 100.0, 100.0, 140.0)
    tapped = (80.0, 120.0, 140.0, 100.0)
    scenario = [
        (0.0, [_make_obs(0, slot, card_id="CARD-A", name="Alpha", sim=0.82, margin=0.20, axis=0)]),
        (0.2, [_make_obs(0, tapped, card_id="NOISY-Z", name="Noise", sim=0.48, margin=0.02, accepted=False, axis=0)]),
        (0.4, [_make_obs(0, slot, card_id="CARD-A", name="Alpha", sim=0.80, margin=0.18, axis=0)]),
        (0.6, [_make_obs(0, slot, card_id="CARD-A", name="Alpha", sim=0.81, margin=0.19, axis=0)]),
        (0.8, [_make_obs(0, slot, card_id="CARD-A", name="Alpha", sim=0.81, margin=0.19, axis=0)]),
        (1.0, [_make_obs(0, slot, card_id="CARD-B", name="Beta", sim=0.84, margin=0.22, accepted=True, axis=3)]),
        (1.2, [_make_obs(0, slot, card_id="CARD-A", name="Alpha", sim=0.78, margin=0.16, axis=0)]),
        (2.8, [_make_obs(0, slot, card_id="CARD-A", name="Alpha", sim=0.80, margin=0.18, axis=0)]),
        # Seek jump -> discontinuity reset + blurred emergence -> lock on next frame!
        (12.0, [_make_obs(0, slot, card_id="CARD-C", name="Gamma", sim=0.50, margin=0.04, accepted=False, axis=5)]),
        (12.2, [_make_obs(0, slot, card_id="CARD-C", name="Gamma", sim=0.83, margin=0.22, accepted=True, axis=5)]),
    ]

    py_graph = BoardGraph(BoardGraphConfig(record_history=True))
    py_raw_steps = [py_graph.step(t, obs) for t, obs in scenario]
    py_steps = [s.to_json() for s in py_raw_steps]
    py_extra = [
        {
            "removedTracks": [
                {
                    "trackId": r.track_id,
                    "reason": r.reason,
                    "lastSeenT": round(r.last_seen_t, 4),
                    "lockedCardId": r.locked_card_id,
                    "lockedIdentity": r.locked_identity,
                    "cls": r.cls,
                }
                for r in s.removed_tracks
            ],
            "tracks": [
                {
                    "settledBox": [round(v, 3) for v in t.settled_box],
                    "settledQuad": (
                        [[round(float(x), 3), round(float(y), 3)] for x, y in t.settled_quad]
                        if t.settled_quad is not None
                        else None
                    ),
                    "observedLook": t.observed_look,
                    "observedMatchesLock": t.observed_matches_lock,
                }
                for t in s.tracks
            ],
        }
        for s in py_raw_steps
    ]
    py_bidir = {str(k): [s.to_json() for s in v] for k, v in py_graph.consolidate_bidirectional().items()}

    js_frames = []
    for t, obs_list in scenario:
        js_obs = []
        for o in obs_list:
            js_obs.append({
                "detIndex": o.det_index,
                "box": list(o.box),
                "detScore": o.det_score,
                "cls": o.cls,
                "topCandidates": [
                    {"identity": c.identity, "cardId": c.card_id, "name": c.name, "similarity": c.similarity}
                    for c in o.top_candidates
                ],
                "top1Sim": o.top1_sim,
                "margin": o.margin,
                "rawAccepted": o.raw_accepted,
                "embedding": o.embedding.tolist() if o.embedding is not None else None,
            })
        js_frames.append({"t": t, "obs": js_obs})

    script = f"""
import {{ BoardGraph, trackSnapshotToJson }} from {json.dumps(bundle.as_uri())};
const frames = {json.dumps(js_frames)};
const g = new BoardGraph({{ recordHistory: true }});
const steps = frames.map((f) => {{
  const res = g.step(f.t, f.obs);
  return {{
    frameIndex: res.frameIndex,
    tSec: Math.round(res.tSec * 10000) / 10000,
    discontinuity: res.discontinuity,
    tracks: res.tracks.map(trackSnapshotToJson),
    extraTracks: res.tracks.map((t) => ({{
      settledBox: t.settledBox.map((v) => Math.round(v * 1000) / 1000),
      settledQuad: t.settledQuad ? t.settledQuad.map(([x, y]) => [Math.round(x * 1000) / 1000, Math.round(y * 1000) / 1000]) : null,
      observedLook: t.observedLook,
      observedMatchesLock: t.observedMatchesLock,
    }})),
    removedTracks: res.removedTracks.map((r) => ({{
      trackId: r.trackId,
      reason: r.reason,
      lastSeenT: Math.round(r.lastSeenT * 10000) / 10000,
      lockedCardId: r.lockedCardId,
      lockedIdentity: r.lockedIdentity,
      cls: r.cls,
    }})),
  }};
}});
const bidir = {{}};
for (const [k, list] of g.consolidateBidirectional().entries()) {{
  bidir[String(k)] = list.map(trackSnapshotToJson);
}}
console.log(JSON.stringify({{ steps, bidir }}));
"""
    proc = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    ts_out = json.loads(proc.stdout)

    def _assert_snap_equal(ts_snap: dict, py_snap: dict) -> None:
        assert set(ts_snap.keys()) == set(py_snap.keys())
        for key in ts_snap:
            if key == "box":
                assert ts_snap[key] == pytest.approx(py_snap[key], abs=1.01e-3)
            elif key in ("tSec", "lockConfidence", "qualityScore", "overlapFrac", "motionScore"):
                assert ts_snap[key] == pytest.approx(py_snap[key], abs=1.01e-3)
            else:
                assert ts_snap[key] == py_snap[key], f"mismatch on {key}: {ts_snap[key]!r} vs {py_snap[key]!r}"

    assert len(ts_out["steps"]) == len(py_steps)
    for ts_step, py_step, py_ex in zip(ts_out["steps"], py_steps, py_extra, strict=True):
        assert ts_step["frameIndex"] == py_step["frameIndex"]
        assert ts_step["discontinuity"] == py_step["discontinuity"]
        assert ts_step["tSec"] == pytest.approx(py_step["tSec"], abs=1e-4)
        assert len(ts_step["tracks"]) == len(py_step["tracks"])
        assert ts_step["removedTracks"] == py_ex["removedTracks"]
        for ts_t, py_t in zip(ts_step["tracks"], py_step["tracks"], strict=True):
            _assert_snap_equal(ts_t, py_t)
        for ts_e, py_e in zip(ts_step["extraTracks"], py_ex["tracks"], strict=True):
            assert ts_e["settledBox"] == pytest.approx(py_e["settledBox"], abs=1.01e-3)
            assert ts_e["settledQuad"] == py_e["settledQuad"]
            assert ts_e["observedLook"] == py_e["observedLook"]
            assert ts_e["observedMatchesLock"] == py_e["observedMatchesLock"]

    assert set(ts_out["bidir"].keys()) == set(py_bidir.keys())
    for k in py_bidir:
        assert len(ts_out["bidir"][k]) == len(py_bidir[k])
        for ts_t, py_t in zip(ts_out["bidir"][k], py_bidir[k], strict=True):
            _assert_snap_equal(ts_t, py_t)


def test_python_browser_board_graph_removed_tracks_and_axis_rot_parity() -> None:
    bundle = Path(__file__).resolve().parents[1] / "browser" / "dist" / "cardvision.js"
    if not shutil.which("node") or not bundle.is_file():
        pytest.skip("requires node and built browser/dist/cardvision.js")

    import math

    def rquad(cx: float, cy: float, w: float, h: float, deg: float):
        rad = math.radians(deg)
        ca, sa = math.cos(rad), math.sin(rad)
        hw, hh = w * 0.5, h * 0.5
        return tuple(
            (cx + x * ca - y * sa, cy + x * sa + y * ca)
            for x, y in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh))
        )

    def aabb(q):
        xs = [p[0] for p in q]
        ys = [p[1] for p in q]
        return (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))

    def mk(idx: int, cid: str, q, *, cls: int = 0, accepted: bool = True, look: int = 0) -> BoardObservation:
        return BoardObservation(
            det_index=idx,
            box=aabb(q),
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

    q_up = rquad(200.0, 200.0, 63.0, 88.0, 0.0)
    q_rot = rquad(200.0, 200.0, 63.0, 88.0, 25.0)
    hand = (170.0, 170.0, 120.0, 140.0)
    frames = [
        (0.0, [mk(0, "CARD-1", q_up, look=0)], []),
        (0.5, [mk(0, "CARD-1", q_rot, look=1)], []),
        (1.0, [mk(0, "CARD-1", q_rot, look=1)], []),
        (1.5, [mk(0, "CARD-1", q_rot, look=1)], []),
        # Single back flicker holds; second emits face_hidden.
        (2.0, [mk(0, "CARD-1", q_rot, cls=1, accepted=False)], []),
        (2.5, [mk(0, "CARD-1", q_rot, cls=1, accepted=False)], []),
        # Replaced track emits reason="replaced".
        (3.0, [mk(0, "CARD-A", q_up)], []),
        (3.5, [mk(0, "CARD-B", q_up)], []),
        (4.2, [mk(0, "CARD-B", q_up)], []),
        # Hand timeout emits reason="timeout".
        (4.5, [], [hand]),
        (5.5, [], [hand]),
        # Clear emits reason="clear".
        (6.0, [mk(0, "CARD-C", q_up)], []),
        (6.5, [], []),
        (7.8, [], []),
        # Discontinuity emits reason="discontinuity".
        (8.0, [mk(0, "CARD-D", q_up)], []),
        (20.0, [], []),
    ]

    cfg_kwargs = {
        "empty_remove_sec": 1.0,
        "replacement_clear_sec": 0.5,
        "max_hand_occluded_sec": 0.8,
        "settle_frames_needed": 2,
    }
    py_g = BoardGraph(BoardGraphConfig(**cfg_kwargs))
    py_res = [py_g.step(t, obs, hand_boxes=hbs) for t, obs, hbs in frames]

    js_frames = [
        {
            "t": t,
            "handBoxes": [list(hb) for hb in hbs],
            "obs": [
                {
                    "detIndex": o.det_index,
                    "box": list(o.box),
                    "detScore": o.det_score,
                    "cls": o.cls,
                    "quad": [list(p) for p in o.quad] if o.quad is not None else None,
                    "orientation": o.orientation,
                    "topCandidates": [
                        {"identity": c.identity, "cardId": c.card_id, "name": c.name, "similarity": c.similarity}
                        for c in o.top_candidates
                    ],
                    "top1Sim": o.top1_sim,
                    "margin": o.margin,
                    "rawAccepted": o.raw_accepted,
                    "glareFrac": o.glare_frac,
                    "sharpness": o.sharpness,
                    "hazeContrast": o.haze_contrast,
                    "motionScore": o.motion_score,
                }
                for o in obs_list
            ],
        }
        for t, obs_list, hbs in frames
    ]
    script = f"""
import {{ BoardGraph }} from {json.dumps(bundle.as_uri())};
const frames = {json.dumps(js_frames)};
const g = new BoardGraph({{
  emptyRemoveSec: 1.0,
  replacementClearSec: 0.5,
  maxHandOccludedSec: 0.8,
  settleFramesNeeded: 2,
}});
const out = frames.map((f) => {{
  const res = g.step(f.t, f.obs, null, {{ handBoxes: f.handBoxes }});
  return {{
    discontinuity: res.discontinuity,
    removedTracks: res.removedTracks.map((r) => ({{
      trackId: r.trackId,
      reason: r.reason,
      lastSeenT: Math.round(r.lastSeenT * 10000) / 10000,
      lockedCardId: r.lockedCardId,
      lockedIdentity: r.lockedIdentity,
      cls: r.cls,
    }})),
    tracks: res.tracks.map((t) => ({{
      trackId: t.trackId,
      state: t.state,
      observedLook: t.observedLook,
      observedMatchesLock: t.observedMatchesLock,
      settledQuad: t.settledQuad ? t.settledQuad.map(([x, y]) => [Math.round(x * 1000) / 1000, Math.round(y * 1000) / 1000]) : null,
    }})),
  }};
}});
console.log(JSON.stringify(out));
"""
    proc = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    ts_res = json.loads(proc.stdout)
    all_reasons = set()
    for py_s, ts_s in zip(py_res, ts_res, strict=True):
        py_rem = [
            {
                "trackId": r.track_id,
                "reason": r.reason,
                "lastSeenT": round(r.last_seen_t, 4),
                "lockedCardId": r.locked_card_id,
                "lockedIdentity": r.locked_identity,
                "cls": r.cls,
            }
            for r in py_s.removed_tracks
        ]
        all_reasons.update(r["reason"] for r in py_rem)
        assert ts_s["discontinuity"] == py_s.discontinuity
        assert ts_s["removedTracks"] == py_rem
        py_tr = [
            {
                "trackId": t.track_id,
                "state": t.state,
                "observedLook": t.observed_look,
                "observedMatchesLock": t.observed_matches_lock,
                "settledQuad": (
                    [[round(float(x), 3), round(float(y), 3)] for x, y in t.settled_quad]
                    if t.settled_quad is not None
                    else None
                ),
            }
            for t in py_s.tracks
        ]
        assert ts_s["tracks"] == py_tr
    assert all_reasons == {"clear", "replaced", "timeout", "face_hidden", "discontinuity"}


def test_python_browser_board_graph_hand_and_priors_parity() -> None:
    bundle = Path(__file__).resolve().parents[1] / "browser" / "dist" / "cardvision.js"
    if not shutil.which("node") or not bundle.is_file():
        pytest.skip("requires node and built browser/dist/cardvision.js")

    slot_bot = (150.0, 480.0, 100.0, 140.0)
    slot_top = (150.0, 80.0, 100.0, 140.0)
    hand_over_bot = (135.0, 470.0, 130.0, 160.0)
    cands_bot = (
        BoardCandidate(identity="RIVAL-X", card_id="RIVAL-X", name="Rival", similarity=0.57),
        BoardCandidate(identity="DECK-BOT", card_id="DECK-BOT", name="Bot Deck", similarity=0.55),
    )
    cands_top = (
        BoardCandidate(identity="RIVAL-Y", card_id="RIVAL-Y", name="Rival Y", similarity=0.57),
        BoardCandidate(identity="ZONE-TOP", card_id="ZONE-TOP", name="Top Zone", similarity=0.55),
    )
    frames = [
        (
            0.0,
            [
                BoardObservation(det_index=0, box=slot_bot, det_score=0.95, top_candidates=cands_bot, top1_sim=0.57, margin=0.02),
                BoardObservation(det_index=1, box=slot_top, det_score=0.95, top_candidates=cands_top, top1_sim=0.57, margin=0.02),
            ],
            [],
        ),
        # Hand covers slot_bot via cls=2 while slot_top stays visible.
        (
            0.4,
            [
                BoardObservation(det_index=0, box=slot_top, det_score=0.95, top_candidates=cands_top, top1_sim=0.57, margin=0.02),
                BoardObservation(det_index=1, box=hand_over_bot, det_score=0.92, cls=DETECTOR_HAND_CLASS),
            ],
            [],
        ),
        # Explicit hand_boxes keeps slot_bot OCCLUDED_BY(["HAND"]) across empty_remove_sec.
        (
            2.0,
            [BoardObservation(det_index=0, box=slot_top, det_score=0.95, top_candidates=cands_top, top1_sim=0.57, margin=0.02)],
            [hand_over_bot],
        ),
        # Hand lifts -> slot_bot reappears and restores T1.
        (
            2.4,
            [
                BoardObservation(det_index=0, box=slot_bot, det_score=0.95, top_candidates=cands_bot, top1_sim=0.57, margin=0.02),
                BoardObservation(det_index=1, box=slot_top, det_score=0.95, top_candidates=cands_top, top1_sim=0.57, margin=0.02),
            ],
            [],
        ),
    ]

    py_graph = BoardGraph(
        BoardGraphConfig(
            decklist_identities=frozenset({"DECK-BOT"}),
            decklist_boost=0.08,
            max_total_prior_boost=0.08,
            zone_priors=(ZonePrior(name="top", rect=(0.0, 0.0, 1.0, 0.5), identities=frozenset({"ZONE-TOP"}), boost=0.08),),
        )
    )
    py_steps = [
        py_graph.step(t, obs, hand_boxes=hbs, frame_size=(1280, 720)).to_json()
        for t, obs, hbs in frames
    ]

    js_frames = [
        {
            "t": t,
            "handBoxes": [list(hb) for hb in hbs],
            "obs": [
                {
                    "detIndex": o.det_index,
                    "box": list(o.box),
                    "detScore": o.det_score,
                    "cls": o.cls,
                    "topCandidates": [
                        {"identity": c.identity, "cardId": c.card_id, "name": c.name, "similarity": c.similarity}
                        for c in o.top_candidates
                    ],
                    "top1Sim": o.top1_sim,
                    "margin": o.margin,
                    "rawAccepted": o.raw_accepted,
                }
                for o in obs_list
            ],
        }
        for t, obs_list, hbs in frames
    ]

    script = f"""
import {{ BoardGraph, trackSnapshotToJson }} from {json.dumps(bundle.as_uri())};
const frames = {json.dumps(js_frames)};
const g = new BoardGraph({{
  decklistIdentities: ["DECK-BOT"],
  decklistBoost: 0.08,
  maxTotalPriorBoost: 0.08,
  zonePriors: [{{ name: "top", rect: [0, 0, 1, 0.5], identities: ["ZONE-TOP"], boost: 0.08 }}],
}});
const steps = frames.map((f) => {{
  const res = g.step(f.t, f.obs, null, {{ handBoxes: f.handBoxes, frameSize: [1280, 720] }});
  return {{
    frameIndex: res.frameIndex,
    tSec: Math.round(res.tSec * 10000) / 10000,
    discontinuity: res.discontinuity,
    tracks: res.tracks.map(trackSnapshotToJson),
  }};
}});
console.log(JSON.stringify(steps));
"""
    proc = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    ts_steps = json.loads(proc.stdout)
    assert len(ts_steps) == len(py_steps)
    for ts_step, py_step in zip(ts_steps, py_steps, strict=True):
        assert ts_step["frameIndex"] == py_step["frameIndex"]
        assert ts_step["discontinuity"] == py_step["discontinuity"]
        assert ts_step["tSec"] == pytest.approx(py_step["tSec"], abs=1e-4)
        assert len(ts_step["tracks"]) == len(py_step["tracks"])
        for ts_t, py_t in zip(ts_step["tracks"], py_step["tracks"], strict=True):
            assert set(ts_t.keys()) == set(py_t.keys())
            for key in ts_t:
                if key == "box":
                    assert ts_t[key] == pytest.approx(py_t[key], abs=1.01e-3)
                elif key in ("tSec", "lockConfidence", "qualityScore", "overlapFrac", "motionScore"):
                    assert ts_t[key] == pytest.approx(py_t[key], abs=1.01e-3)
                else:
                    assert ts_t[key] == py_t[key], f"mismatch on {key}: {ts_t[key]!r} vs {py_t[key]!r}"


def test_board_graph_phase3_hardening_flips_wrong_lock_priors_replacement_and_missing() -> None:
    # Negative max_removed_tracks or invalid face_flip_confirm_frames rejected cleanly
    with pytest.raises(ValueError, match="max_removed_tracks"):
        BoardGraph(BoardGraphConfig(max_removed_tracks=-1))
    with pytest.raises(ValueError, match="face_flip_confirm_frames"):
        BoardGraph(BoardGraphConfig(face_flip_confirm_frames=0))
    with pytest.raises(ValueError, match="face_flip_confirm_frames"):
        BoardGraph(BoardGraphConfig(face_flip_confirm_frames=True))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="face_flip_confirm_frames"):
        BoardGraph(BoardGraphConfig(face_flip_confirm_frames=1.5))  # type: ignore[arg-type]

    slot = (100.0, 100.0, 100.0, 140.0)
    # Single-frame cls=back flicker on a locked face track preserves lock and recovers seamlessly.
    g_flicker = BoardGraph(BoardGraphConfig(include_backs=False))
    sf0 = g_flicker.step(0.0, [_make_obs(0, slot, card_id="CARD-A", name="Alpha", sim=0.82, margin=0.20, axis=0, cls=0)])
    assert sf0.tracks[0].locked_card_id == "CARD-A" and sf0.tracks[0].state == "VISIBLE"
    sf1 = g_flicker.step(0.2, [BoardObservation(det_index=0, box=slot, det_score=0.95, cls=1)])
    assert sf1.removed_tracks == ()
    assert len(sf1.tracks) == 1 and sf1.tracks[0].track_id == "T1"
    assert sf1.tracks[0].cls == 0 and sf1.tracks[0].locked_card_id == "CARD-A"
    assert sf1.tracks[0].state == "OCCLUDED_BY" and sf1.tracks[0].occlusion_reasons == ("BACK_FLICKER",)
    # Face returns on next frame: same track recovers without churning identity, and pending streak resets.
    sf2 = g_flicker.step(0.4, [_make_obs(0, slot, card_id="CARD-A", name="Alpha", sim=0.82, margin=0.20, axis=0, cls=0)])
    assert sf2.removed_tracks == () and sf2.tracks[0].track_id == "T1" and sf2.tracks[0].locked_card_id == "CARD-A"
    # Another isolated single-frame back flicker later still holds lock (streak was reset).
    sf3 = g_flicker.step(0.6, [BoardObservation(det_index=0, box=slot, det_score=0.95, cls=1)])
    assert sf3.removed_tracks == () and sf3.tracks[0].locked_card_id == "CARD-A"
    # Missing frame resets pending_flip_streak so a later single back frame still does not wipe.
    g_flicker.step(0.8, [])
    sf4 = g_flicker.step(1.0, [BoardObservation(det_index=0, box=slot, det_score=0.95, cls=1)])
    assert sf4.removed_tracks == () and sf4.tracks[0].locked_card_id == "CARD-A"

    # G3: Confirmed Face -> Back flip (2 consecutive cls=1 frames) clears identity; Back -> Face restores immediately.
    g_flip = BoardGraph(BoardGraphConfig(include_backs=True, record_history=True))
    s0 = g_flip.step(0.0, [_make_obs(0, slot, card_id="CARD-A", name="Alpha", sim=0.82, margin=0.20, axis=0, cls=0)])
    assert s0.tracks[0].cls == 0 and s0.tracks[0].locked_card_id == "CARD-A"
    s1_hold = g_flip.step(0.2, [BoardObservation(det_index=0, box=slot, det_score=0.95, cls=1)])
    assert s1_hold.tracks[0].cls == 0 and s1_hold.tracks[0].locked_card_id == "CARD-A"
    s1 = g_flip.step(0.4, [BoardObservation(det_index=0, box=slot, det_score=0.95, cls=1)])
    assert s1.tracks[0].track_id == "T1" and s1.tracks[0].cls == 1 and s1.tracks[0].locked_card_id is None
    s2 = g_flip.step(0.6, [_make_obs(0, slot, card_id="CARD-B", name="Beta", sim=0.85, margin=0.22, axis=2, cls=0)])
    assert s2.tracks[0].track_id == "T1" and s2.tracks[0].cls == 0 and s2.tracks[0].locked_card_id == "CARD-B"
    bidir = g_flip.consolidate_bidirectional()
    # Backward propagation must never leak CARD-B onto the confirmed face-down frame 2
    assert bidir[2][0].cls == 1 and bidir[2][0].locked_card_id is None

    # Regression: default include_backs=False must ALSO block backward fill across a face->back->face flip!
    g_flip_def = BoardGraph(BoardGraphConfig(include_backs=False, record_history=True))
    g_flip_def.step(0.0, [_make_obs(0, slot, card_id="CARD-A", name="Alpha", sim=0.49, margin=0.04, accepted=False, axis=0, cls=0)])
    g_flip_def.step(0.2, [BoardObservation(det_index=0, box=slot, det_score=0.95, cls=1)])
    g_flip_def.step(0.4, [_make_obs(0, slot, card_id="CARD-B", name="Beta", sim=0.85, margin=0.25, accepted=True, axis=2, cls=0)])
    bidir_def = g_flip_def.consolidate_bidirectional()
    assert bidir_def[0][0].locked_card_id is None and bidir_def[0][0].propagated_backward is False

    # Regression: a wrong twin lock heals even at exact 5 Hz (0.2, 0.4, 0.6 where 0.6-0.2 = 0.39999999999999997)
    g_twin = BoardGraph()
    g_twin.step(0.0, [_make_obs(0, slot, card_id="WRONG-TWIN", name="Wrong", sim=0.78, margin=0.12, axis=0)])
    assert g_twin.step(0.2, [_make_obs(0, slot, card_id="TRUE-TWIN", name="True", sim=0.84, margin=0.18, axis=0)]).tracks[0].locked_card_id == "WRONG-TWIN"
    g_twin.step(0.4, [_make_obs(0, slot, card_id="TRUE-TWIN", name="True", sim=0.84, margin=0.18, axis=0)])
    healed = g_twin.step(0.6, [_make_obs(0, slot, card_id="TRUE-TWIN", name="True", sim=0.84, margin=0.18, axis=0)])
    assert healed.tracks[0].locked_card_id == "TRUE-TWIN"

    # Regression: a multi-printing identity keeps max raw similarity (not last-write-wins)
    g_multi = BoardGraph(BoardGraphConfig(min_raw_sim_for_lock=0.50, tau_consensus=0.55, min_consensus_obs=2))
    mp_obs = BoardObservation(
        det_index=0,
        box=slot,
        det_score=0.95,
        top_candidates=(
            BoardCandidate(identity="TWIN", card_id="TWIN-HIGH", name="Twin", similarity=0.55),
            BoardCandidate(identity="TWIN", card_id="TWIN-LOW", name="Twin Alt", similarity=0.40),
            BoardCandidate(identity="OTHER", card_id="OTHER-1", name="Other", similarity=0.45),
        ),
        top1_sim=0.55,
        margin=0.10,
        raw_accepted=False,
    )
    g_multi.step(0.0, [mp_obs])
    s_mp = g_multi.step(0.2, [mp_obs])
    assert s_mp.tracks[0].locked_identity == "TWIN"

    # Layer-3 boost cap (0.08) + raw visual floor (0.48) blocks a low-raw-sim card even with stacked priors
    g_prior = BoardGraph(
        BoardGraphConfig(
            decklist_identities=frozenset({"BOGUS"}),
            decklist_boost=0.06,
            zone_priors=(ZonePrior(name="all", rect=(0.0, 0.0, 1.0, 1.0), identities=frozenset({"BOGUS"}), boost=0.06),),
        )
    )
    low_obs = BoardObservation(
        det_index=0,
        box=slot,
        det_score=0.95,
        top_candidates=(
            BoardCandidate(identity="BOGUS", card_id="BOGUS", name="Bogus", similarity=0.45),
            BoardCandidate(identity="OTHER", card_id="OTHER", name="Other", similarity=0.35),
        ),
        top1_sim=0.45,
        margin=0.10,
        raw_accepted=False,
    )
    p0 = g_prior.step(0.0, [low_obs], frame_size=(1280, 720))
    p1 = g_prior.step(0.2, [low_obs], frame_size=(1280, 720))
    assert p0.tracks[0].locked_card_id is None and p1.tracks[0].locked_card_id is None

    # G2 + G8: MISSING state on empty pending clear, replacementClearSec clears replaced slot ghost at 3s,
    # and pre-birth buried backfill keeps confirmed=False & provenance="backfilled"
    g_rep = BoardGraph(BoardGraphConfig(record_history=True, replacement_clear_sec=3.0, max_card_occluded_sec=25.0))
    g_rep.step(0.0, [_make_obs(0, slot, card_id="CARD-A", name="Alpha", sim=0.85, margin=0.20, axis=0)])
    # Card disappears briefly -> MISSING (PENDING_CLEAR), provenance="carried"
    s_miss = g_rep.step(0.4, [])
    assert s_miss.tracks[0].state == "MISSING"
    assert s_miss.tracks[0].provenance == "carried"
    assert s_miss.tracks[0].occlusion_reasons == ("PENDING_CLEAR",)
    assert s_miss.tracks[0].occluded_by_track_ids == ()
    assert s_miss.tracks[0].to_json()["schemaVersion"] == 1

    # Card A returns, then Card B directly replaces slot -> T1 clears after replacement_clear_sec (3.0s), not 25s
    g_rep.step(0.6, [_make_obs(0, slot, card_id="CARD-A", name="Alpha", sim=0.85, margin=0.20, axis=0)])
    s_buried = g_rep.step(1.0, [_make_obs(0, slot, card_id="CARD-B", name="Beta", sim=0.86, margin=0.22, axis=3)])
    assert any(t.track_id == "T1" and t.state == "OCCLUDED_BY" and t.occluded_by_track_ids == ("T2",) for t in s_buried.tracks)
    s_after = g_rep.step(4.2, [_make_obs(0, slot, card_id="CARD-B", name="Beta", sim=0.86, margin=0.22, axis=3)])
    assert [t.track_id for t in s_after.tracks] == ["T2"]

    # Pre-birth buried backfill in consolidate_bidirectional has confirmed=False and provenance="backfilled"
    vod = BoardGraph(BoardGraphConfig(record_history=True))
    vod.step(0.0, [_make_obs(0, slot, card_id="TOP", name="Top", sim=0.85, margin=0.20, axis=0)])
    vod.step(0.2, [_make_obs(0, slot, card_id="UNDER", name="Under", sim=0.84, margin=0.20, axis=4)])
    f0_under = next(s for s in vod.consolidate_bidirectional()[0] if s.locked_card_id == "UNDER")
    assert f0_under.provenance == "backfilled" and f0_under.confirmed is False


def test_board_graph_continuous_pooling_quality_weighting_and_glare_gate() -> None:
    slot = (20.0, 20.0, 80.0, 100.0)

    # 1. Three borderline frames (0.58 vs 0.51, below single-frame tau=0.62) lock via continuous pooling,
    #    whereas three low-similarity negative frames (0.49) never lock.
    g_pool = BoardGraph()
    hl_obs = BoardObservation(
        det_index=0,
        box=slot,
        det_score=0.95,
        top_candidates=(
            BoardCandidate(identity="TRUE-CARD", card_id="TRUE-CARD", name="True", similarity=0.58),
            BoardCandidate(identity="RIVAL-1", card_id="RIVAL-1", name="Rival 1", similarity=0.51),
            BoardCandidate(identity="RIVAL-2", card_id="RIVAL-2", name="Rival 2", similarity=0.45),
        ),
        top1_sim=0.58,
        margin=0.07,
        raw_accepted=False,
    )
    assert g_pool.step(0.0, [hl_obs]).tracks[0].locked_card_id is None
    assert g_pool.step(0.5, [hl_obs]).tracks[0].locked_card_id is None
    s2 = g_pool.step(1.0, [hl_obs])
    assert s2.tracks[0].locked_card_id == "TRUE-CARD"

    g_neg = BoardGraph()
    neg_obs = BoardObservation(
        det_index=0,
        box=slot,
        det_score=0.95,
        top_candidates=(
            BoardCandidate(identity="NOISE-A", card_id="NOISE-A", name="Noise A", similarity=0.49),
            BoardCandidate(identity="NOISE-B", card_id="NOISE-B", name="Noise B", similarity=0.41),
        ),
        top1_sim=0.49,
        margin=0.08,
        raw_accepted=False,
    )
    for k in range(5):
        assert g_neg.step(k * 0.5, [neg_obs]).tracks[0].locked_card_id is None

    # 2. Power-weighted quality pooling: 5 glared/blurry misreads + 3 clean borderline frames lock the true card.
    g_qual = BoardGraph()
    bad_obs = BoardObservation(
        det_index=0,
        box=slot,
        det_score=0.95,
        glare_frac=0.48,
        sharpness=0.15,
        haze_contrast=0.20,
        top_candidates=(
            BoardCandidate(identity="WRONG-GLARE", card_id="WRONG-GLARE", name="Wrong", similarity=0.64),
            BoardCandidate(identity="TRUE-CARD", card_id="TRUE-CARD", name="True", similarity=0.42),
        ),
        top1_sim=0.64,
        margin=0.22,
        raw_accepted=False,
    )
    good_obs = BoardObservation(
        det_index=0,
        box=slot,
        det_score=0.95,
        glare_frac=0.0,
        sharpness=0.95,
        haze_contrast=0.70,
        top_candidates=(
            BoardCandidate(identity="TRUE-CARD", card_id="TRUE-CARD", name="True", similarity=0.59),
            BoardCandidate(identity="RIVAL-1", card_id="RIVAL-1", name="Rival", similarity=0.48),
        ),
        top1_sim=0.59,
        margin=0.11,
        raw_accepted=False,
    )
    for k in range(5):
        # High glare blocks premature single-frame fast-lock even though top1_sim=0.64 >= 0.62
        assert g_qual.step(k * 0.5, [bad_obs]).tracks[0].locked_card_id is None
    for k in range(5, 8):
        step_q = g_qual.step(k * 0.5, [good_obs])
    assert step_q.tracks[0].locked_card_id == "TRUE-CARD"

    # 3. Auto-computed box image quality from frame_rgb blocks fast-lock on a pure whiteout glare frame
    glare_rgb = np.full((160, 160, 3), 245, dtype=np.uint8)
    g_auto = BoardGraph()
    glare_auto_obs = BoardObservation(
        det_index=0,
        box=slot,
        det_score=0.95,
        top_candidates=(
            BoardCandidate(identity="GLARE-SPIKE", card_id="GLARE-SPIKE", name="Spike", similarity=0.65),
            BoardCandidate(identity="RIVAL-1", card_id="RIVAL-1", name="Rival", similarity=0.55),
        ),
        top1_sim=0.65,
        margin=0.10,
        raw_accepted=False,
    )
    s_gl = g_auto.step(0.0, [glare_auto_obs], frame_rgb=glare_rgb)
    assert s_gl.tracks[0].locked_card_id is None


def test_board_graph_ambiguity_gated_decklist_and_narrow_archetype_priors() -> None:
    slot_a = (40.0, 40.0, 80.0, 110.0)
    slot_b = (160.0, 40.0, 80.0, 110.0)
    slot_c = (280.0, 40.0, 80.0, 110.0)
    slot_d = (400.0, 40.0, 80.0, 110.0)

    # Ambiguity gate prevents an in-deck lookalike from hijacking an already cleanly-accepted off-list card
    g_gate = BoardGraph(BoardGraphConfig(decklist_identities=frozenset({"IN-DECK-RIVAL"}), decklist_boost=0.08))
    clean_offlist = BoardObservation(
        det_index=0,
        box=slot_a,
        det_score=0.95,
        top_candidates=(
            BoardCandidate(identity="OFFLIST-CLEAN", card_id="OFFLIST-CLEAN", name="Offlist", similarity=0.65),
            BoardCandidate(identity="IN-DECK-RIVAL", card_id="IN-DECK-RIVAL", name="InDeck", similarity=0.59),
        ),
        top1_sim=0.65,
        margin=0.06,
        raw_accepted=True,
    )
    assert g_gate.step(0.0, [clean_offlist]).tracks[0].locked_card_id == "OFFLIST-CLEAN"

    # Narrow-tag auto-archetype prior: broad tag (>2% of bank) is ignored; narrow tag activates after 2 clean seeds
    g_arch = BoardGraph()
    broad_tag_cards = [f"BROAD-{i}" for i in range(50)]
    g_arch.set_archetype_catalog(
        {
            "broad:color": broad_tag_cards,  # 50/1000 = 5% > 2% -> excluded automatically
            "arch:kewl": ["ARCH-1", "ARCH-2", "ARCH-3"],  # 3/1000 = 0.3% <= 2% -> allowed
        },
        bank_size=1000,
        boost=0.06,
        max_tag_frac=0.02,
        min_clean_seeds=2,
    )
    # Seed 2 clean unboosted locks from arch:kewl + 2 clean locks from broad:color
    g_arch.step(
        0.0,
        [
            _make_obs(0, slot_a, card_id="ARCH-1", name="Arch 1", sim=0.78, margin=0.18, axis=0),
            _make_obs(1, slot_b, card_id="ARCH-2", name="Arch 2", sim=0.76, margin=0.16, axis=1),
            _make_obs(2, slot_c, card_id="BROAD-0", name="Broad 0", sim=0.78, margin=0.18, axis=2),
            _make_obs(3, slot_d, card_id="BROAD-1", name="Broad 1", sim=0.78, margin=0.18, axis=3),
        ],
    )
    # Now an ambiguous arch:kewl card (0.57 vs 0.56 rival) gets boosted to 0.63 -> locks ARCH-3!
    # Meanwhile an ambiguous broad:color card (0.57 vs 0.56 rival) is NOT boosted -> stays unlocked!
    ambig_arch = BoardObservation(
        det_index=4,
        box=(40.0, 220.0, 80.0, 110.0),
        det_score=0.95,
        top_candidates=(
            BoardCandidate(identity="ARCH-3", card_id="ARCH-3", name="Arch 3", similarity=0.57),
            BoardCandidate(identity="OTHER-X", card_id="OTHER-X", name="Other", similarity=0.56),
        ),
        top1_sim=0.57,
        margin=0.01,
        raw_accepted=False,
    )
    ambig_broad = BoardObservation(
        det_index=5,
        box=(160.0, 220.0, 80.0, 110.0),
        det_score=0.95,
        top_candidates=(
            BoardCandidate(identity="BROAD-2", card_id="BROAD-2", name="Broad 2", similarity=0.57),
            BoardCandidate(identity="OTHER-Y", card_id="OTHER-Y", name="Other Y", similarity=0.56),
        ),
        top1_sim=0.57,
        margin=0.01,
        raw_accepted=False,
    )
    s_next = g_arch.step(0.5, [ambig_arch, ambig_broad])
    assert s_next.by_det_index[4].locked_card_id == "ARCH-3"
    assert s_next.by_det_index[5].locked_card_id is None


def test_python_browser_board_graph_pooling_quality_and_archetype_parity() -> None:
    bundle = Path(__file__).resolve().parents[1] / "browser" / "dist" / "cardvision.js"
    if not shutil.which("node") or not bundle.is_file():
        pytest.skip("requires node and built browser/dist/cardvision.js")

    # Build a textured RGB frame:
    # - left box: textured card with a 25% overhead specular glare band (blocks fast-lock, pools cleanly)
    # - right & bottom-right boxes: clean sharp checkerboard texture
    h, w = 220, 320
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(10, 210):
        for x in range(10, 310):
            v = 205 if ((x // 4 + y // 4) % 2 == 0) else 35
            rgb[y, x] = (v, v, v)
    # Paint a specular glare stripe over ~25% of left_box (y=10..90, x=10..90)
    rgb[30:52, 10:90] = 245
    rgba = np.concatenate([rgb, np.full((h, w, 1), 255, dtype=np.uint8)], axis=2)

    left_box = (10.0, 10.0, 80.0, 80.0)
    seed1_box = (110.0, 10.0, 80.0, 80.0)
    seed2_box = (210.0, 10.0, 80.0, 80.0)
    target_box = (110.0, 110.0, 80.0, 80.0)

    py_g = BoardGraph()
    py_g.set_archetype_catalog(
        {"arch:demo": ["SEED-1", "SEED-2", "TARGET-A"], "broad:all": [f"B{i}" for i in range(40)]},
        bank_size=500,
        boost=0.06,
    )
    frames_obs = [
        (
            0.0,
            [
                # Glared box with 0.64 spike: glare gate holds it back on frame 0
                BoardObservation(
                    det_index=0, box=left_box, det_score=0.95,
                    top_candidates=(
                        BoardCandidate(identity="POOL-CARD", card_id="POOL-CARD", name="Pool", similarity=0.64),
                        BoardCandidate(identity="RIV-1", card_id="RIV-1", name="Rival One", similarity=0.54),
                    ),
                    top1_sim=0.64, margin=0.10, raw_accepted=False,
                ),
                # Clean textured box locks immediately and seeds archetype vote #1
                _make_obs(1, seed1_box, card_id="SEED-1", name="Seed 1", sim=0.78, margin=0.18, axis=0),
            ],
        ),
        (
            0.5,
            [
                BoardObservation(
                    det_index=0, box=left_box, det_score=0.95,
                    top_candidates=(
                        BoardCandidate(identity="POOL-CARD", card_id="POOL-CARD", name="Pool", similarity=0.59),
                        BoardCandidate(identity="RIV-1", card_id="RIV-1", name="Rival One", similarity=0.50),
                    ),
                    top1_sim=0.59, margin=0.09, raw_accepted=False,
                ),
                _make_obs(1, seed1_box, card_id="SEED-1", name="Seed 1", sim=0.78, margin=0.18, axis=0),
                _make_obs(2, seed2_box, card_id="SEED-2", name="Seed 2", sim=0.77, margin=0.16, axis=1),
            ],
        ),
        (
            1.0,
            [
                # 3rd settled obs locks POOL-CARD via continuous pooling; archetype-boosted TARGET-A locks on target_box
                BoardObservation(
                    det_index=0, box=left_box, det_score=0.95,
                    top_candidates=(
                        BoardCandidate(identity="POOL-CARD", card_id="POOL-CARD", name="Pool", similarity=0.58),
                        BoardCandidate(identity="RIV-1", card_id="RIV-1", name="Rival One", similarity=0.49),
                    ),
                    top1_sim=0.58, margin=0.09, raw_accepted=False,
                ),
                _make_obs(1, seed1_box, card_id="SEED-1", name="Seed 1", sim=0.78, margin=0.18, axis=0),
                _make_obs(2, seed2_box, card_id="SEED-2", name="Seed 2", sim=0.77, margin=0.16, axis=1),
                BoardObservation(
                    det_index=3, box=target_box, det_score=0.95,
                    top_candidates=(
                        BoardCandidate(identity="TARGET-A", card_id="TARGET-A", name="Target A", similarity=0.57),
                        BoardCandidate(identity="RIV-2", card_id="RIV-2", name="Rival Two", similarity=0.56),
                    ),
                    top1_sim=0.57, margin=0.01, raw_accepted=False,
                ),
            ],
        ),
    ]
    py_steps = [py_g.step(t, obs, frame_rgb=rgb).to_json() for t, obs in frames_obs]
    # Verify expected Python behavior before checking TS parity
    assert py_steps[0]["tracks"][0]["lockedCardId"] is None  # glare blocked fast-lock on frame 0
    assert py_steps[2]["tracks"][0]["lockedCardId"] == "POOL-CARD"  # locked via 3-frame continuous pool
    assert any(t["lockedCardId"] == "TARGET-A" for t in py_steps[2]["tracks"])  # archetype prior rescued TARGET-A

    js_frames = [
        {
            "t": t,
            "obs": [
                {
                    "detIndex": o.det_index,
                    "box": list(o.box),
                    "detScore": o.det_score,
                    "cls": o.cls,
                    "topCandidates": [
                        {"identity": c.identity, "cardId": c.card_id, "name": c.name, "similarity": c.similarity}
                        for c in o.top_candidates
                    ],
                    "top1Sim": o.top1_sim,
                    "margin": o.margin,
                    "rawAccepted": o.raw_accepted,
                    "embedding": o.embedding.tolist() if o.embedding is not None else None,
                }
                for o in obs_list
            ],
        }
        for t, obs_list in frames_obs
    ]
    import base64

    rgba_b64 = base64.b64encode(rgba.tobytes()).decode("ascii")
    script = f"""
import {{ BoardGraph, trackSnapshotToJson }} from {json.dumps(bundle.as_uri())};
const rgba = new Uint8ClampedArray(Buffer.from({json.dumps(rgba_b64)}, "base64"));
const frame = {{ width: {w}, height: {h}, data: rgba }};
const frames = {json.dumps(js_frames)};
const g = new BoardGraph();
g.setArchetypeCatalog(
  {{ "arch:demo": ["SEED-1", "SEED-2", "TARGET-A"], "broad:all": Array.from({{ length: 40 }}, (_, i) => `B${{i}}`) }},
  {{ bankSize: 500, boost: 0.06 }},
);
const steps = frames.map((f) => {{
  const res = g.step(f.t, f.obs, frame);
  return {{
    frameIndex: res.frameIndex,
    tSec: Math.round(res.tSec * 10000) / 10000,
    discontinuity: res.discontinuity,
    tracks: res.tracks.map(trackSnapshotToJson),
  }};
}});
console.log(JSON.stringify(steps));
"""
    proc = subprocess.run(["node", "--input-type=module"], input=script, capture_output=True, text=True, check=True)
    ts_steps = json.loads(proc.stdout)
    assert len(ts_steps) == len(py_steps)
    for ts_step, py_step in zip(ts_steps, py_steps, strict=True):
        assert ts_step["frameIndex"] == py_step["frameIndex"]
        assert ts_step["discontinuity"] == py_step["discontinuity"]
        assert ts_step["tSec"] == pytest.approx(py_step["tSec"], abs=1e-4)
        assert len(ts_step["tracks"]) == len(py_step["tracks"])
        for ts_t, py_t in zip(ts_step["tracks"], py_step["tracks"], strict=True):
            assert set(ts_t.keys()) == set(py_t.keys())
            for key in ts_t:
                if key == "box":
                    assert ts_t[key] == pytest.approx(py_t[key], abs=1.01e-3)
                elif key in ("tSec", "lockConfidence", "qualityScore", "overlapFrac", "motionScore"):
                    assert ts_t[key] == pytest.approx(py_t[key], abs=1.01e-3)
                else:
                    assert ts_t[key] == py_t[key], f"mismatch on {key}: {ts_t[key]!r} vs {py_t[key]!r}"


def test_board_graph_prevents_upstream_allowlist_double_boost_parity() -> None:
    """Upstream recognizer allowlist boosts cannot stack past maxTotalPriorBoost (0.06)
    or bypass minRawSimForLock (0.54) in either Python or browser TypeScript."""
    assert BoardGraphConfig().max_total_prior_boost == pytest.approx(0.06)

    slot_low = (40.0, 40.0, 80.0, 110.0)
    slot_cap = (180.0, 40.0, 80.0, 110.0)
    slot_clean = (320.0, 40.0, 80.0, 110.0)

    # 1. Upstream boosted 0.52 + 0.06 = 0.58: true raw (0.52) is below min_raw_sim_for_lock (0.54)
    #    and BoardGraph decklist boost (+0.05) must NOT stack to 0.63!
    low_raw_obs = BoardObservation(
        det_index=0,
        box=slot_low,
        det_score=0.95,
        top_candidates=(
            BoardCandidate(identity="DECK-LOW", card_id="DECK-LOW", name="Deck Low", similarity=0.58, prior_boost=0.06),
            BoardCandidate(identity="OTHER-A", card_id="OTHER-A", name="Other A", similarity=0.50),
        ),
        top1_sim=0.58,
        margin=0.08,
        raw_accepted=False,
    )
    # 2. Upstream boosted 0.55 + 0.04 = 0.59: BoardGraph decklist boost (+0.05) caps at +0.02
    #    (total boost 0.06 -> 0.61 < tau_single 0.62 on frame 0; never 0.64!)
    cap_obs = BoardObservation(
        det_index=1,
        box=slot_cap,
        det_score=0.95,
        top_candidates=(
            BoardCandidate(identity="DECK-CAP", card_id="DECK-CAP", name="Deck Cap", similarity=0.59, prior_boost=0.04),
            BoardCandidate(identity="OTHER-B", card_id="OTHER-B", name="Other B", similarity=0.54),
        ),
        top1_sim=0.59,
        margin=0.05,
        raw_accepted=False,
    )
    # 3. Clean off-list card (raw 0.65) vs upstream-boosted in-deck rival (raw 0.59 + 0.06 = 0.65):
    #    ambiguity gate sees raw 0.65 vs 0.59 (margin 0.06 >= 0.05) -> strips boost and locks OFFLIST!
    clean_off_obs = BoardObservation(
        det_index=2,
        box=slot_clean,
        det_score=0.95,
        top_candidates=(
            BoardCandidate(identity="DECK-RIV", card_id="DECK-RIV", name="Deck Rival", similarity=0.65, prior_boost=0.06),
            BoardCandidate(identity="OFFLIST-OK", card_id="OFFLIST-OK", name="Offlist OK", similarity=0.65),
        ),
        top1_sim=0.65,
        margin=0.0,
        raw_accepted=False,
    )

    py_g = BoardGraph(
        BoardGraphConfig(
            decklist_identities=frozenset({"DECK-LOW", "DECK-CAP", "DECK-RIV"}),
            decklist_boost=0.05,
        )
    )
    py_steps = [py_g.step(i * 0.5, [low_raw_obs, cap_obs, clean_off_obs]).to_json() for i in range(3)]
    assert py_steps[0]["tracks"][0]["lockedCardId"] is None
    assert py_steps[2]["tracks"][0]["lockedCardId"] is None  # raw 0.52 < 0.54 never locks even after 3 frames
    assert py_steps[0]["tracks"][1]["lockedCardId"] is None  # capped at 0.61 < 0.62 on frame 0 (no double boost!)
    assert py_steps[2]["tracks"][1]["lockedCardId"] == "DECK-CAP"  # pools cleanly across 3 frames at 0.61 vs 0.54
    assert py_steps[0]["tracks"][2]["lockedCardId"] == "OFFLIST-OK"  # clean raw off-list card preserved

    bundle = Path(__file__).resolve().parents[1] / "browser" / "dist" / "cardvision.js"
    if not shutil.which("node") or not bundle.is_file():
        return
    js_obs = [
        {
            "detIndex": o.det_index,
            "box": list(o.box),
            "detScore": o.det_score,
            "cls": o.cls,
            "topCandidates": [
                {
                    "identity": c.identity,
                    "cardId": c.card_id,
                    "name": c.name,
                    "similarity": c.similarity,
                    **({"priorBoost": c.prior_boost} if c.prior_boost > 0 else {}),
                }
                for c in o.top_candidates
            ],
            "top1Sim": o.top1_sim,
            "margin": o.margin,
            "rawAccepted": o.raw_accepted,
        }
        for o in (low_raw_obs, cap_obs, clean_off_obs)
    ]
    script = f"""
import {{ BoardGraph, trackSnapshotToJson }} from {json.dumps(bundle.as_uri())};
const obs = {json.dumps(js_obs)};
const g = new BoardGraph({{
  decklistIdentities: ["DECK-LOW", "DECK-CAP", "DECK-RIV"],
  decklistBoost: 0.05,
}});
const steps = [0, 0.5, 1.0].map((t) => {{
  const res = g.step(t, obs);
  return {{
    frameIndex: res.frameIndex,
    tSec: Math.round(res.tSec * 10000) / 10000,
    discontinuity: res.discontinuity,
    tracks: res.tracks.map(trackSnapshotToJson),
  }};
}});
console.log(JSON.stringify(steps));
"""
    proc = subprocess.run(["node", "--input-type=module"], input=script, capture_output=True, text=True, check=True)
    ts_steps = json.loads(proc.stdout)
    assert ts_steps == py_steps


def test_observations_from_frame_result_reads_rec_look() -> None:
    from cardvision.infer.board_graph import observations_from_frame_result
    from cardvision.infer.pipeline import Card as DetectedCard
    from cardvision.infer.pipeline import FrameResult
    from cardvision.recognize.recognizer import Recognition

    cards = tuple(
        DetectedCard(
            index=k,
            box=(float(k * 100), 10.0, 63.0, 88.0),
            score=0.95,
            cls=0,
            recognition=Recognition(
                name=f"Card {k}",
                card_id=f"C-{k}",
                top_id=f"C-{k}",
                top_name=f"Card {k}",
                similarity=0.9,
                margin=0.2,
                look=k,
                retried=k != 0,
                tau_passed=True,
                accepted=True,
            ),
        )
        for k in range(4)
    )
    frame_res = FrameResult(
        name="look-test",
        source="test",
        t=0.0,
        frame_width=640,
        frame_height=480,
        analysis_width=640,
        analysis_height=480,
        cards=cards,
        ms=1.0,
    )
    obs = observations_from_frame_result(frame_res)
    assert [o.orientation for o in obs] == [0, 1, 2, 3]


def _make_stacked_obs(
    det_index: int,
    box: tuple[float, float, float, float],
    *,
    card_id: str,
    name: str,
    sim: float,
    margin: float,
    accepted: bool | None = None,
    used_spatial: bool = False,
    prior_boost: float = 0.0,
    glare: float | None = None,
    sharpness: float | None = None,
    haze: float | None = None,
    quality_score: float | None = None,
    motion: float | None = None,
    axis: int | None = None,
    cls: int = 0,
    with_candidates: bool = True,
) -> BoardObservation:
    raw_acc = (sim >= 0.62 and margin >= 0.05) if accepted is None else accepted
    cands = (
        (
            BoardCandidate(
                identity=card_id,
                card_id=card_id,
                name=name,
                similarity=sim,
                prior_boost=prior_boost,
            ),
            BoardCandidate(
                identity="RIVAL-Z",
                card_id="RIVAL-Z",
                name="Rival",
                similarity=(sim - prior_boost) - margin,
            ),
        )
        if with_candidates
        else ()
    )
    return BoardObservation(
        det_index=det_index,
        box=box,
        det_score=0.95,
        cls=cls,
        top_candidates=cands,
        top1_sim=sim if with_candidates else 0.0,
        margin=margin if with_candidates else 0.0,
        raw_accepted=raw_acc if with_candidates else False,
        used_spatial_escalation=used_spatial,
        glare_frac=glare,
        sharpness=sharpness,
        haze_contrast=haze,
        quality_score=quality_score,
        motion_score=motion,
        embedding=_unit_vec(axis) if axis is not None else None,
    )


def test_board_graph_stacked_top_lock_and_visible_promotion_parity() -> None:
    base_box = (100.0, 100.0, 100.0, 140.0)
    # Exact 0.65 mutual cover fraction (65 px horizontal overlap out of 100 px width).
    top_box = (135.0, 100.0, 100.0, 140.0)
    frames = [
        (
            0.0,
            [_make_stacked_obs(0, base_box, card_id="CARD-BASE", name="Base", sim=0.84, margin=0.22, accepted=True, axis=0)],
        ),
        (
            0.2,
            [
                _make_stacked_obs(0, base_box, card_id="CARD-BASE", name="Base", sim=0.84, margin=0.22, accepted=True, axis=0),
                _make_stacked_obs(1, top_box, card_id="CARD-TOP", name="Top", sim=0.78, margin=0.16, accepted=True, axis=3),
            ],
        ),
        (
            0.4,
            [
                _make_stacked_obs(0, base_box, card_id="CARD-BASE", name="Base", sim=0.84, margin=0.22, accepted=True, axis=0),
                _make_stacked_obs(1, top_box, card_id="CARD-TOP", name="Top", sim=0.78, margin=0.16, accepted=True, axis=3),
            ],
        ),
        (
            0.6,
            [
                _make_stacked_obs(0, base_box, card_id="CARD-BASE", name="Base", sim=0.84, margin=0.22, accepted=True, axis=0),
                _make_stacked_obs(1, top_box, card_id="CARD-TOP", name="Top", sim=0.78, margin=0.16, accepted=True, axis=3),
            ],
        ),
    ]

    py_g = BoardGraph()
    py_steps = [py_g.step(t, obs).to_json() for t, obs in frames]

    # Single-frame fast-lock stays blocked while overlap_frac >= 0.15.
    top_f1 = next(tr for tr in py_steps[1]["tracks"] if tr["detIndex"] == 1)
    assert top_f1["lockedCardId"] is None
    assert top_f1["overlapFrac"] == pytest.approx(0.65, abs=1e-3)
    # TrackSnapshot qualityScore remains unchanged (unadjusted for overlap discount).
    assert top_f1["qualityScore"] == pytest.approx(0.209, abs=1e-3)

    # Frame 2 (2nd consensus observation): still unlocked.
    top_f2 = next(tr for tr in py_steps[2]["tracks"] if tr["detIndex"] == 1)
    assert top_f2["lockedCardId"] is None
    assert top_f2["state"] == "OCCLUDED_BY"

    # Frame 3 (3rd consensus observation): locks CARD-TOP and promotes to VISIBLE.
    top_f3 = next(tr for tr in py_steps[3]["tracks"] if tr["detIndex"] == 1)
    assert top_f3["lockedCardId"] == "CARD-TOP"
    assert top_f3["confirmed"] is True
    assert top_f3["state"] == "VISIBLE"
    assert top_f3["occludedBy"] == []
    assert top_f3["occludedByTrackIds"] == []
    assert top_f3["occlusionReasons"] == []
    assert top_f3["qualityScore"] == pytest.approx(0.209, abs=1e-3)

    bundle = Path(__file__).resolve().parents[1] / "browser" / "dist" / "cardvision.js"
    if not shutil.which("node") or not bundle.is_file():
        pytest.skip("requires node and built browser/dist/cardvision.js")

    js_frames = [
        {
            "t": t,
            "obs": [
                {
                    "detIndex": o.det_index,
                    "box": list(o.box),
                    "detScore": o.det_score,
                    "cls": o.cls,
                    "topCandidates": [
                        {
                            "identity": c.identity,
                            "cardId": c.card_id,
                            "name": c.name,
                            "similarity": c.similarity,
                            **({"priorBoost": c.prior_boost} if c.prior_boost > 0 else {}),
                        }
                        for c in o.top_candidates
                    ],
                    "top1Sim": o.top1_sim,
                    "margin": o.margin,
                    "rawAccepted": o.raw_accepted,
                    "usedSpatialEscalation": o.used_spatial_escalation,
                    "embedding": o.embedding.tolist() if o.embedding is not None else None,
                }
                for o in obs_list
            ],
        }
        for t, obs_list in frames
    ]
    script = f"""
import {{ BoardGraph, trackSnapshotToJson }} from {json.dumps(bundle.as_uri())};
const frames = {json.dumps(js_frames)};
const g = new BoardGraph();
const steps = frames.map((f) => {{
  const res = g.step(f.t, f.obs);
  return {{
    frameIndex: res.frameIndex,
    tSec: Math.round(res.tSec * 10000) / 10000,
    discontinuity: res.discontinuity,
    tracks: res.tracks.map(trackSnapshotToJson),
  }};
}});
console.log(JSON.stringify(steps));
"""
    proc = subprocess.run(["node", "--input-type=module"], input=script, capture_output=True, text=True, check=True)
    ts_steps = json.loads(proc.stdout)
    assert len(ts_steps) == len(py_steps)
    for ts_step, py_step in zip(ts_steps, py_steps, strict=True):
        assert ts_step["frameIndex"] == py_step["frameIndex"]
        assert ts_step["discontinuity"] == py_step["discontinuity"]
        assert ts_step["tSec"] == pytest.approx(py_step["tSec"], abs=1e-4)
        assert len(ts_step["tracks"]) == len(py_step["tracks"])
        for ts_t, py_t in zip(ts_step["tracks"], py_step["tracks"], strict=True):
            assert set(ts_t.keys()) == set(py_t.keys())
            for key in ts_t:
                if key == "box":
                    assert ts_t[key] == pytest.approx(py_t[key], abs=1.01e-3)
                elif key in ("tSec", "lockConfidence", "qualityScore", "overlapFrac", "motionScore"):
                    assert ts_t[key] == pytest.approx(py_t[key], abs=1.01e-3)
                else:
                    assert ts_t[key] == py_t[key], f"mismatch on {key}: {ts_t[key]!r} vs {py_t[key]!r}"


def test_board_graph_stacked_spawn_min1_and_explicit_quality_respected() -> None:
    box_a = (100.0, 100.0, 100.0, 140.0)
    box_b = (135.0, 100.0, 100.0, 140.0)

    # With min_consensus_obs=1, clean stacked spawn locks and promotes directly to VISIBLE.
    g_min1 = BoardGraph(BoardGraphConfig(min_consensus_obs=1))
    s0 = g_min1.step(
        0.0,
        [
            _make_stacked_obs(0, box_a, card_id="STACK-A", name="Stack A", sim=0.82, margin=0.20, accepted=True, axis=0),
            _make_stacked_obs(1, box_b, card_id="STACK-B", name="Stack B", sim=0.79, margin=0.17, accepted=True, axis=2),
        ],
    )
    assert s0.by_det_index[0].locked_card_id == "STACK-A" and s0.by_det_index[0].state == "VISIBLE"
    assert s0.by_det_index[1].locked_card_id == "STACK-B" and s0.by_det_index[1].state == "VISIBLE"

    # Spatial-only (not clean raw top) stacked spawn with min_consensus_obs=1 may lock via pool
    # but stays TENTATIVE rather than promoting to VISIBLE.
    g_sp = BoardGraph(BoardGraphConfig(min_consensus_obs=1))
    s_sp = g_sp.step(
        0.0,
        [
            _make_stacked_obs(0, box_a, card_id="SP-A", name="Sp A", sim=0.60, margin=0.07, accepted=False, used_spatial=True),
            _make_stacked_obs(1, box_b, card_id="SP-B", name="Sp B", sim=0.60, margin=0.07, accepted=False, used_spatial=True),
        ],
    )
    assert s_sp.by_det_index[0].state != "VISIBLE"
    assert s_sp.by_det_index[1].state != "VISIBLE"

    # Caller-supplied explicit quality_score is preserved (not overwritten by unoverlapped discount).
    g_exp = BoardGraph(BoardGraphConfig(min_consensus_obs=3))
    for k in range(3):
        s_exp = g_exp.step(
            k * 0.2,
            [
                _make_stacked_obs(0, box_a, card_id="EXP-A", name="Exp A", sim=0.80, margin=0.18, accepted=True, quality_score=0.10),
                _make_stacked_obs(1, box_b, card_id="EXP-B", name="Exp B", sim=0.80, margin=0.18, accepted=True, quality_score=0.10),
            ],
        )
    # 3 * (0.10 ** 3) = 0.003 < min_pool_weight (0.05) -> must stay unlocked!
    assert s_exp.by_det_index[0].locked_card_id is None
    assert s_exp.by_det_index[1].locked_card_id is None


def test_board_graph_stacked_neighbor_bleed_guard_and_unstack_recovery() -> None:
    dom_box = (100.0, 100.0, 100.0, 140.0)
    bleed_box = (135.0, 100.0, 100.0, 140.0)
    free_box = (320.0, 100.0, 100.0, 140.0)

    # (a) Raw neighbor bleed and spatial-escalation neighbor bleed are both blocked while overlapped.
    # Use 7 frames at overlap_frac=0.65 (quality=0.209, 7 * 0.209**3 = 0.0639 > min_pool_weight 0.05)
    # so spatial-escalation bleed would actually lock if the bleed guard were removed.
    for used_sp, raw_acc, sim_bleed, boost in (
        (False, True, 0.72, 0.0),
        (True, False, 0.68, 0.0),
        (False, True, 0.86, 0.20),  # boosted above neighbor, raw 0.66 < 0.84 -> still bleed!
    ):
        g = BoardGraph()
        for k in range(7):
            step = g.step(
                k * 0.2,
                [
                    _make_stacked_obs(0, dom_box, card_id="CARD-DOM", name="Dom", sim=0.84, margin=0.22, accepted=True, axis=0),
                    _make_stacked_obs(
                        1,
                        bleed_box,
                        card_id="CARD-DOM",
                        name="Dom",
                        sim=sim_bleed,
                        margin=0.12,
                        accepted=raw_acc,
                        used_spatial=used_sp,
                        prior_boost=boost,
                        axis=1,
                    ),
                ],
            )
            assert step.by_det_index[1].locked_card_id is None
            if k >= 1:
                assert step.by_det_index[1].state == "OCCLUDED_BY"
        assert step.by_det_index[0].locked_card_id == "CARD-DOM"

        # Once unstacked, the previously blocked card locks its true identity cleanly.
        s_free = g.step(
            1.4,
            [
                _make_stacked_obs(0, dom_box, card_id="CARD-DOM", name="Dom", sim=0.84, margin=0.22, accepted=True, axis=0),
                _make_stacked_obs(1, free_box, card_id="CARD-TRUE", name="True", sim=0.81, margin=0.19, accepted=True, axis=4),
            ],
        )
        assert s_free.by_det_index[1].locked_card_id == "CARD-TRUE"

    # (b) Locked-track bleed guard blocks even when the covering neighbor lacks top_candidates on this frame.
    g_lock = BoardGraph()
    g_lock.step(
        0.0,
        [_make_stacked_obs(0, dom_box, card_id="CARD-DOM", name="Dom", sim=0.84, margin=0.22, accepted=True, axis=0)],
    )
    for k in range(1, 5):
        step_b = g_lock.step(
            k * 0.2,
            [
                _make_stacked_obs(0, dom_box, card_id="CARD-DOM", name="Dom", sim=0.0, margin=0.0, with_candidates=False),
                _make_stacked_obs(
                    1,
                    bleed_box,
                    card_id="CARD-DOM",
                    name="Dom",
                    sim=0.70,
                    margin=0.15,
                    accepted=True,
                    axis=1,
                ),
            ],
        )
    assert step_b.by_det_index[0].locked_card_id == "CARD-DOM"
    assert step_b.by_det_index[1].locked_card_id is None
    assert step_b.by_det_index[1].state == "OCCLUDED_BY"


def test_board_graph_stacked_transient_misread_unaccepted_and_bad_quality_never_lock() -> None:
    box_a = (100.0, 100.0, 100.0, 140.0)
    box_b = (135.0, 100.0, 100.0, 140.0)

    # 1. Transient 1-frame overlap misread followed by weak noise never locks WRONG-CARD.
    g_tr = BoardGraph()
    g_tr.step(
        0.0,
        [
            _make_stacked_obs(0, box_a, card_id="ANCHOR", name="Anchor", sim=0.82, margin=0.20, accepted=True, axis=0),
            _make_stacked_obs(1, box_b, card_id="WRONG-CARD", name="Wrong", sim=0.78, margin=0.15, accepted=True, axis=2),
        ],
    )
    for k in range(1, 5):
        s_tr = g_tr.step(
            k * 0.2,
            [
                _make_stacked_obs(0, box_a, card_id="ANCHOR", name="Anchor", sim=0.82, margin=0.20, accepted=True, axis=0),
                _make_stacked_obs(1, box_b, card_id="NOISE", name="Noise", sim=0.48, margin=0.02, accepted=False, axis=2),
            ],
        )
    assert s_tr.by_det_index[1].locked_card_id is None

    # 2. Unaccepted 0.58-0.61 buried card overlapping a neighbor never locks.
    g_un = BoardGraph()
    for k in range(6):
        s_un = g_un.step(
            k * 0.2,
            [
                _make_stacked_obs(0, box_a, card_id="ANCHOR", name="Anchor", sim=0.82, margin=0.20, accepted=True, axis=0),
                _make_stacked_obs(1, box_b, card_id="BURIED", name="Buried", sim=0.60, margin=0.08, accepted=False, axis=3),
            ],
        )
    assert s_un.by_det_index[1].locked_card_id is None
    assert s_un.by_det_index[1].state == "OCCLUDED_BY"

    # 3. Clean raw_accepted scores with poor glare, sharpness, or haze never lock or promote.
    for kw in ({"glare": 0.20}, {"sharpness": 0.25}, {"haze": 0.15}):
        g_bad = BoardGraph()
        for k in range(5):
            s_bad = g_bad.step(
                k * 0.2,
                [
                    _make_stacked_obs(0, box_a, card_id="ANCHOR", name="Anchor", sim=0.82, margin=0.20, accepted=True, axis=0),
                    _make_stacked_obs(1, box_b, card_id="BLURRY", name="Blurry", sim=0.80, margin=0.18, accepted=True, **kw),
                ],
            )
        assert s_bad.by_det_index[1].locked_card_id is None
        assert s_bad.by_det_index[1].state != "VISIBLE"


def test_board_graph_stacked_hand_cover_motion_and_challenger_regressions() -> None:
    box_a = (100.0, 100.0, 100.0, 140.0)
    box_b = (135.0, 100.0, 100.0, 140.0)
    hand_over_b = (150.0, 120.0, 100.0, 100.0)  # covers > 50% of box_b

    # Hand occlusion always precedes heavy overlap (blocks belief update and VISIBLE promotion).
    g_hand = BoardGraph()
    for k in range(5):
        s_h = g_hand.step(
            k * 0.2,
            [
                _make_stacked_obs(0, box_a, card_id="ANCHOR", name="Anchor", sim=0.82, margin=0.20, accepted=True, axis=0),
                _make_stacked_obs(1, box_b, card_id="HAND-TOP", name="Hand Top", sim=0.82, margin=0.20, accepted=True, axis=2),
                BoardObservation(det_index=2, box=hand_over_b, det_score=0.92, cls=DETECTOR_HAND_CLASS),
            ],
        )
    assert s_h.by_det_index[1].locked_card_id is None
    assert s_h.by_det_index[1].state == "OCCLUDED_BY"
    assert s_h.by_det_index[1].occluded_by == ("HAND",)

    # Motion always precedes heavy overlap (never promotes to VISIBLE).
    g_mot = BoardGraph()
    g_mot.step(
        0.0,
        [
            _make_stacked_obs(0, box_a, card_id="ANCHOR", name="Anchor", sim=0.82, margin=0.20, accepted=True, axis=0),
            _make_stacked_obs(1, box_b, card_id="MOV-TOP", name="Mov Top", sim=0.80, margin=0.18, accepted=True, motion=0.0, axis=3),
        ],
    )
    for k in range(1, 5):
        s_m = g_mot.step(
            k * 0.2,
            [
                _make_stacked_obs(0, box_a, card_id="ANCHOR", name="Anchor", sim=0.82, margin=0.20, accepted=True, axis=0),
                _make_stacked_obs(1, box_b, card_id="MOV-TOP", name="Mov Top", sim=0.80, margin=0.18, accepted=True, motion=20.0, axis=3),
            ],
        )
    assert s_m.by_det_index[1].state == "MOVING"
    assert s_m.by_det_index[1].locked_card_id is None

    # Challenger lock-breaking remains strictly overlap_frac < 0.18 even on clean stacked cards.
    g_chal = BoardGraph()
    g_chal.step(
        0.0,
        [_make_stacked_obs(0, box_a, card_id="LOCKED-ORIG", name="Orig", sim=0.85, margin=0.22, accepted=True, axis=0)],
    )
    for k in range(1, 6):
        s_c = g_chal.step(
            k * 0.2,
            [
                _make_stacked_obs(0, box_a, card_id="CHALLENGER", name="Chall", sim=0.88, margin=0.30, accepted=True, axis=0),
                _make_stacked_obs(1, box_b, card_id="SIDE", name="Side", sim=0.82, margin=0.20, accepted=True, axis=5),
            ],
        )
    assert s_c.by_det_index[0].locked_card_id == "LOCKED-ORIG"
    assert s_c.by_det_index[0].state == "OCCLUDED_BY"


def test_board_graph_stacked_spawn_order_independence() -> None:
    box_a = (100.0, 100.0, 100.0, 140.0)
    box_b = (135.0, 100.0, 100.0, 140.0)
    obs_a = _make_stacked_obs(
        0,
        box_a,
        card_id="CARD-SAME",
        name="Same",
        sim=0.58,
        margin=0.07,
        accepted=False,
        used_spatial=True,
        quality_score=0.50,
    )
    obs_b = _make_stacked_obs(
        1,
        box_b,
        card_id="CARD-SAME",
        name="Same",
        sim=0.58,
        margin=0.07,
        accepted=False,
        used_spatial=True,
        quality_score=0.50,
    )

    cfg = BoardGraphConfig(
        min_consensus_obs=1,
        decklist_identities=frozenset({"CARD-SAME"}),
        decklist_boost=0.06,
    )
    fwd = BoardGraph(cfg).step(0.0, [obs_a, obs_b])
    rev = BoardGraph(cfg).step(0.0, [obs_b, obs_a])

    for det_idx in (0, 1):
        assert fwd.by_det_index[det_idx].locked_card_id == "CARD-SAME"
        assert rev.by_det_index[det_idx].locked_card_id == "CARD-SAME"
        assert fwd.by_det_index[det_idx].lock_confidence == pytest.approx(0.64, abs=1e-6)
        assert rev.by_det_index[det_idx].lock_confidence == pytest.approx(0.64, abs=1e-6)


def test_board_graph_high_motion_z_stack_separation_and_rapid_lock_parity() -> None:
    """High inter-frame pixel diff when Card B lands on Card A must not disable Z-Stack separation."""
    slot_a = (100.0, 100.0, 100.0, 140.0)
    slot_b = (102.0, 96.0, 100.0, 140.0)
    slot_c = (106.0, 92.0, 100.0, 140.0)
    # 22% corner hand cover on slot_c (within [0.15, 0.40) light-hand window)
    light_hand = (106.0, 92.0, 50.0, 62.0)

    def _obs(
        idx: int,
        box: tuple[float, float, float, float],
        *,
        card_id: str,
        name: str,
        sim: float,
        margin: float,
        axis: int,
        motion: float = 0.0,
        glare: float = 0.01,
        sharp: float = 0.95,
        haze: float = 0.45,
        accepted: bool = True,
    ) -> BoardObservation:
        emb = np.zeros(8, dtype=np.float32)
        emb[axis % 8] = 1.0
        return BoardObservation(
            det_index=idx,
            box=box,
            det_score=0.92,
            cls=0,
            top_candidates=(
                BoardCandidate(identity=name, card_id=card_id, name=name, similarity=sim),
                BoardCandidate(identity="OTHER", card_id="OTHER", name="Other", similarity=max(0.0, sim - margin)),
            ),
            top1_sim=sim,
            margin=margin,
            raw_accepted=accepted,
            embedding=emb,
            glare_frac=glare,
            sharpness=sharp,
            haze_contrast=haze,
            motion_score=motion,
        )

    frames: list[tuple[float, list[BoardObservation]]] = [
        # Frame 0: Card A settles and locks at slot_a.
        (0.0, [_obs(0, slot_a, card_id="CARD-A", name="Alpha", sim=0.72, margin=0.22, axis=0, motion=0.0)]),
        # Frame 1: Card B lands directly on Card A with high luma motion (45.0 -> quality_score=0.0).
        # Z-Stack gate must separate T1 (OCCLUDED_BY T2, box untouched) and lock T2 in MOVING state.
        (0.5, [_obs(0, slot_b, card_id="CARD-B", name="Beta", sim=0.66, margin=0.14, axis=1, motion=45.0)]),
        # Frame 2: Card C lands on top of Card B while a corner hand covers ~22% of slot_c.
        # Light-hand Z-Stack gate must block T1/T2 from absorbing Card C; T2 stays OCCLUDED_BY.
        (
            1.0,
            [
                _obs(0, slot_c, card_id="CARD-C", name="Gamma", sim=0.78, margin=0.24, axis=2, motion=48.0),
                BoardObservation(det_index=1, box=light_hand, det_score=0.92, cls=DETECTOR_HAND_CLASS),
            ],
        ),
        # Frame 3: Hand clears and Card C stops moving (first clean stationary frame, streak=1 < 2).
        # Unlocked T3 locks promptly while staying non-VISIBLE until settle_frames_needed completes.
        (1.5, [_obs(0, slot_c, card_id="CARD-C", name="Gamma", sim=0.78, margin=0.24, axis=2, motion=4.0)]),
        # Frame 4: Second clean stationary frame -> T3 settles to VISIBLE.
        (2.0, [_obs(0, slot_c, card_id="CARD-C", name="Gamma", sim=0.79, margin=0.25, axis=2, motion=3.0)]),
    ]

    cfg = BoardGraphConfig(tau_single=0.56, delta_single=0.05, tau_consensus=0.50, delta_consensus=0.05)
    g = BoardGraph(cfg)
    py_steps = []
    for t, obs_list in frames:
        res = g.step(t, obs_list)
        py_steps.append(
            {
                "frameIndex": res.frame_index,
                "tSec": round(res.t_sec, 4),
                "discontinuity": res.discontinuity,
                "tracks": [tr.to_json() for tr in res.tracks],
            }
        )

    # Frame 1: T1 stays buried at slot_a; T2 spawns locked to CARD-B in MOVING state (pose still frozen).
    f1 = {t["trackId"]: t for t in py_steps[1]["tracks"]}
    assert f1["T1"]["state"] == "OCCLUDED_BY"
    assert f1["T1"]["occludedBy"] == ["T2"]
    assert f1["T1"]["box"] == pytest.approx(list(slot_a), abs=1e-3)
    assert f1["T2"]["lockedCardId"] == "CARD-B"
    assert f1["T2"]["state"] == "MOVING"

    # Frame 2: T3 spawns for CARD-C under 22% corner hand cover; T1 and T2 stay buried without stealing.
    f2 = {t["trackId"]: t for t in py_steps[2]["tracks"]}
    assert f2["T1"]["state"] == "OCCLUDED_BY"
    assert f2["T2"]["state"] == "OCCLUDED_BY"
    assert f2["T3"]["state"] == "OCCLUDED_BY"
    assert f2["T3"]["lockedCardId"] is None  # hand cover never single-frame fast-locks

    # Frame 3: First clean stationary frame locks T3 while holding state non-VISIBLE until streak=2.
    f3 = {t["trackId"]: t for t in py_steps[3]["tracks"]}
    assert f3["T3"]["lockedCardId"] == "CARD-C"
    assert f3["T3"]["state"] == "OCCLUDED_BY"

    # Frame 4: Second clean stationary frame promotes T3 to VISIBLE.
    f4 = {t["trackId"]: t for t in py_steps[4]["tracks"]}
    assert f4["T3"]["lockedCardId"] == "CARD-C"
    assert f4["T3"]["state"] == "VISIBLE"

    # Verify exact Python <-> TypeScript parity when browser bundle is built.
    bundle = Path(__file__).resolve().parents[1] / "browser" / "dist" / "cardvision.js"
    if not bundle.exists() or shutil.which("node") is None:
        return
    js_frames = [
        {
            "t": t,
            "obs": [
                {
                    "detIndex": o.det_index,
                    "box": list(o.box),
                    "detScore": o.det_score,
                    "cls": o.cls,
                    "topCandidates": [
                        {"identity": c.identity, "cardId": c.card_id, "name": c.name, "similarity": c.similarity}
                        for c in o.top_candidates
                    ],
                    "top1Sim": o.top1_sim,
                    "margin": o.margin,
                    "rawAccepted": o.raw_accepted,
                    "glareFrac": o.glare_frac,
                    "sharpness": o.sharpness,
                    "hazeContrast": o.haze_contrast,
                    "motionScore": o.motion_score,
                    "embedding": o.embedding.tolist() if o.embedding is not None else None,
                }
                for o in obs_list
            ],
        }
        for t, obs_list in frames
    ]
    script = f"""
import {{ BoardGraph, trackSnapshotToJson }} from {json.dumps(bundle.as_uri())};
const frames = {json.dumps(js_frames)};
const g = new BoardGraph({{ tauSingle: 0.56, deltaSingle: 0.05, tauConsensus: 0.5, deltaConsensus: 0.05 }});
const steps = frames.map((f) => {{
  const res = g.step(f.t, f.obs);
  return {{
    frameIndex: res.frameIndex,
    tSec: Math.round(res.tSec * 10000) / 10000,
    discontinuity: res.discontinuity,
    tracks: res.tracks.map(trackSnapshotToJson),
  }};
}});
console.log(JSON.stringify(steps));
"""
    proc = subprocess.run(["node", "--input-type=module"], input=script, capture_output=True, text=True, check=True)
    ts_steps = json.loads(proc.stdout)
    assert len(ts_steps) == len(py_steps)
    for ts_step, py_step in zip(ts_steps, py_steps, strict=True):
        assert len(ts_step["tracks"]) == len(py_step["tracks"])
        for ts_t, py_t in zip(ts_step["tracks"], py_step["tracks"], strict=True):
            for key in ts_t:
                if key in ("box", "tSec", "lockConfidence", "qualityScore", "overlapFrac", "motionScore"):
                    assert ts_t[key] == pytest.approx(py_t[key], abs=1.01e-3)
                else:
                    assert ts_t[key] == py_t[key], f"mismatch on {key}: {ts_t[key]!r} vs {py_t[key]!r}"


def test_board_graph_light_corner_hand_consensus_and_negative_guards() -> None:
    """Light corner hand cover (<40%) locks via consensus on slam-dunk reads, never on noisy/heavy cover."""
    slot = (100.0, 100.0, 100.0, 140.0)
    light_hand = (100.0, 100.0, 50.0, 70.0)  # covers 25% of slot
    heavy_hand = (100.0, 100.0, 80.0, 90.0)  # covers 51.4% of slot (>= 40%)

    def _obs(sim: float, margin: float, *, motion: float = 45.0, glare: float = 0.12) -> BoardObservation:
        emb = np.zeros(8, dtype=np.float32)
        emb[4] = 1.0
        return BoardObservation(
            det_index=0,
            box=slot,
            det_score=0.91,
            cls=0,
            top_candidates=(
                BoardCandidate(identity="Clairvoyance", card_id="OGN-097", name="Clairvoyance", similarity=sim),
                BoardCandidate(identity="Other", card_id="OGN-001", name="Other", similarity=max(0.0, sim - margin)),
            ),
            top1_sim=sim,
            margin=margin,
            raw_accepted=True,
            embedding=emb,
            glare_frac=glare,
            sharpness=0.95,
            haze_contrast=0.65,
            motion_score=motion,
        )

    cfg = BoardGraphConfig(tau_single=0.56, delta_single=0.05, tau_consensus=0.50, delta_consensus=0.05, min_consensus_obs=3)

    # 1. Three consecutive slam-dunk reads under 25% corner hand cover lock on frame 3 (never frame 1 or 2).
    g_ok = BoardGraph(cfg)
    s0 = g_ok.step(0.0, [_obs(0.80, 0.27), BoardObservation(det_index=1, box=light_hand, det_score=0.92, cls=DETECTOR_HAND_CLASS)])
    s1 = g_ok.step(0.5, [_obs(0.86, 0.34), BoardObservation(det_index=1, box=light_hand, det_score=0.92, cls=DETECTOR_HAND_CLASS)])
    s2 = g_ok.step(1.0, [_obs(0.82, 0.32), BoardObservation(det_index=1, box=light_hand, det_score=0.92, cls=DETECTOR_HAND_CLASS)])
    assert s0.tracks[0].locked_card_id is None
    assert s1.tracks[0].locked_card_id is None
    assert s2.tracks[0].locked_card_id == "OGN-097"
    assert s2.tracks[0].state == "MOVING"  # pose/seat stay frozen until hand releases and card settles

    # 2. Moderate confidence below tau_single + 0.14 (0.66 < 0.70) must NOT lock under hand cover.
    g_mod = BoardGraph(cfg)
    for k in range(5):
        sm = g_mod.step(k * 0.5, [_obs(0.66, 0.20), BoardObservation(det_index=1, box=light_hand, det_score=0.92, cls=DETECTOR_HAND_CLASS)])
    assert sm.tracks[0].locked_card_id is None

    # 3. Heavy hand cover (>= 40%) must NEVER lock without spatial escalation even at 0.88 similarity.
    g_heavy = BoardGraph(cfg)
    for k in range(5):
        sh = g_heavy.step(k * 0.5, [_obs(0.88, 0.35), BoardObservation(det_index=1, box=heavy_hand, det_score=0.92, cls=DETECTOR_HAND_CLASS)])
    assert sh.tracks[0].locked_card_id is None

    # 4. Z-Stack negative guards:
    #    (a) heavy hand cover (>= 40%) blocks Z-Stack separation so locked track stays intact;
    #    (b) light hand cover with glare > 0.12 blocks Z-Stack separation;
    #    (c) high-glare landing card blocks single-frame fast-lock even when unobstructed.
    g_guard = BoardGraph(cfg)
    g_guard.step(0.0, [_obs(0.84, 0.30, motion=0.0, glare=0.01)])
    other_emb = np.zeros(8, dtype=np.float32)
    other_emb[7] = 1.0
    other_obs = BoardObservation(
        det_index=0,
        box=slot,
        det_score=0.92,
        cls=0,
        top_candidates=(
            BoardCandidate(identity="Different", card_id="DIFF-1", name="Different", similarity=0.86),
            BoardCandidate(identity="Other", card_id="OGN-001", name="Other", similarity=0.50),
        ),
        top1_sim=0.86,
        margin=0.36,
        raw_accepted=True,
        embedding=other_emb,
        glare_frac=0.01,
        sharpness=0.95,
        haze_contrast=0.55,
        motion_score=45.0,
    )
    s_heavy_split = g_guard.step(0.5, [other_obs, BoardObservation(det_index=1, box=heavy_hand, det_score=0.92, cls=DETECTOR_HAND_CLASS)])
    assert len(s_heavy_split.tracks) == 1
    assert s_heavy_split.tracks[0].locked_card_id == "OGN-097"

    g_glare_lh = BoardGraph(cfg)
    g_glare_lh.step(0.0, [_obs(0.84, 0.30, motion=0.0, glare=0.01)])
    glare_other = BoardObservation(
        det_index=0,
        box=slot,
        det_score=0.92,
        cls=0,
        top_candidates=other_obs.top_candidates,
        top1_sim=0.86,
        margin=0.36,
        raw_accepted=True,
        embedding=other_emb,
        glare_frac=0.18,
        sharpness=0.95,
        haze_contrast=0.55,
        motion_score=45.0,
    )
    s_glare_lh = g_glare_lh.step(0.5, [glare_other, BoardObservation(det_index=1, box=light_hand, det_score=0.92, cls=DETECTOR_HAND_CLASS)])
    assert len(s_glare_lh.tracks) == 1
    assert s_glare_lh.tracks[0].locked_card_id == "OGN-097"

    g_glare_land = BoardGraph(cfg)
    g_glare_land.step(0.0, [_obs(0.84, 0.30, motion=0.0, glare=0.01)])
    s_glare_land = g_glare_land.step(0.5, [glare_other])
    t2_glare = next(t for t in s_glare_land.tracks if t.track_id == "T2")
    assert t2_glare.locked_card_id is None

    # 5. Clean 15% corner hand cover (glare=0, det=1.0 -> 0.65 * static_qual > 0.50) must STILL cap
    #    pooled quality at 0.49 so single-frame fast-lock never fires under hand cover.
    tiny_corner_hand = (100.0, 100.0, 30.0, 70.0)  # covers exactly 15% of slot
    g_cap = BoardGraph(cfg)
    clean_corner_obs = BoardObservation(
        det_index=0,
        box=slot,
        det_score=1.0,
        cls=0,
        top_candidates=(
            BoardCandidate(identity="Clairvoyance", card_id="OGN-097", name="Clairvoyance", similarity=0.88),
            BoardCandidate(identity="Other", card_id="OGN-001", name="Other", similarity=0.50),
        ),
        top1_sim=0.88,
        margin=0.38,
        raw_accepted=True,
        embedding=np.array([0, 0, 0, 0, 1, 0, 0, 0], dtype=np.float32),
        glare_frac=0.0,
        sharpness=1.0,
        haze_contrast=0.65,
        motion_score=45.0,
    )
    c0 = g_cap.step(0.0, [clean_corner_obs, BoardObservation(det_index=1, box=tiny_corner_hand, det_score=0.92, cls=DETECTOR_HAND_CLASS)])
    c1 = g_cap.step(0.5, [clean_corner_obs, BoardObservation(det_index=1, box=tiny_corner_hand, det_score=0.92, cls=DETECTOR_HAND_CLASS)])
    c2 = g_cap.step(1.0, [clean_corner_obs, BoardObservation(det_index=1, box=tiny_corner_hand, det_score=0.92, cls=DETECTOR_HAND_CLASS)])
    assert c0.tracks[0].locked_card_id is None
    assert c1.tracks[0].locked_card_id is None
    assert c2.tracks[0].locked_card_id == "OGN-097"

    # 6. Light corner hand cover with >= 15% card overlap must NOT accumulate light-hand belief.
    overlap_neighbor = (180.0, 100.0, 100.0, 140.0)  # covers 20% of slot
    g_ov = BoardGraph(cfg)
    for k in range(5):
        s_ov = g_ov.step(
            k * 0.5,
            [
                clean_corner_obs,
                BoardObservation(det_index=1, box=overlap_neighbor, det_score=0.92, cls=0, motion_score=0.0),
                BoardObservation(det_index=2, box=tiny_corner_hand, det_score=0.92, cls=DETECTOR_HAND_CLASS),
            ],
        )
    assert s_ov.by_det_index[0].locked_card_id is None

    # 7. Adjacent 0%-overlap high-motion card next to a locked track must NOT bypass motion gating
    #    via z_stack_blocked_oids (both beside a VISIBLE track and an OCCLUDED_BY track).
    g_adj = BoardGraph(cfg)
    g_adj.step(0.0, [_obs(0.84, 0.30, motion=0.0, glare=0.01)])
    adj_slot = (205.0, 100.0, 100.0, 140.0)  # 0% overlap with slot, dist_norm = 1.05 <= 1.15
    adj_obs = BoardObservation(
        det_index=1,
        box=adj_slot,
        det_score=0.92,
        cls=0,
        top_candidates=other_obs.top_candidates,
        top1_sim=0.86,
        margin=0.36,
        raw_accepted=True,
        embedding=other_emb,
        glare_frac=0.01,
        sharpness=0.95,
        haze_contrast=0.55,
        motion_score=45.0,
    )
    s_adj = g_adj.step(0.5, [_obs(0.84, 0.30, motion=0.0, glare=0.01), adj_obs])
    assert s_adj.by_det_index[1].state == "TENTATIVE"
    assert s_adj.by_det_index[1].locked_card_id is None

    g_adj_occ = BoardGraph(cfg)
    g_adj_occ.step(0.0, [_obs(0.84, 0.30, motion=0.0, glare=0.01)])
    g_adj_occ.step(0.2, [BoardObservation(det_index=0, box=heavy_hand, det_score=0.92, cls=DETECTOR_HAND_CLASS)])
    far_adj_obs = BoardObservation(
        det_index=1,
        box=(250.0, 100.0, 100.0, 140.0),  # 0% overlap, dist_norm = 1.50 <= 1.60
        det_score=0.92,
        cls=0,
        top_candidates=other_obs.top_candidates,
        top1_sim=0.86,
        margin=0.36,
        raw_accepted=True,
        embedding=other_emb,
        glare_frac=0.01,
        sharpness=0.95,
        haze_contrast=0.55,
        motion_score=45.0,
    )
    s_adj_occ = g_adj_occ.step(0.5, [BoardObservation(det_index=0, box=heavy_hand, det_score=0.92, cls=DETECTOR_HAND_CLASS), far_adj_obs])
    assert s_adj_occ.by_det_index[1].state == "TENTATIVE"
    assert s_adj_occ.by_det_index[1].locked_card_id is None
