// SPDX-License-Identifier: Apache-2.0
// Tests for Layer-2 persistent tabletop BoardGraph (`browser/src/board-graph.ts`).

import { describe, expect, it } from "vitest";

import { buildFrameInspection } from "../demo/inspector-core.js";
import {
  BoardGraph,
  DETECTOR_HAND_CLASS,
  boardTrackHintsFromStep,
  observationsFromAnalysis,
  solveAssignment,
  solveGatedAssignment,
  trackSnapshotToJson,
  type BoardObservation,
} from "../src/board-graph.js";
import type { FrameAnalysis } from "../src/pipeline.js";
import { toFrameEvidence } from "../src/frame-evidence.js";
import { solidFrame } from "./support.js";

function unitVec(axis: number, dim = 8): Float32Array {
  const v = new Float32Array(dim);
  v[axis % dim] = 1;
  return v;
}

function makeObs(
  detIndex: number,
  box: readonly [number, number, number, number],
  opts: {
    cardId: string;
    name: string;
    sim: number;
    margin: number;
    accepted?: boolean;
    axis?: number;
    motion?: number;
    cls?: number;
  },
): BoardObservation {
  return {
    detIndex,
    box,
    detScore: 0.95,
    cls: opts.cls ?? 0,
    topCandidates: [
      { identity: opts.cardId, cardId: opts.cardId, name: opts.name, similarity: opts.sim },
      { identity: "RIVAL-X", cardId: "RIVAL-X", name: "Rival", similarity: opts.sim - opts.margin },
    ],
    top1Sim: opts.sim,
    margin: opts.margin,
    rawAccepted: opts.accepted ?? (opts.sim >= 0.56 && opts.margin >= 0.055),
    embedding: opts.axis !== undefined ? unitVec(opts.axis) : undefined,
    motionScore: opts.motion,
  };
}

describe("BoardGraph (Layer-2 persistent tabletop memory)", () => {
  it("solves rectangular minimum-cost assignments identically for rows <= cols and rows > cols", () => {
    expect(
      solveAssignment([
        [4, 1, 3],
        [2, 0, 5],
      ]),
    ).toEqual([
      [0, 1],
      [1, 0],
    ]);
    expect(
      solveAssignment([
        [10, 2],
        [1, 10],
        [9, 9],
      ]),
    ).toEqual([
      [0, 1],
      [1, 0],
    ]);
    // G4 regression: dummy unmatched columns prevent infeasible/high-cost rows from stealing or dropping feasible matches
    expect(
      solveGatedAssignment(
        [
          [0.0, 0.8],
          [0.8, 1.2],
        ],
        1.15,
      ),
    ).toEqual([[0, 0]]);
    expect(
      solveGatedAssignment(
        [
          [0.0, 1.379],
          [1.379, 1e6],
        ],
        1.15,
      ),
    ).toEqual([[0, 0]]);
  });

  it("handles lock -> MOVING fidget debounce -> Z-stack burial -> Z-unstack recovery without overwriting", () => {
    const graph = new BoardGraph({ recordHistory: true });
    const slot: readonly [number, number, number, number] = [100, 100, 100, 140];

    // Frame 0: Card A settles and locks cleanly on slot -> T1 VISIBLE.
    const s0 = graph.step(0.0, [makeObs(0, slot, { cardId: "CARD-A", name: "Alpha", sim: 0.82, margin: 0.2, axis: 0 })]);
    expect(s0.tracks).toHaveLength(1);
    expect(s0.tracks[0]!.trackId).toBe("T1");
    expect(s0.tracks[0]!.state).toBe("VISIBLE");
    expect(s0.tracks[0]!.lockedCardId).toBe("CARD-A");

    // Frame 1: Card A is tapped/rotated (aspect flip) with noisy rival recognition -> MOVING, identity FROZEN!
    const tapped: readonly [number, number, number, number] = [80, 120, 140, 100];
    const s1 = graph.step(0.2, [makeObs(0, tapped, { cardId: "NOISY-Z", name: "Noise", sim: 0.48, margin: 0.02, accepted: false, axis: 0 })]);
    expect(s1.tracks[0]!.trackId).toBe("T1");
    expect(s1.tracks[0]!.state).toBe("MOVING");
    expect(s1.tracks[0]!.movingDebounced).toBe(true);
    expect(s1.tracks[0]!.lockedCardId).toBe("CARD-A");

    // Frame 2..4: Card A returns upright (landscape -> portrait flips aspect on frame 2, then 2 settled frames -> VISIBLE).
    graph.step(0.4, [makeObs(0, slot, { cardId: "CARD-A", name: "Alpha", sim: 0.8, margin: 0.18, axis: 0 })]);
    graph.step(0.6, [makeObs(0, slot, { cardId: "CARD-A", name: "Alpha", sim: 0.81, margin: 0.19, axis: 0 })]);
    const s4 = graph.step(0.8, [makeObs(0, slot, { cardId: "CARD-A", name: "Alpha", sim: 0.81, margin: 0.19, axis: 0 })]);
    expect(s4.tracks[0]!.state).toBe("VISIBLE");
    expect(s4.tracks[0]!.lockedCardId).toBe("CARD-A");

    // Frame 5: Z-Stack! Cleanly accepted DIFFERENT Card B lands directly on top of Card A's slot.
    // Z-Stack Appearance Gate keeps T1 alive as OCCLUDED_BY(["T2"]) and spawns T2 (CARD-B) on top!
    const s5 = graph.step(1.0, [makeObs(0, slot, { cardId: "CARD-B", name: "Beta", sim: 0.84, margin: 0.22, accepted: true, axis: 3 })]);
    const t1Buried = s5.tracks.find((t) => t.trackId === "T1")!;
    const t2Top = s5.tracks.find((t) => t.trackId === "T2")!;
    expect(t1Buried.state).toBe("OCCLUDED_BY");
    expect(t1Buried.occludedBy).toEqual(["T2"]);
    expect(t1Buried.lockedCardId).toBe("CARD-A");
    expect(t2Top.state).toBe("VISIBLE");
    expect(t2Top.lockedCardId).toBe("CARD-B");

    // Frame 6: Z-Unstack! Card B is lifted away, revealing Card A underneath.
    // Z-Unstack identity re-association restores T1 -> VISIBLE (CARD-A) and breaks stale T2 occlusion cycle!
    const s6 = graph.step(1.2, [makeObs(0, slot, { cardId: "CARD-A", name: "Alpha", sim: 0.78, margin: 0.16, axis: 0 })]);
    const t1Restored = s6.tracks.find((t) => t.trackId === "T1")!;
    expect(t1Restored.state).toBe("VISIBLE");
    expect(t1Restored.occludedBy).toEqual([]);
    expect(t1Restored.lockedCardId).toBe("CARD-A");
    expect(s6.byDetIndex.get(0)?.trackId).toBe("T1");

    // After emptyRemoveSec (1.4s), lifted Card B (T2) clears cleanly while T1 remains VISIBLE.
    const s7 = graph.step(2.8, [makeObs(0, slot, { cardId: "CARD-A", name: "Alpha", sim: 0.8, margin: 0.18, axis: 0 })]);
    expect(s7.tracks.map((t) => t.trackId)).toEqual(["T1"]);
  });

  it("resets cleanly on seek discontinuity, bounds live memory, and supports opt-in bidirectional VOD fill", () => {
    // Live mode (default recordHistory=false): refuses consolidateBidirectional() and bounds removed tracks.
    const live = new BoardGraph({ maxRemovedTracks: 2, emptyRemoveSec: 0.5 });
    expect(() => live.consolidateBidirectional()).toThrow(/recordHistory: true/);

    // Seek discontinuity resets active tracks cleanly.
    const f0 = live.step(1.0, [makeObs(0, [20, 20, 80, 110], { cardId: "C1", name: "One", sim: 0.8, margin: 0.15, axis: 1 })]);
    expect(f0.discontinuity).toBe(false);
    expect(f0.tracks).toHaveLength(1);
    const seek = live.step(20.0, [makeObs(0, [200, 20, 80, 110], { cardId: "C2", name: "Two", sim: 0.8, margin: 0.15, axis: 2 })]);
    expect(seek.discontinuity).toBe(true);
    expect(seek.tracks.map((t) => t.lockedCardId)).toEqual(["C2"]);

    // Bidirectional VOD mode: propagates later lock backward + reconstructs pre-emergence buried stack!
    const vod = new BoardGraph({ recordHistory: true });
    const boxTop: readonly [number, number, number, number] = [100, 100, 100, 140];
    // Frames 0..1: Card TOP covers boxTop while Card UNDER is completely buried (unseen yet).
    vod.step(0.0, [makeObs(0, boxTop, { cardId: "TOP", name: "Top", sim: 0.85, margin: 0.2, axis: 0 })]);
    vod.step(0.2, [makeObs(0, boxTop, { cardId: "TOP", name: "Top", sim: 0.85, margin: 0.2, axis: 0 })]);
    // Frame 2: TOP is moved aside; UNDER emerges first blurry (unlocked), then locks clearly on Frame 3!
    vod.step(0.4, [makeObs(0, boxTop, { cardId: "UNDER", name: "Under", sim: 0.49, margin: 0.04, accepted: false, axis: 4 })]);
    vod.step(0.6, [makeObs(0, boxTop, { cardId: "UNDER", name: "Under", sim: 0.83, margin: 0.21, accepted: true, axis: 4 })]);

    const bidir = vod.consolidateBidirectional();
    // Pre-emergence frames 0 & 1 reconstruct UNDER as OCCLUDED_BY(["T1"]) with propagatedBackward=true!
    const f0Under = bidir.get(0)!.find((s) => s.lockedCardId === "UNDER");
    expect(f0Under).toBeDefined();
    expect(f0Under!.state).toBe("OCCLUDED_BY");
    expect(f0Under!.occludedBy).toEqual(["T1"]);
    expect(f0Under!.propagatedBackward).toBe(true);
    // Frame 2 blurry frame gets backfilled with UNDER!
    const f2Under = bidir.get(2)!.find((s) => s.lockedCardId === "UNDER");
    expect(f2Under).toBeDefined();
    expect(f2Under!.propagatedBackward).toBe(true);
    expect(trackSnapshotToJson(f2Under!).lockedCardId).toBe("UNDER");
  });

  it("integrates seamlessly with FrameAnalysis and buildFrameInspection BoardTrackHint", () => {
    const analysis: FrameAnalysis = {
      frame: { width: 320, height: 240 },
      boxes: [
        {
          box: [40, 40, 80, 110],
          score: 0.92,
          cls: 0,
          className: "face",
          face: {
            topId: "OP01-001",
            topName: "Luffy",
            similarity: 0.78,
            margin: 0.14,
            look: 0,
            retried: false,
            tauPassed: true,
            accepted: true,
            cardId: "OP01-001",
            name: "Luffy",
            kept: true,
          },
        },
      ],
      hover: { selection: "accepted-nms", cards: [] },
      tracks: { shown: false, cards: [] },
      discontinuity: false,
      retried: 0,
      embeddings: 1,
      timings: { detectorMs: 4, recognizeMs: 6, analyzeMs: 10 },
    };
    const graph = new BoardGraph();
    const frame = solidFrame(320, 240, [60, 60, 60]);
    const step = graph.step(0, observationsFromAnalysis(analysis), frame);
    const hints = boardTrackHintsFromStep(step);
    const inspection = buildFrameInspection(analysis, { tau: 0.62, delta: 0.05 }, { boardTracks: hints });
    expect(inspection.boxes[0]!.trackState).toBe("VISIBLE");
    expect(inspection.boxes[0]!.trackLabel).toContain("T1");
  });

  it("handles cls=2 hand detections as occluders (never spawning tracks) and preserves stationary-hand persistence", () => {
    const graph = new BoardGraph({ maxHandOccludedSec: 2.0, emptyRemoveSec: 0.5 });
    const slot: readonly [number, number, number, number] = [100, 100, 100, 140];
    const handPartial: readonly [number, number, number, number] = [120, 140, 120, 100];
    const handFull: readonly [number, number, number, number] = [90, 90, 130, 160];

    const farHand: BoardObservation = { detIndex: 1, box: [400, 10, 90, 90], detScore: 0.9, cls: DETECTOR_HAND_CLASS };
    const s0 = graph.step(0.0, [makeObs(0, slot, { cardId: "CARD-A", name: "Alpha", sim: 0.84, margin: 0.2, axis: 0 }), farHand]);
    expect(s0.tracks).toHaveLength(1);
    expect(s0.tracks[0]!.state).toBe("VISIBLE");

    // Partial hand overlap freezes belief even against a strong wrong read.
    const s1 = graph.step(0.2, [
      makeObs(0, slot, { cardId: "WRONG-Z", name: "Wrong", sim: 0.9, margin: 0.3, accepted: true, axis: 3, motion: 0 }),
      { detIndex: 1, box: handPartial, detScore: 0.92, cls: DETECTOR_HAND_CLASS },
    ]);
    expect(s1.tracks).toHaveLength(1);
    expect(s1.tracks[0]!.state).toBe("OCCLUDED_BY");
    expect(s1.tracks[0]!.occludedBy).toEqual(["HAND"]);
    expect(s1.tracks[0]!.lockedCardId).toBe("CARD-A");

    // Full stationary hand keeps card alive beyond emptyRemoveSec (0.5s) up to maxHandOccludedSec (2.0s).
    const s2 = graph.step(0.6, [{ detIndex: 0, box: handFull, detScore: 0.93, cls: DETECTOR_HAND_CLASS }]);
    expect(s2.tracks[0]!.state).toBe("OCCLUDED_BY");
    expect(s2.tracks[0]!.occludedBy).toEqual(["HAND"]);
    const s3 = graph.step(1.8, [], null, { handBoxes: [handFull] });
    expect(s3.tracks[0]!.state).toBe("OCCLUDED_BY");
    expect(s3.tracks[0]!.occludedBy).toEqual(["HAND"]);

    // Hand lifts -> T1 recovers to VISIBLE.
    graph.step(2.0, [makeObs(0, slot, { cardId: "CARD-A", name: "Alpha", sim: 0.8, margin: 0.18, axis: 0 })]);
    const s5 = graph.step(2.2, [makeObs(0, slot, { cardId: "CARD-A", name: "Alpha", sim: 0.81, margin: 0.19, axis: 0 })]);
    expect(s5.tracks[0]!.trackId).toBe("T1");
    expect(s5.tracks[0]!.state).toBe("VISIBLE");

    // Exceeding maxHandOccludedSec removes track cleanly.
    graph.step(2.4, [], null, { handBoxes: [handFull] });
    const sExp = graph.step(4.6, [], null, { handBoxes: [handFull] });
    expect(sExp.tracks).toHaveLength(0);
  });

  it("applies Layer-3 decklist and spatial ZonePrior soft boosts without hard-blocking off-list cards", () => {
    expect(
      () => new BoardGraph({ zonePriors: [{ name: "bad", rect: [0.5, 0.5, 0.5, 1.0], identities: ["A"] }] }),
    ).toThrow(/empty rect/);

    const ambigObs: BoardObservation = {
      detIndex: 0,
      box: [100, 500, 100, 140],
      detScore: 0.95,
      topCandidates: [
        { identity: "RIVAL-X", cardId: "RIVAL-X", name: "Rival", similarity: 0.57 },
        { identity: "DECK-1", cardId: "DECK-1", name: "Deck Card", similarity: 0.55 },
      ],
      top1Sim: 0.57,
      margin: 0.02,
      rawAccepted: false,
    };
    const offlistObs: BoardObservation = {
      detIndex: 1,
      box: [320, 500, 100, 140],
      detScore: 0.95,
      topCandidates: [
        { identity: "OFFLIST-TOK", cardId: "OFFLIST-TOK", name: "Surprise Token", similarity: 0.85 },
        { identity: "DECK-1", cardId: "DECK-1", name: "Deck Card", similarity: 0.55 },
      ],
      top1Sim: 0.85,
      margin: 0.3,
      rawAccepted: true,
    };

    const graph = new BoardGraph({ decklistIdentities: ["DECK-1"], decklistBoost: 0.08, maxTotalPriorBoost: 0.08 });
    const s0 = graph.step(0.0, [ambigObs, offlistObs], null, { frameSize: [1280, 720] });
    expect(s0.byDetIndex.get(0)!.lockedCardId).toBe("DECK-1");
    expect(s0.byDetIndex.get(1)!.lockedCardId).toBe("OFFLIST-TOK");

    // Seat-specific ZonePriors with hot-swap setters.
    const zGraph = new BoardGraph();
    zGraph.setDecklistPrior(null);
    zGraph.setZonePriors([
      { name: "seat-top", rect: [0, 0, 1, 0.5], identities: ["SEAT-TOP"], boost: 0.08 },
      { name: "seat-bot", rect: [0, 0.5, 1, 1], identities: ["SEAT-BOT"], boost: 0.08 },
    ]);
    const pair = [
      { identity: "SEAT-TOP", cardId: "SEAT-TOP", name: "Top", similarity: 0.56 },
      { identity: "SEAT-BOT", cardId: "SEAT-BOT", name: "Bot", similarity: 0.56 },
    ];
    const zs = zGraph.step(
      0.0,
      [
        { detIndex: 0, box: [200, 80, 100, 140], detScore: 0.95, topCandidates: pair, top1Sim: 0.56, margin: 0 },
        { detIndex: 1, box: [200, 480, 100, 140], detScore: 0.95, topCandidates: pair, top1Sim: 0.56, margin: 0 },
      ],
      null,
      { frameSize: [1280, 720] },
    );
    expect(zs.byDetIndex.get(0)!.lockedCardId).toBe("SEAT-TOP");
    expect(zs.byDetIndex.get(1)!.lockedCardId).toBe("SEAT-BOT");
  });

  it("handles face<->back flips, twin wrong-lock healing, boost caps, replacement grace, and MISSING provenance", () => {
    expect(() => new BoardGraph({ maxRemovedTracks: -1 })).toThrow(/maxRemovedTracks/);
    expect(() => new BoardGraph({ faceFlipConfirmFrames: 0 })).toThrow(/faceFlipConfirmFrames/);
    const slot: readonly [number, number, number, number] = [100, 100, 100, 140];

    // Single-frame cls=back flicker on a locked face track holds lock as OCCLUDED_BY and recovers cleanly.
    const gFlicker = new BoardGraph({ includeBacks: false });
    const fl0 = gFlicker.step(0.0, [makeObs(0, slot, { cardId: "CARD-A", name: "Alpha", sim: 0.82, margin: 0.2, axis: 0, cls: 0 })]);
    expect(fl0.tracks[0]!.lockedCardId).toBe("CARD-A");
    const fl1 = gFlicker.step(0.2, [{ detIndex: 0, box: slot, detScore: 0.95, cls: 1 }]);
    expect(fl1.tracks[0]!.trackId).toBe("T1");
    expect(fl1.tracks[0]!.cls).toBe(0);
    expect(fl1.tracks[0]!.lockedCardId).toBe("CARD-A");
    expect(fl1.tracks[0]!.state).toBe("OCCLUDED_BY");
    expect(fl1.tracks[0]!.occlusionReasons).toEqual(["BACK_FLICKER"]);
    const fl2 = gFlicker.step(0.4, [makeObs(0, slot, { cardId: "CARD-A", name: "Alpha", sim: 0.82, margin: 0.2, axis: 0, cls: 0 })]);
    expect(fl2.tracks[0]!.trackId).toBe("T1");
    expect(fl2.tracks[0]!.lockedCardId).toBe("CARD-A");
    // Another isolated single cls=back frame immediately after face return still holds lock (streak reset on cls===0).
    const fl2b = gFlicker.step(0.6, [{ detIndex: 0, box: slot, detScore: 0.95, cls: 1 }]);
    expect(fl2b.tracks[0]!.cls).toBe(0);
    expect(fl2b.tracks[0]!.lockedCardId).toBe("CARD-A");
    // Missing frame resets pendingFlipStreak so a later single cls=back frame still holds lock.
    gFlicker.step(0.8, []);
    const fl3 = gFlicker.step(1.0, [{ detIndex: 0, box: slot, detScore: 0.95, cls: 1 }]);
    expect(fl3.tracks[0]!.lockedCardId).toBe("CARD-A");

    // G3: confirmed face <-> back flip (2 consecutive cls=1 frames) resets face identity and never leaks backward across cls=1
    const gFlip = new BoardGraph({ includeBacks: true, recordHistory: true });
    const f0 = gFlip.step(0.0, [makeObs(0, slot, { cardId: "CARD-A", name: "Alpha", sim: 0.82, margin: 0.2, axis: 0, cls: 0 })]);
    expect(f0.tracks[0]!.cls).toBe(0);
    expect(f0.tracks[0]!.lockedCardId).toBe("CARD-A");
    const f1Hold = gFlip.step(0.2, [{ detIndex: 0, box: slot, detScore: 0.95, cls: 1 }]);
    expect(f1Hold.tracks[0]!.cls).toBe(0);
    expect(f1Hold.tracks[0]!.lockedCardId).toBe("CARD-A");
    const f1 = gFlip.step(0.4, [{ detIndex: 0, box: slot, detScore: 0.95, cls: 1 }]);
    expect(f1.tracks[0]!.trackId).toBe("T1");
    expect(f1.tracks[0]!.cls).toBe(1);
    expect(f1.tracks[0]!.lockedCardId).toBeNull();
    const f2 = gFlip.step(0.6, [makeObs(0, slot, { cardId: "CARD-B", name: "Beta", sim: 0.85, margin: 0.22, axis: 2, cls: 0 })]);
    expect(f2.tracks[0]!.trackId).toBe("T1");
    expect(f2.tracks[0]!.lockedCardId).toBe("CARD-B");
    expect(gFlip.consolidateBidirectional().get(2)![0]!.lockedCardId).toBeNull();

    // Regression: default includeBacks=false must ALSO block backward fill across face->back->face flip
    const gFlipDef = new BoardGraph({ includeBacks: false, recordHistory: true });
    gFlipDef.step(0.0, [makeObs(0, slot, { cardId: "CARD-A", name: "Alpha", sim: 0.49, margin: 0.04, accepted: false, axis: 0, cls: 0 })]);
    gFlipDef.step(0.2, [{ detIndex: 0, box: slot, detScore: 0.95, cls: 1 }]);
    gFlipDef.step(0.4, [makeObs(0, slot, { cardId: "CARD-B", name: "Beta", sim: 0.85, margin: 0.25, accepted: true, axis: 2, cls: 0 })]);
    const f0Def = gFlipDef.consolidateBidirectional().get(0)![0]!;
    expect(f0Def.lockedCardId).toBeNull();
    expect(f0Def.propagatedBackward).toBe(false);

    // Regression: a wrong twin lock heals even at exact 5 Hz (0.2, 0.4, 0.6)
    const gTwin = new BoardGraph();
    gTwin.step(0.0, [makeObs(0, slot, { cardId: "WRONG-TWIN", name: "Wrong", sim: 0.78, margin: 0.12, axis: 0 })]);
    expect(
      gTwin.step(0.2, [makeObs(0, slot, { cardId: "TRUE-TWIN", name: "True", sim: 0.84, margin: 0.18, axis: 0 })]).tracks[0]!
        .lockedCardId,
    ).toBe("WRONG-TWIN");
    gTwin.step(0.4, [makeObs(0, slot, { cardId: "TRUE-TWIN", name: "True", sim: 0.84, margin: 0.18, axis: 0 })]);
    const healed = gTwin.step(0.6, [makeObs(0, slot, { cardId: "TRUE-TWIN", name: "True", sim: 0.84, margin: 0.18, axis: 0 })]);
    expect(healed.tracks[0]!.lockedCardId).toBe("TRUE-TWIN");

    // G2 + G8: MISSING state + replacementClearSec + pre-birth confirmed=false + raw floor
    const gRep = new BoardGraph({ recordHistory: true, replacementClearSec: 3.0, maxCardOccludedSec: 25.0 });
    gRep.step(0.0, [makeObs(0, slot, { cardId: "CARD-A", name: "Alpha", sim: 0.85, margin: 0.2, axis: 0 })]);
    const sMiss = gRep.step(0.4, []);
    expect(sMiss.tracks[0]!.state).toBe("MISSING");
    expect(sMiss.tracks[0]!.provenance).toBe("carried");
    expect(sMiss.tracks[0]!.occlusionReasons).toEqual(["PENDING_CLEAR"]);
    expect(trackSnapshotToJson(sMiss.tracks[0]!).schemaVersion).toBe(1);

    gRep.step(0.6, [makeObs(0, slot, { cardId: "CARD-A", name: "Alpha", sim: 0.85, margin: 0.2, axis: 0 })]);
    gRep.step(1.0, [makeObs(0, slot, { cardId: "CARD-B", name: "Beta", sim: 0.86, margin: 0.22, axis: 3 })]);
    const sAfter = gRep.step(4.2, [makeObs(0, slot, { cardId: "CARD-B", name: "Beta", sim: 0.86, margin: 0.22, axis: 3 })]);
    expect(sAfter.tracks.map((t) => t.trackId)).toEqual(["T2"]);

    const vod = new BoardGraph({ recordHistory: true });
    vod.step(0.0, [makeObs(0, slot, { cardId: "TOP", name: "Top", sim: 0.85, margin: 0.2, axis: 0 })]);
    vod.step(0.2, [makeObs(0, slot, { cardId: "UNDER", name: "Under", sim: 0.84, margin: 0.2, axis: 4 })]);
    const f0Under = vod.consolidateBidirectional().get(0)!.find((s) => s.lockedCardId === "UNDER")!;
    expect(f0Under.provenance).toBe("backfilled");
    expect(f0Under.confirmed).toBe(false);

    // Regression: toFrameEvidence preserves discontinuity when either analysis or boardStep signals one
    const analysisDisc: FrameAnalysis = {
      frame: { width: 1280, height: 720 },
      boxes: [],
      hover: { selection: "accepted-nms", cards: [] },
      tracks: { shown: false, cards: [] },
      discontinuity: true,
      retried: 0,
      embeddings: 0,
      timings: { detectorMs: 1, recognizeMs: 0, analyzeMs: 1 },
    };
    const ev = toFrameEvidence(analysisDisc, 1.0, new BoardGraph().step(1.0, []));
    expect(ev.discontinuity).toBe(true);
  });

  it("caps combined upstream allowlist boost + BoardGraph priors and protects raw floor / off-list clean cards", () => {
    const slot: [number, number, number, number] = [100, 100, 100, 140];

    // 1. observationsFromAnalysis forwards boostDelta -> priorBoost
    const analysisBoosted: FrameAnalysis = {
      frame: { width: 1280, height: 720 },
      boxes: [
        {
          box: slot,
          score: 0.95,
          cls: 0,
          className: "face",
          face: {
            topId: "DECK-1",
            topName: "Deck Card",
            similarity: 0.59,
            margin: 0.05,
            look: 0,
            retried: false,
            tauPassed: true,
            accepted: true,
            cardId: "DECK-1",
            name: "Deck Card",
            kept: true,
            topK: [
              { cardId: "DECK-1", name: "Deck Card", similarity: 0.59, margin: 0.05, rawSimilarity: 0.53, boostDelta: 0.06 },
              { cardId: "RIVAL-1", name: "Rival Card", similarity: 0.54, margin: -0.05 },
            ],
          },
        },
      ],
      hover: { selection: "accepted-nms", cards: [] },
      tracks: { shown: false, cards: [] },
      discontinuity: false,
      retried: 0,
      embeddings: 1,
      timings: { detectorMs: 1, recognizeMs: 1, analyzeMs: 2 },
    };
    const obsList = observationsFromAnalysis(analysisBoosted);
    expect(obsList[0]!.topCandidates![0]!.priorBoost).toBeCloseTo(0.06, 6);
    expect(obsList[0]!.topCandidates![1]!.priorBoost).toBeUndefined();

    // 2. Upstream boost (+0.06 on raw 0.53) + BoardGraph decklistBoost (+0.05) must NOT double-stack
    //    past default maxTotalPriorBoost (0.06) and must NOT bypass minRawSimForLock (0.54).
    const gCap = new BoardGraph({ decklistIdentities: ["DECK-1"], decklistBoost: 0.05 });
    const sLow = gCap.step(0.0, obsList, null, { frameSize: [1280, 720] });
    expect(sLow.byDetIndex.get(0)!.lockedCardId).toBeNull();

    // 3. With raw 0.57 + upstream 0.04 + BoardGraph 0.05, combined boost caps at 0.06 (score = 0.63, not 0.66)
    const obsCapped: BoardObservation = {
      detIndex: 0,
      box: slot,
      detScore: 0.95,
      topCandidates: [
        { identity: "DECK-1", cardId: "DECK-1", name: "Deck Card", similarity: 0.61, priorBoost: 0.04 },
        { identity: "RIVAL-1", cardId: "RIVAL-1", name: "Rival Card", similarity: 0.55 },
      ],
      top1Sim: 0.61,
      margin: 0.06,
      rawAccepted: false,
    };
    const sCap = new BoardGraph({ decklistIdentities: ["DECK-1"], decklistBoost: 0.05 }).step(0.0, [obsCapped], null, {
      frameSize: [1280, 720],
    });
    expect(sCap.byDetIndex.get(0)!.lockedCardId).toBe("DECK-1");
    expect(sCap.byDetIndex.get(0)!.lockConfidence).toBeCloseTo(0.63, 6);

    // 4. Ambiguity gate strips upstream boost when an off-list card already cleanly passes raw tau/delta
    const obsCleanOfflist: BoardObservation = {
      detIndex: 0,
      box: slot,
      detScore: 0.95,
      topCandidates: [
        { identity: "DECK-1", cardId: "DECK-1", name: "Deck Card", similarity: 0.68, priorBoost: 0.08 },
        { identity: "OFFLIST-1", cardId: "OFFLIST-1", name: "Offlist Card", similarity: 0.66 },
      ],
      top1Sim: 0.68,
      margin: 0.02,
      rawAccepted: false,
    };
    const sOff = new BoardGraph({ decklistIdentities: ["DECK-1"], decklistBoost: 0.05 }).step(0.0, [obsCleanOfflist], null, {
      frameSize: [1280, 720],
    });
    expect(sOff.byDetIndex.get(0)!.lockedCardId).toBe("OFFLIST-1");
    expect(sOff.byDetIndex.get(0)!.lockConfidence).toBeCloseTo(0.66, 6);
  });

  it("locks clean stacked top cards across 3 overlapped frames, blocks neighbor bleed, and preserves guards", () => {
    const baseBox: readonly [number, number, number, number] = [100, 100, 100, 140];
    const topBox: readonly [number, number, number, number] = [135, 100, 100, 140];
    const freeBox: readonly [number, number, number, number] = [320, 100, 100, 140];
    const handBox: readonly [number, number, number, number] = [150, 120, 100, 100];

    const stackedObs = (
      detIndex: number,
      box: readonly [number, number, number, number],
      opts: {
        cardId: string;
        name: string;
        sim: number;
        margin: number;
        accepted?: boolean;
        usedSpatial?: boolean;
        priorBoost?: number;
        glare?: number;
        sharpness?: number;
        haze?: number;
        qualityScore?: number;
        motion?: number;
        axis?: number;
        withCandidates?: boolean;
      },
    ): BoardObservation => {
      const hasCands = opts.withCandidates ?? true;
      const boost = opts.priorBoost ?? 0;
      return {
        detIndex,
        box,
        detScore: 0.95,
        cls: 0,
        topCandidates: hasCands
          ? [
              {
                identity: opts.cardId,
                cardId: opts.cardId,
                name: opts.name,
                similarity: opts.sim,
                ...(boost > 0 ? { priorBoost: boost } : {}),
              },
              { identity: "RIVAL-Z", cardId: "RIVAL-Z", name: "Rival", similarity: opts.sim - boost - opts.margin },
            ]
          : [],
        top1Sim: hasCands ? opts.sim : 0,
        margin: hasCands ? opts.margin : 0,
        rawAccepted: hasCands ? (opts.accepted ?? (opts.sim >= 0.62 && opts.margin >= 0.05)) : false,
        usedSpatialEscalation: opts.usedSpatial ?? false,
        glareFrac: opts.glare,
        sharpness: opts.sharpness,
        hazeContrast: opts.haze,
        qualityScore: opts.qualityScore,
        motionScore: opts.motion,
        embedding: opts.axis !== undefined ? unitVec(opts.axis) : undefined,
      };
    };

    // High-overlap (0.65) non-collapse lock in 3 frames + VISIBLE promotion; raw qualityScore stays 0.209.
    const g = new BoardGraph();
    g.step(0.0, [stackedObs(0, baseBox, { cardId: "CARD-BASE", name: "Base", sim: 0.84, margin: 0.22, accepted: true, axis: 0 })]);
    const f1 = g.step(0.2, [
      stackedObs(0, baseBox, { cardId: "CARD-BASE", name: "Base", sim: 0.84, margin: 0.22, accepted: true, axis: 0 }),
      stackedObs(1, topBox, { cardId: "CARD-TOP", name: "Top", sim: 0.78, margin: 0.16, accepted: true, axis: 3 }),
    ]);
    expect(f1.byDetIndex.get(1)!.lockedCardId).toBeNull();
    expect(f1.byDetIndex.get(1)!.overlapFrac).toBeCloseTo(0.65, 3);
    expect(f1.byDetIndex.get(1)!.qualityScore).toBeCloseTo(0.209, 3);
    const f2 = g.step(0.4, [
      stackedObs(0, baseBox, { cardId: "CARD-BASE", name: "Base", sim: 0.84, margin: 0.22, accepted: true, axis: 0 }),
      stackedObs(1, topBox, { cardId: "CARD-TOP", name: "Top", sim: 0.78, margin: 0.16, accepted: true, axis: 3 }),
    ]);
    expect(f2.byDetIndex.get(1)!.lockedCardId).toBeNull();
    expect(f2.byDetIndex.get(1)!.state).toBe("OCCLUDED_BY");
    const f3 = g.step(0.6, [
      stackedObs(0, baseBox, { cardId: "CARD-BASE", name: "Base", sim: 0.84, margin: 0.22, accepted: true, axis: 0 }),
      stackedObs(1, topBox, { cardId: "CARD-TOP", name: "Top", sim: 0.78, margin: 0.16, accepted: true, axis: 3 }),
    ]);
    const topF3 = f3.byDetIndex.get(1)!;
    expect(topF3.lockedCardId).toBe("CARD-TOP");
    expect(topF3.state).toBe("VISIBLE");
    expect(topF3.occludedBy).toEqual([]);
    expect(topF3.occludedByTrackIds).toEqual([]);
    expect(topF3.occlusionReasons).toEqual([]);
    expect(topF3.qualityScore).toBeCloseTo(0.209, 3);

    // minConsensusObs=1 clean stacked spawn promotes directly to VISIBLE; spatial-only stays non-VISIBLE.
    const gMin1 = new BoardGraph({ minConsensusObs: 1 });
    const sMin1 = gMin1.step(0.0, [
      stackedObs(0, baseBox, { cardId: "STACK-A", name: "Stack A", sim: 0.82, margin: 0.2, accepted: true, axis: 0 }),
      stackedObs(1, topBox, { cardId: "STACK-B", name: "Stack B", sim: 0.79, margin: 0.17, accepted: true, axis: 2 }),
    ]);
    expect(sMin1.byDetIndex.get(0)!.lockedCardId).toBe("STACK-A");
    expect(sMin1.byDetIndex.get(0)!.state).toBe("VISIBLE");
    expect(sMin1.byDetIndex.get(1)!.lockedCardId).toBe("STACK-B");
    expect(sMin1.byDetIndex.get(1)!.state).toBe("VISIBLE");

    const gSp = new BoardGraph({ minConsensusObs: 1 });
    const sSp = gSp.step(0.0, [
      stackedObs(0, baseBox, { cardId: "SP-A", name: "Sp A", sim: 0.6, margin: 0.07, accepted: false, usedSpatial: true }),
      stackedObs(1, topBox, { cardId: "SP-B", name: "Sp B", sim: 0.6, margin: 0.07, accepted: false, usedSpatial: true }),
    ]);
    expect(sSp.byDetIndex.get(0)!.state).not.toBe("VISIBLE");
    expect(sSp.byDetIndex.get(1)!.state).not.toBe("VISIBLE");

    // Neighbor bleed guard blocks raw, boosted, spatial-escalation, and locked-track bleed until unstacked.
    // Use 7 frames at overlapFrac=0.65 (quality=0.209, 7 * 0.209**3 = 0.0639 > minPoolWeight 0.05)
    // so spatial-escalation bleed would actually lock if the bleed guard were removed.
    for (const [usedSpatial, accepted, sim, priorBoost] of [
      [false, true, 0.72, 0.0],
      [true, false, 0.68, 0.0],
      [false, true, 0.86, 0.2],
    ] as const) {
      const gBleed = new BoardGraph();
      let last!: ReturnType<BoardGraph["step"]>;
      for (let k = 0; k < 7; k++) {
        last = gBleed.step(k * 0.2, [
          stackedObs(0, baseBox, { cardId: "DOM", name: "Dom", sim: 0.84, margin: 0.22, accepted: true, axis: 0 }),
          stackedObs(1, topBox, { cardId: "DOM", name: "Dom", sim, margin: 0.12, accepted, usedSpatial, priorBoost, axis: 1 }),
        ]);
        expect(last.byDetIndex.get(1)!.lockedCardId).toBeNull();
        if (k >= 1) expect(last.byDetIndex.get(1)!.state).toBe("OCCLUDED_BY");
      }
      expect(last.byDetIndex.get(0)!.lockedCardId).toBe("DOM");
      const sFree = gBleed.step(1.4, [
        stackedObs(0, baseBox, { cardId: "DOM", name: "Dom", sim: 0.84, margin: 0.22, accepted: true, axis: 0 }),
        stackedObs(1, freeBox, { cardId: "TRUE", name: "True", sim: 0.81, margin: 0.19, accepted: true, axis: 4 }),
      ]);
      expect(sFree.byDetIndex.get(1)!.lockedCardId).toBe("TRUE");
    }

    const gLockedBleed = new BoardGraph();
    gLockedBleed.step(0.0, [stackedObs(0, baseBox, { cardId: "DOM", name: "Dom", sim: 0.84, margin: 0.22, accepted: true, axis: 0 })]);
    let sLB!: ReturnType<BoardGraph["step"]>;
    for (let k = 1; k < 5; k++) {
      sLB = gLockedBleed.step(k * 0.2, [
        stackedObs(0, baseBox, { cardId: "DOM", name: "Dom", sim: 0, margin: 0, withCandidates: false }),
        stackedObs(1, topBox, { cardId: "DOM", name: "Dom", sim: 0.7, margin: 0.15, accepted: true, axis: 1 }),
      ]);
    }
    expect(sLB.byDetIndex.get(1)!.lockedCardId).toBeNull();
    expect(sLB.byDetIndex.get(1)!.state).toBe("OCCLUDED_BY");

    // Transient 1-frame overlap misread followed by weak noise never locks WRONG.
    const gTr = new BoardGraph();
    gTr.step(0.0, [
      stackedObs(0, baseBox, { cardId: "ANCHOR", name: "Anchor", sim: 0.82, margin: 0.2, accepted: true, axis: 0 }),
      stackedObs(1, topBox, { cardId: "WRONG", name: "Wrong", sim: 0.78, margin: 0.15, accepted: true, axis: 2 }),
    ]);
    let sTr!: ReturnType<BoardGraph["step"]>;
    for (let k = 1; k < 5; k++) {
      sTr = gTr.step(k * 0.2, [
        stackedObs(0, baseBox, { cardId: "ANCHOR", name: "Anchor", sim: 0.82, margin: 0.2, accepted: true, axis: 0 }),
        stackedObs(1, topBox, { cardId: "NOISE", name: "Noise", sim: 0.48, margin: 0.02, accepted: false, axis: 2 }),
      ]);
    }
    expect(sTr.byDetIndex.get(1)!.lockedCardId).toBeNull();

    // Unaccepted 0.58-0.61 buried card overlapping a neighbor never locks.
    const gUn = new BoardGraph();
    let sUn!: ReturnType<BoardGraph["step"]>;
    for (let k = 0; k < 6; k++) {
      sUn = gUn.step(k * 0.2, [
        stackedObs(0, baseBox, { cardId: "ANCHOR", name: "Anchor", sim: 0.82, margin: 0.2, accepted: true, axis: 0 }),
        stackedObs(1, topBox, { cardId: "BURIED", name: "Buried", sim: 0.6, margin: 0.08, accepted: false, axis: 3 }),
      ]);
    }
    expect(sUn.byDetIndex.get(1)!.lockedCardId).toBeNull();

    // Quality boundaries: glare 0.121, sharpness 0.399, haze 0.249 are blocked; glare 0.12 is allowed.
    for (const badOpts of [{ glare: 0.121 }, { sharpness: 0.399 }, { haze: 0.249 }] as const) {
      const gBad = new BoardGraph();
      let sBad!: ReturnType<BoardGraph["step"]>;
      for (let k = 0; k < 5; k++) {
        sBad = gBad.step(k * 0.2, [
          stackedObs(0, baseBox, { cardId: "ANCHOR", name: "Anchor", sim: 0.82, margin: 0.2, accepted: true, axis: 0 }),
          stackedObs(1, topBox, { cardId: "BLURRY", name: "Blurry", sim: 0.8, margin: 0.18, accepted: true, ...badOpts }),
        ]);
      }
      expect(sBad.byDetIndex.get(1)!.lockedCardId).toBeNull();
      expect(sBad.byDetIndex.get(1)!.state).not.toBe("VISIBLE");
    }
    const gGlareOk = new BoardGraph();
    let sGlareOk!: ReturnType<BoardGraph["step"]>;
    for (let k = 0; k < 3; k++) {
      sGlareOk = gGlareOk.step(k * 0.2, [
        stackedObs(0, baseBox, { cardId: "ANCHOR", name: "Anchor", sim: 0.82, margin: 0.2, accepted: true, axis: 0 }),
        stackedObs(1, topBox, { cardId: "GLARE-OK", name: "Glare OK", sim: 0.8, margin: 0.18, accepted: true, glare: 0.12 }),
      ]);
    }
    expect(sGlareOk.byDetIndex.get(1)!.lockedCardId).toBe("GLARE-OK");
    expect(sGlareOk.byDetIndex.get(1)!.state).toBe("VISIBLE");

    // Explicit caller-supplied qualityScore is preserved (3 * 0.10^3 = 0.003 < minPoolWeight 0.05).
    const gExp = new BoardGraph({ minConsensusObs: 3 });
    let sExp!: ReturnType<BoardGraph["step"]>;
    for (let k = 0; k < 3; k++) {
      sExp = gExp.step(k * 0.2, [
        stackedObs(0, baseBox, { cardId: "EXP-A", name: "Exp A", sim: 0.8, margin: 0.18, accepted: true, qualityScore: 0.1 }),
        stackedObs(1, topBox, { cardId: "EXP-B", name: "Exp B", sim: 0.8, margin: 0.18, accepted: true, qualityScore: 0.1 }),
      ]);
    }
    expect(sExp.byDetIndex.get(0)!.lockedCardId).toBeNull();
    expect(sExp.byDetIndex.get(1)!.lockedCardId).toBeNull();

    // Hand cover and motion (motionScore >= 11.0) always precede heavy overlap.
    const gHand = new BoardGraph();
    let sH!: ReturnType<BoardGraph["step"]>;
    for (let k = 0; k < 5; k++) {
      sH = gHand.step(k * 0.2, [
        stackedObs(0, baseBox, { cardId: "ANCHOR", name: "Anchor", sim: 0.82, margin: 0.2, accepted: true, axis: 0 }),
        stackedObs(1, topBox, { cardId: "HAND-TOP", name: "Hand Top", sim: 0.82, margin: 0.2, accepted: true, axis: 2 }),
        { detIndex: 2, box: handBox, detScore: 0.92, cls: DETECTOR_HAND_CLASS },
      ]);
    }
    expect(sH.byDetIndex.get(1)!.lockedCardId).toBeNull();
    expect(sH.byDetIndex.get(1)!.occludedBy).toEqual(["HAND"]);

    const gMot = new BoardGraph();
    gMot.step(0.0, [
      stackedObs(0, baseBox, { cardId: "ANCHOR", name: "Anchor", sim: 0.82, margin: 0.2, accepted: true, motion: 0, axis: 0 }),
      stackedObs(1, topBox, { cardId: "MOV-TOP", name: "Mov Top", sim: 0.8, margin: 0.18, accepted: true, motion: 0, axis: 3 }),
    ]);
    let sM!: ReturnType<BoardGraph["step"]>;
    for (let k = 1; k < 5; k++) {
      sM = gMot.step(k * 0.2, [
        stackedObs(0, baseBox, { cardId: "ANCHOR", name: "Anchor", sim: 0.82, margin: 0.2, accepted: true, motion: 0, axis: 0 }),
        stackedObs(1, topBox, { cardId: "MOV-TOP", name: "Mov Top", sim: 0.8, margin: 0.18, accepted: true, motion: 11.0, axis: 3 }),
      ]);
    }
    expect(sM.byDetIndex.get(1)!.state).toBe("MOVING");
    expect(sM.byDetIndex.get(1)!.lockedCardId).toBeNull();

    const gChal = new BoardGraph();
    gChal.step(0.0, [stackedObs(0, baseBox, { cardId: "ORIG", name: "Orig", sim: 0.85, margin: 0.22, accepted: true, axis: 0 })]);
    let sC!: ReturnType<BoardGraph["step"]>;
    for (let k = 1; k < 6; k++) {
      sC = gChal.step(k * 0.2, [
        stackedObs(0, baseBox, { cardId: "CHAL", name: "Chal", sim: 0.88, margin: 0.3, accepted: true, axis: 0 }),
        stackedObs(1, topBox, { cardId: "SIDE", name: "Side", sim: 0.82, margin: 0.2, accepted: true, axis: 5 }),
      ]);
    }
    expect(sC.byDetIndex.get(0)!.lockedCardId).toBe("ORIG");
    expect(sC.byDetIndex.get(0)!.state).toBe("OCCLUDED_BY");

    // Step 2 spawn order-independence: reversed observation order yields identical prior-boosted locks.
    const spawnA = stackedObs(0, baseBox, {
      cardId: "CARD-SAME",
      name: "Same",
      sim: 0.58,
      margin: 0.07,
      accepted: false,
      usedSpatial: true,
      qualityScore: 0.5,
    });
    const spawnB = stackedObs(1, topBox, {
      cardId: "CARD-SAME",
      name: "Same",
      sim: 0.58,
      margin: 0.07,
      accepted: false,
      usedSpatial: true,
      qualityScore: 0.5,
    });
    const spawnCfg = {
      minConsensusObs: 1,
      decklistIdentities: ["CARD-SAME"],
      decklistBoost: 0.06,
    };
    const sFwd = new BoardGraph(spawnCfg).step(0.0, [spawnA, spawnB]);
    const sRev = new BoardGraph(spawnCfg).step(0.0, [spawnB, spawnA]);
    for (const detIdx of [0, 1]) {
      expect(sFwd.byDetIndex.get(detIdx)!.lockedCardId).toBe("CARD-SAME");
      expect(sRev.byDetIndex.get(detIdx)!.lockedCardId).toBe("CARD-SAME");
      expect(sFwd.byDetIndex.get(detIdx)!.lockConfidence).toBeCloseTo(0.64, 6);
      expect(sRev.byDetIndex.get(detIdx)!.lockConfidence).toBeCloseTo(0.64, 6);
    }
  });

  it("separates high-motion Z-stack landings, supports light corner hand consensus, and locks on first resettle", () => {
    const slotA: [number, number, number, number] = [100, 100, 100, 140];
    const slotB: [number, number, number, number] = [102, 96, 100, 140];
    const slotC: [number, number, number, number] = [106, 92, 100, 140];
    const lightHand: [number, number, number, number] = [106, 92, 50, 62];
    const heavyHand: [number, number, number, number] = [100, 100, 80, 90];

    const cfg = { tauSingle: 0.56, deltaSingle: 0.05, tauConsensus: 0.5, deltaConsensus: 0.05, minConsensusObs: 3 };
    const mk = (
      detIndex: number,
      box: [number, number, number, number],
      cardId: string,
      name: string,
      sim: number,
      margin: number,
      axis: number,
      motion = 0,
      glare = 0.01,
    ): BoardObservation => {
      const emb = new Float32Array(8);
      emb[axis % 8] = 1;
      return {
        detIndex,
        box,
        detScore: 0.92,
        cls: 0,
        topCandidates: [
          { identity: name, cardId, name, similarity: sim },
          { identity: "OTHER", cardId: "OTHER", name: "Other", similarity: Math.max(0, sim - margin) },
        ],
        top1Sim: sim,
        margin,
        rawAccepted: true,
        embedding: emb,
        glareFrac: glare,
        sharpness: 0.95,
        hazeContrast: 0.55,
        motionScore: motion,
      };
    };

    const g = new BoardGraph(cfg);
    g.step(0.0, [mk(0, slotA, "CARD-A", "Alpha", 0.72, 0.22, 0, 0)]);
    const s1 = g.step(0.5, [mk(0, slotB, "CARD-B", "Beta", 0.66, 0.14, 1, 45)]);
    const t1f1 = s1.tracks.find((t) => t.trackId === "T1")!;
    const t2f1 = s1.tracks.find((t) => t.trackId === "T2")!;
    expect(t1f1.state).toBe("OCCLUDED_BY");
    expect(t1f1.occludedBy).toEqual(["T2"]);
    expect(t1f1.box).toEqual(slotA);
    expect(t2f1.lockedCardId).toBe("CARD-B");
    expect(t2f1.state).toBe("MOVING");

    const s2 = g.step(1.0, [
      mk(0, slotC, "CARD-C", "Gamma", 0.78, 0.24, 2, 48),
      { detIndex: 1, box: lightHand, detScore: 0.92, cls: DETECTOR_HAND_CLASS },
    ]);
    const t3f2 = s2.tracks.find((t) => t.trackId === "T3")!;
    expect(t3f2.lockedCardId).toBeNull();
    expect(s2.tracks.find((t) => t.trackId === "T2")!.state).toBe("OCCLUDED_BY");

    const s3 = g.step(1.5, [mk(0, slotC, "CARD-C", "Gamma", 0.78, 0.24, 2, 4)]);
    expect(s3.tracks.find((t) => t.trackId === "T3")!.lockedCardId).toBe("CARD-C");
    expect(s3.tracks.find((t) => t.trackId === "T3")!.state).toBe("OCCLUDED_BY");

    const s4 = g.step(2.0, [mk(0, slotC, "CARD-C", "Gamma", 0.79, 0.25, 2, 3)]);
    expect(s4.tracks.find((t) => t.trackId === "T3")!.state).toBe("VISIBLE");

    // Light corner hand cover (<40%) locks after 3 slam-dunk reads; heavy hand (>=40%) never locks.
    const gLight = new BoardGraph(cfg);
    const l0 = gLight.step(0.0, [
      mk(0, slotA, "OGN-097", "Clairvoyance", 0.8, 0.27, 4, 45, 0.12),
      { detIndex: 1, box: [100, 100, 50, 70], detScore: 0.92, cls: DETECTOR_HAND_CLASS },
    ]);
    const l1 = gLight.step(0.5, [
      mk(0, slotA, "OGN-097", "Clairvoyance", 0.86, 0.34, 4, 45, 0.12),
      { detIndex: 1, box: [100, 100, 50, 70], detScore: 0.92, cls: DETECTOR_HAND_CLASS },
    ]);
    const l2 = gLight.step(1.0, [
      mk(0, slotA, "OGN-097", "Clairvoyance", 0.82, 0.32, 4, 45, 0.12),
      { detIndex: 1, box: [100, 100, 50, 70], detScore: 0.92, cls: DETECTOR_HAND_CLASS },
    ]);
    expect(l0.tracks[0]!.lockedCardId).toBeNull();
    expect(l1.tracks[0]!.lockedCardId).toBeNull();
    expect(l2.tracks[0]!.lockedCardId).toBe("OGN-097");

    const gHeavy = new BoardGraph(cfg);
    let lh!: ReturnType<BoardGraph["step"]>;
    for (let k = 0; k < 5; k++) {
      lh = gHeavy.step(k * 0.5, [
        mk(0, slotA, "OGN-097", "Clairvoyance", 0.88, 0.35, 4, 45, 0.05),
        { detIndex: 1, box: heavyHand, detScore: 0.92, cls: DETECTOR_HAND_CLASS },
      ]);
    }
    expect(lh.tracks[0]!.lockedCardId).toBeNull();

    // Clean 15% corner hand cover (glare=0, det=1 -> 0.65 * staticQuality > 0.5) must still cap
    // pooled quality at 0.49 so single-frame fast-lock never fires under hand cover.
    const tinyCornerHand: [number, number, number, number] = [100, 100, 30, 70];
    const cleanCorner: BoardObservation = {
      ...mk(0, slotA, "OGN-097", "Clairvoyance", 0.88, 0.38, 4, 45, 0),
      detScore: 1,
      sharpness: 1,
      hazeContrast: 0.65,
    };
    const gCap = new BoardGraph(cfg);
    const cap0 = gCap.step(0.0, [cleanCorner, { detIndex: 1, box: tinyCornerHand, detScore: 0.92, cls: DETECTOR_HAND_CLASS }]);
    const cap1 = gCap.step(0.5, [cleanCorner, { detIndex: 1, box: tinyCornerHand, detScore: 0.92, cls: DETECTOR_HAND_CLASS }]);
    const cap2 = gCap.step(1.0, [cleanCorner, { detIndex: 1, box: tinyCornerHand, detScore: 0.92, cls: DETECTOR_HAND_CLASS }]);
    expect(cap0.tracks[0]!.lockedCardId).toBeNull();
    expect(cap1.tracks[0]!.lockedCardId).toBeNull();
    expect(cap2.tracks[0]!.lockedCardId).toBe("OGN-097");

    // Adjacent 0%-overlap high-motion card next to a locked track must stay TENTATIVE (unlocked).
    const gAdj = new BoardGraph(cfg);
    gAdj.step(0.0, [mk(0, slotA, "CARD-A", "Alpha", 0.84, 0.3, 0, 0)]);
    const sAdj = gAdj.step(0.5, [
      mk(0, slotA, "CARD-A", "Alpha", 0.84, 0.3, 0, 0),
      mk(1, [205, 100, 100, 140], "CARD-B", "Beta", 0.86, 0.36, 1, 45),
    ]);
    expect(sAdj.byDetIndex.get(1)!.state).toBe("TENTATIVE");
    expect(sAdj.byDetIndex.get(1)!.lockedCardId).toBeNull();
  });

  it("emits removedTracks reasons, axis-rotation resets, and TableStateV2 snapshot fields", () => {
    const rotQuad = (cx: number, cy: number, w: number, h: number, deg: number): readonly [
      readonly [number, number],
      readonly [number, number],
      readonly [number, number],
      readonly [number, number],
    ] => {
      const rad = (deg * Math.PI) / 180;
      const ca = Math.cos(rad);
      const sa = Math.sin(rad);
      const hw = w * 0.5;
      const hh = h * 0.5;
      const pts = [
        [-hw, -hh],
        [hw, -hh],
        [hw, hh],
        [-hw, hh],
      ].map(([x, y]) => [cx + x! * ca - y! * sa, cy + x! * sa + y! * ca] as const);
      return [pts[0]!, pts[1]!, pts[2]!, pts[3]!];
    };
    const aabb = (q: ReturnType<typeof rotQuad>): readonly [number, number, number, number] => {
      const xs = q.map((p) => p[0]);
      const ys = q.map((p) => p[1]);
      const x0 = Math.min(...xs);
      const y0 = Math.min(...ys);
      return [x0, y0, Math.max(...xs) - x0, Math.max(...ys) - y0];
    };
    const mk = (
      detIndex: number,
      cid: string,
      q: ReturnType<typeof rotQuad>,
      cls = 0,
      accepted = true,
      look = 0,
    ): BoardObservation => ({
      detIndex,
      box: aabb(q),
      detScore: 0.95,
      cls,
      quad: q,
      orientation: look,
      topCandidates: [{ identity: cid, cardId: cid, name: cid, similarity: 0.9 }],
      top1Sim: 0.9,
      margin: 0.25,
      rawAccepted: accepted,
      glareFrac: 0,
      sharpness: 0.9,
      hazeContrast: 0.8,
      motionScore: 0,
    });

    const g = new BoardGraph({ emptyRemoveSec: 1.0, replacementClearSec: 0.5, settleFramesNeeded: 2 });
    const qUp = rotQuad(200, 200, 63, 88, 0);
    const qRot25 = rotQuad(200, 200, 63, 88, 25);

    const s0 = g.step(0, [mk(0, "CARD-1", qUp)]);
    const firstTrackId = s0.tracks[0]!.trackId;
    expect(s0.tracks[0]!.settledQuad).toEqual(qUp);
    expect(s0.tracks[0]!.observedLook).toBe(0);
    expect(s0.tracks[0]!.observedMatchesLock).toBe(true);

    const sMismatch = g.step(0.25, [mk(0, "OTHER-9", qUp, 0, false)]);
    expect(sMismatch.tracks[0]!.observedMatchesLock).toBe(false);

    const s1 = g.step(0.5, [mk(0, "CARD-1", qRot25)]);
    expect(s1.tracks[0]!.state).toBe("MOVING");
    expect(s1.tracks[0]!.settledQuad).toEqual(qUp);

    g.step(1.0, [mk(0, "CARD-1", qRot25)]);
    const s3 = g.step(1.5, [mk(0, "CARD-1", qRot25)]);
    expect(s3.tracks[0]!.state).toBe("VISIBLE");
    expect(s3.tracks[0]!.settledQuad).toEqual(qRot25);

    // Single-frame back flicker holds without face_hidden; second confirms face_hidden.
    const sf1 = g.step(2.0, [mk(0, "CARD-1", qRot25, 1, false)]);
    expect(sf1.removedTracks).toEqual([]);
    const sf2 = g.step(2.5, [mk(0, "CARD-1", qRot25, 1, false)]);
    expect(sf2.removedTracks.some((r) => r.trackId === firstTrackId && r.reason === "face_hidden")).toBe(true);

    // Replaced removal emits reason="replaced".
    const sr0 = g.step(3.0, [mk(0, "CARD-A", qUp)]);
    const repId = sr0.tracks[0]!.trackId;
    g.step(3.5, [mk(0, "CARD-B", qUp)]);
    const sr2 = g.step(4.2, [mk(0, "CARD-B", qUp)]);
    expect(sr2.removedTracks.some((r) => r.trackId === repId && r.reason === "replaced")).toBe(true);

    // Clear removal emits reason="clear"; discontinuity emits reason="discontinuity".
    const blank = solidFrame(640, 360, [0, 0, 0]);
    g.step(4.7, [], blank);
    const sc = g.step(6.0, [], blank);
    expect(sc.removedTracks.some((r) => r.reason === "clear")).toBe(true);

    const sd0 = g.step(6.5, [mk(0, "CARD-C", qUp)]);
    const sd1 = g.step(20.0, []);
    expect(sd1.discontinuity).toBe(true);
    expect(sd1.removedTracks.some((r) => r.trackId === sd0.tracks[0]!.trackId && r.reason === "discontinuity")).toBe(true);
  });
});
