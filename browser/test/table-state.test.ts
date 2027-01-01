// SPDX-License-Identifier: Apache-2.0
// Unit tests for pure browser Level 2 TableStateV2 reducer and quad angle helpers.

import { describe, expect, it } from "vitest";

import {
  type BoardStepResult,
  type RemovedTrackRecord,
  type TrackSnapshot,
} from "../src/board-graph.js";
import type { Quad } from "../src/boxes.js";
import { foldAngleDeg, quadAxisAngleDeg, roundHalfEven } from "../src/detector/quad.js";
import {
  SeatSpec,
  TABLE_EVENT_SCHEMA_VERSION,
  TableLayout,
  TableStateV2,
  axisPoseFoldDeg,
  circularDiffDeg,
  circularMeanDeg,
  classifyFoldedPose,
  eventsToJsonl,
  foldRelativeDeg,
  suggestLayout,
  validateNormalizedRect,
  validateTableLayout,
  validateTableStateConfig,
  wrapDeg180,
  type TableEventV2,
  type TableNormalizedRect,
} from "../src/table-state.js";

function rotatedQuad(cx: number, cy: number, w: number, h: number, deg: number): Quad {
  const rad = (deg * Math.PI) / 180;
  const ca = Math.cos(rad);
  const sa = Math.sin(rad);
  const hw = w * 0.5;
  const hh = h * 0.5;
  const local: ReadonlyArray<readonly [number, number]> = [
    [-hw, -hh],
    [hw, -hh],
    [hw, hh],
    [-hw, hh],
  ];
  const pts = local.map(([x, y]) => [cx + x * ca - y * sa, cy + x * sa + y * ca] as const);
  return [pts[0]!, pts[1]!, pts[2]!, pts[3]!];
}

function aabbOf(quad: Quad): readonly [number, number, number, number] {
  const xs = quad.map((p) => p[0]);
  const ys = quad.map((p) => p[1]);
  const x0 = Math.min(...xs);
  const y0 = Math.min(...ys);
  return [x0, y0, Math.max(...xs) - x0, Math.max(...ys) - y0];
}

interface SnapOpts {
  cardId?: string;
  name?: string;
  identity?: string | null;
  state?: TrackSnapshot["state"];
  cx?: number;
  cy?: number;
  w?: number;
  h?: number;
  angleDeg?: number;
  look?: number | null;
  confirmed?: boolean;
  matchesLock?: boolean;
  cls?: number;
  quad?: Quad | null;
  settledQuad?: Quad | null;
  occludedBy?: readonly string[];
  lockConfidence?: number;
}

function makeSnap(frameIndex: number, tSec: number, trackId: string, opts: SnapOpts = {}): TrackSnapshot {
  const cardId = opts.cardId ?? "OGN-001";
  const name = opts.name ?? "Alpha";
  const confirmed = opts.confirmed ?? true;
  const matchesLock = opts.matchesLock ?? true;
  const cx = opts.cx ?? 300;
  const cy = opts.cy ?? 540;
  const w = opts.w ?? 63;
  const h = opts.h ?? 88;
  const angleDeg = opts.angleDeg ?? 0;
  const q = opts.quad === undefined ? rotatedQuad(cx, cy, w, h, angleDeg) : opts.quad;
  const sq = opts.settledQuad === undefined ? rotatedQuad(cx, cy, w, h, angleDeg) : opts.settledQuad;
  const box = q ? aabbOf(q) : ([cx - w * 0.5, cy - h * 0.5, w, h] as const);
  const sbox = sq ? aabbOf(sq) : ([cx - w * 0.5, cy - h * 0.5, w, h] as const);
  const identity = opts.identity === undefined ? cardId : opts.identity;
  const state = opts.state ?? "VISIBLE";
  return {
    frameIndex,
    tSec,
    trackId,
    cls: opts.cls ?? 0,
    state,
    provenance: "observed",
    box,
    quad: q,
    occludedBy: opts.occludedBy ?? [],
    occludedByTrackIds: [],
    occlusionReasons: [],
    lockedCardId: confirmed ? cardId : null,
    lockedName: confirmed ? name : null,
    lockedIdentity: confirmed ? identity : null,
    lockConfidence: opts.lockConfidence ?? 0.91,
    rawConfidence: opts.lockConfidence ?? 0.91,
    confirmed,
    movingDebounced: state === "MOVING",
    rawTopId: matchesLock ? cardId : "OTHER-999",
    rawTopName: matchesLock ? name : "Other",
    rawAccepted: matchesLock,
    qualityScore: 0.95,
    overlapFrac: 0,
    motionScore: 0,
    propagatedBackward: false,
    detIndex: 0,
    settledBox: sbox,
    settledQuad: sq,
    observedLook: opts.look === undefined ? 0 : opts.look,
    observedMatchesLock: matchesLock,
  };
}

function makeStep(
  frameIndex: number,
  tSec: number,
  tracks: readonly TrackSnapshot[],
  opts?: { discontinuity?: boolean; removedTracks?: readonly RemovedTrackRecord[] },
): BoardStepResult {
  return {
    frameIndex,
    tSec,
    discontinuity: opts?.discontinuity ?? false,
    tracks,
    byDetIndex: new Map(),
    removedTracks: opts?.removedTracks ?? [],
  };
}

function removed(trackId: string, reason: RemovedTrackRecord["reason"], lastSeenT: number, cardId: string | null): RemovedTrackRecord {
  return { trackId, reason, lastSeenT, lockedCardId: cardId, lockedIdentity: cardId, cls: 0 };
}

describe("quad angle helpers (foldAngleDeg & quadAxisAngleDeg)", () => {
  it("handles null quad fallback, negative looks, positive zero, and -180 wrap", () => {
    expect([0, 1, 2, 3].map((k) => foldAngleDeg(null, k))).toEqual([0, 90, 180, -90]);
    expect(foldAngleDeg(null, -2)).toBe(180);
    expect(foldAngleDeg(null, -1)).toBe(-90);
    expect(foldAngleDeg(null, 1.9)).toBe(90);
    const zero = foldAngleDeg(rotatedQuad(100, 100, 63, 88, 0), 0);
    expect(zero).toBe(0);
    expect(Object.is(zero, 0)).toBe(true);
    expect(foldAngleDeg(rotatedQuad(100, 100, 63, 88, -180), 0)).toBe(180);
    expect(foldAngleDeg(rotatedQuad(100, 100, 63, 88, 180), 0)).toBe(180);
    expect(foldAngleDeg(rotatedQuad(100, 100, 63, 88, 90), 0)).toBe(90);
    expect(foldAngleDeg(rotatedQuad(100, 100, 63, 88, -90), 0)).toBe(-90);
    expect(foldAngleDeg(rotatedQuad(100, 100, 63, 88, 0), 1)).toBe(90);
    // Exact IEEE-754 binary float64 half-to-even rounding and post-round -180 -> 180 wrap.
    expect(foldAngleDeg(rotatedQuad(100, 100, 63, 88, 2.675), -1)).toBe(-87.33);
    expect(foldAngleDeg(rotatedQuad(100, 100, 63, 88, -2.675), 0)).toBe(-2.67);
    expect(foldAngleDeg(rotatedQuad(100, 100, 63, 88, 0.145), 0)).toBe(0.15);
    expect(foldAngleDeg(rotatedQuad(100, 100, 63, 88, -179.996), 0)).toBe(180);
    expect(roundHalfEven(2.675, 2)).toBe(2.67);
    expect(roundHalfEven(-2.675, 2)).toBe(-2.67);
    expect(roundHalfEven(0.005, 2)).toBe(0.01);
    expect(roundHalfEven(-0.005, 2)).toBe(-0.01);
    expect(roundHalfEven(0.015, 2)).toBe(0.01);
    expect(roundHalfEven(0.025, 2)).toBe(0.03);
    expect(roundHalfEven(1.555, 2)).toBe(1.55);
    expect(roundHalfEven(0.90055, 4)).toBe(0.9005);
    expect(roundHalfEven(1.23465, 4)).toBe(1.2347);
    expect(roundHalfEven(-179.985, 2)).toBe(-179.99);
    expect(roundHalfEven(0.0005, 3)).toBe(0.001);
    expect(roundHalfEven(-0.0025, 3)).toBe(-0.003);
    expect(roundHalfEven(Number.POSITIVE_INFINITY, 2)).toBe(Number.POSITIVE_INFINITY);
    expect(Number.isNaN(roundHalfEven(Number.NaN, 2))).toBe(true);
  });

  it("computes unsigned long-edge axis angles in [0, 180)", () => {
    expect(quadAxisAngleDeg(rotatedQuad(100, 100, 63, 88, 0))).toBeCloseTo(90, 4);
    expect(quadAxisAngleDeg(rotatedQuad(100, 100, 63, 88, 180))).toBeCloseTo(90, 4);
    expect(quadAxisAngleDeg(rotatedQuad(100, 100, 63, 88, 90))).toBeCloseTo(0, 4);
    expect(quadAxisAngleDeg(rotatedQuad(100, 100, 63, 88, 25))).toBeCloseTo(115, 4);
  });
});

describe("TableStateV2 angle, layout, and config validation helpers", () => {
  it("wraps, averages, folds, and classifies poses identically to Python", () => {
    expect(wrapDeg180(-180)).toBe(180);
    expect(Object.is(wrapDeg180(-0), 0)).toBe(true);
    expect(circularMeanDeg([179, -179])).toBeCloseTo(180, 4);
    expect(circularDiffDeg(179, -179)).toBeCloseTo(2, 4);
    expect(foldRelativeDeg(-120)).toBeCloseTo(60, 4);
    expect(axisPoseFoldDeg(90, "horizontal")).toBeCloseTo(0, 4);
    expect(axisPoseFoldDeg(90, "vertical")).toBeCloseTo(90, 4);
    expect(classifyFoldedPose(55, "parallel")).toBe("sideways");
    expect(classifyFoldedPose(45, "sideways")).toBe("sideways");
    expect(classifyFoldedPose(35, "sideways")).toBe("parallel");
    expect(classifyFoldedPose(45, "parallel")).toBe("parallel");
  });

  it("validates layouts, rects, seats, and TableStateConfig strictly", () => {
    expect(validateTableLayout("2p_lr_upright")).toBe("2p_lr_upright");
    expect(() => validateTableLayout("unknown_mode")).toThrow(RangeError);
    expect(() => TableLayout.preset("4p_quadrants")).toThrow(RangeError);
    expect(validateNormalizedRect([0.5, 0.5, 0.8, 0.8])).toEqual([0.5, 0.5, 0.5, 0.5]);
    expect(() => validateNormalizedRect([1.0, 0.0, 0.2, 0.2])).toThrow(RangeError);
    expect(() => validateNormalizedRect([0.1, 0.1, Number.NaN, 0.2])).toThrow(RangeError);
    expect(() => new SeatSpec("A", Number.NaN, [0, 0, 0.5, 1])).toThrow(RangeError);
    expect(() => new SeatSpec("", 0, [0, 0, 0.5, 1])).toThrow(RangeError);

    const badConfigs: Record<string, unknown>[] = [
      { sessionId: "" },
      { angleAgreeDeg: Number.POSITIVE_INFINITY },
      { moveDistShortEdges: Number.NaN },
      { moveAgreeShortEdges: 0 },
      { untapFoldDeg: 60, tapFoldDeg: 55 },
      { settleFramesNeeded: 1 },
      { settleFramesNeeded: 2.5 },
      { hudBorderFrac: 0.5 },
      { hudBorderAreaMult: 1.0 },
      { hudGlobalAreaMult: Number.POSITIVE_INFINITY },
      { hudMinTracks: 0 },
      { reidEnabled: "yes" },
      { reidMaxAgeSec: -0.1 },
      { reidMaxAgeSec: Number.NaN },
      { reidMaxRetired: -1 },
      { reidMaxRetired: true },
      { handProximityMargin: 0.6 },
      { handProximityWindowSec: -1 },
      { discardSpotRadiusShortEdges: 0 },
      { discardMinReplacements: 1 },
      { discardMinReplacements: false },
      { discardConfirmWindowSec: 0 },
      { discardConfirmWindowSec: Number.NaN },
      { discardStaleSec: -1 },
      { discardStaleSec: Number.POSITIVE_INFINITY },
      { emitSnapshots: "true" },
    ];
    for (const bad of badConfigs) {
      expect(() => validateTableStateConfig(bad)).toThrow(RangeError);
    }
    // Explicit undefined optional properties fall back to defaults instead of throwing.
    expect(validateTableStateConfig({ reidMaxAgeSec: undefined, sessionId: undefined })).toMatchObject({
      reidMaxAgeSec: 6.0,
      sessionId: "session-1",
    });
  });
});

describe("TableStateV2 layouts, hysteresis, moves, HUD, and suggestLayout", () => {
  it("evaluates 2p_lr, 2p_lr_upright, 2p_tb, solo, and unset presets", () => {
    const frameSize: readonly [number, number] = [1920, 1080];

    const lru = new TableStateV2(TableLayout.preset("2p_lr_upright"));
    const lruSnaps = [
      makeSnap(0, 0, "trk_1", { cx: 380, cy: 540, angleDeg: 0 }),
      makeSnap(0, 0, "trk_2", { cx: 380, cy: 740, angleDeg: 90 }),
      makeSnap(0, 0, "trk_3", { cx: 1500, cy: 540, angleDeg: 180 }),
      makeSnap(0, 0, "trk_4", { cx: 1500, cy: 740, angleDeg: -90 }),
      makeSnap(0, 0, "trk_5", { cx: 960, cy: 540, angleDeg: 0 }),
    ];
    lru.step(makeStep(0, 0, lruSnaps), { frameSize });
    const resLru = lru.step(makeStep(1, 0.5, lruSnaps), { frameSize });
    const byLru = new Map(resLru.cards.map((c) => [c.trackId, c]));
    expect(byLru.get("trk_1")).toMatchObject({ seat: "A", tapped: false, pose: "parallel" });
    expect(byLru.get("trk_2")).toMatchObject({ seat: "A", tapped: true, pose: "sideways" });
    expect(byLru.get("trk_3")).toMatchObject({ seat: "B", tapped: false, pose: "parallel" });
    expect(byLru.get("trk_4")).toMatchObject({ seat: "B", tapped: true, pose: "sideways" });
    expect(byLru.get("trk_5")).toMatchObject({ seat: null, tapped: null, pose: "parallel" });

    const lr = new TableStateV2(TableLayout.preset("2p_lr"));
    const lrSnaps = [
      makeSnap(0, 0, "trk_lr_a", { cx: 380, cy: 540, angleDeg: 90 }),
      makeSnap(0, 0, "trk_lr_mid", { cx: 960, cy: 540, angleDeg: 0 }),
    ];
    lr.step(makeStep(0, 0, lrSnaps), { frameSize });
    const resLr = lr.step(makeStep(1, 0.5, lrSnaps), { frameSize });
    const byLr = new Map(resLr.cards.map((c) => [c.trackId, c]));
    expect(byLr.get("trk_lr_a")).toMatchObject({ seat: "A", tapped: false, pose: "parallel" });
    expect(byLr.get("trk_lr_mid")).toMatchObject({ seat: null, tapped: null, pose: "sideways" });

    const tb = new TableStateV2(TableLayout.preset("2p_tb"));
    const tbSnaps = [
      makeSnap(0, 0, "trk_tb_top", { cx: 600, cy: 200, angleDeg: 180 }),
      makeSnap(0, 0, "trk_tb_bot", { cx: 600, cy: 880, angleDeg: 0 }),
    ];
    tb.step(makeStep(0, 0, tbSnaps), { frameSize });
    const resTb = tb.step(makeStep(1, 0.5, tbSnaps), { frameSize });
    const byTb = new Map(resTb.cards.map((c) => [c.trackId, c]));
    expect(byTb.get("trk_tb_top")).toMatchObject({ seat: "A", tapped: false });
    expect(byTb.get("trk_tb_bot")).toMatchObject({ seat: "B", tapped: false });

    const unset = new TableStateV2(TableLayout.preset("unset"));
    const unsetSnap = [makeSnap(0, 0, "trk_unset", { cx: 960, cy: 540, angleDeg: 0 })];
    unset.step(makeStep(0, 0, unsetSnap), { frameSize });
    const resUnset = unset.step(makeStep(1, 0.5, unsetSnap), { frameSize });
    expect(resUnset.cards[0]).toMatchObject({
      seat: null,
      relativeAngleDeg: null,
      pose: "unknown",
      tapped: null,
    });
  });

  it("enforces deadband hysteresis, freezes held poses, and emits card.turned / card.moved", () => {
    const reducer = new TableStateV2(TableLayout.preset("solo"));
    const frameSize: readonly [number, number] = [1280, 720];
    const events: TableEventV2[] = [];
    const push = (idx: number, deg: number, state: TrackSnapshot["state"] = "VISIBLE", matches = true, cx = 300) => {
      const res = reducer.step(
        makeStep(idx, idx * 0.5, [makeSnap(idx, idx * 0.5, "trk_pose", { cx, angleDeg: deg, state, matchesLock: matches })]),
        { frameSize },
      );
      events.push(...res.events);
      return res.cards[0]!;
    };

    expect(push(0, 0).pose).toBe("unknown");
    expect(push(1, 0)).toMatchObject({ angleDeg: 0, pose: "parallel", tapped: false, settled: true });
    // Single-frame glitch ignored.
    expect(push(2, 90)).toMatchObject({ angleDeg: 0, pose: "parallel", tapped: false });
    expect(push(3, 0)).toMatchObject({ angleDeg: 0, pose: "parallel", tapped: false });
    // MOVING / OCCLUDED / mismatch strictly hold pose.
    expect(push(4, 90, "MOVING", true, 900)).toMatchObject({ angleDeg: 0, pose: "parallel", held: true, settled: false });
    expect(push(5, 90, "OCCLUDED_BY", true, 900)).toMatchObject({ angleDeg: 0, pose: "parallel", held: true });
    expect(push(6, 90, "VISIBLE", false, 900)).toMatchObject({ angleDeg: 0, pose: "parallel", held: true });
    // Two clean frames at 88/90 tap once.
    expect(push(7, 88).pose).toBe("parallel");
    expect(push(8, 90)).toMatchObject({ angleDeg: 89, pose: "sideways", tapped: true });
    expect(events.filter((e) => e.kind === "card.turned")).toHaveLength(1);
    // Deadband holds sideways.
    push(9, 45);
    expect(push(10, 45)).toMatchObject({ angleDeg: 45, pose: "sideways", tapped: true });
    expect(events.filter((e) => e.kind === "card.turned")).toHaveLength(1);
    // Untap at <= 35.
    push(11, 20);
    expect(push(12, 20)).toMatchObject({ angleDeg: 20, pose: "parallel", tapped: false });
    expect(events.filter((e) => e.kind === "card.turned")).toHaveLength(2);
    // Move far right and settle twice.
    push(13, 20, "VISIBLE", true, 900);
    expect(events.filter((e) => e.kind === "card.moved")).toHaveLength(0);
    push(14, 20, "VISIBLE", true, 900);
    expect(events.filter((e) => e.kind === "card.moved")).toHaveLength(1);
  });

  it("flags oversized border HUD cards non-destructively and drives suggestLayout", () => {
    const r = new TableStateV2(TableLayout.preset("unset"));
    const frameSize: readonly [number, number] = [1920, 1080];
    const snaps = [
      makeSnap(0, 0, "left_1", { cardId: "left_card_1", cx: 300, cy: 300, angleDeg: 90 }),
      makeSnap(0, 0, "left_2", { cardId: "left_card_2", cx: 300, cy: 500, angleDeg: 90 }),
      makeSnap(0, 0, "left_3", { cardId: "left_card_3", cx: 300, cy: 700, angleDeg: 90 }),
      makeSnap(0, 0, "right_1", { cardId: "right_card_1", cx: 1400, cy: 300, angleDeg: -90 }),
      makeSnap(0, 0, "right_2", { cardId: "right_card_2", cx: 1400, cy: 500, angleDeg: -90 }),
      makeSnap(0, 0, "right_3", { cardId: "right_card_3", cx: 1400, cy: 700, angleDeg: -90 }),
      makeSnap(0, 0, "hud_card", { cardId: "hud_card_1", cx: 1760, cy: 200, w: 126, h: 176, angleDeg: 0 }),
    ];
    r.step(makeStep(0, 0, snaps), { frameSize });
    const res = r.step(makeStep(1, 0.5, snaps), { frameSize });
    const byCid = new Map(res.cards.map((c) => [c.cardId, c]));
    expect(byCid.get("hud_card_1")?.suspectOverlay).toBe(true);
    expect(byCid.get("left_card_1")?.suspectOverlay).toBe(false);
    expect(res.cards).toHaveLength(7);

    const sugg = r.suggestLayout({ hands: [[0.0, 0.4, 0.1, 0.2]] });
    expect(sugg).not.toBeNull();
    expect(sugg?.layout).toBe("2p_lr");
    expect(sugg?.overallPurity).toBe(1);
    expect(sugg?.handBorderCue).toBe("2p_lr");

    // Low-voter and ambiguous boards return null.
    expect(suggestLayout(res.cards.slice(0, 4))).toBeNull();
    expect(r.snapshot().frameCount).toBe(2);
    expect(r.activeCards).toHaveLength(7);
  });

  it("emits roi_excluded, face_hidden, card.identified, and canonical sorted-key JSONL", () => {
    const r = new TableStateV2(
      TableLayout.preset("solo", { excludeRects: [[0.6, 0.6, 0.3, 0.3]] }),
      { sessionId: "unit-session" },
    );
    const frameSize: readonly [number, number] = [1000, 1000];
    const r0 = r.step(
      makeStep(0, 0, [
        makeSnap(0, 0, "table_card", { cardId: "TBL", cx: 200, cy: 200 }),
        makeSnap(0, 0, "pip_card", { cardId: "PIP", cx: 750, cy: 750 }),
        makeSnap(0, 0, "flip_card", { cardId: "FLP", cx: 300, cy: 200 }),
      ]),
      { frameSize },
    );
    expect(r0.cards.map((c) => c.cardId)).toEqual(["TBL", "FLP"]);
    const r1 = r.step(
      makeStep(1, 0.5, [
        makeSnap(1, 0.5, "table_card", { cardId: "TBL-NEW", name: "Renamed", cx: 200, cy: 200 }),
        makeSnap(1, 0.5, "flip_card", { cardId: "FLP", cx: 300, cy: 200, confirmed: false, cls: 1, matchesLock: false }),
      ]),
      { frameSize },
    );
    expect(r1.events.some((e) => e.kind === "card.identified" && e.payload.toCardId === "TBL-NEW")).toBe(true);
    expect(r1.events.some((e) => e.kind === "card.left" && e.payload.reason === "face_hidden")).toBe(true);
    const r2 = r.step(
      makeStep(2, 1.0, [makeSnap(2, 1.0, "table_card", { cardId: "TBL-NEW", name: "Renamed", cx: 750, cy: 750 })]),
      { frameSize },
    );
    expect(r2.events.some((e) => e.kind === "card.left" && e.payload.reason === "roi_excluded")).toBe(true);

    const jsonl = eventsToJsonl([...r0.events, ...r1.events, ...r2.events]);
    expect(jsonl.endsWith("\n")).toBe(true);
    expect(eventsToJsonl([])).toBe("");
    const first = JSON.parse(jsonl.split("\n")[0]!) as Record<string, unknown>;
    expect(first.schemaVersion).toBe(TABLE_EVENT_SCHEMA_VERSION);
    expect(Object.keys(first)).toEqual([...Object.keys(first)].sort());
    // Arrays containing undefined serialize undefined slots as null (valid JSON).
    const arrayEv: TableEventV2 = {
      schemaVersion: TABLE_EVENT_SCHEMA_VERSION,
      sessionId: "unit-session",
      epoch: 1,
      seq: 1,
      frame: 0,
      tMs: 0,
      kind: "table.snapshot",
      payload: { items: [1, undefined, 2], nested: { keep: true, drop: undefined } },
    };
    const serialized = eventsToJsonl([arrayEv]).trim();
    expect(JSON.parse(serialized).payload).toEqual({ items: [1, null, 2], nested: { keep: true } });
  });
});

describe("TableStateV2 cross-track re-ID, hand proximity, discard decay, and epoch purges", () => {
  const frameSize: readonly [number, number] = [1000, 1000];

  it("relinks fast drags across tracks and refuses duplicate ratio/margin/simultaneous ambiguity", () => {
    const lr = new TableStateV2(TableLayout.preset("2p_lr"));
    lr.step(makeStep(0, 0, [makeSnap(0, 0, "drag_1", { cardId: "OGN-001", cx: 200, cy: 500, angleDeg: 90 })]), { frameSize });
    lr.step(
      makeStep(1, 0.5, [], { removedTracks: [removed("drag_1", "clear", 0, "OGN-001")] }),
      { frameSize },
    );
    const relink = lr.step(
      makeStep(2, 2.0, [makeSnap(2, 2.0, "drag_2", { cardId: "OGN-001", cx: 800, cy: 500, angleDeg: -90 })]),
      { frameSize },
    );
    const ent = relink.events.find((e) => e.kind === "card.entered")!;
    const mov = relink.events.find((e) => e.kind === "card.moved")!;
    expect(ent.payload).toMatchObject({
      relinked: true,
      fromTrackId: "drag_1",
      previousInstanceId: "1:1",
      gapMs: 1500,
      transition: "board_to_board",
    });
    expect(mov.payload).toMatchObject({
      relinked: true,
      fromSeat: "A",
      toSeat: "B",
      gapMs: 1500,
      transition: "board_to_board",
    });

    // Margin fails (0.04 < 0.05) even though ratio passes (0.0 <= 0.02).
    const marginGuard = new TableStateV2(TableLayout.preset("solo"));
    marginGuard.step(
      makeStep(0, 0, [
        makeSnap(0, 0, "margin_1", { cardId: "DUP", cx: 200, cy: 500 }),
        makeSnap(0, 0, "margin_2", { cardId: "DUP", cx: 240, cy: 500 }),
      ]),
      { frameSize },
    );
    marginGuard.step(
      makeStep(1, 0.5, [], {
        removedTracks: [
          removed("margin_1", "clear", 0, "DUP"),
          removed("margin_2", "clear", 0, "DUP"),
        ],
      }),
      { frameSize },
    );
    const rMargin = marginGuard.step(
      makeStep(2, 1.0, [makeSnap(2, 1.0, "margin_3", { cardId: "DUP", cx: 200, cy: 500 })]),
      { frameSize },
    );
    expect(rMargin.events.some((e) => e.kind === "card.moved")).toBe(false);

    // Ratio fails (0.25 > 0.5 * 0.35 = 0.175) even though margin passes (0.10 >= 0.05).
    const ratioGuard = new TableStateV2(TableLayout.preset("solo"));
    ratioGuard.step(
      makeStep(0, 0, [
        makeSnap(0, 0, "ratio_1", { cardId: "DUP", cx: 250, cy: 500 }),
        makeSnap(0, 0, "ratio_2", { cardId: "DUP", cx: 150, cy: 500 }),
      ]),
      { frameSize },
    );
    ratioGuard.step(
      makeStep(1, 0.5, [], {
        removedTracks: [
          removed("ratio_1", "clear", 0, "DUP"),
          removed("ratio_2", "clear", 0, "DUP"),
        ],
      }),
      { frameSize },
    );
    const rRatio = ratioGuard.step(
      makeStep(2, 1.0, [makeSnap(2, 1.0, "ratio_3", { cardId: "DUP", cx: 500, cy: 500 })]),
      { frameSize },
    );
    expect(rRatio.events.some((e) => e.kind === "card.moved")).toBe(false);

    // Simultaneous arrivals competing for one retired record both refuse to relink.
    const comp = new TableStateV2(TableLayout.preset("solo"));
    comp.step(makeStep(0, 0, [makeSnap(0, 0, "comp_1", { cardId: "DUP", cx: 200, cy: 500 })]), { frameSize });
    comp.step(makeStep(1, 0.5, [], { removedTracks: [removed("comp_1", "clear", 0, "DUP")] }), { frameSize });
    const rComp = comp.step(
      makeStep(2, 1.0, [
        makeSnap(2, 1.0, "comp_2", { cardId: "DUP", cx: 220, cy: 500 }),
        makeSnap(2, 1.0, "comp_3", { cardId: "DUP", cx: 780, cy: 500 }),
      ]),
      { frameSize },
    );
    expect(rComp.events.some((e) => e.kind === "card.moved")).toBe(false);
  });

  it("handles discard confirm window, stale decay, discard-spot guards, and hand windows", () => {
    const handLane: TableNormalizedRect = [0.45, 0.44, 0.1, 0.12];
    const r = new TableStateV2(TableLayout.preset("solo"));

    // First replacement at t=3.5s, second at t=100.0s (gap 96.5s: > 90s confirm window, < 300s stale).
    // Must NOT confirm the discard spot.
    r.step(makeStep(0, 0, [makeSnap(0, 0, "lane_1", { cardId: "CARD-1", cx: 500, cy: 500 })]), { frameSize });
    const rep1 = r.step(
      makeStep(1, 3.5, [makeSnap(1, 3.5, "lane_2", { cardId: "CARD-2", cx: 500, cy: 500 })], {
        removedTracks: [removed("lane_1", "replaced", 0, "CARD-1")],
      }),
      { frameSize },
    );
    expect(rep1.events.find((e) => e.kind === "card.left")?.payload.transition).toBeUndefined();

    const repAfterConfirmWindow = r.step(
      makeStep(2, 100.0, [makeSnap(2, 100.0, "lane_3", { cardId: "CARD-3", cx: 500, cy: 500 })], {
        removedTracks: [removed("lane_2", "replaced", 3.5, "CARD-2")],
      }),
      { frameSize },
    );
    expect(repAfterConfirmWindow.events.find((e) => e.kind === "card.left")?.payload.transition).toBeUndefined();

    const handEnter = r.step(
      makeStep(3, 100.5, [
        makeSnap(3, 100.5, "lane_3", { cardId: "CARD-3", cx: 500, cy: 500 }),
        makeSnap(3, 100.5, "lane_hand", { cardId: "CARD-4", cx: 500, cy: 500 }),
      ]),
      { frameSize, hands: [handLane] },
    );
    expect(handEnter.events.find((e) => e.kind === "card.entered")?.payload.transition).toBe("hand_to_board");

    // Second distinct replacement within 90s confirms discard spot.
    const conf = r.step(
      makeStep(4, 120.0, [
        makeSnap(4, 120.0, "lane_hand", { cardId: "CARD-4", cx: 500, cy: 500 }),
        makeSnap(4, 120.0, "lane_5", { cardId: "CARD-5", cx: 500, cy: 500 }),
      ], { removedTracks: [removed("lane_3", "replaced", 100.5, "CARD-3")] }),
      { frameSize },
    );
    expect(conf.events.find((e) => e.kind === "card.left")?.payload.transition).toBe("board_to_discard");

    // Fresh non-relinked card entering on a confirmed discard spot under a hand suppresses hand_to_board.
    const freshOnDiscard = r.step(
      makeStep(5, 121.0, [
        makeSnap(5, 121.0, "lane_hand", { cardId: "CARD-4", cx: 500, cy: 500 }),
        makeSnap(5, 121.0, "lane_5", { cardId: "CARD-5", cx: 500, cy: 500 }),
        makeSnap(5, 121.0, "lane_fresh_discard", { cardId: "CARD-FRESH", cx: 500, cy: 500 }),
      ]),
      { frameSize, hands: [handLane] },
    );
    expect(
      freshOnDiscard.events.find((e) => e.kind === "card.entered" && e.payload.cardId === "CARD-FRESH")?.payload
        .transition,
    ).toBeUndefined();

    // Discard-to-discard relink moving 0.65 short edges inside the confirmed discard radius (0.75)
    // emits board_to_board instead of board_to_discard.
    r.step(
      makeStep(6, 122.0, [
        makeSnap(6, 122.0, "lane_5", { cardId: "CARD-5", cx: 500, cy: 500 }),
        makeSnap(6, 122.0, "lane_fresh_discard", { cardId: "CARD-FRESH", cx: 500, cy: 500 }),
      ], { removedTracks: [removed("lane_hand", "clear", 121.0, "CARD-4")] }),
      { frameSize },
    );
    const discardToDiscard = r.step(
      makeStep(7, 122.5, [
        makeSnap(7, 122.5, "lane_5", { cardId: "CARD-5", cx: 500, cy: 500 }),
        makeSnap(7, 122.5, "lane_fresh_discard", { cardId: "CARD-FRESH", cx: 500, cy: 500 }),
        makeSnap(7, 122.5, "lane_hand_shift", { cardId: "CARD-4", cx: 540.95, cy: 500 }),
      ]),
      { frameSize },
    );
    const d2dMove = discardToDiscard.events.find((e) => e.kind === "card.moved");
    expect(d2dMove?.payload.relinked).toBe(true);
    expect(d2dMove?.payload.transition).toBe("board_to_board");

    // In-place timeout relink on the confirmed discard spot does NOT claim board_to_discard.
    r.step(
      makeStep(8, 125.0, [
        makeSnap(8, 125.0, "lane_5", { cardId: "CARD-5", cx: 500, cy: 500 }),
        makeSnap(8, 125.0, "lane_fresh_discard", { cardId: "CARD-FRESH", cx: 500, cy: 500 }),
      ], {
        removedTracks: [removed("lane_hand_shift", "timeout", 122.5, "CARD-4")],
      }),
      { frameSize, hands: [handLane] },
    );
    const inplace = r.step(
      makeStep(9, 126.0, [
        makeSnap(9, 126.0, "lane_5", { cardId: "CARD-5", cx: 500, cy: 500 }),
        makeSnap(9, 126.0, "lane_fresh_discard", { cardId: "CARD-FRESH", cx: 500, cy: 500 }),
        makeSnap(9, 126.0, "lane_hand_back", { cardId: "CARD-4", cx: 541.5, cy: 500.5 }),
      ]),
      { frameSize },
    );
    expect(inplace.events.find((e) => e.kind === "card.entered")?.payload.transition).toBeUndefined();
    expect(inplace.events.find((e) => e.kind === "card.moved")?.payload.transition).toBeUndefined();

    // After > 300s idle from last replacement (t=120.0 -> t=421.0), confirmed spot decays.
    const afterStale = r.step(
      makeStep(10, 421.0, [
        makeSnap(10, 421.0, "lane_5", { cardId: "CARD-5", cx: 500, cy: 500 }),
        makeSnap(10, 421.0, "lane_fresh_discard", { cardId: "CARD-FRESH", cx: 500, cy: 500 }),
        makeSnap(10, 421.0, "lane_hand_back", { cardId: "CARD-4", cx: 541.5, cy: 500.5 }),
        makeSnap(10, 421.0, "lane_after", { cardId: "CARD-6", cx: 500, cy: 500 }),
      ]),
      { frameSize, hands: [handLane] },
    );
    expect(afterStale.events.find((e) => e.kind === "card.entered")?.payload.transition).toBe("hand_to_board");

    // Hand pickup fires within 2.0s window and expires beyond it.
    const hw = new TableStateV2(TableLayout.preset("solo"));
    hw.step(makeStep(0, 0, [makeSnap(0, 0, "pickup_1", { cardId: "pickup_card_1", cx: 500, cy: 500 })]), {
      frameSize,
      hands: [handLane],
    });
    const pickOk = hw.step(
      makeStep(1, 1.5, [], { removedTracks: [removed("pickup_1", "clear", 0, "pickup_card_1")] }),
      { frameSize },
    );
    expect(pickOk.events.find((e) => e.kind === "card.left")?.payload.transition).toBe("hand_pickup");

    hw.step(makeStep(2, 2.0, [makeSnap(2, 2.0, "pickup_2", { cardId: "pickup_card_2", cx: 500, cy: 500 })]), {
      frameSize,
      hands: [handLane],
    });
    const pickLate = hw.step(
      makeStep(3, 5.0, [], { removedTracks: [removed("pickup_2", "clear", 2.0, "pickup_card_2")] }),
      { frameSize },
    );
    expect(pickLate.events.find((e) => e.kind === "card.left")?.payload.transition).toBeUndefined();
  });

  it("purges retired pool and discard spots on discontinuity, reset, and setLayout", () => {
    const handAtDisc: TableNormalizedRect = [0.8, 0.64, 0.1, 0.12];
    const r = new TableStateV2(TableLayout.preset("solo"));

    const seedDiscard = (baseFrame: number, baseT: number, prefix: string) => {
      r.step(
        makeStep(baseFrame, baseT, [
          makeSnap(baseFrame, baseT, `${prefix}_keep`, { cardId: "KEEP", cx: 200, cy: 200 }),
          makeSnap(baseFrame, baseT, `${prefix}_a`, { cardId: `${prefix}_DA`, cx: 850, cy: 700 }),
        ]),
        { frameSize },
      );
      r.step(
        makeStep(baseFrame + 1, baseT + 0.5, [makeSnap(baseFrame + 1, baseT + 0.5, `${prefix}_b`, { cardId: `${prefix}_DB`, cx: 850, cy: 700 })], {
          removedTracks: [
            removed(`${prefix}_keep`, "clear", baseT, "KEEP"),
            removed(`${prefix}_a`, "replaced", baseT, `${prefix}_DA`),
          ],
        }),
        { frameSize },
      );
      r.step(
        makeStep(baseFrame + 2, baseT + 1.0, [makeSnap(baseFrame + 2, baseT + 1.0, `${prefix}_c`, { cardId: `${prefix}_DC`, cx: 850, cy: 700 })], {
          removedTracks: [removed(`${prefix}_b`, "replaced", baseT + 0.5, `${prefix}_DB`)],
        }),
        { frameSize },
      );
    };

    seedDiscard(0, 0, "ep1");
    const rDisc = r.step(
      makeStep(
        3,
        1.5,
        [
          makeSnap(3, 1.5, "ep2_keep", { cardId: "KEEP", cx: 210, cy: 200 }),
          makeSnap(3, 1.5, "ep2_d", { cardId: "DD", cx: 850, cy: 700 }),
        ],
        { discontinuity: true },
      ),
      { frameSize, hands: [handAtDisc] },
    );
    expect(rDisc.epoch).toBe(2);
    expect(rDisc.events.some((e) => e.kind === "card.moved")).toBe(false);
    expect(
      rDisc.events.find((e) => e.kind === "card.entered" && e.payload.cardId === "DD")?.payload.transition,
    ).toBe("hand_to_board");

    seedDiscard(4, 2.0, "ep2");
    r.reset({ tSec: 3.5 });
    const rReset = r.step(
      makeStep(7, 4.0, [
        makeSnap(7, 4.0, "ep3_keep", { cardId: "KEEP", cx: 210, cy: 200 }),
        makeSnap(7, 4.0, "ep3_d", { cardId: "DE", cx: 850, cy: 700 }),
      ]),
      { frameSize, hands: [handAtDisc] },
    );
    expect(rReset.epoch).toBe(3);
    expect(rReset.events.some((e) => e.kind === "card.moved")).toBe(false);
    expect(
      rReset.events.find((e) => e.kind === "card.entered" && e.payload.cardId === "DE")?.payload.transition,
    ).toBe("hand_to_board");

    seedDiscard(8, 4.5, "ep3");
    // Equal layout does NOT bump epoch.
    const sameEv = r.setLayout(TableLayout.preset("solo"), { tSec: 5.8 });
    expect(sameEv.epoch).toBe(3);
    // Changing layout bumps epoch and clears retired/discard state.
    const layEv = r.setLayout(TableLayout.preset("2p_lr"), { tSec: 6.0 });
    expect(layEv.epoch).toBe(4);
    const rLay = r.step(
      makeStep(11, 6.5, [makeSnap(11, 6.5, "ep4_d", { cardId: "DF", cx: 850, cy: 700 })]),
      { frameSize, hands: [handAtDisc] },
    );
    expect(
      rLay.events.find((e) => e.kind === "card.entered" && e.payload.cardId === "DF")?.payload.transition,
    ).toBe("hand_to_board");
  });
});
