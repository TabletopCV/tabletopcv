// SPDX-License-Identifier: Apache-2.0
// Tests for opt-in BoardGraph integration in CardAppearanceScanner (mirrors tests/test_scanner.py).

import { describe, expect, it } from "vitest";

import type { EmbeddingBank } from "../src/bank.js";
import type { Candidate } from "../src/boxes.js";
import type { Frame, FrameDetector } from "../src/detector/detector.js";
import type { BatchEmbedder } from "../src/embedder.js";
import { BoardGraph } from "../src/board-graph.js";
import { Pipeline } from "../src/pipeline.js";
import { CardAppearanceScanner } from "../src/scanner.js";

function unitVec(a: number, b: number, c: number, d: number): [number, number, number, number] {
  const n = Math.hypot(a, b, c, d);
  return [a / n, b / n, c / n, d / n];
}

function makeBank(): { bank: EmbeddingBank; names: Map<string, string> } {
  const vA = unitVec(1, 0, 0, 0);
  const vAP = unitVec(0.95, 0.3122499, 0, 0);
  const vB = unitVec(0, 1, 0, 0);
  const vC = unitVec(0, 0, 1, 0);
  const bank: EmbeddingBank = {
    version: 1,
    model: "test-model",
    dim: 4,
    tau: 0.62,
    preprocessing: "full128",
    ids: ["CARD-A", "CARD-A-P", "CARD-B", "CARD-C"],
    matrix: new Float32Array([...vA, ...vAP, ...vB, ...vC]),
  };
  const names = new Map([
    ["CARD-A", "Alpha"],
    ["CARD-A-P", "Alpha"],
    ["CARD-B", "Beta"],
    ["CARD-C", "Gamma"],
  ]);
  return { bank, names };
}

function texturedCardFrame(
  opts: {
    width?: number;
    height?: number;
    cardBox?: readonly [number, number, number, number];
    handBox?: readonly [number, number, number, number] | null;
    showCard?: boolean;
    bg?: number;
  } = {},
): Frame {
  const width = opts.width ?? 160;
  const height = opts.height ?? 120;
  const [cx, cy, cw, ch] = opts.cardBox ?? [20, 20, 40, 60];
  const showCard = opts.showCard ?? true;
  const bg = opts.bg ?? 20;
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    data[i * 4] = bg;
    data[i * 4 + 1] = bg;
    data[i * 4 + 2] = bg;
    data[i * 4 + 3] = 255;
  }
  if (showCard) {
    for (let y = 0; y < ch; y++) {
      for (let x = 0; x < cw; x++) {
        const v = (Math.floor(x / 4) + Math.floor(y / 4)) % 2 === 0 ? 190 : 40;
        const p = ((cy + y) * width + (cx + x)) * 4;
        data[p] = v;
        data[p + 1] = v;
        data[p + 2] = v;
        data[p + 3] = 255;
      }
    }
  }
  if (opts.handBox) {
    const [hx, hy, hw, hh] = opts.handBox;
    for (let y = hy; y < hy + hh; y++) {
      for (let x = hx; x < hx + hw; x++) {
        const p = (y * width + x) * 4;
        data[p] = 180;
        data[p + 1] = 130;
        data[p + 2] = 100;
        data[p + 3] = 255;
      }
    }
  }
  return { data, width, height };
}

function mkCand(x: number, y: number, w: number, h: number, cls = 0, score = 0.95): Candidate {
  return {
    aabb: { x, y, width: w, height: h },
    rect: { cx: x + w / 2, cy: y + h / 2, w, h, angle: 0 },
    score,
    cls,
  };
}

function makeScheduledPipeline(
  detSchedule: Candidate[][],
  embSchedule: Array<[number, number, number, number]>,
): { pipeline: Pipeline; getDetectCalls: () => number } {
  const { bank, names } = makeBank();
  let detCalls = 0;
  let embCalls = 0;
  const detector: FrameDetector = {
    lastTimings: null,
    async propose() {
      const idx = detCalls++;
      return detSchedule[Math.min(idx, detSchedule.length - 1)] ?? [];
    },
  };
  const embedder: BatchEmbedder = {
    async embedBatch(_batch, count) {
      const v = embSchedule[Math.min(embCalls++, embSchedule.length - 1)]!;
      const out = new Float32Array(count * 4);
      for (let i = 0; i < count; i++) out.set(v, i * 4);
      return out;
    },
  };
  const pipeline = new Pipeline({
    detector,
    embedder,
    bank,
    names,
    identityGroups: {
      version: 1,
      groups: [["CARD-A", "CARD-A-P"]],
      representative: new Map([["CARD-A-P", "CARD-A"]]),
    },
    accept: { tau: 0.62, delta: 0.05, rotationRetry: false },
    minCropPx: 20,
  });
  return { pipeline, getDetectCalls: () => detCalls };
}

// Shared cross-runtime parity fixture (matches tests/test_scanner.py verbatim):
const BORDERLINE_A = unitVec(0.58, 0.0, 0.45, Math.sqrt(1 - 0.58 ** 2 - 0.45 ** 2));
const STRONG_A = unitVec(0.92, 0.1, 0.0, Math.sqrt(1 - 0.92 ** 2 - 0.1 ** 2));
const AMBIG_B_SINGLE = unitVec(0.0, 0.59, 0.54, Math.sqrt(1 - 0.59 ** 2 - 0.54 ** 2));
const AMBIG_B_FLIP_C = unitVec(0.0, 0.56, 0.562, Math.sqrt(1 - 0.56 ** 2 - 0.562 ** 2));
const CLEAN_C = unitVec(0.0, 0.1, 0.92, Math.sqrt(1 - 0.92 ** 2 - 0.1 ** 2));
const DET_CARD = mkCand(20, 20, 40, 60, 0, 0.95);
const DET_HAND = mkCand(15, 15, 50, 70, 2, 0.92);

describe("CardAppearanceScanner with opt-in BoardGraph", () => {
  it("consensus-locks borderline frames (0.58) and blocks static skip until locked (Python parity)", async () => {
    const frame = texturedCardFrame();

    // Baseline (useBoardGraph: false): 4 borderline frames never confirm.
    const { pipeline: pipeOff } = makeScheduledPipeline([[DET_CARD]], [BORDERLINE_A]);
    const scanOff = new CardAppearanceScanner(pipeOff, { confirmFrames: 1, tileMadThreshold: 3.0 });
    for (let i = 0; i < 4; i++) {
      const step = await scanOff.push(frame, i);
      expect(step.boardStep).toBeNull();
      expect(step.active).toHaveLength(0);
    }
    expect(scanOff.finish()).toHaveLength(0);

    // With injected boardGraph: static frames do NOT skip while track is unlocked,
    // lock on frame 2 (3rd obs), then static-skip cleanly on frame 3+.
    const { pipeline: pipeOn, getDetectCalls } = makeScheduledPipeline([[DET_CARD]], [BORDERLINE_A]);
    const scanOn = new CardAppearanceScanner(pipeOn, {
      confirmFrames: 1,
      tileMadThreshold: 3.0,
      boardGraph: new BoardGraph(),
    });

    const s0 = await scanOn.push(frame, 0);
    expect(s0.staticSkipped).toBe(false);
    expect(s0.boardStep?.tracks[0]?.confirmed).toBe(false);
    expect(s0.active).toHaveLength(0);

    const s1 = await scanOn.push(frame, 1);
    expect(s1.staticSkipped).toBe(false);
    expect(getDetectCalls()).toBe(2);
    expect(s1.boardStep?.tracks[0]?.confirmed).toBe(false);
    expect(s1.active).toHaveLength(0);

    const s2 = await scanOn.push(frame, 2);
    expect(s2.staticSkipped).toBe(false);
    expect(getDetectCalls()).toBe(3);
    expect(s2.boardStep?.tracks[0]?.confirmed).toBe(true);
    expect(s2.boardStep?.tracks[0]?.lockedCardId).toBe("CARD-A");
    expect(s2.events.map((e) => e.kind)).toEqual(["appear"]);
    expect(s2.active[0]?.cardId).toBe("CARD-A");
    expect(s2.active[0]?.bestScore).toBeCloseTo(0.58, 4);

    const s3 = await scanOn.push(frame, 3);
    expect(s3.staticSkipped).toBe(true);
    expect(getDetectCalls()).toBe(3);
    expect(s3.boardStep).toBeNull();
    expect(s3.active[0]?.tLastSec).toBe(3);

    // Long static-skipped span (> default 5s discontinuityForwardSec) must NOT wipe locked tracks.
    for (let t = 4; t <= 9; t++) {
      expect((await scanOn.push(frame, t)).staticSkipped).toBe(true);
    }
    const shifted = texturedCardFrame({ bg: 80 });
    const s10 = await scanOn.push(shifted, 10);
    expect(s10.staticSkipped).toBe(false);
    expect(s10.boardStep?.discontinuity).toBe(false);
    expect(s10.boardStep?.tracks[0]?.trackId).toBe("T1");
    expect(s10.active.map((a) => a.cardId)).toEqual(["CARD-A"]);

    // Backward seek (-0.5s < -0.25s) resets BoardGraph cleanly and flags discontinuity: true.
    const sBack = await scanOn.push(shifted, 9.5);
    expect(sBack.boardStep?.discontinuity).toBe(true);
    expect(sBack.events.some((e) => e.kind === "disappear" && e.appearance.cardId === "CARD-A")).toBe(true);
  });

  it("defers forward-gap discontinuity and PTS jitter to scanner on injected BoardGraph", async () => {
    const frame = texturedCardFrame();
    const injected = new BoardGraph(); // default discontinuityForwardSec: 5.0
    const { pipeline } = makeScheduledPipeline([[DET_CARD]], [STRONG_A]);
    const scanner = new CardAppearanceScanner(pipeline, {
      confirmFrames: 1,
      tileMadThreshold: 0,
      discontinuityForwardSec: 10.0,
      boardGraph: injected,
    });

    const s0 = await scanner.push(frame, 0.0);
    expect(s0.boardStep?.tracks[0]?.trackId).toBe("T1");

    // Forward gap 6.0s > BoardGraph default 5.0s, but <= scanner 10.0s.
    const s6 = await scanner.push(frame, 6.0);
    expect(s6.boardStep?.discontinuity).toBe(false);
    expect(s6.boardStep?.tracks[0]?.trackId).toBe("T1");
    expect(s6.active.map((a) => a.cardId)).toEqual(["CARD-A"]);

    // Small backward jitter (-0.1s) is inside scanner -0.25s threshold.
    const s7 = await scanner.push(frame, 7.0);
    expect(s7.boardStep?.tracks[0]?.trackId).toBe("T1");
    const sJit = await scanner.push(frame, 6.9);
    expect(sJit.boardStep?.discontinuity).toBe(false);
    expect(sJit.boardStep?.tracks[0]?.trackId).toBe("T1");
    expect(sJit.active.map((a) => a.cardId)).toEqual(["CARD-A"]);
  });

  it("preserves hot-swapped decklist prior and offlistPenalty across overrides and filter mode", async () => {
    const frame = texturedCardFrame();
    const ambigASingle = unitVec(0.59, 0.0, 0.54, Math.sqrt(1 - 0.59 ** 2 - 0.54 ** 2));

    // 1. Hot-swapped prior with offlistPenalty is NOT clobbered by per-call boost override,
    //    and offlistPenalty does NOT leak into the override step itself.
    const graph = new BoardGraph();
    const { pipeline } = makeScheduledPipeline([[DET_CARD]], [
      AMBIG_B_SINGLE,
      AMBIG_B_SINGLE,
      AMBIG_B_SINGLE,
      ambigASingle,
      ambigASingle,
      ambigASingle,
    ]);
    const scanner = new CardAppearanceScanner(pipeline, {
      confirmFrames: 1,
      tileMadThreshold: 0,
      boardGraph: graph,
    });
    graph.setDecklistPrior(["CARD-A"], { boost: 0.04, offlistPenalty: 0.02 });

    const ov = { allowlist: ["CARD-B"], allowlistMode: "boost" as const, allowlistBoost: 0.03 };
    await scanner.push(frame, 0.0, ov);
    await scanner.push(frame, 1.0, ov);
    const sOv = await scanner.push(frame, 2.0, ov);
    // If offlistPenalty (0.02) leaked, Beta would be 0.59 + 0.03 - 0.02 = 0.60 instead of 0.62!
    expect(sOv.boardStep?.tracks[0]?.lockedCardId).toBe("CARD-B");
    expect(sOv.boardStep?.tracks[0]?.lockConfidence).toBeCloseTo(0.62, 4);
    const afterOv = graph.decklistPrior();
    expect([...afterOv.identities]).toEqual(["CARD-A"]);
    expect(afterOv.boost).toBeCloseTo(0.04, 6);
    expect(afterOv.offlistPenalty).toBeCloseTo(0.02, 6);

    // Seek forward to clear T1 so we can test the restored prior on a fresh track.
    // On t=10.0 (matchSeen empty after discontinuity): CARD-A +0.04 -> 0.59 + 0.04 = 0.63 (single-locks cleanly!).
    const sRestored = await scanner.push(frame, 10.0);
    expect(sRestored.boardStep?.tracks[0]?.lockedCardId).toBe("CARD-A");
    expect(sRestored.boardStep?.tracks[0]?.lockConfidence).toBeCloseTo(0.63, 4);

    // 2. allowlistMode: "filter" does NOT clobber a pre-existing BoardGraph decklist prior.
    const graphFilter = new BoardGraph({ decklistIdentities: ["CARD-B"], decklistBoost: 0.06 });
    const { pipeline: pipeFilter } = makeScheduledPipeline([[DET_CARD]], [AMBIG_B_FLIP_C]);
    const scannerFilter = new CardAppearanceScanner(pipeFilter, {
      allowlist: ["CARD-A", "CARD-B", "CARD-C"],
      allowlistMode: "filter",
      confirmFrames: 1,
      tileMadThreshold: 0,
      boardGraph: graphFilter,
    });
    await scannerFilter.push(frame, 0.0);
    await scannerFilter.push(frame, 1.0);
    const sFilter = await scannerFilter.push(frame, 2.0);
    expect(sFilter.boardStep?.tracks[0]?.lockedCardId).toBe("CARD-B");
    expect(sFilter.boardStep?.tracks[0]?.lockConfidence).toBeCloseTo(0.62, 4);
  });

  it("carries locked cards across hand occlusion and expires on PENDING_CLEAR removal", async () => {
    const cardFrame = texturedCardFrame({ showCard: true });
    const handFrame = texturedCardFrame({ showCard: true, handBox: [15, 15, 50, 70] });
    const emptyFrame = texturedCardFrame({ showCard: false });

    const { pipeline } = makeScheduledPipeline(
      [[DET_CARD], [DET_HAND], [DET_HAND], [DET_CARD], [DET_CARD], [DET_CARD], [], [], []],
      [STRONG_A],
    );
    const scanner = new CardAppearanceScanner(pipeline, {
      confirmFrames: 1,
      disappearAfterSec: 1.0,
      tileMadThreshold: 0,
      boardGraph: new BoardGraph({ maxHandOccludedSec: 5.0, emptyRemoveSec: 1.4 }),
    });

    const s0 = await scanner.push(cardFrame, 0.0);
    expect(s0.events.map((e) => e.kind)).toEqual(["appear"]);

    const s1 = await scanner.push(handFrame, 0.5);
    expect(s1.boardStep?.tracks[0]?.state).toBe("OCCLUDED_BY");
    expect(s1.active.map((a) => a.cardId)).toEqual(["CARD-A"]);

    const s2 = await scanner.push(handFrame, 1.5);
    expect(s2.boardStep?.tracks[0]?.state).toBe("OCCLUDED_BY");
    expect(s2.active.map((a) => a.cardId)).toEqual(["CARD-A"]);
    expect(s2.events.every((e) => e.kind !== "disappear")).toBe(true);

    const s3 = await scanner.push(cardFrame, 2.0);
    expect(s3.boardStep?.tracks[0]?.state).toBe("MOVING");
    expect(s3.events.every((e) => e.kind !== "appear")).toBe(true);

    const s3b = await scanner.push(cardFrame, 2.5);
    expect(s3b.boardStep?.tracks[0]?.state).toBe("MOVING");
    expect(s3b.events.every((e) => e.kind !== "appear")).toBe(true);

    const s3c = await scanner.push(cardFrame, 3.0);
    expect(s3c.boardStep?.tracks[0]?.state).toBe("VISIBLE");
    expect(s3c.events.every((e) => e.kind !== "appear")).toBe(true);

    const s4 = await scanner.push(emptyFrame, 4.0);
    expect(s4.boardStep?.tracks[0]?.state).toBe("MISSING");
    expect(s4.boardStep?.tracks[0]?.occlusionReasons).toContain("MOTION");
    expect(s4.active.map((a) => a.cardId)).toEqual(["CARD-A"]);

    const s5 = await scanner.push(emptyFrame, 4.5);
    expect(s5.boardStep?.tracks[0]?.state).toBe("MISSING");
    expect(s5.boardStep?.tracks[0]?.occlusionReasons).toContain("PENDING_CLEAR");
    expect(s5.active.map((a) => a.cardId)).toEqual(["CARD-A"]);

    const s6 = await scanner.push(emptyFrame, 5.0);
    expect(s6.events.map((e) => e.kind)).toEqual(["disappear"]);
    expect(s6.active).toHaveLength(0);

    const apps = scanner.finish();
    expect(apps).toHaveLength(1);
    expect(apps[0]).toMatchObject({ cardId: "CARD-A", tFirstSec: 0.0, tLastSec: 4.0 });
  });

  it("syncs identity-expanded boost allowlist to BoardGraph once with ambiguity gating", async () => {
    const frame = texturedCardFrame();

    // 1. Ambiguous observation (Beta=0.59, Gamma=0.54) with boost=0.03 -> locks at 0.62 (not double-boosted to 0.65).
    const { pipeline: pipeSingle } = makeScheduledPipeline([[DET_CARD]], [AMBIG_B_SINGLE]);
    const scannerSingle = new CardAppearanceScanner(pipeSingle, {
      allowlist: ["CARD-B"],
      allowlistMode: "boost",
      allowlistBoost: 0.03,
      confirmFrames: 1,
      tileMadThreshold: 0,
      boardGraph: new BoardGraph(),
    });
    await scannerSingle.push(frame, 0.0);
    await scannerSingle.push(frame, 1.0);
    const sSingle = await scannerSingle.push(frame, 2.0);
    expect(sSingle.boardStep?.tracks[0]?.lockedCardId).toBe("CARD-B");
    expect(sSingle.boardStep?.tracks[0]?.lockConfidence).toBeCloseTo(0.62, 4);

    // 2. Ambiguous near-tie (Beta=0.56, Gamma=0.562) with boost=0.06 flips winner to Beta (0.62 vs 0.562).
    const { pipeline } = makeScheduledPipeline([[DET_CARD]], [AMBIG_B_FLIP_C]);
    const scanner = new CardAppearanceScanner(pipeline, {
      allowlist: ["CARD-B"],
      allowlistMode: "boost",
      allowlistBoost: 0.06,
      confirmFrames: 1,
      tileMadThreshold: 0,
      boardGraph: new BoardGraph(),
    });
    await scanner.push(frame, 0.0);
    await scanner.push(frame, 1.0);
    const s2 = await scanner.push(frame, 2.0);
    expect(s2.boardStep?.tracks[0]?.lockedCardId).toBe("CARD-B");
    expect(s2.boardStep?.tracks[0]?.lockConfidence).toBeCloseTo(0.62, 4);

    // 3. Clean off-list CARD-C (0.92) stays unhijacked by the ambiguity gate.
    const { pipeline: pipeClean } = makeScheduledPipeline([[DET_CARD]], [CLEAN_C]);
    const scannerClean = new CardAppearanceScanner(pipeClean, {
      allowlist: ["CARD-B"],
      allowlistMode: "boost",
      allowlistBoost: 0.06,
      confirmFrames: 1,
      tileMadThreshold: 0,
      boardGraph: new BoardGraph(),
    });
    const sc = await scannerClean.push(frame, 0.0);
    expect(sc.boardStep?.tracks[0]?.lockedCardId).toBe("CARD-C");

    // 4. Alt-printing ID CARD-A-P expands to identity CARD-A when syncing to BoardGraph.
    const { pipeline: pipeAlt } = makeScheduledPipeline([[DET_CARD]], [
      unitVec(0.56, 0.0, 0.562, Math.sqrt(1 - 0.56 ** 2 - 0.562 ** 2)),
    ]);
    const scannerAlt = new CardAppearanceScanner(pipeAlt, {
      allowlist: ["CARD-A-P"],
      allowlistMode: "boost",
      allowlistBoost: 0.06,
      confirmFrames: 1,
      tileMadThreshold: 0,
      boardGraph: new BoardGraph(),
    });
    await scannerAlt.push(frame, 0.0);
    await scannerAlt.push(frame, 1.0);
    const sAlt = await scannerAlt.push(frame, 2.0);
    expect(sAlt.boardStep?.tracks[0]?.lockedCardId).toBe("CARD-A");
    expect(sAlt.boardStep?.tracks[0]?.lockConfidence).toBeCloseTo(0.62, 4);
  });

  it("ensures topK >= poolTopK and deduplicates multiple confirmed tracks with the same cardId", async () => {
    const { bank, names } = makeBank();
    const twoCards = texturedCardFrame();
    for (let y = 20; y < 80; y++) {
      for (let x = 0; x < 40; x++) {
        const src = (y * twoCards.width + (20 + x)) * 4;
        const dst = (y * twoCards.width + (90 + x)) * 4;
        twoCards.data[dst] = twoCards.data[src]!;
        twoCards.data[dst + 1] = twoCards.data[src + 1]!;
        twoCards.data[dst + 2] = twoCards.data[src + 2]!;
        twoCards.data[dst + 3] = 255;
      }
    }
    const detA = mkCand(20, 20, 40, 60, 0, 0.95);
    const detB = mkCand(90, 20, 40, 60, 0, 0.95);
    const v1 = unitVec(0.88, 0.0, 0.0, Math.sqrt(1 - 0.88 ** 2));
    const v2 = unitVec(0.93, 0.0, 0.0, Math.sqrt(1 - 0.93 ** 2));
    let embBatch = 0;
    const pipeline = new Pipeline({
      detector: { lastTimings: null, async propose() { return [detA, detB]; } },
      embedder: {
        async embedBatch(_b, count) {
          const out = new Float32Array(count * 4);
          for (let i = 0; i < count; i++) out.set(i === 0 ? v1 : v2, i * 4);
          embBatch += 1;
          return out;
        },
      },
      bank,
      names,
      identityGroups: {
        version: 1,
        groups: [["CARD-A", "CARD-A-P"]],
        representative: new Map([["CARD-A-P", "CARD-A"]]),
      },
      accept: { tau: 0.62, delta: 0.05, rotationRetry: false },
      minCropPx: 20,
    });
    const observedTopKs: Array<number | undefined> = [];
    const origAnalyze = pipeline.analyze.bind(pipeline);
    pipeline.analyze = (f, t, opts) => {
      observedTopKs.push(opts?.topK);
      return origAnalyze(f, t, opts);
    };
    const scanner = new CardAppearanceScanner(pipeline, {
      topK: 2,
      confirmFrames: 1,
      tileMadThreshold: 0,
      boardGraph: new BoardGraph({ poolTopK: 12 }),
    });
    const step = await scanner.push(twoCards, 0.0);
    expect(observedTopKs).toEqual([12]);
    expect(embBatch).toBe(1);
    expect(step.analysis?.boxes[0]?.face?.topK?.length).toBeGreaterThanOrEqual(3);
    expect(step.active).toHaveLength(1);
    expect(step.active[0]?.cardId).toBe("CARD-A");
    expect(step.active[0]?.bestScore).toBeCloseTo(0.93, 4);
  });
});
