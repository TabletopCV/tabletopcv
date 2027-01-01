// SPDX-License-Identifier: Apache-2.0
// Pure causal Level 2 tabletop state reducer (`TableStateV2`).
//
// Transforms per-frame `BoardGraph` snapshots into deterministic, settled, per-seat
// `TableEventV2` events and `CardStateV2` projections with optional unambiguous
// cross-track re-linking and geometric hand/discard transition context, without DOM,
// ONNX Runtime, WebGPU, wall-clock calls, or hidden-card inference.
// Mirrors `cardvision/infer/table_state.py`.

import type { BoardStepResult, BoardTrackState, TrackSnapshot } from "./board-graph.js";
import type { Quad } from "./boxes.js";
import { canonicalizeQuad, foldAngleDeg, polygonArea, quadCoverFrac } from "./detector/quad.js";

export const TABLE_EVENT_SCHEMA_VERSION = 2;
export const DEFAULT_TAP_FOLD_DEG = 55.0;
export const DEFAULT_UNTAP_FOLD_DEG = 35.0;
export const DEFAULT_ANGLE_AGREE_DEG = 10.0;
export const DEFAULT_SETTLE_FRAMES = 2;
export const DEFAULT_MOVE_DIST_SHORT_EDGES = 0.60;
export const DEFAULT_MOVE_AGREE_SHORT_EDGES = 0.25;
export const DEFAULT_CENTER_BAND_FRAC = 0.10;
export const DEFAULT_HUD_BORDER_FRAC = 0.18;
export const DEFAULT_HUD_BORDER_AREA_MULT = 2.6;
export const DEFAULT_HUD_GLOBAL_AREA_MULT = 3.5;
export const DEFAULT_HUD_MIN_TRACKS = 4;
export const DEFAULT_REID_MAX_AGE_SEC = 6.0;
export const DEFAULT_REID_MAX_RETIRED = 128;
export const DEFAULT_HAND_PROXIMITY_MARGIN = 0.06;
export const DEFAULT_HAND_PROXIMITY_WINDOW_SEC = 2.0;
export const DEFAULT_DISCARD_SPOT_RADIUS_SHORT_EDGES = 0.75;
export const DEFAULT_DISCARD_MIN_REPLACEMENTS = 2;
export const DEFAULT_DISCARD_CONFIRM_WINDOW_SEC = 90.0;
export const DEFAULT_DISCARD_STALE_SEC = 300.0;

const REID_ELIGIBLE_REASONS: ReadonlySet<string> = new Set(["clear", "timeout"]);
const REID_DISAMBIG_RATIO = 0.5;
const REID_DISAMBIG_MIN_MARGIN_NORM = 0.05;
const MAX_DISCARD_SPOTS = 32;
const MAX_DISCARD_SPOT_CARDS = 32;

export type LayoutKind = "2p_lr" | "2p_lr_upright" | "2p_tb" | "solo" | "4p_quadrants" | "unset";
export type PoseKind = "parallel" | "sideways" | "unknown";
export type TableEventKind =
  | "table.layout"
  | "table.reset"
  | "table.snapshot"
  | "card.entered"
  | "card.identified"
  | "card.turned"
  | "card.moved"
  | "card.left";

/** Normalized `[x, y, w, h]` rectangle in `[0, 1]` frame coordinates. */
export type TableNormalizedRect = readonly [number, number, number, number];

const VALID_LAYOUTS: ReadonlySet<string> = new Set([
  "2p_lr",
  "2p_lr_upright",
  "2p_tb",
  "solo",
  "4p_quadrants",
  "unset",
]);

function roundHalfEven(value: number, decimals: number): number {
  const factor = 10 ** decimals;
  const scaled = value * factor;
  const floored = Math.floor(scaled);
  const diff = scaled - floored;
  let rounded: number;
  if (diff < 0.5) rounded = floored;
  else if (diff > 0.5) rounded = floored + 1;
  else rounded = floored % 2 === 0 ? floored : floored + 1;
  const out = rounded / factor;
  return out === 0 ? 0 : out;
}

/** Wrap `deg` into `(-180, 180]`, normalizing `-180` to `180` and `-0` to `0`. */
export function wrapDeg180(deg: number): number {
  const raw = deg + 180.0;
  const mod = ((raw % 360.0) + 360.0) % 360.0;
  const val = mod - 180.0;
  if (val <= -180.0) return 180.0;
  return val === 0.0 ? 0.0 : val;
}

function roundNormDeg(deg: number): number {
  const val = roundHalfEven(wrapDeg180(deg), 2);
  if (val <= -180.0) return 180.0;
  return val === 0.0 ? 0.0 : val;
}

/** Circular mean of angles in degrees, returned in `(-180, 180]`. */
export function circularMeanDeg(angles: readonly number[]): number {
  if (angles.length === 0) throw new Error("angles must be non-empty");
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < angles.length; i++) {
    const rad = (angles[i]! * Math.PI) / 180.0;
    sx += Math.cos(rad);
    sy += Math.sin(rad);
  }
  if (Math.hypot(sx, sy) < 1e-12) return wrapDeg180(angles[angles.length - 1]!);
  return wrapDeg180((Math.atan2(sy, sx) * 180.0) / Math.PI);
}

/** Shortest unsigned angular distance in `[0, 180]` degrees. */
export function circularDiffDeg(a: number, b: number): number {
  return Math.abs(wrapDeg180(a - b));
}

/** Fold a signed seat-relative angle into `[0, 90]` degrees (0 = parallel, 90 = sideways). */
export function foldRelativeDeg(relDeg: number): number {
  const absRel = Math.abs(wrapDeg180(relDeg));
  return Math.min(absRel, 180.0 - absRel);
}

/** Fold an absolute card angle into `[0, 90]` relative to a table axis. */
export function axisPoseFoldDeg(angleDeg: number, axis: "horizontal" | "vertical"): number {
  const base = axis === "horizontal" ? 90.0 : 0.0;
  return foldRelativeDeg(angleDeg - base);
}

/** Classify a folded angle in `[0, 90]` with deadband hysteresis. */
export function classifyFoldedPose(
  foldDeg: number,
  prevPose: PoseKind,
  opts?: { tapThresh?: number; untapThresh?: number },
): PoseKind {
  const tapThresh = opts?.tapThresh ?? DEFAULT_TAP_FOLD_DEG;
  const untapThresh = opts?.untapThresh ?? DEFAULT_UNTAP_FOLD_DEG;
  if (foldDeg >= tapThresh) return "sideways";
  if (foldDeg <= untapThresh) return "parallel";
  return prevPose;
}

/** Validate a layout identifier string. */
export function validateTableLayout(layout: string): LayoutKind {
  if (typeof layout !== "string" || !VALID_LAYOUTS.has(layout)) {
    const allowed = [...VALID_LAYOUTS].sort().join(", ");
    throw new RangeError(`layout must be one of [${allowed}], got ${JSON.stringify(layout)}`);
  }
  return layout as LayoutKind;
}

/** Validate a normalized `[x, y, w, h]` rectangle inside `[0, 1]`. */
export function validateNormalizedRect(raw: readonly number[], fieldName = "rect"): TableNormalizedRect {
  if (!Array.isArray(raw) || raw.length !== 4) {
    throw new RangeError(`${fieldName} must be [x, y, w, h]`);
  }
  const vals: number[] = [];
  for (let i = 0; i < 4; i++) {
    const coord = raw[i];
    if (typeof coord !== "number" || !Number.isFinite(coord)) {
      throw new RangeError(`${fieldName} coordinates must be finite numbers`);
    }
    vals.push(coord);
  }
  const [x, y, w, h] = vals as [number, number, number, number];
  if (!(x >= 0.0 && x < 1.0 && y >= 0.0 && y < 1.0 && w > 0.0 && w <= 1.0 && h > 0.0 && h <= 1.0)) {
    throw new RangeError(`${fieldName} must satisfy 0 <= x,y < 1 and 0 < w,h <= 1`);
  }
  const cw = x + w <= 1.0 ? w : 1.0 - x;
  const ch = y + h <= 1.0 ? h : 1.0 - y;
  return [x, y, cw, ch];
}

/** Return true iff normalized `(nx, ny)` lies inside or on `rect`. */
export function pointInRect(nx: number, ny: number, rect: TableNormalizedRect): boolean {
  const [rx, ry, rw, rh] = rect;
  return rx <= nx && nx <= rx + rw && ry <= ny && ny <= ry + rh;
}

function rectCoverFrac(
  quad: Quad | null,
  box: readonly [number, number, number, number],
  rect: TableNormalizedRect,
  fw: number,
  fh: number,
): number {
  const rx0 = rect[0] * fw;
  const ry0 = rect[1] * fh;
  const rx1 = (rect[0] + rect[2]) * fw;
  const ry1 = (rect[1] + rect[3]) * fh;
  if (quad !== null) {
    const rectQuad: Quad = [
      [rx0, ry0],
      [rx1, ry0],
      [rx1, ry1],
      [rx0, ry1],
    ];
    return quadCoverFrac(quad, rectQuad);
  }
  const [bx0, by0, bw, bh] = box;
  const area = bw * bh;
  if (area <= 1e-6) return 0.0;
  const ix0 = Math.max(bx0, rx0);
  const iy0 = Math.max(by0, ry0);
  const ix1 = Math.min(bx0 + bw, rx1);
  const iy1 = Math.min(by0 + bh, ry1);
  const inter = Math.max(0.0, ix1 - ix0) * Math.max(0.0, iy1 - iy0);
  return Math.max(0.0, Math.min(1.0, inter / area));
}

function quadAreaNorm(
  quad: Quad | null,
  box: readonly [number, number, number, number],
  fw: number,
  fh: number,
): number {
  const frameArea = Math.max(1e-9, fw * fh);
  if (quad !== null) return polygonArea(quad) / frameArea;
  return Math.max(0.0, box[2] * box[3]) / frameArea;
}

function quadShortEdgePx(quad: Quad | null, box: readonly [number, number, number, number]): number {
  if (quad !== null) {
    const canon = canonicalizeQuad(quad, true);
    const edgeTop = Math.hypot(canon[1][0] - canon[0][0], canon[1][1] - canon[0][1]);
    const edgeBot = Math.hypot(canon[3][0] - canon[2][0], canon[3][1] - canon[2][1]);
    const short = 0.5 * (edgeTop + edgeBot);
    if (short > 1e-6) return short;
  }
  return Math.max(1e-6, Math.min(box[2], box[3]));
}

function centerPx(
  box: readonly [number, number, number, number],
  quad: Quad | null,
): readonly [number, number] {
  if (quad !== null) {
    return [
      0.25 * (quad[0][0] + quad[1][0] + quad[2][0] + quad[3][0]),
      0.25 * (quad[0][1] + quad[1][1] + quad[2][1] + quad[3][1]),
    ];
  }
  return [box[0] + 0.5 * box[2], box[1] + 0.5 * box[3]];
}

function clamp01(value: number): number {
  if (value < 0.0) return 0.0;
  if (value > 1.0) return 1.0;
  return value;
}

function pixelDistShort(
  centerA: readonly [number, number],
  centerB: readonly [number, number],
  fw: number,
  fh: number,
  shortPx: number,
): number {
  const dx = (centerA[0] - centerB[0]) * fw;
  const dy = (centerA[1] - centerB[1]) * fh;
  return Math.hypot(dx, dy) / Math.max(1e-6, shortPx);
}

function boxNearAnyHand(
  box: TableNormalizedRect,
  hands: readonly TableNormalizedRect[],
  margin: number,
): boolean {
  if (hands.length === 0) return false;
  const [bx0, by0, bw, bh] = box;
  if (bw <= 0.0 || bh <= 0.0) return false;
  const bx1 = bx0 + bw;
  const by1 = by0 + bh;
  for (let i = 0; i < hands.length; i++) {
    const [hx0, hy0, hw, hh] = hands[i]!;
    if (hw <= 0.0 || hh <= 0.0) continue;
    if (
      bx0 <= hx0 + hw + margin &&
      bx1 >= hx0 - margin &&
      by0 <= hy0 + hh + margin &&
      by1 >= hy0 - margin
    ) {
      return true;
    }
  }
  return false;
}

function instanceSortKey(instanceId: string): number {
  const colon = instanceId.indexOf(":");
  return Number.parseInt(colon >= 0 ? instanceId.slice(colon + 1) : instanceId, 10);
}

function rectEquals(a: TableNormalizedRect, b: TableNormalizedRect): boolean {
  return a[0] === b[0] && a[1] === b[1] && a[2] === b[2] && a[3] === b[3];
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function assertFiniteNumber(value: unknown, name: string): number {
  if (!isFiniteNumber(value)) {
    throw new RangeError(`${name} must be finite, got ${String(value)}`);
  }
  return value;
}

/** Recursively sort object keys and serialize as compact UTF-8 JSON without spaces. */
function canonicalJsonStringify(value: unknown): string {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    const parts = value.map((item) => canonicalJsonStringify(item));
    return `[${parts.join(",")}]`;
  }
  const obj = value as Record<string, unknown>;
  const keys = Object.keys(obj).sort();
  const parts: string[] = [];
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i]!;
    const v = obj[k];
    if (v === undefined) continue;
    parts.push(`${JSON.stringify(k)}:${canonicalJsonStringify(v)}`);
  }
  return `{${parts.join(",")}}`;
}

/** One player seat region and its upright card orientation in frame coordinates. */
export class SeatSpec {
  readonly seatId: string;
  readonly uprightDeg: number;
  readonly rect: TableNormalizedRect;

  constructor(seatId: string, uprightDeg: number, rect: TableNormalizedRect) {
    if (!seatId || typeof seatId !== "string") {
      throw new RangeError("seatId must be non-empty");
    }
    assertFiniteNumber(uprightDeg, `seat[${seatId}].uprightDeg`);
    this.seatId = seatId;
    this.uprightDeg = wrapDeg180(uprightDeg);
    this.rect = validateNormalizedRect(rect, `seat[${seatId}].rect`);
  }

  equals(other: SeatSpec): boolean {
    return (
      this.seatId === other.seatId &&
      this.uprightDeg === other.uprightDeg &&
      rectEquals(this.rect, other.rect)
    );
  }

  toJson(): Record<string, unknown> {
    return {
      seatId: this.seatId,
      uprightDeg: roundHalfEven(this.uprightDeg, 2),
      rect: this.rect.map((v) => roundHalfEven(v, 4)),
    };
  }
}

export interface TableLayoutOptions {
  readonly layout?: LayoutKind;
  readonly tableRoi?: TableNormalizedRect | null;
  readonly excludeRects?: readonly TableNormalizedRect[];
  readonly seats?: readonly SeatSpec[];
  readonly minRoiAreaFrac?: number;
  readonly centerBandFrac?: number;
}

export interface TableLayoutPresetOptions {
  readonly tableRoi?: TableNormalizedRect | null;
  readonly excludeRects?: readonly TableNormalizedRect[];
  readonly centerBandFrac?: number;
  readonly soloUprightDeg?: number;
  readonly minRoiAreaFrac?: number;
}

/** Operator-supplied (or unset) physical table geometry and seat mapping. */
export class TableLayout {
  readonly layout: LayoutKind;
  readonly tableRoi: TableNormalizedRect | null;
  readonly excludeRects: readonly TableNormalizedRect[];
  readonly seats: readonly SeatSpec[];
  readonly minRoiAreaFrac: number;
  readonly centerBandFrac: number;

  constructor(opts: TableLayoutOptions = {}) {
    const layout = validateTableLayout(opts.layout ?? "unset");
    const tableRoi =
      opts.tableRoi !== undefined && opts.tableRoi !== null
        ? validateNormalizedRect(opts.tableRoi, "tableRoi")
        : null;
    const excludeRects = (opts.excludeRects ?? []).map((r, i) =>
      validateNormalizedRect(r, `excludeRects[${i}]`),
    );
    const minRoiAreaFrac = opts.minRoiAreaFrac ?? 0.0;
    const centerBandFrac = opts.centerBandFrac ?? DEFAULT_CENTER_BAND_FRAC;
    if (!isFiniteNumber(minRoiAreaFrac) || minRoiAreaFrac < 0.0 || minRoiAreaFrac > 1.0) {
      throw new RangeError(`minRoiAreaFrac must be in [0, 1], got ${String(minRoiAreaFrac)}`);
    }
    if (!isFiniteNumber(centerBandFrac) || centerBandFrac < 0.0 || centerBandFrac >= 0.8) {
      throw new RangeError(`centerBandFrac must be in [0, 0.8), got ${String(centerBandFrac)}`);
    }
    this.layout = layout;
    this.tableRoi = tableRoi;
    this.excludeRects = excludeRects;
    this.seats = opts.seats ? [...opts.seats] : [];
    this.minRoiAreaFrac = minRoiAreaFrac;
    this.centerBandFrac = centerBandFrac;
  }

  /** Build a standard `2p_lr`, `2p_lr_upright`, `2p_tb`, `solo`, or `unset` layout over `tableRoi`. */
  static preset(layout: LayoutKind, opts: TableLayoutPresetOptions = {}): TableLayout {
    validateTableLayout(layout);
    const centerBandFrac = opts.centerBandFrac ?? DEFAULT_CENTER_BAND_FRAC;
    if (!isFiniteNumber(centerBandFrac) || centerBandFrac < 0.0 || centerBandFrac >= 0.8) {
      throw new RangeError(`centerBandFrac must be in [0, 0.8), got ${String(centerBandFrac)}`);
    }
    const roi =
      opts.tableRoi !== undefined && opts.tableRoi !== null
        ? validateNormalizedRect(opts.tableRoi, "tableRoi")
        : null;
    const [rx, ry, rw, rh] = roi ?? [0.0, 0.0, 1.0, 1.0];
    const halfBand = 0.5 * centerBandFrac;
    const soloUprightDeg = opts.soloUprightDeg ?? 0.0;
    let seats: SeatSpec[];
    if (layout === "2p_lr") {
      const sideW = rw * (0.5 - halfBand);
      seats = [
        new SeatSpec("A", 90.0, [rx, ry, sideW, rh]),
        new SeatSpec("B", -90.0, [rx + rw * (0.5 + halfBand), ry, sideW, rh]),
      ];
    } else if (layout === "2p_lr_upright") {
      const sideW = rw * (0.5 - halfBand);
      seats = [
        new SeatSpec("A", 0.0, [rx, ry, sideW, rh]),
        new SeatSpec("B", 0.0, [rx + rw * (0.5 + halfBand), ry, sideW, rh]),
      ];
    } else if (layout === "2p_tb") {
      const sideH = rh * (0.5 - halfBand);
      seats = [
        new SeatSpec("A", 180.0, [rx, ry, rw, sideH]),
        new SeatSpec("B", 0.0, [rx, ry + rh * (0.5 + halfBand), rw, sideH]),
      ];
    } else if (layout === "solo") {
      seats = [new SeatSpec("A", soloUprightDeg, [rx, ry, rw, rh])];
    } else if (layout === "unset") {
      seats = [];
    } else {
      throw new RangeError(
        `preset() does not define default seats for layout ${JSON.stringify(layout)}; pass seats explicitly`,
      );
    }
    return new TableLayout({
      layout,
      tableRoi: roi,
      excludeRects: opts.excludeRects ?? [],
      seats,
      minRoiAreaFrac: opts.minRoiAreaFrac ?? 0.0,
      centerBandFrac,
    });
  }

  /** Return the seat containing normalized `(nx, ny)`, or `null` if unassigned. */
  seatFor(nx: number, ny: number): SeatSpec | null {
    for (let i = 0; i < this.seats.length; i++) {
      const seat = this.seats[i]!;
      if (pointInRect(nx, ny, seat.rect)) return seat;
    }
    return null;
  }

  equals(other: TableLayout): boolean {
    if (this.layout !== other.layout) return false;
    if (this.minRoiAreaFrac !== other.minRoiAreaFrac) return false;
    if (this.centerBandFrac !== other.centerBandFrac) return false;
    if ((this.tableRoi === null) !== (other.tableRoi === null)) return false;
    if (this.tableRoi !== null && other.tableRoi !== null && !rectEquals(this.tableRoi, other.tableRoi)) {
      return false;
    }
    if (this.excludeRects.length !== other.excludeRects.length) return false;
    for (let i = 0; i < this.excludeRects.length; i++) {
      if (!rectEquals(this.excludeRects[i]!, other.excludeRects[i]!)) return false;
    }
    if (this.seats.length !== other.seats.length) return false;
    for (let i = 0; i < this.seats.length; i++) {
      if (!this.seats[i]!.equals(other.seats[i]!)) return false;
    }
    return true;
  }

  toJson(): Record<string, unknown> {
    return {
      layout: this.layout,
      tableRoi: this.tableRoi !== null ? this.tableRoi.map((v) => roundHalfEven(v, 4)) : null,
      excludeRects: this.excludeRects.map((r) => r.map((v) => roundHalfEven(v, 4))),
      minRoiAreaFrac: roundHalfEven(this.minRoiAreaFrac, 4),
      centerBandFrac: roundHalfEven(this.centerBandFrac, 4),
      seats: this.seats.map((s) => s.toJson()),
    };
  }
}

/** Read-only layout suggestion computed from settled non-HUD tracks. */
export interface LayoutSuggestion {
  readonly layout: "2p_lr" | "2p_tb";
  readonly overallPurity: number;
  readonly sideAPurity: number;
  readonly sideBPurity: number;
  readonly sideAVoters: number;
  readonly sideBVoters: number;
  readonly competingPurity: number;
  readonly marginPp: number;
  readonly handBorderCue: "2p_lr" | "2p_tb" | "mixed" | null;
}

/** Serialize a `LayoutSuggestion` into the canonical JSON shape. */
export function layoutSuggestionToJson(s: LayoutSuggestion): Record<string, unknown> {
  return {
    layout: s.layout,
    overallPurity: roundHalfEven(s.overallPurity, 4),
    sideAPurity: roundHalfEven(s.sideAPurity, 4),
    sideBPurity: roundHalfEven(s.sideBPurity, 4),
    sideAVoters: s.sideAVoters,
    sideBVoters: s.sideBVoters,
    competingPurity: roundHalfEven(s.competingPurity, 4),
    marginPp: roundHalfEven(s.marginPp, 2),
    handBorderCue: s.handBorderCue,
  };
}

/** Tunable parameters for `TableStateV2`. */
export interface TableStateConfig {
  sessionId?: string;
  tapFoldDeg?: number;
  untapFoldDeg?: number;
  angleAgreeDeg?: number;
  settleFramesNeeded?: number;
  moveDistShortEdges?: number;
  moveAgreeShortEdges?: number;
  hudBorderFrac?: number;
  hudBorderAreaMult?: number;
  hudGlobalAreaMult?: number;
  hudMinTracks?: number;
  reidEnabled?: boolean;
  reidMaxAgeSec?: number;
  reidMaxRetired?: number;
  handProximityMargin?: number;
  handProximityWindowSec?: number;
  discardSpotRadiusShortEdges?: number;
  discardMinReplacements?: number;
  discardConfirmWindowSec?: number;
  discardStaleSec?: number;
  emitSnapshots?: boolean;
}

export const DEFAULT_TABLE_STATE_CONFIG: Readonly<Required<TableStateConfig>> = Object.freeze({
  sessionId: "session-1",
  tapFoldDeg: DEFAULT_TAP_FOLD_DEG,
  untapFoldDeg: DEFAULT_UNTAP_FOLD_DEG,
  angleAgreeDeg: DEFAULT_ANGLE_AGREE_DEG,
  settleFramesNeeded: DEFAULT_SETTLE_FRAMES,
  moveDistShortEdges: DEFAULT_MOVE_DIST_SHORT_EDGES,
  moveAgreeShortEdges: DEFAULT_MOVE_AGREE_SHORT_EDGES,
  hudBorderFrac: DEFAULT_HUD_BORDER_FRAC,
  hudBorderAreaMult: DEFAULT_HUD_BORDER_AREA_MULT,
  hudGlobalAreaMult: DEFAULT_HUD_GLOBAL_AREA_MULT,
  hudMinTracks: DEFAULT_HUD_MIN_TRACKS,
  reidEnabled: true,
  reidMaxAgeSec: DEFAULT_REID_MAX_AGE_SEC,
  reidMaxRetired: DEFAULT_REID_MAX_RETIRED,
  handProximityMargin: DEFAULT_HAND_PROXIMITY_MARGIN,
  handProximityWindowSec: DEFAULT_HAND_PROXIMITY_WINDOW_SEC,
  discardSpotRadiusShortEdges: DEFAULT_DISCARD_SPOT_RADIUS_SHORT_EDGES,
  discardMinReplacements: DEFAULT_DISCARD_MIN_REPLACEMENTS,
  discardConfirmWindowSec: DEFAULT_DISCARD_CONFIRM_WINDOW_SEC,
  discardStaleSec: DEFAULT_DISCARD_STALE_SEC,
  emitSnapshots: true,
});

/** Merge and strictly validate a `TableStateConfig`, throwing `RangeError` on invalid values. */
export function validateTableStateConfig(config: TableStateConfig = {}): Readonly<Required<TableStateConfig>> {
  const merged: Required<TableStateConfig> = { ...DEFAULT_TABLE_STATE_CONFIG, ...config };
  if (typeof merged.sessionId !== "string" || merged.sessionId.length === 0) {
    throw new RangeError("sessionId must be non-empty");
  }
  const floatKeys: readonly (keyof Required<TableStateConfig>)[] = [
    "tapFoldDeg",
    "untapFoldDeg",
    "angleAgreeDeg",
    "moveDistShortEdges",
    "moveAgreeShortEdges",
    "hudBorderFrac",
    "hudBorderAreaMult",
    "hudGlobalAreaMult",
    "reidMaxAgeSec",
    "handProximityMargin",
    "handProximityWindowSec",
    "discardSpotRadiusShortEdges",
    "discardConfirmWindowSec",
    "discardStaleSec",
  ];
  for (const key of floatKeys) {
    assertFiniteNumber(merged[key], key);
  }
  if (typeof merged.reidEnabled !== "boolean") {
    throw new RangeError(`reidEnabled must be a boolean, got ${String(merged.reidEnabled)}`);
  }
  if (typeof merged.emitSnapshots !== "boolean") {
    throw new RangeError(`emitSnapshots must be a boolean, got ${String(merged.emitSnapshots)}`);
  }
  if (!(merged.untapFoldDeg >= 0.0 && merged.untapFoldDeg < merged.tapFoldDeg && merged.tapFoldDeg <= 90.0)) {
    throw new RangeError("must satisfy 0 <= untapFoldDeg < tapFoldDeg <= 90");
  }
  if (
    typeof merged.settleFramesNeeded !== "number" ||
    !Number.isInteger(merged.settleFramesNeeded) ||
    merged.settleFramesNeeded < 2
  ) {
    throw new RangeError(`settleFramesNeeded must be an integer >= 2, got ${String(merged.settleFramesNeeded)}`);
  }
  if (merged.angleAgreeDeg <= 0.0) {
    throw new RangeError(`angleAgreeDeg must be > 0, got ${merged.angleAgreeDeg}`);
  }
  if (merged.moveDistShortEdges <= 0.0) {
    throw new RangeError(`moveDistShortEdges must be > 0, got ${merged.moveDistShortEdges}`);
  }
  if (merged.moveAgreeShortEdges <= 0.0) {
    throw new RangeError(`moveAgreeShortEdges must be > 0, got ${merged.moveAgreeShortEdges}`);
  }
  if (!(merged.hudBorderFrac >= 0.0 && merged.hudBorderFrac < 0.5)) {
    throw new RangeError(`hudBorderFrac must be in [0, 0.5), got ${merged.hudBorderFrac}`);
  }
  if (merged.hudBorderAreaMult <= 1.0 || merged.hudGlobalAreaMult <= 1.0) {
    throw new RangeError("HUD area multipliers must be > 1.0");
  }
  if (
    typeof merged.hudMinTracks !== "number" ||
    !Number.isInteger(merged.hudMinTracks) ||
    merged.hudMinTracks < 1
  ) {
    throw new RangeError(`hudMinTracks must be an integer >= 1, got ${String(merged.hudMinTracks)}`);
  }
  if (merged.reidMaxAgeSec < 0.0) {
    throw new RangeError(`reidMaxAgeSec must be >= 0, got ${merged.reidMaxAgeSec}`);
  }
  if (
    typeof merged.reidMaxRetired !== "number" ||
    !Number.isInteger(merged.reidMaxRetired) ||
    merged.reidMaxRetired < 0
  ) {
    throw new RangeError(`reidMaxRetired must be an integer >= 0, got ${String(merged.reidMaxRetired)}`);
  }
  if (!(merged.handProximityMargin >= 0.0 && merged.handProximityMargin <= 0.5)) {
    throw new RangeError(`handProximityMargin must be in [0, 0.5], got ${merged.handProximityMargin}`);
  }
  if (merged.handProximityWindowSec < 0.0) {
    throw new RangeError(`handProximityWindowSec must be >= 0, got ${merged.handProximityWindowSec}`);
  }
  if (merged.discardSpotRadiusShortEdges <= 0.0) {
    throw new RangeError(
      `discardSpotRadiusShortEdges must be > 0, got ${merged.discardSpotRadiusShortEdges}`,
    );
  }
  if (
    typeof merged.discardMinReplacements !== "number" ||
    !Number.isInteger(merged.discardMinReplacements) ||
    merged.discardMinReplacements < 2
  ) {
    throw new RangeError(
      `discardMinReplacements must be an integer >= 2, got ${String(merged.discardMinReplacements)}`,
    );
  }
  if (merged.discardConfirmWindowSec <= 0.0) {
    throw new RangeError(
      `discardConfirmWindowSec must be > 0, got ${merged.discardConfirmWindowSec}`,
    );
  }
  if (merged.discardStaleSec <= 0.0) {
    throw new RangeError(`discardStaleSec must be > 0, got ${merged.discardStaleSec}`);
  }
  return Object.freeze(merged);
}

/** Deterministic per-instance tabletop state projection emitted by `TableStateV2`. */
export interface CardStateV2 {
  readonly instanceId: string;
  readonly trackId: string;
  readonly cardId: string;
  readonly name: string;
  readonly identity: string;
  readonly boardState: BoardTrackState;
  readonly center: readonly [number, number];
  readonly box: TableNormalizedRect;
  readonly quad: readonly (readonly [number, number])[] | null;
  readonly angleDeg: number | null;
  readonly relativeAngleDeg: number | null;
  readonly pose: PoseKind;
  readonly tapped: boolean | null;
  readonly seat: string | null;
  readonly settled: boolean;
  readonly held: boolean;
  readonly suspectOverlay: boolean;
  readonly confidence: number;
  readonly enteredTMs: number;
  readonly lastSeenTMs: number;
}

/** Serialize a `CardStateV2` into the canonical JSON shape. */
export function cardStateV2ToJson(card: CardStateV2): Record<string, unknown> {
  return {
    instanceId: card.instanceId,
    trackId: card.trackId,
    cardId: card.cardId,
    name: card.name,
    identity: card.identity,
    boardState: card.boardState,
    center: [roundHalfEven(card.center[0], 4), roundHalfEven(card.center[1], 4)],
    box: card.box.map((v) => roundHalfEven(v, 4)),
    quad:
      card.quad !== null
        ? card.quad.map((p) => [roundHalfEven(p[0], 4), roundHalfEven(p[1], 4)])
        : null,
    angleDeg: card.angleDeg !== null ? roundHalfEven(card.angleDeg, 2) : null,
    relativeAngleDeg:
      card.relativeAngleDeg !== null ? roundHalfEven(card.relativeAngleDeg, 2) : null,
    pose: card.pose,
    tapped: card.tapped,
    seat: card.seat,
    settled: card.settled,
    held: card.held,
    suspectOverlay: card.suspectOverlay,
    confidence: roundHalfEven(card.confidence, 4),
    enteredTMs: card.enteredTMs,
    lastSeenTMs: card.lastSeenTMs,
  };
}

/** Version-2 deterministic tabletop event envelope (media-clock `tMs`, zero wall clock). */
export interface TableEventV2 {
  readonly schemaVersion: number;
  readonly sessionId: string;
  readonly epoch: number;
  readonly seq: number;
  readonly frame: number;
  readonly tMs: number;
  readonly kind: TableEventKind;
  readonly payload: Readonly<Record<string, unknown>>;
}

/** Serialize a `TableEventV2` into the canonical JSON object. */
export function tableEventV2ToJson(ev: TableEventV2): Record<string, unknown> {
  return {
    schemaVersion: ev.schemaVersion,
    sessionId: ev.sessionId,
    epoch: ev.epoch,
    seq: ev.seq,
    frame: ev.frame,
    tMs: ev.tMs,
    kind: ev.kind,
    payload: ev.payload,
  };
}

/** Serialize a single `TableEventV2` as a compact sorted-key JSON line. */
export function tableEventV2ToJsonl(ev: TableEventV2): string {
  return canonicalJsonStringify(tableEventV2ToJson(ev));
}

/** Serialize a sequence of `TableEventV2` records as canonical sorted-key JSONL. */
export function eventsToJsonl(events: readonly TableEventV2[]): string {
  if (events.length === 0) return "";
  return `${events.map((ev) => tableEventV2ToJsonl(ev)).join("\n")}\n`;
}

/** Options for `TableStateV2.step`. */
export interface TableStepOptions {
  readonly frameSize: readonly [number, number];
  readonly hands?: readonly TableNormalizedRect[];
  readonly emitSnapshot?: boolean;
}

/** Output of a single causal `TableStateV2.step` call. */
export interface TableStepResult {
  readonly frame: number;
  readonly tMs: number;
  readonly epoch: number;
  readonly layout: TableLayout;
  readonly cards: readonly CardStateV2[];
  readonly events: readonly TableEventV2[];
  readonly hands: readonly TableNormalizedRect[];
}

/** Read-only snapshot returned by `TableStateV2.snapshot()`. */
export interface TableStateSnapshot {
  readonly epoch: number;
  readonly seq: number;
  readonly frameCount: number;
  readonly layout: TableLayout;
  readonly cards: readonly CardStateV2[];
  readonly hands: readonly TableNormalizedRect[];
}

export interface SuggestLayoutOptions {
  readonly centerBandFrac?: number;
  readonly angleTolDeg?: number;
  readonly minVotersPerSide?: number;
  readonly minOverallPurity?: number;
  readonly minSidePurity?: number;
  readonly minLeadPp?: number;
}

type HandShape = TableNormalizedRect | readonly (readonly number[])[];

function handBorderCue(
  hands: readonly HandShape[],
  edgeBand = 0.08,
): "2p_lr" | "2p_tb" | "mixed" | null {
  let lrVotes = 0;
  let tbVotes = 0;
  for (let i = 0; i < hands.length; i++) {
    const h = hands[i]!;
    if (h.length !== 4) continue;
    let x0: number;
    let x1: number;
    let y0: number;
    let y1: number;
    if (Array.isArray(h[0])) {
      const pts = h as readonly (readonly number[])[];
      x0 = Math.min(pts[0]![0]!, pts[1]![0]!, pts[2]![0]!, pts[3]![0]!);
      x1 = Math.max(pts[0]![0]!, pts[1]![0]!, pts[2]![0]!, pts[3]![0]!);
      y0 = Math.min(pts[0]![1]!, pts[1]![1]!, pts[2]![1]!, pts[3]![1]!);
      y1 = Math.max(pts[0]![1]!, pts[1]![1]!, pts[2]![1]!, pts[3]![1]!);
    } else {
      const rect = h as TableNormalizedRect;
      x0 = rect[0];
      y0 = rect[1];
      x1 = rect[0] + rect[2];
      y1 = rect[1] + rect[3];
    }
    const touchesLr = x0 <= edgeBand || x1 >= 1.0 - edgeBand;
    const touchesTb = y0 <= edgeBand || y1 >= 1.0 - edgeBand;
    if (touchesLr && !touchesTb) lrVotes += 1;
    else if (touchesTb && !touchesLr) tbVotes += 1;
  }
  if (lrVotes === 0 && tbVotes === 0) return null;
  if (lrVotes > tbVotes) return "2p_lr";
  if (tbVotes > lrVotes) return "2p_tb";
  return "mixed";
}

/**
 * Suggest `2p_lr` or `2p_tb` when settled non-HUD voters meet strict purity margins.
 * Suggestion-only: callers decide whether to apply the result. Returns `null` on
 * low-voter, rested-heavy, or ambiguous boards.
 */
export function suggestLayout(
  tracks: readonly CardStateV2[],
  hands: readonly HandShape[] = [],
  opts: SuggestLayoutOptions = {},
): LayoutSuggestion | null {
  const centerBandFrac = opts.centerBandFrac ?? DEFAULT_CENTER_BAND_FRAC;
  const angleTolDeg = opts.angleTolDeg ?? 35.0;
  const minVotersPerSide = opts.minVotersPerSide ?? 3;
  const minOverallPurity = opts.minOverallPurity ?? 0.85;
  const minSidePurity = opts.minSidePurity ?? 0.75;
  const minLeadPp = opts.minLeadPp ?? 20.0;

  const unique = new Map<string, CardStateV2>();
  for (let i = 0; i < tracks.length; i++) {
    const tr = tracks[i]!;
    if (!tr.settled || tr.angleDeg === null || tr.suspectOverlay) continue;
    if (!unique.has(tr.instanceId)) unique.set(tr.instanceId, tr);
  }
  const voters = [...unique.values()];
  if (voters.length === 0) return null;

  const halfBand = 0.5 * centerBandFrac;
  const left = voters.filter((t) => t.center[0] < 0.5 - halfBand);
  const right = voters.filter((t) => t.center[0] > 0.5 + halfBand);
  const top = voters.filter((t) => t.center[1] < 0.5 - halfBand);
  const bottom = voters.filter((t) => t.center[1] > 0.5 + halfBand);

  const lOk = left.filter((t) => circularDiffDeg(t.angleDeg ?? 0.0, 90.0) <= angleTolDeg).length;
  const rOk = right.filter((t) => circularDiffDeg(t.angleDeg ?? 0.0, -90.0) <= angleTolDeg).length;
  const tOk = top.filter((t) => circularDiffDeg(t.angleDeg ?? 0.0, 180.0) <= angleTolDeg).length;
  const bOk = bottom.filter((t) => circularDiffDeg(t.angleDeg ?? 0.0, 0.0) <= angleTolDeg).length;

  const lrTotal = left.length + right.length;
  const tbTotal = top.length + bottom.length;
  const lrOverall = lrTotal > 0 ? (lOk + rOk) / lrTotal : 0.0;
  const tbOverall = tbTotal > 0 ? (tOk + bOk) / tbTotal : 0.0;

  const handCue = handBorderCue(hands);
  const candidates: LayoutSuggestion[] = [];

  if (left.length >= minVotersPerSide && right.length >= minVotersPerSide) {
    const lp = lOk / left.length;
    const rp = rOk / right.length;
    const leadPp = (lrOverall - tbOverall) * 100.0;
    if (
      lrOverall >= minOverallPurity &&
      lp >= minSidePurity &&
      rp >= minSidePurity &&
      leadPp >= minLeadPp
    ) {
      candidates.push({
        layout: "2p_lr",
        overallPurity: lrOverall,
        sideAPurity: lp,
        sideBPurity: rp,
        sideAVoters: left.length,
        sideBVoters: right.length,
        competingPurity: tbOverall,
        marginPp: leadPp,
        handBorderCue: handCue,
      });
    }
  }

  if (top.length >= minVotersPerSide && bottom.length >= minVotersPerSide) {
    const tp = tOk / top.length;
    const bp = bOk / bottom.length;
    const leadPp = (tbOverall - lrOverall) * 100.0;
    if (
      tbOverall >= minOverallPurity &&
      tp >= minSidePurity &&
      bp >= minSidePurity &&
      leadPp >= minLeadPp
    ) {
      candidates.push({
        layout: "2p_tb",
        overallPurity: tbOverall,
        sideAPurity: tp,
        sideBPurity: bp,
        sideAVoters: top.length,
        sideBVoters: bottom.length,
        competingPurity: lrOverall,
        marginPp: leadPp,
        handBorderCue: handCue,
      });
    }
  }

  return candidates.length === 1 ? candidates[0]! : null;
}

interface InstanceState {
  instanceId: string;
  trackId: string;
  cardId: string;
  name: string;
  identity: string;
  enteredTMs: number;
  lastSeenTMs: number;
  enteredEmitted: boolean;
  angleDeg: number | null;
  relativeAngleDeg: number | null;
  pose: PoseKind;
  tapped: boolean | null;
  seat: string | null;
  settled: boolean;
  held: boolean;
  suspectOverlay: boolean;
  pendingAngles: number[];
  pendingPose: PoseKind | null;
  pendingPoseStreak: number;
  anchorCenterPx: readonly [number, number] | null;
  anchorCenterNorm: readonly [number, number] | null;
  anchorShortEdgePx: number;
  anchorSeat: string | null;
  pendingMoveCentersPx: Array<readonly [number, number]>;
  lastShortEdgePx: number;
  lastHandNearTMs: number | null;
  lastCardState: CardStateV2 | null;
}

interface RetiredTrackRecord {
  readonly instanceId: string;
  readonly trackId: string;
  readonly cardId: string;
  readonly seat: string | null;
  readonly box: TableNormalizedRect;
  readonly center: readonly [number, number];
  readonly shortEdgePx: number;
  readonly removedAtMs: number;
}

interface DiscardSpot {
  readonly center: readonly [number, number];
  readonly shortPx: number;
  readonly cardIds: Set<string>;
  confirmed: boolean;
  lastTMs: number;
}

/**
 * Deterministic causal reducer producing `TableEventV2` from `BoardStepResult`.
 * Cross-track re-ID runs once when a newly confirmed track first enters, matching
 * unambiguously against eligible retired records within `reidMaxAgeSec`.
 */
export class TableStateV2 {
  readonly config: Readonly<Required<TableStateConfig>>;
  private _layout: TableLayout;
  private _epoch = 1;
  private _seq = 0;
  private _nextInstanceNum = 0;
  private _frameCount = 0;
  private _lastTMs = 0;
  private _layoutEmitted = false;
  private readonly _instances = new Map<string, InstanceState>();
  private _retired: RetiredTrackRecord[] = [];
  private _discardSpots: DiscardSpot[] = [];
  private _currentCards: readonly CardStateV2[] = [];
  private _recentHands: readonly TableNormalizedRect[] = [];

  constructor(layout: TableLayout | null = null, config: TableStateConfig = {}) {
    this.config = validateTableStateConfig(config);
    this._layout = layout ?? TableLayout.preset("unset");
  }

  get layout(): TableLayout {
    return this._layout;
  }

  get epoch(): number {
    return this._epoch;
  }

  get seq(): number {
    return this._seq;
  }

  get frameCount(): number {
    return this._frameCount;
  }

  get cards(): readonly CardStateV2[] {
    return this._currentCards;
  }

  get activeCards(): readonly CardStateV2[] {
    return this._currentCards;
  }

  snapshot(): TableStateSnapshot {
    return {
      epoch: this._epoch,
      seq: this._seq,
      frameCount: this._frameCount,
      layout: this._layout,
      cards: this._currentCards,
      hands: this._recentHands,
    };
  }

  private emit(
    kind: TableEventKind,
    payload: Record<string, unknown>,
    frame: number,
    tMs: number,
  ): TableEventV2 {
    this._seq += 1;
    return {
      schemaVersion: TABLE_EVENT_SCHEMA_VERSION,
      sessionId: this.config.sessionId,
      epoch: this._epoch,
      seq: this._seq,
      frame,
      tMs,
      kind,
      payload,
    };
  }

  private allocInstanceId(): string {
    this._nextInstanceNum += 1;
    return `${this._epoch}:${this._nextInstanceNum}`;
  }

  private admitTrack(snap: TrackSnapshot, fw: number, fh: number): boolean {
    const useSettled =
      snap.state === "OCCLUDED_BY" || snap.state === "MISSING" || snap.state === "MOVING";
    const refBox =
      useSettled && snap.settledBox[2] > 0.0 && snap.settledBox[3] > 0.0
        ? snap.settledBox
        : snap.box;
    const refQuad = useSettled && snap.settledQuad !== null ? snap.settledQuad : snap.quad;
    const [cxPx, cyPx] = centerPx(refBox, refQuad);
    const nx = cxPx / fw;
    const ny = cyPx / fh;
    for (let i = 0; i < this._layout.excludeRects.length; i++) {
      if (pointInRect(nx, ny, this._layout.excludeRects[i]!)) return false;
    }
    if (this._layout.tableRoi === null) return true;
    if (!pointInRect(nx, ny, this._layout.tableRoi)) return false;
    if (this._layout.minRoiAreaFrac > 0.0) {
      const cov = rectCoverFrac(refQuad, refBox, this._layout.tableRoi, fw, fh);
      if (cov < this._layout.minRoiAreaFrac) return false;
    }
    return true;
  }

  private computeOverlayFlags(
    admitted: readonly TrackSnapshot[],
    fw: number,
    fh: number,
  ): Map<string, boolean> {
    const flags = new Map<string, boolean>();
    if (this._layout.tableRoi !== null || admitted.length < this.config.hudMinTracks) {
      for (let i = 0; i < admitted.length; i++) flags.set(admitted[i]!.trackId, false);
      return flags;
    }
    const areas: number[] = [];
    const perTrack: Array<readonly [string, number, number, number]> = [];
    for (let i = 0; i < admitted.length; i++) {
      const s = admitted[i]!;
      const refBox = s.settledBox[2] > 0.0 && s.settledBox[3] > 0.0 ? s.settledBox : s.box;
      const refQuad = s.settledQuad !== null ? s.settledQuad : s.quad;
      const area = quadAreaNorm(refQuad, refBox, fw, fh);
      const [cxPx, cyPx] = centerPx(refBox, refQuad);
      areas.push(area);
      perTrack.push([s.trackId, area, cxPx / fw, cyPx / fh]);
    }
    areas.sort((a, b) => a - b);
    const mid = Math.floor(areas.length / 2);
    const medianArea =
      areas.length % 2 === 1 ? areas[mid]! : 0.5 * (areas[mid - 1]! + areas[mid]!);
    if (medianArea <= 1e-9) {
      for (let i = 0; i < admitted.length; i++) flags.set(admitted[i]!.trackId, false);
      return flags;
    }
    const bf = this.config.hudBorderFrac;
    for (let i = 0; i < perTrack.length; i++) {
      const [tid, area, nx, ny] = perTrack[i]!;
      const inBorder = nx < bf || nx > 1.0 - bf || ny < bf || ny > 1.0 - bf;
      flags.set(
        tid,
        (area > this.config.hudBorderAreaMult * medianArea && inBorder) ||
          area > this.config.hudGlobalAreaMult * medianArea,
      );
    }
    return flags;
  }

  private resetPoseForLayoutChange(): void {
    for (const inst of this._instances.values()) {
      inst.relativeAngleDeg = null;
      inst.pose = "unknown";
      inst.tapped = null;
      inst.seat = null;
      inst.settled = false;
      inst.pendingAngles = [];
      inst.pendingPose = null;
      inst.pendingPoseStreak = 0;
      inst.anchorSeat = null;
      inst.pendingMoveCentersPx = [];
    }
  }

  private cardInLayout(card: CardStateV2): boolean {
    const [nx, ny] = card.center;
    for (let i = 0; i < this._layout.excludeRects.length; i++) {
      if (pointInRect(nx, ny, this._layout.excludeRects[i]!)) return false;
    }
    if (this._layout.tableRoi !== null && !pointInRect(nx, ny, this._layout.tableRoi)) {
      return false;
    }
    return true;
  }

  private refreshCurrentCardsForLayout(): void {
    const refreshed: CardStateV2[] = [];
    for (const inst of this._instances.values()) {
      const last = inst.lastCardState;
      if (last === null) continue;
      const resetCard: CardStateV2 = {
        ...last,
        relativeAngleDeg: null,
        pose: "unknown",
        tapped: null,
        seat: null,
        settled: false,
      };
      inst.lastCardState = resetCard;
      if (this.cardInLayout(resetCard)) refreshed.push(resetCard);
    }
    refreshed.sort((a, b) => instanceSortKey(a.instanceId) - instanceSortKey(b.instanceId));
    this._currentCards = refreshed;
  }

  private pruneRetired(tMs: number): void {
    const maxAgeMs = roundHalfEven(this.config.reidMaxAgeSec * 1000.0, 0);
    if (!this.config.reidEnabled || maxAgeMs <= 0 || this.config.reidMaxRetired <= 0) {
      this._retired = [];
      return;
    }
    this._retired = this._retired.filter((rec) => {
      const age = tMs - rec.removedAtMs;
      return age >= 0 && age <= maxAgeMs;
    });
    if (this._retired.length > this.config.reidMaxRetired) {
      this._retired.sort(
        (a, b) => a.removedAtMs - b.removedAtMs || instanceSortKey(a.instanceId) - instanceSortKey(b.instanceId),
      );
      this._retired = this._retired.slice(-this.config.reidMaxRetired);
    }
  }

  private pruneDiscardSpots(tMs: number): void {
    const confirmWindowMs = roundHalfEven(this.config.discardConfirmWindowSec * 1000.0, 0);
    const staleMs = roundHalfEven(this.config.discardStaleSec * 1000.0, 0);
    const kept: DiscardSpot[] = [];
    for (let i = 0; i < this._discardSpots.length; i++) {
      const spot = this._discardSpots[i]!;
      const ageMs = tMs - spot.lastTMs;
      const limitMs = spot.confirmed ? staleMs : confirmWindowMs;
      if (ageMs >= 0 && ageMs <= limitMs) kept.push(spot);
    }
    this._discardSpots = kept;
  }

  private recordDiscardReplacement(
    cardId: string,
    center: readonly [number, number],
    shortPx: number,
    fw: number,
    fh: number,
    tMs: number,
  ): boolean {
    let bestSpot: DiscardSpot | null = null;
    let bestDist = Infinity;
    for (let i = 0; i < this._discardSpots.length; i++) {
      const spot = this._discardSpots[i]!;
      const refShort = 0.5 * (spot.shortPx + shortPx);
      const dist = pixelDistShort(center, spot.center, fw, fh, refShort);
      if (dist <= this.config.discardSpotRadiusShortEdges && dist < bestDist) {
        bestDist = dist;
        bestSpot = spot;
      }
    }
    if (bestSpot !== null) {
      if (bestSpot.cardIds.size < MAX_DISCARD_SPOT_CARDS) {
        bestSpot.cardIds.add(cardId);
      }
      bestSpot.lastTMs = tMs;
      if (bestSpot.cardIds.size >= this.config.discardMinReplacements) {
        bestSpot.confirmed = true;
      }
      return bestSpot.confirmed;
    }
    const spot: DiscardSpot = {
      center,
      shortPx,
      cardIds: new Set([cardId]),
      confirmed: false,
      lastTMs: tMs,
    };
    if (this._discardSpots.length >= MAX_DISCARD_SPOTS) {
      let evictIdx = 0;
      let evictConf = this._discardSpots[0]!.confirmed ? 1 : 0;
      let evictT = this._discardSpots[0]!.lastTMs;
      for (let i = 1; i < this._discardSpots.length; i++) {
        const cur = this._discardSpots[i]!;
        const curConf = cur.confirmed ? 1 : 0;
        if (curConf < evictConf || (curConf === evictConf && cur.lastTMs < evictT)) {
          evictIdx = i;
          evictConf = curConf;
          evictT = cur.lastTMs;
        }
      }
      this._discardSpots.splice(evictIdx, 1);
    }
    this._discardSpots.push(spot);
    return false;
  }

  private isDiscardSpot(
    center: readonly [number, number],
    shortPx: number,
    fw: number,
    fh: number,
  ): boolean {
    for (let i = 0; i < this._discardSpots.length; i++) {
      const spot = this._discardSpots[i]!;
      if (!spot.confirmed) continue;
      const refShort = 0.5 * (spot.shortPx + shortPx);
      if (pixelDistShort(center, spot.center, fw, fh, refShort) <= this.config.discardSpotRadiusShortEdges) {
        return true;
      }
    }
    return false;
  }

  private matchRelinks(
    newSnaps: readonly TrackSnapshot[],
    fw: number,
    fh: number,
    tMs: number,
  ): Map<string, RetiredTrackRecord> {
    const matched = new Map<string, RetiredTrackRecord>();
    if (!this.config.reidEnabled || newSnaps.length === 0 || this._retired.length === 0) {
      return matched;
    }
    const liveInstanceIds = new Set<string>();
    for (const inst of this._instances.values()) liveInstanceIds.add(inst.instanceId);
    const retiredByCid = new Map<string, RetiredTrackRecord[]>();
    for (let i = 0; i < this._retired.length; i++) {
      const rec = this._retired[i]!;
      if (liveInstanceIds.has(rec.instanceId)) continue;
      let list = retiredByCid.get(rec.cardId);
      if (!list) {
        list = [];
        retiredByCid.set(rec.cardId, list);
      }
      list.push(rec);
    }

    const proposed = new Map<string, RetiredTrackRecord>();
    const claimCounts = new Map<string, number>();
    for (let i = 0; i < newSnaps.length; i++) {
      const snap = newSnaps[i]!;
      if (snap.lockedCardId === null) continue;
      const cands = retiredByCid.get(snap.lockedCardId);
      if (!cands || cands.length === 0) continue;
      let pick: RetiredTrackRecord;
      if (cands.length === 1) {
        pick = cands[0]!;
      } else {
        const [cxPx, cyPx] = centerPx(snap.box, snap.quad);
        const toCenter: readonly [number, number] = [clamp01(cxPx / fw), clamp01(cyPx / fh)];
        const ranked = cands
          .map((r) => ({
            dist: Math.hypot(toCenter[0] - r.center[0], toCenter[1] - r.center[1]),
            age: tMs - r.removedAtMs,
            sortKey: instanceSortKey(r.instanceId),
            rec: r,
          }))
          .sort((a, b) => a.dist - b.dist || a.age - b.age || a.sortKey - b.sortKey);
        const best = ranked[0]!;
        const second = ranked[1]!;
        if (
          !(
            best.dist <= second.dist * REID_DISAMBIG_RATIO &&
            second.dist - best.dist >= REID_DISAMBIG_MIN_MARGIN_NORM
          )
        ) {
          continue;
        }
        pick = best.rec;
      }
      proposed.set(snap.trackId, pick);
      claimCounts.set(pick.instanceId, (claimCounts.get(pick.instanceId) ?? 0) + 1);
    }

    const consumedIds = new Set<string>();
    for (const [tid, rec] of proposed.entries()) {
      if ((claimCounts.get(rec.instanceId) ?? 0) === 1) {
        matched.set(tid, rec);
        consumedIds.add(rec.instanceId);
      }
    }
    if (consumedIds.size > 0) {
      this._retired = this._retired.filter((rec) => !consumedIds.has(rec.instanceId));
    }
    return matched;
  }

  /** Update the active table layout; increments `epoch` when the layout changes. */
  setLayout(layout: TableLayout, opts?: { tSec?: number | null }): TableEventV2 {
    const tMs =
      opts?.tSec === undefined || opts.tSec === null
        ? this._lastTMs
        : roundHalfEven(opts.tSec * 1000.0, 0);
    if (!layout.equals(this._layout)) {
      this._epoch += 1;
      this._layout = layout;
      this._retired = [];
      this._discardSpots = [];
      this.resetPoseForLayoutChange();
      this.refreshCurrentCardsForLayout();
    }
    this._layoutEmitted = true;
    return this.emit("table.layout", { layout: this._layout.toJson() }, this._frameCount, tMs);
  }

  /** Retire all active instances, advance `epoch` (never resetting counters), and emit `table.reset`. */
  reset(opts?: { tSec?: number | null; reason?: string }): readonly TableEventV2[] {
    const tMs =
      opts?.tSec === undefined || opts.tSec === null
        ? this._lastTMs
        : roundHalfEven(opts.tSec * 1000.0, 0);
    const reason = opts?.reason ?? "reset";
    const events: TableEventV2[] = [];
    const enteredInsts = [...this._instances.values()]
      .filter((inst) => inst.enteredEmitted)
      .sort((a, b) => instanceSortKey(a.instanceId) - instanceSortKey(b.instanceId));
    for (let i = 0; i < enteredInsts.length; i++) {
      const inst = enteredInsts[i]!;
      events.push(
        this.emit(
          "card.left",
          {
            instanceId: inst.instanceId,
            trackId: inst.trackId,
            cardId: inst.cardId,
            name: inst.name,
            reason,
          },
          this._frameCount,
          tMs,
        ),
      );
    }
    this._instances.clear();
    this._retired = [];
    this._discardSpots = [];
    this._recentHands = [];
    this._currentCards = [];
    this._epoch += 1;
    events.push(
      this.emit("table.reset", { reason, newEpoch: this._epoch }, this._frameCount, tMs),
    );
    return events;
  }

  /** Return a read-only layout suggestion from current settled non-HUD cards. */
  suggestLayout(opts?: { hands?: readonly HandShape[] }): LayoutSuggestion | null {
    const hands = opts?.hands && opts.hands.length > 0 ? opts.hands : this._recentHands;
    return suggestLayout(this._currentCards, hands, {
      centerBandFrac: this._layout.centerBandFrac,
    });
  }

  private clearPending(inst: InstanceState): void {
    inst.pendingAngles = [];
    inst.pendingPose = null;
    inst.pendingPoseStreak = 0;
    inst.pendingMoveCentersPx = [];
  }

  private cardStateFromSnap(
    inst: InstanceState,
    snap: TrackSnapshot,
    fw: number,
    fh: number,
  ): CardStateV2 {
    const [bx, by, bw, bh] = snap.box;
    const nbox: TableNormalizedRect = [
      clamp01(bx / fw),
      clamp01(by / fh),
      clamp01(bw / fw),
      clamp01(bh / fh),
    ];
    const nquad: readonly (readonly [number, number])[] | null =
      snap.quad !== null
        ? snap.quad.map(([x, y]) => [clamp01(x / fw), clamp01(y / fh)] as const)
        : null;
    const [cxPx, cyPx] = centerPx(snap.box, snap.quad);
    const center: readonly [number, number] = [clamp01(cxPx / fw), clamp01(cyPx / fh)];
    return {
      instanceId: inst.instanceId,
      trackId: inst.trackId,
      cardId: inst.cardId,
      name: inst.name,
      identity: inst.identity,
      boardState: snap.state,
      center,
      box: nbox,
      quad: nquad,
      angleDeg: inst.angleDeg,
      relativeAngleDeg: inst.relativeAngleDeg,
      pose: inst.pose,
      tapped: inst.tapped,
      seat: inst.seat,
      settled: inst.settled,
      held: inst.held,
      suspectOverlay: inst.suspectOverlay,
      confidence: snap.lockConfidence,
      enteredTMs: inst.enteredTMs,
      lastSeenTMs: inst.lastSeenTMs,
    };
  }

  /** Advance the causal state machine by one `BoardStepResult` frame. */
  step(boardStep: BoardStepResult, opts: TableStepOptions): TableStepResult {
    const fw = Math.max(1, Math.trunc(opts.frameSize[0]));
    const fh = Math.max(1, Math.trunc(opts.frameSize[1]));
    const frame = Math.trunc(boardStep.frameIndex);
    const tMs = roundHalfEven(boardStep.tSec * 1000.0, 0);
    const hands = opts.hands ?? [];
    this._lastTMs = tMs;
    this._frameCount = frame + 1;
    this._recentHands = [...hands];
    const wantSnap = opts.emitSnapshot ?? this.config.emitSnapshots;

    const preludeEvents: TableEventV2[] = [];
    const leftBucket: Array<readonly [number, Record<string, unknown>]> = [];
    const identBucket: Array<readonly [number, Record<string, unknown>]> = [];
    const enteredBucket: Array<readonly [number, Record<string, unknown>]> = [];
    const movedBucket: Array<readonly [number, Record<string, unknown>]> = [];
    const turnedBucket: Array<readonly [number, Record<string, unknown>]> = [];

    if (boardStep.discontinuity) {
      const enteredInsts = [...this._instances.values()]
        .filter((inst) => inst.enteredEmitted)
        .sort((a, b) => instanceSortKey(a.instanceId) - instanceSortKey(b.instanceId));
      for (let i = 0; i < enteredInsts.length; i++) {
        const inst = enteredInsts[i]!;
        preludeEvents.push(
          this.emit(
            "card.left",
            {
              instanceId: inst.instanceId,
              trackId: inst.trackId,
              cardId: inst.cardId,
              name: inst.name,
              reason: "discontinuity",
            },
            frame,
            tMs,
          ),
        );
      }
      this._instances.clear();
      this._retired = [];
      this._discardSpots = [];
      this._epoch += 1;
      preludeEvents.push(
        this.emit("table.reset", { reason: "discontinuity", newEpoch: this._epoch }, frame, tMs),
      );
    }

    if (!this._layoutEmitted) {
      this._layoutEmitted = true;
      preludeEvents.push(
        this.emit("table.layout", { layout: this._layout.toJson() }, frame, tMs),
      );
    }

    const removedReasons = new Map<string, string>();
    for (let i = 0; i < boardStep.removedTracks.length; i++) {
      const r = boardStep.removedTracks[i]!;
      removedReasons.set(r.trackId, r.reason);
    }

    const admittedSnaps = boardStep.tracks.filter((s) => this.admitTrack(s, fw, fh));
    const admittedByTid = new Map<string, TrackSnapshot>();
    const confirmedSnaps: TrackSnapshot[] = [];
    const confirmedByTid = new Map<string, TrackSnapshot>();
    for (let i = 0; i < admittedSnaps.length; i++) {
      const s = admittedSnaps[i]!;
      admittedByTid.set(s.trackId, s);
      if (s.confirmed && s.lockedCardId !== null) {
        confirmedSnaps.push(s);
        confirmedByTid.set(s.trackId, s);
      }
    }
    const allByTid = new Map<string, TrackSnapshot>();
    for (let i = 0; i < boardStep.tracks.length; i++) {
      const s = boardStep.tracks[i]!;
      allByTid.set(s.trackId, s);
    }
    const overlayFlags = this.computeOverlayFlags(admittedSnaps, fw, fh);

    this.pruneRetired(tMs);
    this.pruneDiscardSpots(tMs);
    const handMargin = this.config.handProximityMargin;
    const handWindowMs = roundHalfEven(this.config.handProximityWindowSec * 1000.0, 0);
    const maxAgeMs = roundHalfEven(this.config.reidMaxAgeSec * 1000.0, 0);
    const reidPoolActive =
      this.config.reidEnabled && maxAgeMs > 0 && this.config.reidMaxRetired > 0;

    // Departures (removed by BoardGraph, flipped face-down/unconfirmed, or excluded by ROI).
    const departingTids = [...this._instances.keys()]
      .filter((tid) => !confirmedByTid.has(tid))
      .sort((a, b) => {
        const ia = this._instances.get(a)!;
        const ib = this._instances.get(b)!;
        return instanceSortKey(ia.instanceId) - instanceSortKey(ib.instanceId);
      });

    for (let i = 0; i < departingTids.length; i++) {
      const tid = departingTids[i]!;
      const inst = this._instances.get(tid)!;
      this._instances.delete(tid);
      if (inst.enteredEmitted) {
        let reason: string;
        if (removedReasons.has(tid)) reason = removedReasons.get(tid)!;
        else if (admittedByTid.has(tid)) reason = "face_hidden";
        else if (allByTid.has(tid)) reason = "roi_excluded";
        else reason = "clear";

        const lastState = inst.lastCardState;
        const departPayload: Record<string, unknown> = {
          instanceId: inst.instanceId,
          trackId: inst.trackId,
          cardId: inst.cardId,
          name: inst.name,
          reason,
        };
        if (reason === "replaced" && lastState !== null) {
          const shortPx =
            inst.lastShortEdgePx > 0.0
              ? inst.lastShortEdgePx
              : inst.anchorShortEdgePx > 0.0
                ? inst.anchorShortEdgePx
                : Math.max(1e-6, Math.min(lastState.box[2] * fw, lastState.box[3] * fh));
          if (this.recordDiscardReplacement(inst.cardId, lastState.center, shortPx, fw, fh, tMs)) {
            departPayload.transition = "board_to_discard";
          }
        } else if (REID_ELIGIBLE_REASONS.has(reason) && lastState !== null) {
          const handNearDep =
            boxNearAnyHand(lastState.box, hands, handMargin) ||
            (inst.lastHandNearTMs !== null &&
              tMs - inst.lastHandNearTMs >= 0 &&
              tMs - inst.lastHandNearTMs <= handWindowMs);
          if (handNearDep) departPayload.transition = "hand_pickup";
          if (reidPoolActive) {
            const shortPx =
              inst.lastShortEdgePx > 0.0
                ? inst.lastShortEdgePx
                : inst.anchorShortEdgePx > 0.0
                  ? inst.anchorShortEdgePx
                  : Math.max(1e-6, Math.min(lastState.box[2] * fw, lastState.box[3] * fh));
            let depSeat = inst.seat;
            if (depSeat === null) {
              const seatSpec = this._layout.seatFor(lastState.center[0], lastState.center[1]);
              depSeat = seatSpec !== null ? seatSpec.seatId : null;
            }
            this._retired.push({
              instanceId: inst.instanceId,
              trackId: inst.trackId,
              cardId: inst.cardId,
              seat: depSeat,
              box: lastState.box,
              center: lastState.center,
              shortEdgePx: shortPx,
              removedAtMs: tMs,
            });
            if (this._retired.length > this.config.reidMaxRetired) {
              this._retired.sort(
                (a, b) =>
                  a.removedAtMs - b.removedAtMs ||
                  instanceSortKey(a.instanceId) - instanceSortKey(b.instanceId),
              );
              this._retired = this._retired.slice(-this.config.reidMaxRetired);
            }
          }
        }
        leftBucket.push([instanceSortKey(inst.instanceId), departPayload]);
      }
    }

    const newSnaps = confirmedSnaps.filter((s) => !this._instances.has(s.trackId));
    const relinkMatches = this.matchRelinks(newSnaps, fw, fh, tMs);

    const settleN = this.config.settleFramesNeeded;
    const cardsList: CardStateV2[] = [];

    for (let i = 0; i < confirmedSnaps.length; i++) {
      const snap = confirmedSnaps[i]!;
      const cardId = snap.lockedCardId!;
      const ident = snap.lockedIdentity ?? cardId;
      const name = snap.lockedName ?? cardId;
      let isNew = false;
      let relinkRec: RetiredTrackRecord | null = null;
      let inst = this._instances.get(snap.trackId);
      if (!inst) {
        relinkRec = relinkMatches.get(snap.trackId) ?? null;
        inst = {
          instanceId: this.allocInstanceId(),
          trackId: snap.trackId,
          cardId,
          name,
          identity: ident,
          enteredTMs: tMs,
          lastSeenTMs: tMs,
          enteredEmitted: false,
          angleDeg: null,
          relativeAngleDeg: null,
          pose: "unknown",
          tapped: null,
          seat: null,
          settled: false,
          held: false,
          suspectOverlay: false,
          pendingAngles: [],
          pendingPose: null,
          pendingPoseStreak: 0,
          anchorCenterPx: null,
          anchorCenterNorm: null,
          anchorShortEdgePx: 0.0,
          anchorSeat: null,
          pendingMoveCentersPx: [],
          lastShortEdgePx: 0.0,
          lastHandNearTMs: null,
          lastCardState: null,
        };
        this._instances.set(snap.trackId, inst);
        isNew = true;
      } else {
        if (inst.cardId !== cardId || inst.identity !== ident) {
          const prevCardId = inst.cardId;
          const prevName = inst.name;
          const prevIdent = inst.identity;
          inst.cardId = cardId;
          inst.name = name;
          inst.identity = ident;
          this.clearPending(inst);
          identBucket.push([
            instanceSortKey(inst.instanceId),
            {
              instanceId: inst.instanceId,
              trackId: inst.trackId,
              fromCardId: prevCardId,
              fromName: prevName,
              fromIdentity: prevIdent,
              toCardId: inst.cardId,
              toName: inst.name,
              toIdentity: inst.identity,
              cardId: inst.cardId,
              name: inst.name,
              identity: inst.identity,
              confidence: roundHalfEven(snap.lockConfidence, 4),
            },
          ]);
        }
        if (snap.state === "VISIBLE" || snap.state === "MOVING") {
          inst.lastSeenTMs = tMs;
        }
      }

      inst.suspectOverlay = overlayFlags.get(snap.trackId) ?? false;

      const cleanSettled =
        snap.state === "VISIBLE" &&
        snap.confirmed &&
        snap.lockedCardId !== null &&
        snap.settledQuad !== null &&
        snap.observedLook !== null &&
        snap.observedMatchesLock;

      if (!cleanSettled) {
        inst.settled = false;
        inst.held =
          snap.state === "MOVING" ||
          snap.state === "OCCLUDED_BY" ||
          snap.state === "MISSING" ||
          !snap.observedMatchesLock;
        this.clearPending(inst);
      } else {
        const settledQuad = snap.settledQuad!;
        const observedLook = snap.observedLook!;
        inst.held = false;
        const rawAngle = foldAngleDeg(settledQuad, observedLook);
        const [scxPx, scyPx] = centerPx(snap.settledBox, settledQuad);
        const scxNorm = clamp01(scxPx / fw);
        const scyNorm = clamp01(scyPx / fh);
        const curShortPx = quadShortEdgePx(settledQuad, snap.settledBox);
        const seatSpec = this._layout.seatFor(scxNorm, scyNorm);
        const curSeatId = seatSpec !== null ? seatSpec.seatId : null;

        if (inst.pendingAngles.length > 0) {
          const pendMean = circularMeanDeg(inst.pendingAngles);
          if (circularDiffDeg(rawAngle, pendMean) <= this.config.angleAgreeDeg) {
            inst.pendingAngles.push(rawAngle);
          } else {
            inst.pendingAngles = [rawAngle];
          }
        } else {
          inst.pendingAngles = [rawAngle];
        }
        if (inst.pendingAngles.length > settleN) {
          inst.pendingAngles = inst.pendingAngles.slice(-settleN);
        }

        let candPose: PoseKind;
        if (this._layout.layout === "unset") {
          candPose = "unknown";
        } else if (seatSpec !== null) {
          const rawRel = wrapDeg180(rawAngle - seatSpec.uprightDeg);
          candPose = classifyFoldedPose(foldRelativeDeg(rawRel), inst.pose, {
            tapThresh: this.config.tapFoldDeg,
            untapThresh: this.config.untapFoldDeg,
          });
        } else {
          const axis: "horizontal" | "vertical" =
            this._layout.layout === "2p_lr" ? "horizontal" : "vertical";
          candPose = classifyFoldedPose(axisPoseFoldDeg(rawAngle, axis), inst.pose, {
            tapThresh: this.config.tapFoldDeg,
            untapThresh: this.config.untapFoldDeg,
          });
        }

        if (candPose === inst.pendingPose) {
          inst.pendingPoseStreak += 1;
        } else {
          inst.pendingPose = candPose;
          inst.pendingPoseStreak = 1;
        }

        let readyToMove = false;
        if (inst.anchorCenterPx === null) {
          inst.anchorCenterPx = [scxPx, scyPx];
          inst.anchorCenterNorm = [scxNorm, scyNorm];
          inst.anchorShortEdgePx = curShortPx;
          inst.anchorSeat = curSeatId;
          inst.pendingMoveCentersPx = [];
        } else {
          const [ancCx, ancCy] = inst.anchorCenterPx;
          const distShort =
            Math.hypot(scxPx - ancCx, scyPx - ancCy) / Math.max(1e-6, inst.anchorShortEdgePx);
          if (distShort >= this.config.moveDistShortEdges) {
            if (inst.pendingMoveCentersPx.length > 0) {
              let sumX = 0;
              let sumY = 0;
              for (let j = 0; j < inst.pendingMoveCentersPx.length; j++) {
                sumX += inst.pendingMoveCentersPx[j]![0];
                sumY += inst.pendingMoveCentersPx[j]![1];
              }
              const pmx = sumX / inst.pendingMoveCentersPx.length;
              const pmy = sumY / inst.pendingMoveCentersPx.length;
              if (
                Math.hypot(scxPx - pmx, scyPx - pmy) / Math.max(1e-6, curShortPx) <=
                this.config.moveAgreeShortEdges
              ) {
                inst.pendingMoveCentersPx.push([scxPx, scyPx]);
              } else {
                inst.pendingMoveCentersPx = [[scxPx, scyPx]];
              }
            } else {
              inst.pendingMoveCentersPx = [[scxPx, scyPx]];
            }
            if (inst.pendingMoveCentersPx.length > settleN) {
              inst.pendingMoveCentersPx = inst.pendingMoveCentersPx.slice(-settleN);
            }
            readyToMove = inst.pendingMoveCentersPx.length >= settleN;
          } else {
            inst.pendingMoveCentersPx = [];
          }
        }

        if (inst.pendingAngles.length >= settleN) {
          const committedAngle = roundNormDeg(circularMeanDeg(inst.pendingAngles));
          inst.angleDeg = committedAngle;
          inst.seat = curSeatId;
          inst.settled = true;
          if (readyToMove && inst.anchorCenterPx !== null) {
            const [ancCx, ancCy] = inst.anchorCenterPx;
            let sumX = 0;
            let sumY = 0;
            for (let j = 0; j < inst.pendingMoveCentersPx.length; j++) {
              sumX += inst.pendingMoveCentersPx[j]![0];
              sumY += inst.pendingMoveCentersPx[j]![1];
            }
            const meanX = sumX / inst.pendingMoveCentersPx.length;
            const meanY = sumY / inst.pendingMoveCentersPx.length;
            const meanNorm: readonly [number, number] = [clamp01(meanX / fw), clamp01(meanY / fh)];
            const finalDist =
              Math.hypot(meanX - ancCx, meanY - ancCy) / Math.max(1e-6, inst.anchorShortEdgePx);
            const fromSeat = inst.anchorSeat;
            const fromCenter = inst.anchorCenterNorm ?? meanNorm;
            const movedSeat = this._layout.seatFor(meanNorm[0], meanNorm[1]);
            const toSeat = movedSeat !== null ? movedSeat.seatId : null;
            inst.seat = toSeat;
            const movePayload: Record<string, unknown> = {
              instanceId: inst.instanceId,
              trackId: inst.trackId,
              cardId: inst.cardId,
              name: inst.name,
              fromCenter: [roundHalfEven(fromCenter[0], 4), roundHalfEven(fromCenter[1], 4)],
              toCenter: [roundHalfEven(meanNorm[0], 4), roundHalfEven(meanNorm[1], 4)],
              fromSeat,
              toSeat,
              distShortEdges: roundHalfEven(finalDist, 3),
              transition: this.isDiscardSpot(meanNorm, curShortPx, fw, fh)
                ? "board_to_discard"
                : "board_to_board",
            };
            movedBucket.push([instanceSortKey(inst.instanceId), movePayload]);
            inst.anchorCenterPx = [meanX, meanY];
            inst.anchorCenterNorm = meanNorm;
            inst.anchorShortEdgePx = curShortPx;
            inst.anchorSeat = toSeat;
            inst.pendingMoveCentersPx = [];
          }
          if (inst.pendingPoseStreak >= settleN && inst.pendingPose !== null) {
            const prevPose = inst.pose;
            const prevTapped = inst.tapped;
            inst.pose = inst.pendingPose;
            if (this._layout.layout === "unset") {
              inst.relativeAngleDeg = null;
              inst.tapped = null;
            } else if (seatSpec !== null) {
              inst.relativeAngleDeg = roundNormDeg(wrapDeg180(committedAngle - seatSpec.uprightDeg));
              inst.tapped = inst.pose !== "unknown" ? inst.pose === "sideways" : null;
            } else {
              inst.relativeAngleDeg = null;
              inst.tapped = null;
            }
            if (prevPose !== "unknown" && inst.pose !== "unknown" && inst.pose !== prevPose) {
              turnedBucket.push([
                instanceSortKey(inst.instanceId),
                {
                  instanceId: inst.instanceId,
                  trackId: inst.trackId,
                  cardId: inst.cardId,
                  name: inst.name,
                  seat: inst.seat,
                  fromPose: prevPose,
                  toPose: inst.pose,
                  fromTapped: prevTapped,
                  toTapped: inst.tapped,
                  angleDeg: inst.angleDeg,
                  relativeAngleDeg: inst.relativeAngleDeg,
                },
              ]);
            }
          } else if (this._layout.layout === "unset" || seatSpec === null) {
            inst.relativeAngleDeg = null;
            inst.tapped = null;
          }
        } else {
          inst.settled = false;
        }
      }

      const cardState = this.cardStateFromSnap(inst, snap, fw, fh);
      inst.lastShortEdgePx = quadShortEdgePx(snap.quad, snap.box);
      const handNearNow = boxNearAnyHand(cardState.box, hands, handMargin);
      if (handNearNow || snap.occludedBy.includes("HAND")) {
        inst.lastHandNearTMs = tMs;
      }
      inst.lastCardState = cardState;
      cardsList.push(cardState);

      if (isNew || !inst.enteredEmitted) {
        inst.enteredEmitted = true;
        const enteredPayload = cardStateV2ToJson(cardState);
        const onDiscardSpot = this.isDiscardSpot(
          cardState.center,
          inst.lastShortEdgePx,
          fw,
          fh,
        );
        if (relinkRec !== null) {
          const gapMs = Math.max(0, tMs - relinkRec.removedAtMs);
          const distShort = pixelDistShort(
            cardState.center,
            relinkRec.center,
            fw,
            fh,
            relinkRec.shortEdgePx,
          );
          const toSeatSpec = this._layout.seatFor(cardState.center[0], cardState.center[1]);
          const toSeat = toSeatSpec !== null ? toSeatSpec.seatId : null;
          const fromDiscardSpot = this.isDiscardSpot(
            relinkRec.center,
            relinkRec.shortEdgePx,
            fw,
            fh,
          );
          let relinkTransition: string | null;
          if (distShort < this.config.moveDistShortEdges) {
            relinkTransition = null;
          } else if (onDiscardSpot && !fromDiscardSpot) {
            relinkTransition = "board_to_discard";
          } else {
            relinkTransition = "board_to_board";
          }
          enteredPayload.relinked = true;
          enteredPayload.fromTrackId = relinkRec.trackId;
          enteredPayload.previousInstanceId = relinkRec.instanceId;
          enteredPayload.gapMs = gapMs;
          if (relinkTransition !== null) enteredPayload.transition = relinkTransition;
          const relinkMovePayload: Record<string, unknown> = {
            instanceId: inst.instanceId,
            trackId: inst.trackId,
            cardId: inst.cardId,
            name: inst.name,
            fromCenter: [
              roundHalfEven(relinkRec.center[0], 4),
              roundHalfEven(relinkRec.center[1], 4),
            ],
            toCenter: [
              roundHalfEven(cardState.center[0], 4),
              roundHalfEven(cardState.center[1], 4),
            ],
            fromSeat: relinkRec.seat,
            toSeat,
            distShortEdges: roundHalfEven(distShort, 3),
            relinked: true,
            fromTrackId: relinkRec.trackId,
            previousInstanceId: relinkRec.instanceId,
            gapMs,
          };
          if (relinkTransition !== null) relinkMovePayload.transition = relinkTransition;
          movedBucket.push([instanceSortKey(inst.instanceId), relinkMovePayload]);
        } else if (handNearNow && !onDiscardSpot) {
          enteredPayload.transition = "hand_to_board";
        }
        enteredBucket.push([instanceSortKey(inst.instanceId), enteredPayload]);
      }
    }

    cardsList.sort((a, b) => instanceSortKey(a.instanceId) - instanceSortKey(b.instanceId));
    this._currentCards = cardsList;

    const events: TableEventV2[] = [...preludeEvents];
    const orderedBuckets: ReadonlyArray<
      readonly [TableEventKind, Array<readonly [number, Record<string, unknown>]>]
    > = [
      ["card.left", leftBucket],
      ["card.identified", identBucket],
      ["card.entered", enteredBucket],
      ["card.moved", movedBucket],
      ["card.turned", turnedBucket],
    ];
    for (let bi = 0; bi < orderedBuckets.length; bi++) {
      const [kind, bucket] = orderedBuckets[bi]!;
      bucket.sort((a, b) => a[0] - b[0]);
      for (let i = 0; i < bucket.length; i++) {
        events.push(this.emit(kind, bucket[i]![1], frame, tMs));
      }
    }

    if (wantSnap) {
      events.push(
        this.emit(
          "table.snapshot",
          {
            layout: this._layout.toJson(),
            cards: cardsList.map((c) => cardStateV2ToJson(c)),
            hands: hands.map((h) => h.map((v) => roundHalfEven(v, 4))),
          },
          frame,
          tMs,
        ),
      );
    }

    return {
      frame,
      tMs,
      epoch: this._epoch,
      layout: this._layout,
      cards: this._currentCards,
      events,
      hands: [...hands],
    };
  }
}
