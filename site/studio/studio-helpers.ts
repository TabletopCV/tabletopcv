// SPDX-License-Identifier: Apache-2.0
// Pure helper utilities for TabletopCV Studio (/studio/), extracted for unit testing.

import type { Point, Quad } from "../../browser/src/boxes.js";
import { pointInQuad } from "../../browser/src/detector/quad.js";
import type { PackArtTemplate } from "../../browser/src/pack.js";
import type { CardAppearance } from "../../browser/src/scanner.js";

export const VIDEO_CONTROLS_BAND_PX = 72;
export const MIN_LOOP_DELAY_MS = 250;
export const TARGET_LOOP_INTERVAL_MS = 500;
export const LIVE_ANALYSIS_WIDTH = { min: 720, max: 1280 } as const;
export const STILL_ANALYSIS_WIDTH = { min: 720, max: 1920 } as const;
export const OPENING_BOARD_WINDOW_SEC = 0.8;
export const LOW_CONFIDENCE_THRESHOLD = 0.65;
const MAX_REPLAY_APPEARANCES = 500;
const MAX_REPLAY_FRAMES = 2000;
const MAX_REPLAY_BOXES_PER_FRAME = 128;
const FORBIDDEN_RECORD_KEYS: ReadonlySet<string> = new Set(["__proto__", "constructor", "prototype"]);

export const SAFE_MEDIA_PATH_RE = /^\/media\/[A-Za-z0-9._/-]+$/;
export const SAFE_CARD_ID_RE = /^[A-Z0-9][A-Z0-9._-]{0,47}$/i;

export const RESERVED_PACK_IDS: ReadonlySet<string> = new Set([
  "tabletopcv",
  "cardvision",
  "default",
  "system",
  "builtin",
  "__proto__",
  "constructor",
  "prototype",
]);

export interface StageBoxHitTarget {
  readonly quad: Quad;
  readonly state: "lock" | "rot" | "hold" | "hand";
}

export interface RectVerticalBounds {
  readonly top: number;
  readonly height: number;
  readonly bottom?: number;
}

/**
 * Return true when `clientY` falls inside the native `<video controls>` strip at the bottom
 * of the video element so Studio never intercepts play, pause, scrub, volume, or fullscreen clicks.
 */
export function isInVideoControlsBand(
  clientY: number,
  rect: RectVerticalBounds,
  mediaMode: string,
  hasControls: boolean = true,
  bandPx: number = VIDEO_CONTROLS_BAND_PX,
): boolean {
  if (mediaMode !== "video" || !hasControls) return false;
  if (!(rect.height > 0) || !Number.isFinite(clientY) || !Number.isFinite(rect.top)) return false;
  const bottom = typeof rect.bottom === "number" && Number.isFinite(rect.bottom)
    ? rect.bottom
    : rect.top + rect.height;
  if (clientY > bottom || clientY < rect.top) return false;
  const effectiveBand = Math.min(bandPx, rect.height);
  return clientY >= bottom - effectiveBand;
}

/**
 * Re-match `selectedBoxIdx` to the current frame's boxes by `selectedCardId` so a shifted
 * array index never highlights the wrong card after a live frame update.
 */
export function reconcileSelectedBoxIndex(
  boxes: readonly { readonly cardId: string | null }[],
  selectedCardId: string | null,
): number | null {
  if (!selectedCardId) return null;
  const idx = boxes.findIndex((b) => b.cardId === selectedCardId);
  return idx >= 0 ? idx : null;
}

/**
 * Compute adaptive cooldown delay (ms) between video/webcam frame captures.
 * Always leaves at least `minDelayMs` (default 250 ms) of idle breathing room.
 */
export function adaptiveLoopDelayMs(
  elapsedMs: number,
  minDelayMs: number = MIN_LOOP_DELAY_MS,
  targetIntervalMs: number = TARGET_LOOP_INTERVAL_MS,
): number {
  const safeElapsed = Number.isFinite(elapsedMs) && elapsedMs > 0 ? elapsedMs : 0;
  return Math.max(minDelayMs, Math.round(targetIntervalMs - safeElapsed));
}

/** Return the top-most non-hand stage box index containing `(fx, fy)`, or `null`. */
export function hitTestStageBoxes(
  boxes: readonly StageBoxHitTarget[],
  fx: number,
  fy: number,
): number | null {
  if (!Number.isFinite(fx) || !Number.isFinite(fy)) return null;
  for (let i = boxes.length - 1; i >= 0; i -= 1) {
    const b = boxes[i]!;
    if (b.state === "hand") continue;
    if (pointInQuad(fx, fy, b.quad)) return i;
  }
  return null;
}

/** Return the stage container CSS cursor for the current hover target. Never returns `crosshair`. */
export function cursorForStageHit(hitIdx: number | null, inControlsBand = false): "" | "pointer" {
  if (inControlsBand || hitIdx === null) return "";
  return "pointer";
}

/** Format bytes for concise UI receipts. */
export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

/** Format seconds as `m:ss` or `h:mm:ss`. */
export function formatTimestamp(sec: number): string {
  const whole = Math.max(0, Math.floor(sec));
  const h = Math.floor(whole / 3600);
  const m = Math.floor((whole % 3600) / 60);
  const s = whole % 60;
  const pad = (n: number) => String(n).padStart(2, "0");
  return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
}

/** Neutralize spreadsheet formula prefixes and quote CSV cells safely. */
export function csvCell(value: string): string {
  const neutralized = /^[ \t\r\n]*[=+\-@\t\r\n]/.test(value) ? `'${value}` : value;
  if (/[",\n\r]/.test(neutralized)) {
    return `"${neutralized.replace(/"/g, '""')}"`;
  }
  return neutralized;
}

/** Normalize a display name into a valid Game Pack v1 slug. */
export function slugifyPackId(raw: string): string {
  const slug = raw
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 60)
    .replace(/-+$/g, "");
  if (!slug || slug.length < 2) return "custom-tcg-pack";
  if (RESERVED_PACK_IDS.has(slug)) return `${slug}-pack`;
  return slug;
}

/** Derive a default card ID and human-readable display name from an image filename. */
export function deriveCardFromFilename(filename: string, index: number): { id: string; name: string } {
  const base = filename.split(/[\\/]/).pop() ?? filename;
  const stem = base.replace(/\.[^.]+$/, "").trim();
  const cleanId = stem
    .toUpperCase()
    .replace(/[^A-Z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 48) || `CARD-${String(index + 1).padStart(3, "0")}`;

  const withoutTrailingNum = stem
    .replace(/[_.\-\s]+(?:v?\d+[a-z]?)$/i, "")
    .replace(/[_.\-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  const title = (withoutTrailingNum || stem || `Card ${index + 1}`)
    .split(" ")
    .map((w) => (w.length > 0 ? w[0]!.toUpperCase() + w.slice(1) : ""))
    .join(" ");
  return { id: cleanId, name: title };
}

/** Allow only safe same-origin `/media/*` asset paths without traversal. */
export function safeMediaUrl(rel: unknown): string | null {
  if (typeof rel !== "string") return null;
  const normalized = rel.startsWith("/media/") ? rel : `/media/${rel.replace(/^\/+/, "")}`;
  if (!SAFE_MEDIA_PATH_RE.test(normalized) || normalized.includes("..")) return null;
  return normalized;
}

/** Allow only clean HTTPS URLs with no credentials, control chars, or localhost targets. */
export function safeHttpsUrl(raw: unknown, maxLen = 512): string | null {
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > maxLen) return null;
  if (/[\x00-\x1f\x7f<>\\]/.test(trimmed)) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "https:" || parsed.username || parsed.password) return null;
    if (!parsed.hostname.includes(".") || parsed.hostname === "localhost") return null;
    return parsed.href;
  } catch {
    return null;
  }
}

function isAllAsciiDigits(value: string): boolean {
  if (value.length === 0) return false;
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code < 48 || code > 57) return false;
  }
  return true;
}

/** Strip leading quantity prefixes such as `4 `, `2x `, or `3 x ` from a decklist line. */
export function stripQtyPrefix(rawLine: string): string {
  const trimmed = rawLine.trim();
  if (!trimmed) return "";
  const parts = trimmed.split(/\s+/);
  if (parts.length >= 2) {
    const head = parts[0]!;
    const hasX = head.endsWith("x") || head.endsWith("X");
    const digits = hasX ? head.slice(0, -1) : head;
    if (digits.length >= 1 && digits.length <= 3 && isAllAsciiDigits(digits)) {
      if (!hasX && (parts[1] === "x" || parts[1] === "X")) {
        if (parts.length >= 3) {
          const tail = parts.slice(2).join(" ").trim();
          if (tail) return tail;
        }
        return trimmed;
      }
      const rest = parts.slice(1).join(" ").trim();
      if (rest) return rest;
    }
  }
  return trimmed;
}

/** Parse pasted decklist boost text into normalized card ID/name tokens. */
export function parseDecklistBoostLines(rawText: string): string[] {
  const lines: string[] = [];
  for (const raw of rawText.split(/\r?\n/)) {
    const trimmed = raw.trim();
    if (!trimmed || trimmed.startsWith("#") || trimmed.startsWith("//")) continue;
    const token = stripQtyPrefix(trimmed);
    if (token) lines.push(token);
  }
  return lines;
}

/** Format seconds compactly as `0:09` or `1:05:02` for scrubber/timeline UI. */
export function formatShortTime(sec: number): string {
  const safe = Number.isFinite(sec) && sec > 0 ? Math.floor(sec) : 0;
  const h = Math.floor(safe / 3600);
  const m = Math.floor((safe % 3600) / 60);
  const s = safe % 60;
  const pad = (n: number) => String(n).padStart(2, "0");
  return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${m}:${pad(s)}`;
}

export type TimelineDisplayRow =
  | {
      readonly kind: "opening";
      readonly tSec: number;
      readonly uniqueCount: number;
      readonly summaryNames: string;
      readonly appearances: readonly CardAppearance[];
      readonly primary: CardAppearance;
    }
  | {
      readonly kind: "card";
      readonly tSec: number;
      readonly appearance: CardAppearance;
      readonly lowConfidence: boolean;
    };

export interface DecklistSummaryEntry {
  readonly key: string;
  readonly cardId: string;
  readonly name: string;
  readonly sightings: number;
  readonly firstSec: number;
  readonly bestScore: number;
  readonly lowConfidence: boolean;
  readonly appearance: CardAppearance;
}

function cardIdentityKey(cardId: string, name: string | null): string {
  const trimmed = (name ?? "").trim().toLowerCase();
  return trimmed || cardId.trim().toLowerCase();
}

/**
 * Group match appearances into a clean timeline:
 * - Multiple cards already present during the opening window (`< openingWindowSec`) fold into
 *   one `0:00 On the table at the start` row so opening detections never flood the list.
 * - Subsequent cards appear once per unique card name in chronological order.
 */
export function groupTimelineEntries(
  appearances: readonly CardAppearance[],
  openingWindowSec: number = OPENING_BOARD_WINDOW_SEC,
): TimelineDisplayRow[] {
  if (appearances.length === 0) return [];
  const sorted = [...appearances].sort((a, b) => a.tFirstSec - b.tFirstSec);

  const openingByKey = new Map<string, CardAppearance>();
  const laterRows: TimelineDisplayRow[] = [];
  const seenKeys = new Set<string>();

  for (const app of sorted) {
    const key = cardIdentityKey(app.cardId, app.name);
    if (app.tFirstSec < openingWindowSec) {
      const prev = openingByKey.get(key);
      if (!prev || app.bestScore > prev.bestScore) {
        openingByKey.set(key, app);
      }
      seenKeys.add(key);
    } else if (!seenKeys.has(key)) {
      seenKeys.add(key);
      laterRows.push({
        kind: "card",
        tSec: app.tFirstSec,
        appearance: app,
        lowConfidence: app.bestScore > 0 && app.bestScore < LOW_CONFIDENCE_THRESHOLD,
      });
    }
  }

  const rows: TimelineDisplayRow[] = [];
  const openingUnique = [...openingByKey.values()].sort((a, b) => b.bestScore - a.bestScore);
  if (openingUnique.length === 1) {
    const single = openingUnique[0]!;
    rows.push({
      kind: "card",
      tSec: 0,
      appearance: single,
      lowConfidence: single.bestScore > 0 && single.bestScore < LOW_CONFIDENCE_THRESHOLD,
    });
  } else if (openingUnique.length > 1) {
    const previewNames = openingUnique
      .slice(0, 3)
      .map((a) => (a.name ?? a.cardId).split(",")[0]!.trim())
      .join(", ");
    const suffix = openingUnique.length > 3 ? ` +${openingUnique.length - 3} more` : "";
    rows.push({
      kind: "opening",
      tSec: 0,
      uniqueCount: openingUnique.length,
      summaryNames: `${openingUnique.length} cards · ${previewNames}${suffix}`,
      appearances: openingUnique,
      primary: openingUnique[0]!,
    });
  }
  rows.push(...laterRows);
  return rows;
}

/**
 * Group match appearances into a unique card list merged by card name so alternate printings
 * of the same card combine sightings while keeping the highest-confidence printing ID.
 */
export function groupDecklistEntries(appearances: readonly CardAppearance[]): DecklistSummaryEntry[] {
  const byKey = new Map<
    string,
    {
      key: string;
      cardId: string;
      name: string;
      sightings: number;
      firstSec: number;
      bestScore: number;
      appearance: CardAppearance;
    }
  >();

  for (const app of appearances) {
    const key = cardIdentityKey(app.cardId, app.name);
    const displayName = (app.name ?? "").trim() || app.cardId;
    const prev = byKey.get(key);
    if (!prev) {
      byKey.set(key, {
        key,
        cardId: app.cardId,
        name: displayName,
        sightings: app.sightings,
        firstSec: app.tFirstSec,
        bestScore: app.bestScore,
        appearance: app,
      });
    } else {
      prev.sightings += app.sightings;
      if (app.tFirstSec < prev.firstSec) {
        prev.firstSec = app.tFirstSec;
      }
      if (app.bestScore > prev.bestScore) {
        prev.bestScore = app.bestScore;
        prev.cardId = app.cardId;
        prev.name = displayName;
        prev.appearance = app;
      }
    }
  }

  return [...byKey.values()]
    .sort((a, b) => a.firstSec - b.firstSec || b.sightings - a.sightings)
    .map((entry) => ({
      ...entry,
      lowConfidence: entry.bestScore > 0 && entry.bestScore < LOW_CONFIDENCE_THRESHOLD,
    }));
}

/** Format deduplicated YouTube description timestamps starting at `0:00`. */
export function formatYoutubeTimestamps(
  appearances: readonly CardAppearance[],
  openingWindowSec: number = OPENING_BOARD_WINDOW_SEC,
): string {
  const rows = groupTimelineEntries(appearances, openingWindowSec);
  if (rows.length === 0) return "";
  const lines: string[] = [];
  const first = rows[0]!;
  if (first.kind === "card" && first.tSec >= 1) {
    lines.push("0:00 Match start");
  }
  for (let i = 0; i < rows.length; i += 1) {
    const row = rows[i]!;
    if (row.kind === "opening") {
      const names = row.appearances
        .slice(0, 4)
        .map((a) => (a.name ?? a.cardId).trim())
        .join(", ");
      const extra = row.appearances.length > 4 ? ` (+${row.appearances.length - 4} more)` : "";
      lines.push(`0:00 On the table at start: ${names}${extra}`);
    } else {
      const stamp = i === 0 && row.tSec < 1 ? "0:00" : formatShortTime(row.tSec);
      lines.push(`${stamp} ${row.appearance.name ?? row.appearance.cardId}`);
    }
  }
  return lines.join("\n");
}

/** Format a clean plain-text card list for still-photo copy export. */
export function formatCardListText(
  boxes: readonly { readonly cardId: string | null; readonly name: string | null }[],
): string {
  const counts = new Map<string, { name: string; cardId: string; count: number }>();
  for (const b of boxes) {
    if (!b.cardId) continue;
    const key = cardIdentityKey(b.cardId, b.name);
    const prev = counts.get(key);
    if (prev) {
      prev.count += 1;
    } else {
      counts.set(key, { name: (b.name ?? "").trim() || b.cardId, cardId: b.cardId, count: 1 });
    }
  }
  return [...counts.values()]
    .map((item) => `${item.count}x ${item.name} (${item.cardId})`)
    .join("\n");
}

export interface SampleReplayBox {
  readonly quad: Quad;
  readonly state: "lock" | "rot" | "hold";
  readonly cardId: string;
  readonly name: string;
  readonly confidencePct: number;
  readonly tiltDeg: number;
}

export interface SampleReplayFrame {
  readonly t: number;
  readonly boxes: readonly SampleReplayBox[];
  readonly hands: ReadonlyArray<readonly Point[]>;
}

export interface SampleReplayData {
  readonly game: string;
  readonly durationSec: number;
  readonly frameWidth: number;
  readonly frameHeight: number;
  readonly artTemplate: PackArtTemplate | null;
  readonly externalIds: ReadonlyMap<string, Record<string, string>>;
  readonly thumbs: ReadonlyMap<string, string>;
  readonly appearances: readonly CardAppearance[];
  readonly frames: readonly SampleReplayFrame[];
}

function parseNormalizedPoly(raw: unknown, minPts: number): Point[] | null {
  if (!Array.isArray(raw) || raw.length < minPts) return null;
  const pts: Point[] = [];
  for (const pt of raw) {
    if (
      !Array.isArray(pt) ||
      pt.length !== 2 ||
      typeof pt[0] !== "number" ||
      typeof pt[1] !== "number" ||
      !Number.isFinite(pt[0]) ||
      !Number.isFinite(pt[1]) ||
      pt[0] < -0.25 ||
      pt[0] > 1.25 ||
      pt[1] < -0.25 ||
      pt[1] > 1.25
    ) {
      return null;
    }
    pts.push([pt[0], pt[1]]);
  }
  return pts;
}

/** Validate a pre-recorded sample-replay.json payload defensively. */
export function parseSampleReplay(
  raw: unknown,
  allowedArtHosts: ReadonlySet<string>,
): SampleReplayData | null {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const obj = raw as Record<string, unknown>;
  if (obj.schemaVersion !== 1) return null;
  const game = typeof obj.game === "string" && obj.game.trim() ? obj.game.trim() : "";
  const durationSec = typeof obj.durationSec === "number" && Number.isFinite(obj.durationSec) && obj.durationSec > 0
    ? obj.durationSec
    : 0;
  const frameWidth = typeof obj.frameWidth === "number" && obj.frameWidth > 0 ? Math.round(obj.frameWidth) : 1280;
  const frameHeight = typeof obj.frameHeight === "number" && obj.frameHeight > 0 ? Math.round(obj.frameHeight) : 720;
  if (!game || !(durationSec > 0) || !Array.isArray(obj.frames) || obj.frames.length === 0) return null;

  let artTemplate: PackArtTemplate | null = null;
  const rawArt = obj.artTemplate;
  if (rawArt && typeof rawArt === "object" && !Array.isArray(rawArt)) {
    const artObj = rawArt as Record<string, unknown>;
    if (
      artObj.mode === "template" &&
      typeof artObj.urlTemplate === "string" &&
      typeof artObj.attribution === "string"
    ) {
      try {
        const probe = new URL(artObj.urlTemplate.replace(/\{[^}]+\}/g, "probe"));
        if (
          probe.protocol === "https:" &&
          !probe.username &&
          !probe.password &&
          allowedArtHosts.has(probe.hostname.toLowerCase())
        ) {
          const safeAttrUrl = safeHttpsUrl(artObj.attributionUrl);
          artTemplate = {
            mode: "template",
            urlTemplate: artObj.urlTemplate,
            attribution: artObj.attribution,
            ...(safeAttrUrl ? { attributionUrl: safeAttrUrl } : {}),
          };
        }
      } catch {
        // Ignore unparseable template.
      }
    }
  }

  const externalIds = new Map<string, Record<string, string>>();
  if (obj.externalIds && typeof obj.externalIds === "object" && !Array.isArray(obj.externalIds)) {
    for (const [cardId, rawExt] of Object.entries(obj.externalIds as Record<string, unknown>)) {
      if (!SAFE_CARD_ID_RE.test(cardId) || !rawExt || typeof rawExt !== "object" || Array.isArray(rawExt)) continue;
      const clean = Object.create(null) as Record<string, string>;
      let count = 0;
      for (const [k, v] of Object.entries(rawExt as Record<string, unknown>)) {
        if (FORBIDDEN_RECORD_KEYS.has(k)) continue;
        if (typeof v === "string" && v.length > 0 && v.length <= 200) {
          clean[k] = v;
          count += 1;
        }
      }
      if (count > 0) externalIds.set(cardId, clean);
    }
  }

  const thumbs = new Map<string, string>();
  if (obj.thumbs && typeof obj.thumbs === "object" && !Array.isArray(obj.thumbs)) {
    for (const [cardId, rawThumb] of Object.entries(obj.thumbs as Record<string, unknown>)) {
      if (!SAFE_CARD_ID_RE.test(cardId)) continue;
      const safe = safeMediaUrl(rawThumb);
      if (safe) thumbs.set(cardId, safe);
    }
  }

  const appearances: CardAppearance[] = [];
  if (Array.isArray(obj.appearances)) {
    for (const item of obj.appearances) {
      if (appearances.length >= MAX_REPLAY_APPEARANCES) break;
      if (!item || typeof item !== "object" || Array.isArray(item)) continue;
      const a = item as Record<string, unknown>;
      if (typeof a.cardId !== "string" || !SAFE_CARD_ID_RE.test(a.cardId)) continue;
      const tFirst = typeof a.tFirstSec === "number" && Number.isFinite(a.tFirstSec) ? Math.max(0, a.tFirstSec) : 0;
      const tLast = typeof a.tLastSec === "number" && Number.isFinite(a.tLastSec) ? Math.max(tFirst, a.tLastSec) : tFirst;
      const sightings = typeof a.sightings === "number" && Number.isFinite(a.sightings) ? Math.max(1, Math.round(a.sightings)) : 1;
      const bestScore = typeof a.bestScore === "number" && Number.isFinite(a.bestScore) ? Math.max(0, Math.min(1, a.bestScore)) : 0;
      const rawBox = a.box && typeof a.box === "object" && !Array.isArray(a.box) ? (a.box as Record<string, unknown>) : null;
      const box = {
        x: typeof rawBox?.x === "number" && Number.isFinite(rawBox.x) ? rawBox.x : 0,
        y: typeof rawBox?.y === "number" && Number.isFinite(rawBox.y) ? rawBox.y : 0,
        width: typeof rawBox?.width === "number" && Number.isFinite(rawBox.width) ? rawBox.width : 0,
        height: typeof rawBox?.height === "number" && Number.isFinite(rawBox.height) ? rawBox.height : 0,
      };
      appearances.push({
        cardId: a.cardId,
        name: typeof a.name === "string" && a.name.trim() ? a.name.trim() : null,
        tFirstSec: tFirst,
        tLastSec: tLast,
        sightings,
        bestScore,
        box,
        boxes: [{ tSec: tFirst, score: bestScore, box }],
        active: false,
      });
    }
  }

  const frames: SampleReplayFrame[] = [];
  for (const rawFrame of obj.frames) {
    if (frames.length >= MAX_REPLAY_FRAMES) break;
    if (!rawFrame || typeof rawFrame !== "object" || Array.isArray(rawFrame)) continue;
    const f = rawFrame as Record<string, unknown>;
    if (typeof f.t !== "number" || !Number.isFinite(f.t) || f.t < 0) continue;
    const boxes: SampleReplayBox[] = [];
    if (Array.isArray(f.boxes)) {
      for (const rawBox of f.boxes) {
        if (boxes.length >= MAX_REPLAY_BOXES_PER_FRAME) break;
        if (!rawBox || typeof rawBox !== "object" || Array.isArray(rawBox)) continue;
        const b = rawBox as Record<string, unknown>;
        const poly = parseNormalizedPoly(b.q, 4);
        if (!poly || poly.length !== 4 || typeof b.id !== "string" || !SAFE_CARD_ID_RE.test(b.id)) continue;
        const st: "lock" | "rot" | "hold" = b.s === "hold" ? "hold" : b.s === "rot" ? "rot" : "lock";
        boxes.push({
          quad: [poly[0]!, poly[1]!, poly[2]!, poly[3]!],
          state: st,
          cardId: b.id,
          name: typeof b.n === "string" && b.n.trim() ? b.n.trim() : b.id,
          confidencePct: typeof b.p === "number" && Number.isFinite(b.p) ? Math.max(0, Math.min(100, Math.round(b.p))) : 0,
          tiltDeg: typeof b.a === "number" && Number.isFinite(b.a) ? Math.abs(Math.round(b.a)) : 0,
        });
      }
    }
    const hands: Point[][] = [];
    if (Array.isArray(f.hands)) {
      for (const rawHand of f.hands) {
        if (hands.length >= MAX_REPLAY_BOXES_PER_FRAME) break;
        const poly = parseNormalizedPoly(rawHand, 3);
        if (poly) hands.push(poly);
      }
    }
    frames.push({ t: f.t, boxes, hands });
  }
  if (frames.length === 0) return null;
  frames.sort((a, b) => a.t - b.t);

  return {
    game,
    durationSec,
    frameWidth,
    frameHeight,
    artTemplate,
    externalIds,
    thumbs,
    appearances,
    frames,
  };
}

/** Find the latest recorded replay frame at or before `tSec` (or the first frame if `tSec < frames[0].t`). */
export function findReplayFrameAtTime(
  frames: readonly SampleReplayFrame[],
  tSec: number,
): SampleReplayFrame | null {
  if (frames.length === 0) return null;
  const safeT = Number.isFinite(tSec) && tSec >= 0 ? tSec : 0;
  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (frames[mid]!.t <= safeT + 0.08) lo = mid;
    else hi = mid - 1;
  }
  return frames[lo]!;
}
