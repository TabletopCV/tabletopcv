// SPDX-License-Identifier: Apache-2.0
// Pure helper utilities for TabletopCV Studio (/studio/), extracted for unit testing.

import type { Quad } from "../../browser/src/boxes.js";
import { pointInQuad } from "../../browser/src/detector/quad.js";

export const VIDEO_CONTROLS_BAND_PX = 72;
export const MIN_LOOP_DELAY_MS = 250;
export const TARGET_LOOP_INTERVAL_MS = 500;
export const LIVE_ANALYSIS_WIDTH = { min: 720, max: 1280 } as const;
export const STILL_ANALYSIS_WIDTH = { min: 720, max: 1920 } as const;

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
