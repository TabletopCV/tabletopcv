// SPDX-License-Identifier: Apache-2.0
// Card tooltip ViewAdapter sizing & placing the isolated extension-origin view iframe beside the
// hovered card, matching RiftSight & Kenbunshoku dimensions (320x448 portrait / 448 landscape base,
// 70-150% user scale + >1080p stage growth, viewport/beside-card fitting, neighbor avoidance).

import type { ShownCard, ViewAdapter, ViewFrame, ViewLayout } from "@cardvision/host-content";

import { CARD_SIZE_DEFAULT, clampCardSizePct } from "./constants.js";
import { parseFromView, type TooltipShape, VIEW_TAG } from "./messages.js";

export const INITIAL_TOOLTIP_SIZE = Object.freeze({ width: 320, height: 448 });
export const TOOLTIP_GAP = 10;
export const VIEWPORT_MARGIN = 8;
export const CARD_PAD = 8;
export const MIN_ART_WIDTH = 180;
export const CARD_CORNER_RATIO = 0.045;

export interface Rect {
  readonly left: number;
  readonly top: number;
  readonly width: number;
  readonly height: number;
}

/** Proportional growth on stages taller than 1080px so tooltips stay readable on big/4K monitors. */
export function stageGrowth(stageHeightPx: number): number {
  return Number.isFinite(stageHeightPx) && stageHeightPx > 1080 ? stageHeightPx / 1080 : 1;
}

/** Scale card artwork dimensions by `scale` while keeping compact fallback pills unscaled. */
export function scaleTooltipSize(
  size: { readonly width: number; readonly height: number; readonly shape: TooltipShape },
  scale: number,
): { readonly width: number; readonly height: number; readonly shape: TooltipShape } {
  if (size.shape === "pill" || !(scale > 0) || scale === 1) return size;
  return {
    shape: size.shape,
    width: Math.max(1, Math.round(size.width * scale)),
    height: Math.max(1, Math.round(size.height * scale)),
  };
}

/** Shrink a card picture if needed to fit inside the viewport below `minTop`, preserving aspect. */
export function fitTooltipSize(
  size: { readonly width: number; readonly height: number; readonly shape: TooltipShape },
  viewport: { readonly width: number; readonly height: number },
  minTop = 0,
): { readonly width: number; readonly height: number } {
  if (size.shape === "pill") return { width: size.width, height: size.height };
  const top = Math.max(VIEWPORT_MARGIN, minTop);
  const roomW = Math.max(1, viewport.width - 2 * VIEWPORT_MARGIN);
  const roomH = Math.max(1, viewport.height - top - VIEWPORT_MARGIN);
  const factor = Math.min(1, roomW / size.width, roomH / size.height);
  if (!(factor < 1)) return { width: size.width, height: size.height };
  const minW = Math.min(MIN_ART_WIDTH, size.width, roomW);
  const width = Math.max(minW, Math.floor(size.width * Math.max(0, factor)));
  const height = Math.max(1, Math.floor((width * size.height) / size.width));
  return { width, height };
}

/** Shrink a card picture so it fits on at least one side beside `card` without covering it. */
export function fitBesideCard(
  card: Rect,
  size: { readonly width: number; readonly height: number },
  viewport: { readonly width: number; readonly height: number },
  minTop = 0,
): { readonly width: number; readonly height: number } {
  const top = Math.max(VIEWPORT_MARGIN, minTop);
  const bottom = viewport.height - VIEWPORT_MARGIN;
  const fullW = viewport.width - 2 * VIEWPORT_MARGIN;
  const sides = [
    { width: viewport.width - VIEWPORT_MARGIN - (card.left + card.width + TOOLTIP_GAP), height: bottom - top },
    { width: card.left - TOOLTIP_GAP - VIEWPORT_MARGIN, height: bottom - top },
    { width: fullW, height: bottom - (card.top + card.height + TOOLTIP_GAP) },
    { width: fullW, height: card.top - TOOLTIP_GAP - top },
  ];
  const factor = Math.max(...sides.map((s) => Math.min(s.width / size.width, s.height / size.height)));
  if (!(factor < 1)) return size;
  const minW = Math.min(MIN_ART_WIDTH, size.width);
  const width = Math.max(minW, Math.floor(size.width * Math.max(0, factor)));
  const height = Math.max(1, Math.floor((width * size.height) / size.width));
  return { width, height };
}

function overlapArea(a: Rect, b: Rect): number {
  const w = Math.min(a.left + a.width, b.left + b.width) - Math.max(a.left, b.left);
  const h = Math.min(a.top + a.height, b.top + b.height) - Math.max(a.top, b.top);
  return w > 0 && h > 0 ? w * h : 0;
}

/** Choose the candidate position beside `card` that avoids covering `card` and neighboring `others`. */
export function placeTooltipAvoiding(
  card: Rect,
  size: { readonly width: number; readonly height: number },
  viewport: { readonly width: number; readonly height: number },
  others: readonly Rect[],
  minTop = 0,
): { readonly left: number; readonly top: number } {
  const top0 = Math.max(VIEWPORT_MARGIN, Math.min(minTop, viewport.height - VIEWPORT_MARGIN - size.height));
  const maxX = Math.max(VIEWPORT_MARGIN, viewport.width - VIEWPORT_MARGIN - size.width);
  const maxY = Math.max(top0, viewport.height - VIEWPORT_MARGIN - size.height);
  const clampX = (x: number): number => Math.max(VIEWPORT_MARGIN, Math.min(x, maxX));
  const clampY = (y: number): number => Math.max(top0, Math.min(y, maxY));

  const right = card.left + card.width + TOOLTIP_GAP;
  const left = card.left - TOOLTIP_GAP - size.width;
  const centered = card.top + card.height / 2 - size.height / 2;
  const middleX = card.left + card.width / 2 - size.width / 2;
  const candidates = [
    { left: right, top: centered },
    { left, top: centered },
    { left: right, top: card.top },
    { left, top: card.top },
    { left: middleX, top: card.top + card.height + TOOLTIP_GAP },
    { left: middleX, top: card.top - TOOLTIP_GAP - size.height },
  ].map((c) => ({ left: Math.round(clampX(c.left)), top: Math.round(clampY(c.top)) }));

  const guarded: Rect = {
    left: card.left - CARD_PAD,
    top: card.top - CARD_PAD,
    width: card.width + 2 * CARD_PAD,
    height: card.height + 2 * CARD_PAD,
  };

  let best = candidates[0]!;
  let bestScore = Infinity;
  for (const c of candidates) {
    const r: Rect = { left: c.left, top: c.top, width: size.width, height: size.height };
    const onCard = overlapArea(r, guarded);
    let onOthers = 0;
    for (const o of others) onOthers += overlapArea(r, o);
    const score = (onCard > 0 ? 1e12 : 0) + onCard * 10 + onOthers;
    if (score < bestScore) {
      best = c;
      bestScore = score;
    }
  }
  return best;
}

export function tooltipCornerRadius(size: { readonly width: number; readonly height: number }, shape: TooltipShape): number {
  return shape === "pill" ? 12 : Math.round(size.width * CARD_CORNER_RATIO);
}

export interface CardViewAdapterOptions {
  /** Initial hover card size percentage (70-150). */
  readonly initialCardSizePct?: number;
  /** Optional ephemeral callback fired whenever a card becomes the current hovered card. */
  readonly onCardShown?: (card: { readonly cardId: string; readonly name: string }) => void;
  /** When true, suppresses displaying hover tooltips (e.g. while the in-player drawer is open). */
  readonly shouldSuppress?: () => boolean;
}

export interface CardViewAdapter extends ViewAdapter {
  /** Update the viewer's card hover size percentage (70-150). Returns true when the value changed. */
  setCardSize(percent: number): boolean;
  /** Current clamped card hover size percentage. */
  getCardSize(): number;
}

export function createCardViewAdapter(opts: CardViewAdapterOptions = {}): CardViewAdapter {
  let frame: ViewFrame | null = null;
  let ready = false;
  let cardSizePct = clampCardSizePct(opts.initialCardSizePct ?? CARD_SIZE_DEFAULT);
  let told: { cardId: string; name: string; held: boolean; seq: number } | null = null;
  let sized: { cardId: string; seq: number; width: number; height: number; shape: TooltipShape } | null = null;
  let seq = 0;

  return {
    look: {
      title: "TabletopCV card preview",
      shadow: "0 12px 34px rgba(8, 7, 12, 0.62), 0 2px 10px rgba(8, 7, 12, 0.38)",
    },

    setCardSize(percent: number): boolean {
      const next = clampCardSizePct(percent);
      if (next === cardSizePct) return false;
      cardSizePct = next;
      return true;
    },

    getCardSize(): number {
      return cardSizePct;
    },

    attach(next) {
      frame = next;
      ready = false;
      told = null;
      sized = null;
      next.place({
        left: 0,
        top: 0,
        ...INITIAL_TOOLTIP_SIZE,
        cornerRadius: tooltipCornerRadius(INITIAL_TOOLTIP_SIZE, "card"),
      });
    },

    detach() {
      frame = null;
      ready = false;
      told = null;
      sized = null;
    },

    message(data) {
      const msg = parseFromView(data);
      if (!msg) return false;
      if (msg.kind === "ready") {
        const changed = !ready;
        ready = true;
        return changed;
      }
      if (!told || msg.cardId !== told.cardId || msg.seq !== told.seq) return false;
      const changed =
        !sized ||
        sized.width !== msg.width ||
        sized.height !== msg.height ||
        sized.shape !== msg.shape ||
        sized.seq !== msg.seq;
      sized = { cardId: msg.cardId, seq: msg.seq, width: msg.width, height: msg.height, shape: msg.shape };
      return changed;
    },

    show(card: ShownCard, layout: ViewLayout) {
      if (!frame || !ready) return false;
      if (opts.shouldSuppress?.()) {
        if (told !== null) {
          frame.post({ tag: VIEW_TAG, kind: "hide" });
          told = null;
          sized = null;
        }
        return false;
      }
      const held = card.held === true;
      if (!told || told.cardId !== card.cardId || told.name !== card.name || told.held !== held) {
        const isNewIdentity = !told || told.cardId !== card.cardId || told.name !== card.name;
        seq += 1;
        told = { cardId: card.cardId, name: card.name, held, seq };
        sized = null;
        const ok = frame.post({
          tag: VIEW_TAG,
          kind: "card",
          cardId: card.cardId,
          name: card.name,
          ...(held ? { held: true as const } : {}),
          seq,
        });
        if (!ok) {
          told = null;
          return false;
        }
        if (isNewIdentity) {
          opts.onCardShown?.({ cardId: card.cardId, name: card.name });
        }
      }
      if (!sized || sized.cardId !== card.cardId || sized.seq !== told.seq) return false;

      const effectiveScale = (cardSizePct / 100) * stageGrowth(layout.picture.height);
      const scaled = scaleTooltipSize(sized, effectiveScale);
      const fitted = fitTooltipSize(scaled, layout.viewport, layout.minTop);
      const finalSize =
        sized.shape === "card"
          ? fitBesideCard(layout.card, fitted, layout.viewport, layout.minTop)
          : fitted;
      const pos = placeTooltipAvoiding(layout.card, finalSize, layout.viewport, layout.others, layout.minTop);
      frame.place({
        left: pos.left,
        top: pos.top,
        width: finalSize.width,
        height: finalSize.height,
        cornerRadius: tooltipCornerRadius(finalSize, sized.shape),
      });
      return true;
    },

    hide() {
      frame?.post({ tag: VIEW_TAG, kind: "hide" });
      told = null;
      sized = null;
    },
  };
}
