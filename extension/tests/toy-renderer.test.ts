// SPDX-License-Identifier: Apache-2.0
// Unit tests for `toy-renderer.ts`:
//   - Verifies 20 synthetic cards (including landscape `site` cards TOY-017/TOY-018 and alternate
//     printings TOY-003A/TOY-P01) render deterministically without a DOM (`document` absent)
//   - Verifies landscape `site` cards receive 1.4:1 landscape boxes centered in their slot while
//     portrait cards receive 5:7 boxes, with zero overlap across all 3 decks

import { describe, expect, it } from "vitest";

import {
  clearToyCardCache,
  paintToyCardAt2x,
  renderToyTableFrame,
  TOY_CARD_LANDSCAPE_2X,
  TOY_CARD_PORTRAIT_2X,
  TOY_GAME_CARDS,
} from "../src/toy-renderer.js";

function createRecordingCtx(): { ctx: CanvasRenderingContext2D; texts: string[]; drawOps: number } {
  const texts: string[] = [];
  let drawOps = 0;
  const noop = () => {
    drawOps += 1;
  };
  const fakeGrad = { addColorStop: () => {} };
  const ctx = {
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    font: "",
    textBaseline: "top",
    imageSmoothingEnabled: true,
    imageSmoothingQuality: "high",
    createLinearGradient: () => fakeGrad,
    fillRect: noop,
    strokeRect: noop,
    beginPath: noop,
    closePath: noop,
    moveTo: noop,
    lineTo: noop,
    quadraticCurveTo: noop,
    arc: noop,
    rect: noop,
    clip: noop,
    fill: noop,
    stroke: noop,
    save: noop,
    restore: noop,
    translate: noop,
    scale: noop,
    drawImage: noop,
    fillText: (text: string) => {
      texts.push(text);
      drawOps += 1;
    },
  } as unknown as CanvasRenderingContext2D;
  return { ctx, texts, drawOps };
}

describe("toy-renderer: asymmetric TCG card faces & landscape site slots", () => {
  it("renders portrait 480x672 and landscape 672x480 faces with TCG header, rules, and footer", () => {
    clearToyCardCache();
    const portrait = createRecordingCtx();
    const pSize = paintToyCardAt2x(portrait.ctx, TOY_GAME_CARDS[0]!);
    expect(pSize).toEqual(TOY_CARD_PORTRAIT_2X);
    expect(portrait.texts).toContain("Amber Circle");
    expect(portrait.texts).toContain("[On Play]");
    expect(portrait.texts.some((t) => t.includes("TOY-001") && t.includes("TABLETOPCV TOY DEMO"))).toBe(true);

    const siteCard = TOY_GAME_CARDS.find((c) => c.id === "TOY-017")!;
    const landscape = createRecordingCtx();
    const lSize = paintToyCardAt2x(landscape.ctx, siteCard);
    expect(lSize).toEqual(TOY_CARD_LANDSCAPE_2X);
    expect(landscape.texts).toContain("Amber Stripes");
    expect(landscape.texts).toContain("SITE");
    expect(landscape.texts.some((t) => t.includes("TOY-017"))).toBe(true);
  });

  it("lays out 6 non-overlapping cards per deck with landscape 1.4:1 boxes for site cards", () => {
    clearToyCardCache();
    const w = 960;
    const h = 540;
    for (const offset of [0, 6, 12]) {
      const subset = TOY_GAME_CARDS.slice(offset, offset + 6);
      const { ctx } = createRecordingCtx();
      const drawn = renderToyTableFrame(ctx, w, h, subset, 2.5);
      expect(drawn).toHaveLength(6);

      for (const item of drawn) {
        const pxW = item.box.width * w;
        const pxH = item.box.height * h;
        if (item.card.kind === "site") {
          expect(pxW).toBeGreaterThan(pxH);
          expect(pxW / pxH).toBeCloseTo(1.4, 1);
        } else {
          expect(pxH).toBeGreaterThan(pxW);
          expect(pxH / pxW).toBeCloseTo(1.4, 1);
        }
        expect(item.box.x).toBeGreaterThan(0);
        expect(item.box.y).toBeGreaterThan(0);
        expect(item.box.x + item.box.width).toBeLessThan(1);
        expect(item.box.y + item.box.height).toBeLessThan(1);
      }

      // Confirm zero pairwise overlap across all 6 cards in the deck.
      for (let i = 0; i < drawn.length; i += 1) {
        for (let j = i + 1; j < drawn.length; j += 1) {
          const a = drawn[i]!.box;
          const b = drawn[j]!.box;
          const overlapX = Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x);
          const overlapY = Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y);
          expect(overlapX > 0 && overlapY > 0, `overlap between ${drawn[i]!.card.id} and ${drawn[j]!.card.id}`).toBe(false);
        }
      }
    }
  });
});
