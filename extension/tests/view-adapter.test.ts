// SPDX-License-Identifier: Apache-2.0
// Unit tests for `createCardViewAdapter()`:
//   - RiftSight/Kenbunshoku-matched 320x448 portrait & 448 landscape base card art sizing
//   - 70%-150% card size scaling + >1080p stageGrowth + viewport & beside-card fitting
//   - Neighbor card avoidance & left/right edge flipping
//   - hide() clearing told/sized so re-hovering after slider change always re-measures cleanly
//   - shouldSuppress() hiding active tooltip while the player drawer is open

import type { ShownCard, ViewFrame, ViewLayout } from "@cardvision/host-content";
import { describe, expect, it } from "vitest";

import { VIEW_TAG } from "../src/messages.js";
import { createCardViewAdapter, stageGrowth } from "../src/view-adapter.js";

function makeCard(cardId = "VEN-068A", name = "Jayce, Brilliant Inventor"): ShownCard {
  return {
    cardId,
    name,
    box: { x: 0.4, y: 0.3, width: 0.1, height: 0.2 },
  };
}

function makeLayout(overrides: Partial<ViewLayout> = {}): ViewLayout {
  return {
    picture: { left: 0, top: 0, width: 1600, height: 900 },
    card: { left: 600, top: 250, width: 120, height: 170 },
    others: [],
    viewport: { width: 1600, height: 900 },
    minTop: 40,
    visible: true,
    ...overrides,
  };
}

describe("createCardViewAdapter", () => {
  it("sizes full-bleed card art at 320x448 default, scales 70%-150%, flips left near right edge, and avoids neighbors", () => {
    const placed: Array<{ left: number; top: number; width: number; height: number; cornerRadius: number }> = [];
    const posted: unknown[] = [];
    const frame: ViewFrame = {
      place(box) {
        placed.push(box);
      },
      post(msg) {
        posted.push(msg);
        return true;
      },
    };

    const adapter = createCardViewAdapter();
    adapter.attach(frame);
    expect(placed[0]).toMatchObject({ width: 320, height: 448 });
    expect(adapter.message({ tag: VIEW_TAG, kind: "ready" })).toBe(true);

    const card = makeCard();
    // Initial show posts card message and waits for measured size.
    expect(adapter.show(card, makeLayout())).toBe(false);
    expect(posted).toHaveLength(1);
    const seq = (posted[0] as { seq: number }).seq;

    // 100% portrait card art (320x448) fits cleanly on the right of x=600..720.
    expect(adapter.message({ tag: VIEW_TAG, kind: "size", shape: "card", cardId: card.cardId, seq, width: 320, height: 448 })).toBe(true);
    expect(adapter.show(card, makeLayout())).toBe(true);
    expect(placed.at(-1)).toMatchObject({ left: 730, width: 320, height: 448, cornerRadius: Math.round(320 * 0.045) });

    // Scaling to 70% shrinks portrait card art to 224x314 immediately on relayout.
    expect(adapter.setCardSize(70)).toBe(true);
    expect(adapter.show(card, makeLayout())).toBe(true);
    expect(placed.at(-1)).toMatchObject({ width: 224, height: 314 });

    // Scaling to 150% grows portrait card art to 480x672 immediately on relayout.
    expect(adapter.setCardSize(150)).toBe(true);
    expect(adapter.show(card, makeLayout())).toBe(true);
    expect(placed.at(-1)).toMatchObject({ width: 480, height: 672 });
    expect(placed.at(-1)!.width).toBeGreaterThan(224 * 2);

    // Back to 100% near right edge (card at left=1350, width=120): flips left cleanly.
    expect(adapter.setCardSize(100)).toBe(true);
    expect(
      adapter.show(
        card,
        makeLayout({ card: { left: 1350, top: 250, width: 120, height: 170 } }),
      ),
    ).toBe(true);
    expect(placed.at(-1)).toMatchObject({ left: 1350 - 10 - 320, width: 320, height: 448 });

    // Neighbor card blocking right side prefers left side instead of covering neighbor.
    expect(
      adapter.show(
        card,
        makeLayout({
          card: { left: 600, top: 250, width: 120, height: 170 },
          others: [{ left: 740, top: 200, width: 260, height: 300 }],
        }),
      ),
    ).toBe(true);
    expect(placed.at(-1)!.left).toBe(600 - 10 - 320);

    // Landscape card art (448x320) updates cleanly on the same (cardId, seq).
    expect(adapter.message({ tag: VIEW_TAG, kind: "size", shape: "card", cardId: card.cardId, seq, width: 448, height: 320 })).toBe(true);
    expect(adapter.show(card, makeLayout())).toBe(true);
    expect(placed.at(-1)).toMatchObject({ width: 448, height: 320 });

    // Stage taller than 1080px grows tooltips proportionally like RiftSight.
    expect(stageGrowth(1080)).toBe(1);
    expect(stageGrowth(1440)).toBeCloseTo(1440 / 1080, 4);

    // Narrow viewport (300x420) fits card cleanly within viewport margins below minTop.
    expect(adapter.message({ tag: VIEW_TAG, kind: "size", shape: "card", cardId: card.cardId, seq, width: 320, height: 448 })).toBe(true);
    expect(
      adapter.show(
        card,
        makeLayout({
          picture: { left: 0, top: 40, width: 300, height: 380 },
          card: { left: 100, top: 50, width: 80, height: 112 },
          viewport: { width: 300, height: 420 },
          minTop: 40,
        }),
      ),
    ).toBe(true);
    const narrowBox = placed.at(-1)!;
    expect(narrowBox.left).toBeGreaterThanOrEqual(8);
    expect(narrowBox.top).toBeGreaterThanOrEqual(40);
    expect(narrowBox.width).toBeLessThanOrEqual(284);
  });

  it("clears told/sized on hide() so re-hovering the same card after slider changes always re-sends and resizes cleanly", () => {
    const placed: Array<{ left: number; top: number; width: number; height: number }> = [];
    const posted: Array<{ kind: string; seq?: number }> = [];
    const frame: ViewFrame = {
      place(box) {
        placed.push(box);
      },
      post(msg) {
        posted.push(msg as { kind: string; seq?: number });
        return true;
      },
    };

    const adapter = createCardViewAdapter({ initialCardSizePct: 70 });
    adapter.attach(frame);
    adapter.message({ tag: VIEW_TAG, kind: "ready" });

    const c1 = makeCard("OP18-001", "Karoo");
    expect(adapter.show(c1, makeLayout())).toBe(false);
    const seq1 = posted.at(-1)!.seq!;
    adapter.message({ tag: VIEW_TAG, kind: "size", shape: "card", cardId: c1.cardId, seq: seq1, width: 320, height: 447 });
    expect(adapter.show(c1, makeLayout())).toBe(true);
    expect(placed.at(-1)).toMatchObject({ width: 224, height: 313 });

    // User moves off card -> hide() -> drags slider to 150% -> re-hovers SAME card!
    adapter.hide();
    expect(posted.at(-1)).toMatchObject({ kind: "hide" });
    adapter.setCardSize(150);

    // Must re-post a fresh card message with seq2 > seq1 instead of re-using stale told/sized!
    expect(adapter.show(c1, makeLayout())).toBe(false);
    const seq2 = posted.at(-1)!.seq!;
    expect(seq2).toBeGreaterThan(seq1);
    adapter.message({ tag: VIEW_TAG, kind: "size", shape: "card", cardId: c1.cardId, seq: seq2, width: 320, height: 447 });
    expect(adapter.show(c1, makeLayout())).toBe(true);
    expect(placed.at(-1)).toMatchObject({ width: 480, height: 671 });
  });

  it("suppresses tooltips while the player drawer is open and fires onCardShown once per card identity", () => {
    let drawerOpen = false;
    const shown: Array<{ cardId: string; name: string }> = [];
    const posted: Array<{ kind: string; seq?: number }> = [];
    const frame: ViewFrame = {
      place() {},
      post(msg) {
        posted.push(msg as { kind: string; seq?: number });
        return true;
      },
    };
    const adapter = createCardViewAdapter({
      shouldSuppress: () => drawerOpen,
      onCardShown(c) {
        shown.push(c);
      },
    });
    adapter.attach(frame);
    adapter.message({ tag: VIEW_TAG, kind: "ready" });

    const c1 = makeCard("VEN-068A", "Jayce, Brilliant Inventor");
    adapter.show(c1, makeLayout());
    adapter.show({ ...c1, held: true }, makeLayout());
    expect(shown).toEqual([{ cardId: "VEN-068A", name: "Jayce, Brilliant Inventor" }]);

    // Opening drawer immediately hides and suppresses tooltip until drawer closes.
    drawerOpen = true;
    expect(adapter.show(c1, makeLayout())).toBe(false);
    expect(posted.at(-1)).toMatchObject({ kind: "hide" });

    drawerOpen = false;
    const c2 = makeCard("OGN-123", "Lux, Lady of Luminosity");
    adapter.show(c2, makeLayout());
    expect(shown).toEqual([
      { cardId: "VEN-068A", name: "Jayce, Brilliant Inventor" },
      { cardId: "OGN-123", name: "Lux, Lady of Luminosity" },
    ]);
  });
});
