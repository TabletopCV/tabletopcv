// SPDX-License-Identifier: Apache-2.0
// Unit tests for `createCardViewAdapter()` sizing, left/right flip, viewport clamping, and resize updates.

import type { ShownCard, ViewFrame, ViewLayout } from "@cardvision/host-content";
import { describe, expect, it } from "vitest";

import { VIEW_TAG } from "../src/messages.js";
import { createCardViewAdapter } from "../src/view-adapter.js";

function makeCard(cardId = "VEN-068A", name = "Jayce, Brilliant Inventor"): ShownCard {
  return {
    cardId,
    name,
    box: { x: 0.4, y: 0.3, width: 0.1, height: 0.2 },
  };
}

function makeLayout(overrides: Partial<ViewLayout> = {}): ViewLayout {
  return {
    picture: { left: 0, top: 0, width: 1280, height: 720 },
    card: { left: 500, top: 200, width: 120, height: 170 },
    others: [],
    viewport: { width: 1280, height: 720 },
    minTop: 40,
    visible: true,
    ...overrides,
  };
}

describe("createCardViewAdapter", () => {
  it("places portrait and landscape card tooltips beside the card, flipping left near the right edge and clamping vertically", () => {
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
    expect(adapter.message({ tag: VIEW_TAG, kind: "ready" })).toBe(true);

    const card = makeCard();
    // Initial show posts card message and waits for measured size.
    expect(adapter.show(card, makeLayout())).toBe(false);
    expect(posted).toHaveLength(1);
    const seq = (posted[0] as { seq: number }).seq;

    // Portrait art size (244x360) fits on the right of x=500..620.
    expect(adapter.message({ tag: VIEW_TAG, kind: "size", cardId: card.cardId, seq, width: 244, height: 360 })).toBe(true);
    expect(adapter.show(card, makeLayout())).toBe(true);
    expect(placed.at(-1)).toMatchObject({ left: 632, top: 200, width: 244, height: 360 });

    // Near right edge (card at left=1050, width=120 -> right=1182 + 244 > 1272): flips left cleanly.
    expect(
      adapter.show(
        card,
        makeLayout({ card: { left: 1050, top: 200, width: 120, height: 170 } }),
      ),
    ).toBe(true);
    expect(placed.at(-1)).toMatchObject({ left: 1050 - 12 - 244, top: 200, width: 244, height: 360 });

    // Near bottom edge (card at top=550, height=360 -> clamped to viewport.height - 360 - 8 = 352).
    expect(
      adapter.show(
        card,
        makeLayout({ card: { left: 500, top: 550, width: 120, height: 170 } }),
      ),
    ).toBe(true);
    expect(placed.at(-1)).toMatchObject({ left: 632, top: 352, width: 244, height: 360 });

    // Narrow viewport (300px wide) clamps left >= 8 and top >= minTop + 8.
    expect(
      adapter.show(
        card,
        makeLayout({
          card: { left: 100, top: 10, width: 100, height: 120 },
          viewport: { width: 300, height: 420 },
          minTop: 40,
        }),
      ),
    ).toBe(true);
    expect(placed.at(-1)).toMatchObject({ left: 8, top: 48, width: 244, height: 360 });

    // Landscape image resize on the same (cardId, seq) updates frame dimensions cleanly.
    expect(adapter.message({ tag: VIEW_TAG, kind: "size", cardId: card.cardId, seq, width: 284, height: 248 })).toBe(true);
    expect(adapter.show(card, makeLayout())).toBe(true);
    expect(placed.at(-1)).toMatchObject({ left: 632, top: 200, width: 284, height: 248 });
  });

  it("fires onCardShown once per hovered card identity (and not again when held flips)", () => {
    const shown: Array<{ cardId: string; name: string }> = [];
    const frame: ViewFrame = {
      place() {},
      post() {
        return true;
      },
    };
    const adapter = createCardViewAdapter({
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

    const c2 = makeCard("OGN-123", "Lux, Lady of Luminosity");
    adapter.show(c2, makeLayout());
    expect(shown).toEqual([
      { cardId: "VEN-068A", name: "Jayce, Brilliant Inventor" },
      { cardId: "OGN-123", name: "Lux, Lady of Luminosity" },
    ]);
  });
});
