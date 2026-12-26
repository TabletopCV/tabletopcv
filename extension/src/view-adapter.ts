// SPDX-License-Identifier: Apache-2.0
// Names-only ViewAdapter placing the isolated tooltip iframe beside the hovered card.

import type { ShownCard, ViewAdapter, ViewFrame, ViewLayout } from "@cardvision/host-content";

import { parseFromView, VIEW_TAG } from "./messages.js";

const FIRST_SIZE = { width: 220, height: 56 };
const GAP = 12;
const CORNER_RADIUS = 10;

export function createNamesOnlyViewAdapter(): ViewAdapter {
  let frame: ViewFrame | null = null;
  let ready = false;
  let told: { cardId: string; name: string; held: boolean; seq: number } | null = null;
  let sized: { cardId: string; seq: number; width: number; height: number } | null = null;
  let seq = 0;

  return {
    look: { title: "TabletopCV card name", shadow: "0 8px 24px rgba(8, 7, 12, 0.55)" },

    attach(next) {
      frame = next;
      ready = false;
      told = null;
      sized = null;
      next.place({ left: 0, top: 0, ...FIRST_SIZE, cornerRadius: CORNER_RADIUS });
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
      const changed = !sized || sized.width !== msg.width || sized.height !== msg.height || sized.seq !== msg.seq;
      sized = { cardId: msg.cardId, seq: msg.seq, width: msg.width, height: msg.height };
      return changed;
    },

    show(card: ShownCard, layout: ViewLayout) {
      if (!frame || !ready) return false;
      const held = card.held === true;
      if (!told || told.cardId !== card.cardId || told.name !== card.name || told.held !== held) {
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
      }
      if (!sized || sized.cardId !== card.cardId || sized.seq !== told.seq) return false;
      const { width, height } = sized;
      const { card: box, viewport, minTop } = layout;
      const right = box.left + box.width + GAP;
      const left = right + width <= viewport.width ? right : Math.max(8, box.left - GAP - width);
      const top = Math.min(Math.max(box.top, minTop + 8), Math.max(minTop + 8, viewport.height - height - 8));
      frame.place({ left, top, width, height, cornerRadius: CORNER_RADIUS });
      return true;
    },

    hide() {
      frame?.post({ tag: VIEW_TAG, kind: "hide" });
    },
  };
}
