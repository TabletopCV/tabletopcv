// SPDX-License-Identifier: Apache-2.0
// Isolated names-only tooltip iframe (`view.html`).
// Renders strictly via `textContent` (zero `innerHTML`, zero `<img>`, zero remote requests).

import { allowedParentOrigin } from "@cardvision/host-settings";

import { makeProductConfig } from "./config.js";
import { type FromViewMessage, parseToView, VIEW_TAG } from "./messages.js";

const config = makeProductConfig();
const cardEl = document.getElementById("card") as HTMLElement;
const nameEl = document.getElementById("name") as HTMLElement;
const badgeEl = document.getElementById("badge") as HTMLElement;

const ancestor = (location as Location & { ancestorOrigins?: DOMStringList }).ancestorOrigins?.[0];
const parentOrigin = ancestor !== undefined && allowedParentOrigin(ancestor, config) ? ancestor : null;

function postParent(message: FromViewMessage): void {
  if (parentOrigin !== null) {
    window.parent.postMessage(message, parentOrigin);
  }
}

window.addEventListener("message", (event) => {
  if (!event.isTrusted || event.source !== window.parent || parentOrigin === null || event.origin !== parentOrigin) {
    return;
  }
  const msg = parseToView(event.data);
  if (!msg) return;
  if (msg.kind === "hide") {
    cardEl.hidden = true;
    return;
  }
  nameEl.textContent = msg.name;
  badgeEl.textContent = msg.held ? "TabletopCV · held" : "TabletopCV · names only";
  cardEl.hidden = false;
  const rect = cardEl.getBoundingClientRect();
  postParent({
    tag: VIEW_TAG,
    kind: "size",
    cardId: msg.cardId,
    seq: msg.seq,
    width: Math.max(120, Math.ceil(rect.width)),
    height: Math.max(44, Math.ceil(rect.height)),
  });
});

postParent({ tag: VIEW_TAG, kind: "ready" });
