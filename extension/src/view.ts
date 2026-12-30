// SPDX-License-Identifier: Apache-2.0
// Isolated extension-origin tooltip iframe (`view.html`).
//
// Renders card text strictly via `textContent` (zero `innerHTML`). When the active pack has
// user-approved opt-in card art (`art.mode: "template"`), resolves the image URL strictly from
// extension-origin IndexedDB via `resolveApprovedCardArt()` and loads it with
// `referrerPolicy = "no-referrer"`. Scales cleanly via user-configured `cardSizePct` (70-140%)
// and falls back cleanly to a compact name-only card whenever art is disabled, absent, or fails.

import { allowedParentOrigin } from "@cardvision/host-settings";
import type { PackManifestV1 } from "@tabletopcv/pack";

import { createLatestAsyncGuard, parseCatalogExternalIds, resolveApprovedCardArt } from "./art-resolver.js";
import { makeProductConfig } from "./config.js";
import { BUILTIN_TOY_PACK_KEY, CARD_SIZE_DEFAULT, clampCardSizePct, STORAGE_KEYS } from "./constants.js";
import { openPackDb } from "./db.js";
import { type FromViewMessage, parseToView, type ToViewMessage, VIEW_TAG } from "./messages.js";

interface PackArtContext {
  readonly manifest: PackManifestV1;
  readonly artEnabled: boolean;
  readonly approvedArtOrigin: string | null;
  readonly externalIdsByCardId: ReadonlyMap<string, Readonly<Record<string, string>>>;
}

type CardViewMessage = Extract<ToViewMessage, { readonly kind: "card" }>;

const SLOW_IMAGE_FALLBACK_MS = 450;

const config = makeProductConfig();
const cardEl = document.getElementById("card") as HTMLElement;
const artEl = document.getElementById("art") as HTMLImageElement;
const nameEl = document.getElementById("name") as HTMLElement;
const badgeEl = document.getElementById("badge") as HTMLElement;

artEl.referrerPolicy = "no-referrer";

const ancestor = (location as Location & { ancestorOrigins?: DOMStringList }).ancestorOrigins?.[0];
const parentOrigin = ancestor !== undefined && allowedParentOrigin(ancestor, config) ? ancestor : null;
const packKey = new URLSearchParams(window.location.search).get("packKey") || BUILTIN_TOY_PACK_KEY;

const contextLoadGen = createLatestAsyncGuard();
const cardSizeGen = createLatestAsyncGuard();
let artContext: PackArtContext | null = null;
let lastCardMsg: CardViewMessage | null = null;
let cardSizePct = CARD_SIZE_DEFAULT;
let renderToken = 0;
let slowTimer: number | null = null;

function applyCardScale(pct: number): void {
  cardSizePct = clampCardSizePct(pct);
  document.documentElement.style.setProperty("--card-scale", String(cardSizePct / 100));
  if (lastCardMsg !== null) {
    if (!cardEl.hidden) reportSize(lastCardMsg);
  }
}

function clearSlowTimer(): void {
  if (slowTimer !== null) {
    window.clearTimeout(slowTimer);
    slowTimer = null;
  }
}

function postParent(message: FromViewMessage): void {
  if (parentOrigin !== null) {
    window.parent.postMessage(message, parentOrigin);
  }
}

function reportSize(msg: CardViewMessage): void {
  const scale = cardSizePct / 100;
  const maxWidth = Math.min(460, Math.round(320 * scale));
  const maxHeight = Math.min(640, Math.round(440 * scale));
  const rect = cardEl.getBoundingClientRect();
  const width = Math.min(maxWidth, Math.max(140, Math.ceil(Math.max(rect.width, cardEl.scrollWidth))));
  const height = Math.min(maxHeight, Math.max(44, Math.ceil(Math.max(rect.height, cardEl.scrollHeight))));
  postParent({
    tag: VIEW_TAG,
    kind: "size",
    cardId: msg.cardId,
    seq: msg.seq,
    width,
    height,
  });
}

function showNamesOnly(msg: CardViewMessage, clearSrc = true): void {
  if (clearSrc) {
    artEl.onload = null;
    artEl.onerror = null;
    artEl.removeAttribute("src");
  }
  artEl.hidden = true;
  cardEl.classList.remove("has-art", "is-landscape");
  nameEl.textContent = msg.name;
  badgeEl.textContent = msg.held ? "TabletopCV · held" : "TabletopCV · names only";
  cardEl.hidden = false;
  reportSize(msg);
}

function showWithLoadedArt(msg: CardViewMessage, attribution: string): void {
  const landscape = artEl.naturalWidth > artEl.naturalHeight * 1.08;
  artEl.hidden = false;
  cardEl.classList.add("has-art");
  cardEl.classList.toggle("is-landscape", landscape);
  nameEl.textContent = msg.name;
  badgeEl.textContent = msg.held ? `${attribution} · held` : attribution;
  cardEl.hidden = false;
  reportSize(msg);
}

function renderCard(msg: CardViewMessage): void {
  clearSlowTimer();
  const token = ++renderToken;
  lastCardMsg = msg;

  const resolved = artContext
    ? resolveApprovedCardArt({
        manifest: artContext.manifest,
        artEnabled: artContext.artEnabled,
        approvedArtOrigin: artContext.approvedArtOrigin,
        cardId: msg.cardId,
        externalIdsByCardId: artContext.externalIdsByCardId,
      })
    : null;

  if (!resolved) {
    showNamesOnly(msg, true);
    return;
  }

  artEl.referrerPolicy = "no-referrer";
  artEl.alt = msg.name;

  // Fast path: exact approved HTTPS URL is already loaded in the browser image cache.
  if (artEl.getAttribute("src") === resolved.url && artEl.complete && artEl.naturalWidth > 0) {
    showWithLoadedArt(msg, resolved.attribution);
    return;
  }

  const onLoad = (): void => {
    if (token !== renderToken) return;
    clearSlowTimer();
    if (artEl.naturalWidth > 0) {
      showWithLoadedArt(msg, resolved.attribution);
    } else {
      showNamesOnly(msg, true);
    }
  };

  const onError = (): void => {
    if (token !== renderToken) return;
    clearSlowTimer();
    showNamesOnly(msg, true);
  };

  artEl.onload = onLoad;
  artEl.onerror = onError;
  artEl.hidden = true;
  cardEl.classList.remove("has-art", "is-landscape");
  artEl.src = resolved.url;

  // If the remote art host is slow, surface the readable name-only card after 450ms, then
  // seamlessly expand with artwork once `onload` completes for this hover.
  slowTimer = window.setTimeout(() => {
    if (token !== renderToken) return;
    slowTimer = null;
    if (artEl.hidden) {
      showNamesOnly(msg, false);
    }
  }, SLOW_IMAGE_FALLBACK_MS);
}

async function loadCardSize(): Promise<void> {
  if (typeof chrome === "undefined" || !chrome.storage?.local) return;
  const gen = cardSizeGen.next();
  try {
    const stored = await chrome.storage.local.get([STORAGE_KEYS.cardSizePct]);
    if (!cardSizeGen.isCurrent(gen)) return;
    applyCardScale(clampCardSizePct(stored[STORAGE_KEYS.cardSizePct]));
  } catch {
    if (!cardSizeGen.isCurrent(gen)) return;
    applyCardScale(CARD_SIZE_DEFAULT);
  }
}

async function loadPackArtContext(): Promise<void> {
  const gen = contextLoadGen.next();
  if (packKey === BUILTIN_TOY_PACK_KEY) {
    artContext = null;
    if (lastCardMsg !== null) renderCard(lastCardMsg);
    return;
  }
  let nextContext: PackArtContext | null = null;
  try {
    const db = await openPackDb();
    try {
      if (!contextLoadGen.isCurrent(gen)) return;
      const active = await db.getActivePackFiles(packKey);
      if (!contextLoadGen.isCurrent(gen)) return;
      if (active && active.record.enabled) {
        const artEnabled = active.record.artEnabled === true;
        const approvedArtOrigin = active.record.approvedArtOrigin ?? null;
        let externalIdsByCardId: ReadonlyMap<string, Readonly<Record<string, string>>> = new Map();
        if (artEnabled && approvedArtOrigin && active.record.manifest.art.mode === "template") {
          try {
            const catalogText = await active.catalogBlob.text();
            if (!contextLoadGen.isCurrent(gen)) return;
            const rawCatalog: unknown = JSON.parse(catalogText);
            externalIdsByCardId = parseCatalogExternalIds(rawCatalog);
          } catch {
            externalIdsByCardId = new Map();
          }
        }
        nextContext = {
          manifest: active.record.manifest,
          artEnabled,
          approvedArtOrigin,
          externalIdsByCardId,
        };
      }
    } finally {
      db.close();
    }
  } catch {
    nextContext = null;
  }

  if (!contextLoadGen.isCurrent(gen)) return;
  artContext = nextContext;

  if (lastCardMsg !== null) {
    renderCard(lastCardMsg);
  }
}

window.addEventListener("message", (event) => {
  if (!event.isTrusted || event.source !== window.parent || parentOrigin === null || event.origin !== parentOrigin) {
    return;
  }
  const msg = parseToView(event.data);
  if (!msg) return;
  if (msg.kind === "hide") {
    clearSlowTimer();
    renderToken += 1;
    lastCardMsg = null;
    artEl.onload = null;
    artEl.onerror = null;
    artEl.hidden = true;
    cardEl.classList.remove("has-art", "is-landscape");
    cardEl.hidden = true;
    return;
  }
  renderCard(msg);
});

if (typeof chrome !== "undefined" && chrome.storage?.onChanged) {
  chrome.storage.onChanged.addListener((changes, areaName) => {
    if (areaName !== "local") return;
    if (changes[STORAGE_KEYS.packRevision]) {
      void loadPackArtContext();
    }
    const sizeChange = changes[STORAGE_KEYS.cardSizePct];
    if (sizeChange) {
      cardSizeGen.next();
      applyCardScale(clampCardSizePct(sizeChange.newValue));
    }
  });
}

void loadCardSize();
void loadPackArtContext();
postParent({ tag: VIEW_TAG, kind: "ready" });
