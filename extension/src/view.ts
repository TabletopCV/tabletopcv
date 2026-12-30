// SPDX-License-Identifier: Apache-2.0
// Isolated extension-origin tooltip iframe (`view.html`).
//
// Renders full-bleed card artwork at natural aspect ratio (320px portrait base / 448px landscape
// base, matching RiftSight & Kenbunshoku; host `view-adapter.ts` applies user cardSizePct 70-150%
// and viewport fitting without any iframe storage races). Strictly resolves image URLs inside
// extension origin from IndexedDB via `resolveApprovedCardArt()` and enforces
// `referrerPolicy = "no-referrer"`. Falls back cleanly to a compact name pill when art is absent
// or fails to load, using `textContent` only (zero `innerHTML`).

import { allowedParentOrigin } from "@cardvision/host-settings";
import type { PackManifestV1 } from "@tabletopcv/pack";

import { createLatestAsyncGuard, parseCatalogExternalIds, resolveApprovedCardArt } from "./art-resolver.js";
import { makeProductConfig } from "./config.js";
import { BUILTIN_TOY_PACK_KEY, STORAGE_KEYS } from "./constants.js";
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
const PORTRAIT_BASE_WIDTH = 320;
const LANDSCAPE_BASE_WIDTH = 448;
const DEFAULT_CARD_ASPECT = 88 / 63;

const config = makeProductConfig();
const artWrapEl = document.getElementById("art-wrap") as HTMLElement;
const artEl = document.getElementById("art") as HTMLImageElement;
const heldTagEl = document.getElementById("held-tag") as HTMLElement;
const pillEl = document.getElementById("pill") as HTMLElement;
const nameEl = document.getElementById("name") as HTMLElement;
const badgeEl = document.getElementById("badge") as HTMLElement;

artEl.referrerPolicy = "no-referrer";

const ancestor = (location as Location & { ancestorOrigins?: DOMStringList }).ancestorOrigins?.[0];
const parentOrigin = ancestor !== undefined && allowedParentOrigin(ancestor, config) ? ancestor : null;
const packKey = new URLSearchParams(window.location.search).get("packKey") || BUILTIN_TOY_PACK_KEY;

const contextLoadGen = createLatestAsyncGuard();
let artContext: PackArtContext | null = null;
let loadedContextKey: string | null = null;
let lastCardMsg: CardViewMessage | null = null;
let renderToken = 0;
let slowTimer: number | null = null;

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

function computeBaseArtSize(naturalWidth: number, naturalHeight: number): { width: number; height: number } {
  if (!(naturalWidth > 0 && naturalHeight > 0)) {
    return { width: PORTRAIT_BASE_WIDTH, height: Math.round(PORTRAIT_BASE_WIDTH * DEFAULT_CARD_ASPECT) };
  }
  const landscape = naturalWidth > naturalHeight * 1.08;
  const width = landscape ? LANDSCAPE_BASE_WIDTH : PORTRAIT_BASE_WIDTH;
  const height = Math.max(120, Math.round((width * naturalHeight) / naturalWidth));
  return { width, height };
}

function showPill(msg: CardViewMessage, clearSrc = true): void {
  if (clearSrc) {
    artEl.onload = null;
    artEl.onerror = null;
    artEl.removeAttribute("src");
  }
  artWrapEl.hidden = true;
  heldTagEl.hidden = true;
  nameEl.textContent = msg.name;
  badgeEl.textContent = msg.held ? "TabletopCV · held" : "TabletopCV";
  pillEl.hidden = false;

  const rect = pillEl.getBoundingClientRect();
  const width = Math.min(320, Math.max(156, Math.ceil(Math.max(rect.width, pillEl.scrollWidth))));
  const height = Math.min(180, Math.max(48, Math.ceil(Math.max(rect.height, pillEl.scrollHeight))));
  postParent({
    tag: VIEW_TAG,
    kind: "size",
    shape: "pill",
    cardId: msg.cardId,
    seq: msg.seq,
    width,
    height,
  });
}

function showWithLoadedArt(msg: CardViewMessage): void {
  pillEl.hidden = true;
  artWrapEl.hidden = false;
  heldTagEl.hidden = msg.held !== true;
  const { width, height } = computeBaseArtSize(artEl.naturalWidth, artEl.naturalHeight);
  postParent({
    tag: VIEW_TAG,
    kind: "size",
    shape: "card",
    cardId: msg.cardId,
    seq: msg.seq,
    width,
    height,
  });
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
    showPill(msg, true);
    return;
  }

  artEl.referrerPolicy = "no-referrer";
  artEl.alt = msg.name;

  // Fast path: exact approved HTTPS URL is already decoded in the image cache.
  if (artEl.getAttribute("src") === resolved.url && artEl.complete && artEl.naturalWidth > 0) {
    showWithLoadedArt(msg);
    return;
  }

  const onLoad = (): void => {
    if (token !== renderToken) return;
    clearSlowTimer();
    if (artEl.naturalWidth > 0) {
      showWithLoadedArt(msg);
    } else {
      showPill(msg, true);
    }
  };

  const onError = (): void => {
    if (token !== renderToken) return;
    clearSlowTimer();
    showPill(msg, true);
  };

  artEl.onload = onLoad;
  artEl.onerror = onError;
  artWrapEl.hidden = true;
  pillEl.hidden = true;
  artEl.src = resolved.url;

  // If the remote art host is slow, surface the compact name pill after 450ms, then expand
  // seamlessly to full-bleed card artwork once `onload` completes for this hover.
  slowTimer = window.setTimeout(() => {
    if (token !== renderToken) return;
    slowTimer = null;
    if (artWrapEl.hidden) {
      showPill(msg, false);
    }
  }, SLOW_IMAGE_FALLBACK_MS);
}

async function loadPackArtContext(): Promise<void> {
  const gen = contextLoadGen.next();
  if (packKey === BUILTIN_TOY_PACK_KEY) {
    artContext = null;
    if (lastCardMsg !== null) renderCard(lastCardMsg);
    return;
  }
  let nextContext: PackArtContext | null = null;
  let nextContextKey: string | null = null;
  try {
    const db = await openPackDb();
    try {
      if (!contextLoadGen.isCurrent(gen)) return;
      const active = await db.getActivePackFiles(packKey);
      if (!contextLoadGen.isCurrent(gen)) return;
      if (active && active.record.enabled) {
        const artEnabled = active.record.artEnabled === true;
        const approvedArtOrigin = active.record.approvedArtOrigin ?? null;
        nextContextKey = `${packKey}|${active.record.activeGen}|${artEnabled ? 1 : 0}|${approvedArtOrigin ?? ""}|1`;
        if (nextContextKey === loadedContextKey && artContext !== null) {
          return;
        }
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
    nextContextKey = null;
  }

  if (!contextLoadGen.isCurrent(gen)) return;
  artContext = nextContext;
  loadedContextKey = nextContextKey;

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
    artWrapEl.hidden = true;
    heldTagEl.hidden = true;
    pillEl.hidden = true;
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
  });
}

void loadPackArtContext();
postParent({ tag: VIEW_TAG, kind: "ready" });
