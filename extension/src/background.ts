// SPDX-License-Identifier: Apache-2.0
// TabletopCV Chrome Mode A v0.1 background service worker.
//
// Responsibilities:
//   - Handle externally_connectable handoff pinned strictly to https://tabletop.cv/* (opens
//     manager.html?install=... for explicit Consent Card review; NEVER installs silently).
//   - Serve installed pack metadata (MatchablePack[]) from extension-origin IndexedDB to content
//     scripts on youtube.com / twitch.tv.
//   - Update per-pack opt-in card art preference authoritatively inside extension origin (deriving
//     approvedArtOrigin exclusively from stored manifest, never trusting page/content-script input).
//   - Serialize packRevision/storage mutations so concurrent updates never drop a revision bump.
//   - Sweep orphaned staged IndexedDB blobs on install/startup and prune channel/global prefs on removal.

import { packArtOrigin } from "@tabletopcv/pack";

import { EXTERNAL_CONNECTABLE_ORIGIN, STORAGE_KEYS } from "./constants.js";
import { type InstalledPackRecord, openPackDb } from "./db.js";
import { type InternalMessage, parseExternalSiteMessage } from "./messages.js";
import { canonicalizePackUrl } from "./pack-verify.js";
import { type ChannelPackPrefs, type MatchablePack, pruneRemovedPackFromPrefs } from "./stream-match.js";

/** Promise queue that strictly serializes read-modify-write storage/IDB mutations. */
export function createMutationQueue(): <T>(fn: () => Promise<T>) => Promise<T> {
  let tail: Promise<unknown> = Promise.resolve();
  return <T>(fn: () => Promise<T>): Promise<T> => {
    const next = tail.then(fn, fn);
    tail = next.then(
      () => undefined,
      () => undefined,
    );
    return next;
  };
}

export interface StorageLike {
  get(keys: string[]): Promise<Record<string, unknown>>;
  set(items: Record<string, unknown>): Promise<void>;
}

export interface ArtToggleDbLike {
  getPack(packKey: string): Promise<Pick<InstalledPackRecord, "manifest"> | null>;
  setPackArtEnabled(packKey: string, artEnabled: boolean, approvedArtOrigin: string | null): Promise<unknown>;
}

const enqueueStorageMutation = createMutationQueue();

/** Open an extension page tab, or focus/update an existing one matching `basePath`. */
async function openOrFocusExtensionPage(basePath: string, query = ""): Promise<void> {
  const baseUrl = chrome.runtime.getURL(basePath);
  const fullUrl = query ? `${baseUrl}?${query}` : baseUrl;
  const existing = await chrome.tabs.query({ url: `${baseUrl}*` });
  const first = existing[0];
  if (first?.id !== undefined) {
    await chrome.tabs.update(first.id, { url: fullUrl, active: true });
    return;
  }
  await chrome.tabs.create({ url: fullUrl, active: true });
}

/** Validate an incoming externally_connectable message strictly against https://tabletop.cv. */
export async function handleExternalSiteMessage(
  rawMessage: unknown,
  senderOrigin: string | undefined,
  deps: {
    version: string;
    openManager: (canonicalUrl: string) => Promise<void>;
  },
): Promise<Record<string, unknown>> {
  if (senderOrigin !== EXTERNAL_CONNECTABLE_ORIGIN) {
    return { ok: false, error: "origin-not-allowed" };
  }
  const msg = parseExternalSiteMessage(rawMessage);
  if (!msg) {
    return { ok: false, error: "invalid-message" };
  }
  if (msg.type === "ping") {
    return { ok: true, version: deps.version, mode: "mode-a" };
  }
  const canon = canonicalizePackUrl(msg.url);
  if (!canon.ok) {
    return { ok: false, error: canon.issue.code, message: canon.issue.message };
  }
  await deps.openManager(canon.url);
  return { ok: true, openedManager: true };
}

/** Atomically bump `packRevision` and prune removed pack references inside a serialized queue. */
export async function bumpPackRevision(storage: StorageLike, removedPackKey?: string): Promise<number> {
  const stored = await storage.get([
    STORAGE_KEYS.channelPrefs,
    STORAGE_KEYS.packRevision,
    STORAGE_KEYS.activePackKey,
  ]);
  const rawRev = stored[STORAGE_KEYS.packRevision];
  const prevRev = typeof rawRev === "number" ? rawRev : 0;
  const nextRev = prevRev + 1;
  const updates: Record<string, unknown> = { [STORAGE_KEYS.packRevision]: nextRev };
  if (removedPackKey) {
    const rawPrefs = stored[STORAGE_KEYS.channelPrefs];
    const prefs: ChannelPackPrefs =
      typeof rawPrefs === "object" && rawPrefs !== null && !Array.isArray(rawPrefs) ? (rawPrefs as ChannelPackPrefs) : {};
    updates[STORAGE_KEYS.channelPrefs] = pruneRemovedPackFromPrefs(prefs, removedPackKey);
    if (stored[STORAGE_KEYS.activePackKey] === removedPackKey) {
      updates[STORAGE_KEYS.activePackKey] = null;
    }
  }
  await storage.set(updates);
  return nextRev;
}

/** Derive approved art origin exclusively from the stored manifest in extension-origin IDB. */
export async function applyPackArtToggle(
  db: ArtToggleDbLike,
  storage: StorageLike,
  packKey: string,
  artEnabled: boolean,
): Promise<{ ok: boolean; artEnabled: boolean; approvedArtOrigin: string | null }> {
  const existing = await db.getPack(packKey);
  if (!existing) return { ok: false, artEnabled: false, approvedArtOrigin: null };
  const declaredArtOrigin = packArtOrigin(existing.manifest);
  const nextEnabled = artEnabled && declaredArtOrigin !== null;
  const approvedOrigin = nextEnabled ? declaredArtOrigin : null;
  await db.setPackArtEnabled(packKey, nextEnabled, approvedOrigin);
  await bumpPackRevision(storage);
  return { ok: true, artEnabled: nextEnabled, approvedArtOrigin: approvedOrigin };
}

async function listMatchablePacks(): Promise<MatchablePack[]> {
  const db = await openPackDb();
  try {
    const packs = await db.listPacks();
    return packs.map((p) => {
      const declaredArtOrigin = packArtOrigin(p.manifest);
      const artOn = declaredArtOrigin !== null && p.artEnabled === true && p.approvedArtOrigin === declaredArtOrigin;
      return {
        packKey: p.packKey,
        displayName: p.displayName,
        shortName: p.shortName,
        cardCount: p.cardCount,
        enabled: p.enabled,
        twitchCategories: p.twitchCategories,
        artOrigin: declaredArtOrigin,
        artEnabled: artOn,
      };
    });
  } finally {
    db.close();
  }
}

function handleSetPackArtEnabled(packKey: string, artEnabled: boolean): Promise<{ ok: boolean; artEnabled: boolean }> {
  return enqueueStorageMutation(async () => {
    const db = await openPackDb();
    try {
      const res = await applyPackArtToggle(db, chrome.storage.local, packKey, artEnabled);
      return { ok: res.ok, artEnabled: res.artEnabled };
    } finally {
      db.close();
    }
  });
}

function handlePacksChanged(removedPackKey?: string): Promise<void> {
  return enqueueStorageMutation(async () => {
    await bumpPackRevision(chrome.storage.local, removedPackKey);
  });
}

if (typeof chrome !== "undefined" && chrome.runtime) {
  chrome.runtime.onInstalled.addListener(() => {
    void openPackDb()
      .then(async (db) => {
        try {
          await db.sweepOrphanBlobs();
        } finally {
          db.close();
        }
      })
      .catch(() => undefined);
  });

  chrome.runtime.onMessageExternal.addListener((message, sender, sendResponse) => {
    let origin = sender.origin;
    if (!origin && sender.url) {
      try {
        origin = new URL(sender.url).origin;
      } catch {
        origin = undefined;
      }
    }
    void handleExternalSiteMessage(message, origin, {
      version: chrome.runtime.getManifest().version,
      openManager: (canonicalUrl) => openOrFocusExtensionPage("manager.html", `install=${encodeURIComponent(canonicalUrl)}`),
    })
      .then((res) => sendResponse(res))
      .catch((err) => sendResponse({ ok: false, error: String(err) }));
    return true;
  });

  chrome.runtime.onMessage.addListener((message: unknown, sender, sendResponse) => {
    if (sender.id !== chrome.runtime.id) return false;
    if (typeof message !== "object" || message === null || typeof (message as { type?: unknown }).type !== "string") {
      return false;
    }
    const msg = message as InternalMessage;
    switch (msg.type) {
      case "open-manager": {
        const query = msg.installUrl ? `install=${encodeURIComponent(msg.installUrl)}` : "";
        void openOrFocusExtensionPage("manager.html", query)
          .then(() => sendResponse({ ok: true }))
          .catch((err) => sendResponse({ ok: false, error: String(err) }));
        return true;
      }
      case "open-toy-table": {
        void openOrFocusExtensionPage("toy-table.html")
          .then(() => sendResponse({ ok: true }))
          .catch((err) => sendResponse({ ok: false, error: String(err) }));
        return true;
      }
      case "list-matchable-packs": {
        void listMatchablePacks()
          .then((packs) => sendResponse({ ok: true, packs }))
          .catch((err) => sendResponse({ ok: false, error: String(err), packs: [] }));
        return true;
      }
      case "set-pack-art-enabled": {
        if (typeof msg.packKey !== "string" || typeof msg.artEnabled !== "boolean") {
          sendResponse({ ok: false, error: "invalid-args" });
          return false;
        }
        void handleSetPackArtEnabled(msg.packKey, msg.artEnabled)
          .then((res) => sendResponse(res))
          .catch((err) => sendResponse({ ok: false, error: String(err) }));
        return true;
      }
      case "packs-changed": {
        void handlePacksChanged(msg.removedPackKey)
          .then(() => sendResponse({ ok: true }))
          .catch((err) => sendResponse({ ok: false, error: String(err) }));
        return true;
      }
      case "get-tab-status":
      case "set-tab-pack":
        return false;
    }
  });
}
