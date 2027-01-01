// SPDX-License-Identifier: Apache-2.0
// TabletopCV Chrome Mode A v0.1 background service worker.
//
// Responsibilities:
//   - Handle externally_connectable handoff pinned strictly to https://tabletop.cv/* (opens
//     manager.html?install=... for explicit Consent Card review; NEVER installs silently).
//   - Serve installed pack metadata (MatchablePack[]) from extension-origin IndexedDB to content
//     scripts on youtube.com / twitch.tv.
//   - Serialize packRevision/storage mutations so concurrent updates never drop a revision bump.
//   - Sweep orphaned staged IndexedDB blobs and clear stale built-in toy selections on install.

import { packArtOrigin } from "@tabletopcv/pack";

import { BUILTIN_TOY_PACK_KEY, EXTERNAL_CONNECTABLE_ORIGIN, STORAGE_KEYS } from "./constants.js";
import { openPackDb, withPackDbLock } from "./db.js";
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

const enqueueStorageMutation = createMutationQueue();
const pageOpenQueues = new Map<string, ReturnType<typeof createMutationQueue>>();

function getPageOpenQueue(basePath: string): ReturnType<typeof createMutationQueue> {
  let queue = pageOpenQueues.get(basePath);
  if (!queue) {
    queue = createMutationQueue();
    pageOpenQueues.set(basePath, queue);
  }
  return queue;
}

export interface OpenPageDeps {
  getUrl(path: string): string;
  queryTabs(queryInfo: { url: string }): Promise<Array<{ id?: number; windowId?: number }>>;
  updateTab(tabId: number, props: { url?: string; active?: boolean }): Promise<unknown>;
  createTab(props: { url: string; active: boolean }): Promise<{ windowId?: number }>;
  sendTabMessage(tabId: number, message: Record<string, unknown>): Promise<unknown>;
  focusWindow?: (windowId: number) => Promise<unknown>;
}

async function focusOrOpenExtensionPageNow(
  basePath: string,
  query: string,
  deps: OpenPageDeps,
): Promise<void> {
  const baseUrl = deps.getUrl(basePath);
  const fullUrl = query ? `${baseUrl}?${query}` : baseUrl;
  const existing = await deps.queryTabs({ url: `${baseUrl}*` });
  const first = existing[0];
  if (first?.id !== undefined) {
    const installParam = query ? new URLSearchParams(query).get("install") : null;
    if (installParam) {
      await deps.updateTab(first.id, { active: true });
      if (first.windowId !== undefined && deps.focusWindow) {
        await deps.focusWindow(first.windowId).catch(() => undefined);
      }
      let handled = false;
      try {
        const reply = (await deps.sendTabMessage(first.id, { type: "open-install-url", url: installParam })) as
          | { ok?: boolean }
          | undefined;
        handled = reply?.ok === true;
      } catch {
        handled = false;
      }
      if (!handled) {
        await deps.updateTab(first.id, { url: fullUrl, active: true });
      }
      return;
    }
    const updateProps: { url?: string; active?: boolean } = query ? { url: fullUrl, active: true } : { active: true };
    await deps.updateTab(first.id, updateProps);
    if (first.windowId !== undefined && deps.focusWindow) {
      await deps.focusWindow(first.windowId).catch(() => undefined);
    }
    return;
  }
  const created = await deps.createTab({ url: fullUrl, active: true });
  if (created.windowId !== undefined && deps.focusWindow) {
    await deps.focusWindow(created.windowId).catch(() => undefined);
  }
}

/** Focus an existing extension page tab (delivering `?install=...` via in-page message so active
 *  downloads are never aborted by a forced reload), or create a new tab if none exists.
 *  Serialized per `basePath` so concurrent IPC messages never race to open duplicate tabs
 *  (if a second call arrives before a newly created tab registers its listener, it reuses that
 *  single tab via `updateTab` rather than spawning a duplicate). */
export function focusOrOpenExtensionPage(
  basePath: string,
  query: string,
  deps: OpenPageDeps,
): Promise<void> {
  return getPageOpenQueue(basePath)(() => focusOrOpenExtensionPageNow(basePath, query, deps));
}

/** Open an extension page tab, or focus an existing one (and its browser window) matching `basePath`. */
async function openOrFocusExtensionPage(basePath: string, query = ""): Promise<void> {
  await focusOrOpenExtensionPage(basePath, query, {
    getUrl: (path) => chrome.runtime.getURL(path),
    queryTabs: (info) => chrome.tabs.query(info),
    updateTab: (tabId, props) => chrome.tabs.update(tabId, props),
    createTab: (props) => chrome.tabs.create(props),
    sendTabMessage: (tabId, msg) => chrome.tabs.sendMessage(tabId, msg),
    ...(chrome.windows?.update ? { focusWindow: (windowId: number) => chrome.windows.update(windowId, { focused: true }) } : {}),
  });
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

/** Clear legacy `builtin:toy-game` active selection and retired `channelPrefs` overrides left from earlier builds. */
export async function clearStaleBuiltinToySelection(storage: StorageLike): Promise<boolean> {
  const stored = await storage.get([STORAGE_KEYS.activePackKey, STORAGE_KEYS.channelPrefs]);
  const updates: Record<string, unknown> = {};
  if (stored[STORAGE_KEYS.activePackKey] === BUILTIN_TOY_PACK_KEY) {
    updates[STORAGE_KEYS.activePackKey] = null;
  }
  const rawPrefs = stored[STORAGE_KEYS.channelPrefs];
  if (typeof rawPrefs === "object" && rawPrefs !== null && !Array.isArray(rawPrefs)) {
    const prefs = rawPrefs as ChannelPackPrefs;
    if (Object.keys(prefs).length > 0) {
      updates[STORAGE_KEYS.channelPrefs] = {};
    }
  }
  if (Object.keys(updates).length === 0) return false;
  await storage.set(updates);
  return true;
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

function handlePacksChanged(removedPackKey?: string): Promise<void> {
  return enqueueStorageMutation(async () => {
    await bumpPackRevision(chrome.storage.local, removedPackKey);
  });
}

if (typeof chrome !== "undefined" && chrome.runtime) {
  chrome.runtime.onInstalled.addListener(() => {
    void enqueueStorageMutation(() => clearStaleBuiltinToySelection(chrome.storage.local)).catch(() => undefined);
    void withPackDbLock(async () => {
      const db = await openPackDb();
      try {
        await db.sweepOrphanBlobs();
      } finally {
        db.close();
      }
    }).catch(() => undefined);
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
      case "packs-changed": {
        void handlePacksChanged(msg.removedPackKey)
          .then(() => sendResponse({ ok: true }))
          .catch((err) => sendResponse({ ok: false, error: String(err) }));
        return true;
      }
      case "get-tab-status":
      case "set-tab-pack":
      case "open-install-url":
        return false;
    }
  });
}
