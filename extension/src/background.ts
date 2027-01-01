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

/** Window (ms) in which a newly created tab that has not yet appeared in `runtime.getContexts`
 *  is still recognized as loading this extension page before falling back to creating a new tab. */
const PENDING_TAB_WINDOW_MS = 5_000;

interface PendingCreatedTab {
  readonly tabId: number;
  readonly windowId?: number;
  readonly url: string;
  readonly createdAt: number;
}

const pendingCreatedTabs = new Map<string, PendingCreatedTab>();

function getPageOpenQueue(basePath: string): ReturnType<typeof createMutationQueue> {
  let queue = pageOpenQueues.get(basePath);
  if (!queue) {
    queue = createMutationQueue();
    pageOpenQueues.set(basePath, queue);
  }
  return queue;
}

export interface ExtensionTabContext {
  readonly tabId?: number;
  readonly windowId?: number;
  readonly documentUrl?: string;
}

export interface OpenPageDeps {
  getUrl(path: string): string;
  queryTabs(queryInfo: { url: string }): Promise<Array<{ id?: number; windowId?: number }>>;
  getContexts?: (filter: { contextTypes: string[] }) => Promise<ExtensionTabContext[]>;
  getTab?: (tabId: number) => Promise<{ id?: number; windowId?: number; status?: string } | undefined>;
  updateTab(tabId: number, props: { url?: string; active?: boolean }): Promise<unknown>;
  createTab(props: { url: string; active: boolean }): Promise<{ id?: number; windowId?: number }>;
  sendTabMessage(tabId: number, message: Record<string, unknown>): Promise<unknown>;
  focusWindow?: (windowId: number) => Promise<unknown>;
  now?: () => number;
}

function matchesExtensionPageUrl(docUrl: string | undefined, baseUrl: string): boolean {
  if (typeof docUrl !== "string") return false;
  if (docUrl === baseUrl) return true;
  if (!docUrl.startsWith(baseUrl)) return false;
  const boundary = docUrl[baseUrl.length];
  return boundary === "?" || boundary === "#";
}

async function findTabFromContexts(
  baseUrl: string,
  deps: OpenPageDeps,
): Promise<{ id: number; windowId?: number } | null> {
  if (!deps.getContexts) return null;
  try {
    const contexts = await deps.getContexts({ contextTypes: ["TAB"] });
    for (const ctx of contexts) {
      if (
        typeof ctx.tabId === "number" &&
        ctx.tabId >= 0 &&
        matchesExtensionPageUrl(ctx.documentUrl, baseUrl)
      ) {
        return {
          id: ctx.tabId,
          ...(typeof ctx.windowId === "number" && ctx.windowId >= 0 ? { windowId: ctx.windowId } : {}),
        };
      }
    }
  } catch {
    // Fall back to tabs.query / pending creation tracking.
  }
  return null;
}

async function resolveExistingExtensionTab(
  baseUrl: string,
  deps: OpenPageDeps,
  nowMs: number,
): Promise<{ id: number; windowId?: number; pendingUrl?: string; pendingCreatedAt?: number } | null> {
  // 1. Prefer MV3 chrome.runtime.getContexts (works without the "tabs" permission).
  const fromContexts = await findTabFromContexts(baseUrl, deps);
  if (fromContexts) {
    pendingCreatedTabs.delete(baseUrl);
    return fromContexts;
  }

  // 2. Fallback to tabs.query when permissions/environment expose extension tab URLs.
  const existing = await deps.queryTabs({ url: `${baseUrl}*` });
  const first = existing[0];
  if (first?.id !== undefined) {
    pendingCreatedTabs.delete(baseUrl);
    return {
      id: first.id,
      ...(first.windowId !== undefined ? { windowId: first.windowId } : {}),
    };
  }

  // 3. Cover the brief window right after tabs.create while the tab is still loading and has not
  //    yet created its document context in runtime.getContexts.
  const pending = pendingCreatedTabs.get(baseUrl);
  if (!pending) return null;
  if (nowMs < pending.createdAt || nowMs - pending.createdAt > PENDING_TAB_WINDOW_MS || !deps.getTab) {
    pendingCreatedTabs.delete(baseUrl);
    return null;
  }
  let tab: { id?: number; windowId?: number; status?: string } | undefined;
  try {
    tab = await deps.getTab(pending.tabId);
  } catch {
    pendingCreatedTabs.delete(baseUrl);
    return null;
  }
  if (!tab || tab.id === undefined) {
    pendingCreatedTabs.delete(baseUrl);
    return null;
  }
  if (tab.status === "loading") {
    const windowId = tab.windowId ?? pending.windowId;
    return {
      id: tab.id,
      ...(windowId !== undefined ? { windowId } : {}),
      pendingUrl: pending.url,
      pendingCreatedAt: pending.createdAt,
    };
  }
  // Tab finished loading: re-check getContexts once in case it completed between step 1 and now.
  // If it still does not appear as our extension page, the user navigated away; do not hijack it.
  pendingCreatedTabs.delete(baseUrl);
  return findTabFromContexts(baseUrl, deps);
}

async function focusOrOpenExtensionPageNow(
  basePath: string,
  query: string,
  deps: OpenPageDeps,
): Promise<void> {
  const baseUrl = deps.getUrl(basePath);
  const fullUrl = query ? `${baseUrl}?${query}` : baseUrl;
  const nowMs = deps.now ? deps.now() : Date.now();
  const target = await resolveExistingExtensionTab(baseUrl, deps, nowMs);
  if (target !== null) {
    const installParam = query ? new URLSearchParams(query).get("install") : null;
    if (installParam) {
      await deps.updateTab(target.id, { active: true });
      if (target.windowId !== undefined && deps.focusWindow) {
        await deps.focusWindow(target.windowId).catch(() => undefined);
      }
      let handled = false;
      try {
        const reply = (await deps.sendTabMessage(target.id, { type: "open-install-url", url: installParam })) as
          | { ok?: boolean }
          | undefined;
        handled = reply?.ok === true;
      } catch {
        handled = false;
      }
      if (!handled) {
        if (target.pendingUrl === fullUrl) {
          return;
        }
        await deps.updateTab(target.id, { url: fullUrl, active: true });
        if (target.pendingUrl !== undefined) {
          pendingCreatedTabs.set(baseUrl, {
            tabId: target.id,
            ...(target.windowId !== undefined ? { windowId: target.windowId } : {}),
            url: fullUrl,
            createdAt: target.pendingCreatedAt ?? nowMs,
          });
        }
      }
      return;
    }
    const updateProps: { url?: string; active?: boolean } = query ? { url: fullUrl, active: true } : { active: true };
    await deps.updateTab(target.id, updateProps);
    if (target.windowId !== undefined && deps.focusWindow) {
      await deps.focusWindow(target.windowId).catch(() => undefined);
    }
    return;
  }
  const created = await deps.createTab({ url: fullUrl, active: true });
  if (created.id !== undefined) {
    pendingCreatedTabs.set(baseUrl, {
      tabId: created.id,
      ...(created.windowId !== undefined ? { windowId: created.windowId } : {}),
      url: fullUrl,
      createdAt: nowMs,
    });
  }
  if (created.windowId !== undefined && deps.focusWindow) {
    await deps.focusWindow(created.windowId).catch(() => undefined);
  }
}

/** Focus an existing extension page tab (delivering `?install=...` via in-page message so active
 *  downloads are never aborted by a forced reload), or create a new tab if none exists.
 *  Uses `runtime.getContexts` (which works without the `"tabs"` permission) plus short-lived
 *  pending-creation tracking, serialized per `basePath` so concurrent IPC never opens duplicate tabs. */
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
    ...(typeof chrome.runtime.getContexts === "function"
      ? { getContexts: (filter) => chrome.runtime.getContexts!(filter) }
      : {}),
    ...(typeof chrome.tabs.get === "function" ? { getTab: (tabId) => chrome.tabs.get(tabId) } : {}),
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
