// SPDX-License-Identifier: Apache-2.0
// Content script for https://www.youtube.com/* and https://www.twitch.tv/*.
//
// Activation policy (Mode A v0.1):
//   - Sticky Global Active Pack persists across YouTube SPA video clicks, navigation, and tabs
//     until the viewer explicitly switches games or pauses ("off").
//   - Twitch: when Twitch auto-match is on and hovering is not paused, exact normalized category
//     match activates cleanly (tie >= 2 stays idle/ambiguous); unmatched streams fall back to the
//     sticky global active pack if set.
//   - YouTube: NEVER auto-activates from video titles.
//   - Mounts a collapsible right-edge Shadow-DOM player drawer (`Alt+Shift+T`) inside the active
//     video player for 1-click pack switching, hover card size (70-150%), and recent cards.
//   - Synchronizes storage and popup IPC synchronously (no IDB race on pack toggle) and degrades
//     cleanly with a Refresh prompt if the extension is reloaded while a tab is open.

import { type HostContent, pagePolicy, startPushHostContent } from "@cardvision/host-content";

import { makeProductConfig } from "./config.js";
import { CARD_SIZE_DEFAULT, clampCardSizePct, STORAGE_KEYS } from "./constants.js";
import type { TabWatchStatus } from "./messages.js";
import { readScopedTwitchCategory, readScopedYouTubeChannel } from "./page-selectors.js";
import {
  createPlayerDrawer,
  findPlayerContainer,
  PLAYER_DRAWER_ID,
  type RecentCardEntry,
  recordRecentCard,
} from "./player-drawer.js";
import { createPackRecoveryTracker, excludeQuery } from "./recovery.js";
import {
  type ActivationDecision,
  type ChannelPackPrefs,
  isActiveWatchPage,
  type MatchablePack,
  planManualPackSelection,
  resolveStreamActivation,
  twitchNavigationKey,
  type WatchSite,
} from "./stream-match.js";
import { type CardViewAdapter, createCardViewAdapter } from "./view-adapter.js";

function detectSite(): WatchSite | null {
  if (location.protocol !== "https:") return null;
  if (location.hostname === "www.youtube.com") return "youtube";
  if (location.hostname === "www.twitch.tv") return "twitch";
  return null;
}

function isContextValid(): boolean {
  try {
    return typeof chrome !== "undefined" && Boolean(chrome.runtime?.id);
  } catch {
    return false;
  }
}

function readChannelInfo(site: WatchSite): { key: string | null; label: string | null } {
  if (site === "youtube") return readScopedYouTubeChannel(document);
  const navKey = twitchNavigationKey(location.pathname);
  return { key: navKey.startsWith("tw:") ? navKey : null, label: navKey.startsWith("tw:") ? navKey.slice(3) : null };
}

async function fetchMatchablePacks(): Promise<MatchablePack[]> {
  if (!isContextValid()) return [];
  try {
    const res = (await chrome.runtime.sendMessage({ type: "list-matchable-packs" })) as { ok?: boolean; packs?: MatchablePack[] } | undefined;
    return Array.isArray(res?.packs) ? res.packs : [];
  } catch {
    return [];
  }
}

interface StoredViewerPrefs {
  readonly channelPrefs: ChannelPackPrefs;
  readonly globalActivePackKey: string | null;
  readonly twitchAutoMatch: boolean;
  readonly cardSizePct: number;
}

async function readViewerPrefs(): Promise<StoredViewerPrefs | null> {
  if (!isContextValid()) return null;
  try {
    const stored = await chrome.storage.local.get([
      STORAGE_KEYS.channelPrefs,
      STORAGE_KEYS.activePackKey,
      STORAGE_KEYS.twitchAutoMatch,
      STORAGE_KEYS.cardSizePct,
    ]);
    const rawPrefs = stored[STORAGE_KEYS.channelPrefs];
    const channelPrefs: ChannelPackPrefs =
      typeof rawPrefs === "object" && rawPrefs !== null && !Array.isArray(rawPrefs) ? (rawPrefs as ChannelPackPrefs) : {};
    const rawActive = stored[STORAGE_KEYS.activePackKey];
    const globalActivePackKey = typeof rawActive === "string" && rawActive.length > 0 ? rawActive : null;
    const twitchAutoMatch = stored[STORAGE_KEYS.twitchAutoMatch] !== false;
    const cardSizePct = clampCardSizePct(stored[STORAGE_KEYS.cardSizePct]);
    return { channelPrefs, globalActivePackKey, twitchAutoMatch, cardSizePct };
  } catch {
    return null;
  }
}

const site = detectSite();
if (site !== null) {
  // Remove any stale drawer left behind by an earlier content-script instance before mounting ours.
  document.getElementById(PLAYER_DRAWER_ID)?.remove();

  let packs: MatchablePack[] = [];
  let channelPrefs: ChannelPackPrefs = {};
  let globalActivePackKey: string | null = null;
  let twitchAutoMatch = true;
  let cardSizePct = CARD_SIZE_DEFAULT;
  let tabOverride: string | null = null;
  let lastDecision: ActivationDecision = { kind: "idle", reason: site === "youtube" ? "youtube-manual-only" : "no-match" };
  let activePackKey: string | null = null;
  let activeHost: HostContent | null = null;
  let activeViewAdapter: CardViewAdapter | null = null;
  const recovery = createPackRecoveryTracker();
  let recentCards: RecentCardEntry[] = [];
  let invalidated = false;
  const routeConfig = makeProductConfig();
  const prefsWriteSeq = { active: 0, auto: 0, prefs: 0, size: 0 };

  const isOnActiveWatchRoute = (): boolean => {
    try {
      const parsed = new URL(location.href);
      return isActiveWatchPage(parsed, pagePolicy(parsed, routeConfig));
    } catch {
      return false;
    }
  };

  const packNameFor = (key: string | null): string | null => {
    if (!key) return null;
    return packs.find((p) => p.packKey === key)?.displayName ?? null;
  };

  const stopHost = (): void => {
    const prev = activeHost;
    activeHost = null;
    activeViewAdapter = null;
    activePackKey = null;
    if (prev) {
      try {
        prev.stop();
      } catch {
        // Ignore storage/runtime cleanup errors if the extension context was invalidated.
      }
    }
  };

  let observer: MutationObserver | null = null;
  let refreshScheduled: ReturnType<typeof setTimeout> | null = null;

  const handleContextInvalidated = (): void => {
    if (invalidated) return;
    invalidated = true;
    if (refreshScheduled !== null) {
      clearTimeout(refreshScheduled);
      refreshScheduled = null;
    }
    observer?.disconnect();
    observer = null;
    stopHost();
    drawer.setInvalidated();
  };

  const safeStorageSet = (items: Record<string, unknown>): boolean => {
    if (!isContextValid()) {
      handleContextInvalidated();
      return false;
    }
    try {
      void chrome.storage.local.set(items).catch(() => {
        if (!isContextValid()) handleContextInvalidated();
      });
      return true;
    } catch {
      handleContextInvalidated();
      return false;
    }
  };

  const safeSendRuntimeMessage = (msg: Record<string, unknown>): boolean => {
    if (!isContextValid()) {
      handleContextInvalidated();
      return false;
    }
    try {
      void chrome.runtime.sendMessage(msg).catch(() => {
        if (!isContextValid()) handleContextInvalidated();
      });
      return true;
    } catch {
      handleContextInvalidated();
      return false;
    }
  };

  const syncDrawer = (): void => {
    if (invalidated) return;
    if (!isOnActiveWatchRoute()) {
      drawer.setContainer(null);
      return;
    }
    const playerContainer = findPlayerContainer(document, site);
    drawer.setContainer(playerContainer);
    drawer.updateState({
      site,
      packs,
      activePackKey: lastDecision.kind === "active" ? lastDecision.packKey : null,
      globalActivePackKey,
      reason: lastDecision.kind === "ambiguous" ? "multiple-packs-match" : lastDecision.reason,
      twitchCategory: site === "twitch" ? readScopedTwitchCategory(document) : null,
      twitchAutoMatch,
      cardSizePct,
      recentCards,
    });
  };

  const applyCardSize = (nextPct: number): void => {
    const clamped = clampCardSizePct(nextPct);
    cardSizePct = clamped;
    if (activeViewAdapter?.setCardSize(clamped)) {
      activeHost?.relayout();
    }
  };

  const drawer = createPlayerDrawer(document, {
    onSelectGlobalPack(packKey) {
      if (!isContextValid()) {
        handleContextInvalidated();
        return;
      }
      const channel = readChannelInfo(site);
      const plan = planManualPackSelection({
        site,
        selectedPackKey: packKey,
        currentState: lastDecision.kind,
        currentReason: lastDecision.kind === "ambiguous" ? "multiple-packs-match" : lastDecision.reason,
        channelKey: channel.key,
        channelPrefs,
      });
      tabOverride = plan.tabOverride;
      globalActivePackKey = plan.globalActivePackKey;
      prefsWriteSeq.active += 1;
      recovery.resetFailed();
      const updates: Record<string, unknown> = { [STORAGE_KEYS.activePackKey]: plan.globalActivePackKey };
      if (plan.nextChannelPrefs !== null) {
        channelPrefs = plan.nextChannelPrefs;
        prefsWriteSeq.prefs += 1;
        updates[STORAGE_KEYS.channelPrefs] = plan.nextChannelPrefs;
      }
      if (!safeStorageSet(updates)) return;
      evaluate();
    },
    onSetCardSizePct(pct) {
      const clamped = clampCardSizePct(pct);
      prefsWriteSeq.size += 1;
      applyCardSize(clamped);
      safeStorageSet({ [STORAGE_KEYS.cardSizePct]: clamped });
    },
    onSetTwitchAutoMatch(enabled) {
      twitchAutoMatch = enabled;
      prefsWriteSeq.auto += 1;
      if (!safeStorageSet({ [STORAGE_KEYS.twitchAutoMatch]: enabled })) return;
      evaluate();
    },
    onOpenManager() {
      safeSendRuntimeMessage({ type: "open-manager" });
    },
    onOpenChange() {
      activeHost?.relayout();
    },
  });

  const buildComputePath = (packKey: string): string => {
    const parts = [`packKey=${encodeURIComponent(packKey)}`];
    const ex = excludeQuery(recovery.excluded());
    if (ex) parts.push(ex);
    return `compute.html?${parts.join("&")}`;
  };

  const buildViewPath = (packKey: string): string => `view.html?packKey=${encodeURIComponent(packKey)}`;

  const handleRuntimeFailure = (reason: string, backend: string | null): boolean => {
    if (!activePackKey) return false;
    const plan = recovery.onFailure(activePackKey, backend, reason);
    if (plan.kind === "ignore") return false;
    if (plan.kind === "recreate") {
      mountHostForPack(activePackKey);
      return true;
    }
    console.warn(`TabletopCV: vision stopped after runtime failure (${reason}).`);
    stopHost();
    return true;
  };

  const mountHostForPack = (packKey: string): void => {
    if (!isContextValid()) {
      handleContextInvalidated();
      return;
    }
    stopHost();
    activePackKey = packKey;
    const config = makeProductConfig(buildComputePath(packKey), buildViewPath(packKey));
    const viewAdapter = createCardViewAdapter({
      initialCardSizePct: cardSizePct,
      shouldSuppress: () => drawer.isOpen(),
      onCardShown(card) {
        recentCards = recordRecentCard(recentCards, card);
        syncDrawer();
      },
    });
    activeViewAdapter = viewAdapter;
    activeHost = startPushHostContent({
      config,
      win: window,
      doc: document,
      extensionUrl: (path) => chrome.runtime.getURL(path),
      storage: chrome.storage.local,
      storageChanges: chrome.storage.onChanged,
      view: viewAdapter,
      sendNonce: (msg) => chrome.runtime.sendMessage(msg),
      onRuntimeFailure: (reason, info) => handleRuntimeFailure(reason, info.backend),
    });
  };

  const evaluate = (): void => {
    if (invalidated) return;
    if (!isContextValid()) {
      handleContextInvalidated();
      return;
    }
    if (!isOnActiveWatchRoute()) {
      lastDecision = { kind: "idle", reason: site === "youtube" ? "youtube-manual-only" : "no-match" };
      stopHost();
      drawer.setContainer(null);
      return;
    }
    const twitchCategory = site === "twitch" ? readScopedTwitchCategory(document) : null;
    const channel = readChannelInfo(site);
    const decision = resolveStreamActivation({
      site,
      packs,
      twitchCategory,
      channelKey: channel.key,
      tabOverride,
      channelPrefs,
      globalActivePackKey,
      twitchAutoMatch,
    });
    lastDecision = decision;

    if (decision.kind === "active") {
      if (!recovery.shouldMount(decision.packKey)) {
        stopHost();
      } else if (activePackKey !== decision.packKey || !activeHost) {
        mountHostForPack(decision.packKey);
      }
    } else {
      stopHost();
    }
    syncDrawer();
  };

  const scheduleEvaluate = (): void => {
    if (invalidated || refreshScheduled !== null) return;
    refreshScheduled = setTimeout(() => {
      refreshScheduled = null;
      evaluate();
    }, 350);
  };

  let packFetchSeq = 0;
  const refreshPacks = async (): Promise<void> => {
    const seq = ++packFetchSeq;
    const nextPacks = await fetchMatchablePacks();
    if (invalidated || seq !== packFetchSeq) return;
    if (!isContextValid()) {
      handleContextInvalidated();
      return;
    }
    packs = nextPacks;
    recovery.resetFailed();
    if (tabOverride !== null && tabOverride !== "off" && !packs.some((p) => p.packKey === tabOverride && p.enabled)) {
      tabOverride = null;
    }
    evaluate();
  };

  const refreshAll = async (): Promise<void> => {
    const seq = ++packFetchSeq;
    const startSeq = { ...prefsWriteSeq };
    const [nextPacks, prefs] = await Promise.all([fetchMatchablePacks(), readViewerPrefs()]);
    if (invalidated || seq !== packFetchSeq) return;
    if (!prefs || !isContextValid()) {
      handleContextInvalidated();
      return;
    }
    packs = nextPacks;
    if (prefsWriteSeq.prefs === startSeq.prefs) channelPrefs = prefs.channelPrefs;
    if (prefsWriteSeq.active === startSeq.active) globalActivePackKey = prefs.globalActivePackKey;
    if (prefsWriteSeq.auto === startSeq.auto) twitchAutoMatch = prefs.twitchAutoMatch;
    if (prefsWriteSeq.size === startSeq.size) applyCardSize(prefs.cardSizePct);
    evaluate();
  };

  void refreshAll();

  chrome.storage.onChanged.addListener((changes, areaName) => {
    if (areaName !== "local" || invalidated) return;
    let shouldEvaluate = false;
    let shouldSyncDrawer = false;

    const activeChange = changes[STORAGE_KEYS.activePackKey];
    if (activeChange) {
      prefsWriteSeq.active += 1;
      const nextActive = typeof activeChange.newValue === "string" && activeChange.newValue.length > 0 ? activeChange.newValue : null;
      if (nextActive !== globalActivePackKey || tabOverride !== null) {
        globalActivePackKey = nextActive;
        recovery.resetFailed();
        // Global switch (especially Pause/"off") clears stale per-tab overrides immediately unless
        // set-tab-pack sets a fresh Twitch override synchronously right after.
        if (nextActive === "off" || site !== "twitch") {
          tabOverride = null;
        }
        shouldEvaluate = true;
      }
    }

    const autoChange = changes[STORAGE_KEYS.twitchAutoMatch];
    if (autoChange) {
      prefsWriteSeq.auto += 1;
      twitchAutoMatch = autoChange.newValue !== false;
      shouldEvaluate = true;
    }

    const prefsChange = changes[STORAGE_KEYS.channelPrefs];
    if (prefsChange) {
      prefsWriteSeq.prefs += 1;
      const raw = prefsChange.newValue;
      channelPrefs = typeof raw === "object" && raw !== null && !Array.isArray(raw) ? (raw as ChannelPackPrefs) : {};
      shouldEvaluate = true;
    }

    const sizeChange = changes[STORAGE_KEYS.cardSizePct];
    if (sizeChange) {
      prefsWriteSeq.size += 1;
      applyCardSize(clampCardSizePct(sizeChange.newValue));
      shouldSyncDrawer = true;
    }

    if (changes[STORAGE_KEYS.packRevision]) {
      void refreshPacks();
    }
    if (shouldEvaluate) {
      evaluate();
    } else if (shouldSyncDrawer) {
      syncDrawer();
    }
  });

  // Watch SPA navigation & player container swaps cleanly without wiping YouTube active game selection.
  let lastHref = location.href;
  let lastTwitchNavKey = site === "twitch" ? twitchNavigationKey(location.pathname) : null;
  observer = new MutationObserver(() => {
    if (invalidated) return;
    if (!isContextValid()) {
      handleContextInvalidated();
      return;
    }
    if (location.href !== lastHref) {
      lastHref = location.href;
      // Reset ephemeral recent-card history when moving to a new video; keep global active pack sticky!
      recentCards = [];
      if (site === "twitch") {
        const nextTw = twitchNavigationKey(location.pathname);
        if (nextTw !== lastTwitchNavKey) {
          lastTwitchNavKey = nextTw;
          tabOverride = null;
        }
      }
    }
    scheduleEvaluate();
  });
  observer.observe(document.documentElement, { childList: true, subtree: true });

  chrome.runtime.onMessage.addListener((message: unknown, sender, sendResponse) => {
    if (invalidated || !isContextValid()) return false;
    if (sender.id !== chrome.runtime.id) return false;
    if (typeof message !== "object" || message === null) return false;
    const m = message as { type?: unknown; packKey?: unknown; globalActivePackKey?: unknown };
    if (m.type === "get-tab-status") {
      evaluate();
      const channel = readChannelInfo(site);
      const status: TabWatchStatus = {
        site,
        activePackKey: lastDecision.kind === "active" ? lastDecision.packKey : null,
        activePackName: lastDecision.kind === "active" ? packNameFor(lastDecision.packKey) : null,
        state: lastDecision.kind,
        reason: lastDecision.kind === "ambiguous" ? "multiple-packs-match" : lastDecision.reason,
        matchingPackKeys: lastDecision.kind === "ambiguous" ? lastDecision.matchingPackKeys : [],
        twitchCategory: site === "twitch" ? readScopedTwitchCategory(document) : null,
        channelKey: channel.key,
        channelLabel: channel.label,
        tabOverride,
        rememberedPackKey: null,
        globalActivePackKey,
        twitchAutoMatch,
      };
      sendResponse({ ok: true, status });
      return false;
    }
    if (m.type === "set-tab-pack") {
      tabOverride = typeof m.packKey === "string" ? m.packKey : null;
      recovery.resetFailed();
      if ("globalActivePackKey" in m) {
        globalActivePackKey =
          typeof m.globalActivePackKey === "string" && m.globalActivePackKey.length > 0
            ? m.globalActivePackKey
            : null;
      }
      evaluate();
      sendResponse({ ok: true });
      return false;
    }
    return false;
  });
}
