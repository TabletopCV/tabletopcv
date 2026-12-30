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

import { type HostContent, startPushHostContent } from "@cardvision/host-content";
import type { ExecutionProvider } from "@tabletopcv/providers";

import { makeProductConfig } from "./config.js";
import { CARD_SIZE_DEFAULT, clampCardSizePct, STORAGE_KEYS } from "./constants.js";
import type { TabWatchStatus } from "./messages.js";
import {
  createPlayerDrawer,
  findPlayerContainer,
  PLAYER_DRAWER_ID,
  type RecentCardEntry,
  recordRecentCard,
} from "./player-drawer.js";
import { excludeQuery, planRecovery, RECOVERY_FAILURE_LIMIT } from "./recovery.js";
import {
  type ActivationDecision,
  type ChannelPackPrefs,
  type MatchablePack,
  planManualPackSelection,
  resolveStreamActivation,
  twitchChannelKey,
  type WatchSite,
  youtubeChannelKey,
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

/** Read current Twitch category link safely using textContent only (zero HTML parsing). */
function readTwitchCategory(): string | null {
  const selectors = [
    'a[data-a-target="stream-game-link"]',
    'a[href^="/directory/category/"]',
    'a[href^="/directory/game/"]',
  ];
  for (const sel of selectors) {
    const el = document.querySelector(sel);
    const text = el?.textContent?.trim();
    if (text) return text;
  }
  return null;
}

/** Read canonical YouTube channel handle/ID and display name safely via DOM properties. */
function readYouTubeChannel(): { key: string | null; label: string | null } {
  const link = document.querySelector<HTMLAnchorElement>(
    'ytd-video-owner-renderer a[href*="/@"], ytd-video-owner-renderer a[href*="/channel/"], ytd-channel-name a[href]',
  );
  if (!link) return { key: null, label: null };
  const key = youtubeChannelKey(link.getAttribute("href") ?? link.href);
  const label = link.textContent?.trim() || null;
  return { key, label };
}

function readChannelInfo(site: WatchSite): { key: string | null; label: string | null } {
  if (site === "youtube") return readYouTubeChannel();
  const key = twitchChannelKey(location.pathname);
  return { key, label: key ? key.slice(3) : null };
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
  let excludedProviders: ExecutionProvider[] = [];
  let consecutiveFailures = 0;
  let recentCards: RecentCardEntry[] = [];
  let invalidated = false;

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
    const playerContainer = findPlayerContainer(document, site);
    drawer.setContainer(playerContainer);
    drawer.updateState({
      site,
      packs,
      activePackKey: lastDecision.kind === "active" ? lastDecision.packKey : null,
      globalActivePackKey,
      reason: lastDecision.kind === "ambiguous" ? "multiple-packs-match" : lastDecision.reason,
      twitchCategory: site === "twitch" ? readTwitchCategory() : null,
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
      const updates: Record<string, unknown> = { [STORAGE_KEYS.activePackKey]: plan.globalActivePackKey };
      if (plan.nextChannelPrefs !== null) {
        channelPrefs = plan.nextChannelPrefs;
        updates[STORAGE_KEYS.channelPrefs] = plan.nextChannelPrefs;
      }
      if (!safeStorageSet(updates)) return;
      evaluate();
    },
    onSetCardSizePct(pct) {
      const clamped = clampCardSizePct(pct);
      applyCardSize(clamped);
      safeStorageSet({ [STORAGE_KEYS.cardSizePct]: clamped });
    },
    onSetTwitchAutoMatch(enabled) {
      twitchAutoMatch = enabled;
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
    const ex = excludeQuery(excludedProviders);
    if (ex) parts.push(ex);
    return `compute.html?${parts.join("&")}`;
  };

  const buildViewPath = (packKey: string): string => `view.html?packKey=${encodeURIComponent(packKey)}`;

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
    });
  };

  /** Trigger GPU-loss recovery by recreating the compute iframe without WebGPU. */
  const handleRuntimeFailure = (): void => {
    consecutiveFailures += 1;
    if (consecutiveFailures < RECOVERY_FAILURE_LIMIT || !activePackKey) return;
    consecutiveFailures = 0;
    const plan = planRecovery(
      { executionProviders: ["webgpu", "wasm"], inUse: ["webgpu"], hasFallbackTier: true },
      excludedProviders,
    );
    if (plan.kind === "recreate") {
      excludedProviders = plan.exclude;
      mountHostForPack(activePackKey);
    } else {
      stopHost();
    }
  };

  window.addEventListener("error", (ev) => {
    if (activeHost && typeof ev.message === "string" && /webgpu|device lost/i.test(ev.message)) {
      handleRuntimeFailure();
    }
  });

  const evaluate = (): void => {
    if (invalidated) return;
    if (!isContextValid()) {
      handleContextInvalidated();
      return;
    }
    const twitchCategory = site === "twitch" ? readTwitchCategory() : null;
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
      if (activePackKey !== decision.packKey || !activeHost) {
        consecutiveFailures = 0;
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
    if (tabOverride !== null && tabOverride !== "off" && !packs.some((p) => p.packKey === tabOverride && p.enabled)) {
      tabOverride = null;
    }
    evaluate();
  };

  const refreshAll = async (): Promise<void> => {
    const seq = ++packFetchSeq;
    const [nextPacks, prefs] = await Promise.all([fetchMatchablePacks(), readViewerPrefs()]);
    if (invalidated || seq !== packFetchSeq) return;
    if (!prefs || !isContextValid()) {
      handleContextInvalidated();
      return;
    }
    packs = nextPacks;
    channelPrefs = prefs.channelPrefs;
    globalActivePackKey = prefs.globalActivePackKey;
    twitchAutoMatch = prefs.twitchAutoMatch;
    applyCardSize(prefs.cardSizePct);
    evaluate();
  };

  void refreshAll();

  chrome.storage.onChanged.addListener((changes, areaName) => {
    if (areaName !== "local" || invalidated) return;
    let shouldEvaluate = false;
    let shouldSyncDrawer = false;

    const activeChange = changes[STORAGE_KEYS.activePackKey];
    if (activeChange) {
      const nextActive = typeof activeChange.newValue === "string" && activeChange.newValue.length > 0 ? activeChange.newValue : null;
      if (nextActive !== globalActivePackKey || tabOverride !== null) {
        globalActivePackKey = nextActive;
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
      twitchAutoMatch = autoChange.newValue !== false;
      shouldEvaluate = true;
    }

    const prefsChange = changes[STORAGE_KEYS.channelPrefs];
    if (prefsChange) {
      const raw = prefsChange.newValue;
      channelPrefs = typeof raw === "object" && raw !== null && !Array.isArray(raw) ? (raw as ChannelPackPrefs) : {};
      shouldEvaluate = true;
    }

    const sizeChange = changes[STORAGE_KEYS.cardSizePct];
    if (sizeChange) {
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
  let lastTwitchChannel = site === "twitch" ? twitchChannelKey(location.pathname) : null;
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
        const nextTw = twitchChannelKey(location.pathname);
        if (nextTw !== lastTwitchChannel) {
          lastTwitchChannel = nextTw;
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
        twitchCategory: site === "twitch" ? readTwitchCategory() : null,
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
