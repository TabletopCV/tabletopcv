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
//     video player for 1-click pack switching, card art toggle, hover card size, and recent cards.

import { type HostContent, startPushHostContent } from "@cardvision/host-content";
import type { ExecutionProvider } from "@tabletopcv/providers";

import { makeProductConfig } from "./config.js";
import { BUILTIN_TOY_PACK_KEY, CARD_SIZE_DEFAULT, clampCardSizePct, STORAGE_KEYS } from "./constants.js";
import type { TabWatchStatus } from "./messages.js";
import { createPlayerDrawer, findPlayerContainer, type RecentCardEntry, recordRecentCard } from "./player-drawer.js";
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
import { createCardViewAdapter } from "./view-adapter.js";

function detectSite(): WatchSite | null {
  if (location.protocol !== "https:") return null;
  if (location.hostname === "www.youtube.com") return "youtube";
  if (location.hostname === "www.twitch.tv") return "twitch";
  return null;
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

async function readViewerPrefs(): Promise<StoredViewerPrefs> {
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
}

const site = detectSite();
if (site !== null) {
  let packs: MatchablePack[] = [];
  let channelPrefs: ChannelPackPrefs = {};
  let globalActivePackKey: string | null = null;
  let twitchAutoMatch = true;
  let cardSizePct = CARD_SIZE_DEFAULT;
  let tabOverride: string | null = null;
  let lastDecision: ActivationDecision = { kind: "idle", reason: site === "youtube" ? "youtube-manual-only" : "no-match" };
  let activePackKey: string | null = null;
  let activeHost: HostContent | null = null;
  let excludedProviders: ExecutionProvider[] = [];
  let consecutiveFailures = 0;
  let recentCards: RecentCardEntry[] = [];

  const packNameFor = (key: string | null): string | null => {
    if (!key) return null;
    if (key === BUILTIN_TOY_PACK_KEY) return "Toy Card Game (Built-in Demo)";
    return packs.find((p) => p.packKey === key)?.displayName ?? null;
  };

  const syncDrawer = (): void => {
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

  const drawer = createPlayerDrawer(document, {
    onSelectGlobalPack(packKey) {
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
      void chrome.storage.local.set(updates);
      evaluate();
    },
    onSetPackArtEnabled(packKey, artEnabled) {
      void chrome.runtime
        .sendMessage({ type: "set-pack-art-enabled", packKey, artEnabled })
        .then((res: unknown) => {
          if (typeof res !== "object" || res === null || (res as { ok?: unknown }).ok !== true) {
            void refreshAll();
          }
        })
        .catch(() => {
          void refreshAll();
        });
    },
    onSetCardSizePct(pct) {
      const clamped = clampCardSizePct(pct);
      cardSizePct = clamped;
      void chrome.storage.local.set({ [STORAGE_KEYS.cardSizePct]: clamped });
    },
    onSetTwitchAutoMatch(enabled) {
      twitchAutoMatch = enabled;
      void chrome.storage.local.set({ [STORAGE_KEYS.twitchAutoMatch]: enabled });
      evaluate();
    },
    onOpenManager() {
      void chrome.runtime.sendMessage({ type: "open-manager" });
    },
  });

  const stopHost = (): void => {
    if (activeHost) {
      activeHost.stop();
      activeHost = null;
    }
    activePackKey = null;
  };

  const buildComputePath = (packKey: string): string => {
    const parts = [`packKey=${encodeURIComponent(packKey)}`];
    const ex = excludeQuery(excludedProviders);
    if (ex) parts.push(ex);
    return `compute.html?${parts.join("&")}`;
  };

  const buildViewPath = (packKey: string): string => `view.html?packKey=${encodeURIComponent(packKey)}`;

  const mountHostForPack = (packKey: string): void => {
    stopHost();
    activePackKey = packKey;
    const config = makeProductConfig(buildComputePath(packKey), buildViewPath(packKey));
    activeHost = startPushHostContent({
      config,
      win: window,
      doc: document,
      extensionUrl: (path) => chrome.runtime.getURL(path),
      storage: chrome.storage.local,
      storageChanges: chrome.storage.onChanged,
      view: createCardViewAdapter({
        onCardShown(card) {
          recentCards = recordRecentCard(recentCards, card);
          syncDrawer();
        },
      }),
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

  let refreshScheduled: ReturnType<typeof setTimeout> | null = null;
  const scheduleEvaluate = (): void => {
    if (refreshScheduled !== null) return;
    refreshScheduled = setTimeout(() => {
      refreshScheduled = null;
      evaluate();
    }, 350);
  };

  const refreshAll = async (): Promise<void> => {
    const [nextPacks, prefs] = await Promise.all([fetchMatchablePacks(), readViewerPrefs()]);
    packs = nextPacks;
    channelPrefs = prefs.channelPrefs;
    globalActivePackKey = prefs.globalActivePackKey;
    twitchAutoMatch = prefs.twitchAutoMatch;
    cardSizePct = prefs.cardSizePct;
    evaluate();
  };

  void refreshAll();

  chrome.storage.onChanged.addListener((changes, areaName) => {
    if (areaName !== "local") return;
    const sizeChange = changes[STORAGE_KEYS.cardSizePct];
    const needsFullRefresh = Boolean(
      changes[STORAGE_KEYS.packRevision] ||
        changes[STORAGE_KEYS.channelPrefs] ||
        changes[STORAGE_KEYS.activePackKey] ||
        changes[STORAGE_KEYS.twitchAutoMatch],
    );
    if (needsFullRefresh) {
      void refreshAll();
      return;
    }
    if (sizeChange) {
      cardSizePct = clampCardSizePct(sizeChange.newValue);
      syncDrawer();
    }
  });

  // Watch SPA navigation & player container swaps cleanly without wiping YouTube active game selection.
  let lastHref = location.href;
  let lastTwitchChannel = site === "twitch" ? twitchChannelKey(location.pathname) : null;
  const observer = new MutationObserver(() => {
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
    if (sender.id !== chrome.runtime.id) return false;
    if (typeof message !== "object" || message === null) return false;
    const m = message as { type?: unknown; packKey?: unknown };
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
        rememberedPackKey: channel.key ? channelPrefs[channel.key] ?? null : null,
        globalActivePackKey,
        twitchAutoMatch,
      };
      sendResponse({ ok: true, status });
      return false;
    }
    if (m.type === "set-tab-pack") {
      tabOverride = typeof m.packKey === "string" ? m.packKey : null;
      evaluate();
      sendResponse({ ok: true });
      return false;
    }
    return false;
  });
}
