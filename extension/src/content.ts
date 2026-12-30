// SPDX-License-Identifier: Apache-2.0
// Content script for https://www.youtube.com/* and https://www.twitch.tv/*.
//
// Activation policy (Mode A v0.1):
//   - Twitch: exact normalized category match across enabled packs (tie >= 2 stays idle).
//   - YouTube: manual per-tab or remembered per-channel picker ONLY (NEVER title auto-match).
// Uses Push Host v2 (`startPushHostContent`) + nonce-bound private `MessagePort` + GPU-loss
// recovery (`?exclude=webgpu` routing to bundled Nano CPU WASM fallback).

import { type HostContent, startPushHostContent } from "@cardvision/host-content";
import type { ExecutionProvider } from "@tabletopcv/providers";

import { makeProductConfig } from "./config.js";
import { BUILTIN_TOY_PACK_KEY, STORAGE_KEYS } from "./constants.js";
import type { TabWatchStatus } from "./messages.js";
import { excludeQuery, planRecovery, RECOVERY_FAILURE_LIMIT } from "./recovery.js";
import {
  type ActivationDecision,
  type ChannelPackPrefs,
  type MatchablePack,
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

async function readChannelPrefs(): Promise<ChannelPackPrefs> {
  const stored = await chrome.storage.local.get([STORAGE_KEYS.channelPrefs]);
  const raw = stored[STORAGE_KEYS.channelPrefs];
  return typeof raw === "object" && raw !== null && !Array.isArray(raw) ? (raw as ChannelPackPrefs) : {};
}

const site = detectSite();
if (site !== null) {
  let packs: MatchablePack[] = [];
  let channelPrefs: ChannelPackPrefs = {};
  let tabOverride: string | null = null;
  let lastDecision: ActivationDecision = { kind: "idle", reason: site === "youtube" ? "youtube-manual-only" : "no-match" };
  let activePackKey: string | null = null;
  let activeHost: HostContent | null = null;
  let excludedProviders: ExecutionProvider[] = [];
  let consecutiveFailures = 0;

  const packNameFor = (key: string | null): string | null => {
    if (!key) return null;
    if (key === BUILTIN_TOY_PACK_KEY) return "Toy Card Game (Built-in Demo)";
    return packs.find((p) => p.packKey === key)?.displayName ?? null;
  };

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
      view: createCardViewAdapter(),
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
    const [nextPacks, nextPrefs] = await Promise.all([fetchMatchablePacks(), readChannelPrefs()]);
    packs = nextPacks;
    channelPrefs = nextPrefs;
    evaluate();
  };

  void refreshAll();

  chrome.storage.onChanged.addListener((changes, areaName) => {
    if (areaName !== "local") return;
    if (changes[STORAGE_KEYS.packRevision] || changes[STORAGE_KEYS.channelPrefs]) {
      void refreshAll();
    }
  });

  // Watch SPA navigation & Twitch category updates cleanly without polling.
  let lastHref = location.href;
  const observer = new MutationObserver(() => {
    if (location.href !== lastHref) {
      lastHref = location.href;
      // Clear per-tab override only on cross-channel/video navigation on YouTube/Twitch.
      tabOverride = null;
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
