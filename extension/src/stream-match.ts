// SPDX-License-Identifier: Apache-2.0
// Stream activation policy for TabletopCV Chrome Mode A v0.1:
//   - Sticky Global Active Pack: once the user picks a game pack, it stays active across videos,
//     YouTube SPA navigation, and new tabs until switched or paused ("off").
//   - Twitch: when Twitch auto-match is enabled and global hover is not paused ("off"), an exact
//     normalized category match activates the matching pack (0 matches -> falls back to sticky
//     global active pack if set; >= 2 matches -> ambiguous/idle so no hostile pack can hijack).
//   - YouTube: NEVER auto-activates from video titles in v0.1 (`youtubeTitlePatterns` is ignored).
//     Activates from a per-tab override, a remembered per-channel pref, or the user's explicit
//     sticky global active pack.

export type WatchSite = "youtube" | "twitch";

export interface MatchablePack {
  readonly packKey: string;
  readonly displayName: string;
  readonly enabled: boolean;
  readonly twitchCategories: readonly string[];
  readonly shortName?: string;
  readonly cardCount?: number;
  readonly artOrigin?: string | null;
  readonly artEnabled?: boolean;
}

/** Remembered per-channel selections keyed by `"yt:<channelId>"` or `"tw:<channelLogin>"`. */
export type ChannelPackPrefs = Record<string, string>;

export interface ActivationInput {
  readonly site: WatchSite;
  readonly packs: readonly MatchablePack[];
  /** Raw Twitch category text (e.g. "Riftbound TCG"), null on YouTube or when absent. */
  readonly twitchCategory: string | null;
  /** Canonical channel key (`"yt:<id>"` or `"tw:<login>"`), or null if unknown. */
  readonly channelKey: string | null;
  /** Explicit per-tab manual selection (`null` = not set, `"off"` = forced off, else `packKey`). */
  readonly tabOverride: string | null;
  /** Deprecated legacy per-channel map (ignored since sticky global active pack replaced per-channel prefs). */
  readonly channelPrefs?: Readonly<ChannelPackPrefs>;
  /** Sticky global active pack (`null`/`undefined` = unset, `"off"` = paused everywhere, else `packKey`). */
  readonly globalActivePackKey?: string | null;
  /** Whether Twitch exact category matching is active (defaults to true). */
  readonly twitchAutoMatch?: boolean;
}

export type ActivationDecision =
  | {
      readonly kind: "active";
      readonly packKey: string;
      readonly reason: "tab-override" | "channel-pref" | "twitch-category" | "global-active";
    }
  | { readonly kind: "ambiguous"; readonly matchingPackKeys: readonly string[]; readonly twitchCategory: string }
  | { readonly kind: "idle"; readonly reason: "forced-off" | "youtube-manual-only" | "no-twitch-category" | "no-match" };

export function normalizeCategory(value: string): string {
  return value.normalize("NFKC").trim().toLowerCase();
}

/** Canonical YouTube channel identifier derived from channel href or handle, or null. */
export function youtubeChannelKey(rawHrefOrHandle: string | null | undefined): string | null {
  if (!rawHrefOrHandle) return null;
  const trimmed = rawHrefOrHandle.trim();
  if (!trimmed) return null;
  const handleMatch = /(?:^|\/)(@[A-Za-z0-9._-]{2,60})(?:\/|$|[?#])/.exec(trimmed);
  if (handleMatch?.[1]) return `yt:${handleMatch[1].toLowerCase()}`;
  const channelIdMatch = /\/channel\/(UC[A-Za-z0-9_-]{10,40})(?:\/|$|[?#])/.exec(trimmed);
  if (channelIdMatch?.[1]) return `yt:${channelIdMatch[1]}`;
  const customMatch = /\/(?:c|user)\/([A-Za-z0-9._-]{2,60})(?:\/|$|[?#])/.exec(trimmed);
  if (customMatch?.[1]) return `yt:c:${customMatch[1].toLowerCase()}`;
  return null;
}

/** Canonical Twitch channel key from a twitch.tv pathname, or null on non-channel pages. */
export function twitchChannelKey(pathname: string): string | null {
  const m = /^\/([A-Za-z0-9_]{1,25})(?:\/(?:clip\/[A-Za-z0-9_-]+)?)?\/?$/.exec(pathname);
  if (!m?.[1]) return null;
  const login = m[1].toLowerCase();
  const reserved = new Set([
    "bits", "broadcast", "collections", "creatorcamp", "directory", "downloads", "drops",
    "following", "friends", "inventory", "jobs", "messages", "moderator", "p", "payments",
    "popout", "prime", "privacy", "products", "search", "settings", "store", "subscriptions",
    "team", "turbo", "u", "videos", "wallet",
  ]);
  if (reserved.has(login)) return null;
  return `tw:${login}`;
}

/** Canonical Twitch navigation key distinguishing channels, VODs (`/videos/<id>`), and clips. */
export function twitchNavigationKey(pathname: string): string {
  const normalized = pathname.replace(/\/+$/, "") || "/";
  const vod = /^\/videos\/(\d+)$/i.exec(normalized);
  if (vod?.[1]) return `vod:${vod[1]}`;
  const clip = /^\/([A-Za-z0-9_]{1,25})\/clip\/([A-Za-z0-9_-]+)$/.exec(normalized);
  if (clip?.[1] && clip?.[2]) return `clip:${clip[1].toLowerCase()}:${clip[2]}`;
  const ch = twitchChannelKey(normalized);
  if (ch) return ch;
  return `path:${normalized.toLowerCase()}`;
}

const NON_WATCH_TWITCH_SEGMENTS = new Set([
  "bits",
  "broadcast",
  "creatorcamp",
  "directory",
  "downloads",
  "drops",
  "following",
  "friends",
  "inventory",
  "jobs",
  "messages",
  "moderator",
  "p",
  "payments",
  "popout",
  "prime",
  "privacy",
  "products",
  "search",
  "settings",
  "store",
  "subscriptions",
  "turbo",
  "u",
  "wallet",
]);

/** Gate drawer mounting and active status to real watch pages (excluding YouTube miniplayers,
 *  the Twitch homepage carousel, and non-watch Twitch routes while keeping shared site-policy
 *  contracts intact). */
export function isActiveWatchPage(
  url: Pick<URL, "pathname">,
  policy: { readonly active: boolean; readonly site?: string; readonly route?: string },
): boolean {
  if (!policy.active) return false;
  if (policy.site === "twitch" && policy.route === "tw-other") {
    const first = url.pathname.split("/").filter(Boolean)[0]?.toLowerCase() ?? "";
    if (first === "" || NON_WATCH_TWITCH_SEGMENTS.has(first)) return false;
  }
  return true;
}

function isSelectablePack(packKey: string, packs: readonly MatchablePack[]): boolean {
  return packs.some((p) => p.packKey === packKey && p.enabled);
}

/** Decide which pack (if any) activates on the current YouTube or Twitch tab. */
export function resolveStreamActivation(input: ActivationInput): ActivationDecision {
  // 1. Explicit per-tab manual override always wins.
  if (input.tabOverride === "off") {
    return { kind: "idle", reason: "forced-off" };
  }
  if (input.tabOverride && isSelectablePack(input.tabOverride, input.packs)) {
    return { kind: "active", packKey: input.tabOverride, reason: "tab-override" };
  }

  // 2. Global pause ("off") pauses hovering across YouTube and Twitch until resumed.
  const globalKey = input.globalActivePackKey ?? null;
  if (globalKey === "off") {
    return { kind: "idle", reason: "forced-off" };
  }
  const hasValidGlobal = globalKey !== null && isSelectablePack(globalKey, input.packs);

  // 3. YouTube NEVER silently auto-activates from titles in v0.1; uses explicit sticky global pack if set.
  if (input.site === "youtube") {
    if (hasValidGlobal) {
      return { kind: "active", packKey: globalKey, reason: "global-active" };
    }
    return { kind: "idle", reason: "youtube-manual-only" };
  }

  // 4. Twitch exact category match across enabled packs when auto-match is enabled.
  const twitchAuto = input.twitchAutoMatch !== false;
  if (twitchAuto) {
    const rawCat = input.twitchCategory?.trim() ?? "";
    if (rawCat) {
      const target = normalizeCategory(rawCat);
      const matched: string[] = [];
      for (const pack of input.packs) {
        if (!pack.enabled) continue;
        const hit = pack.twitchCategories.some((cat) => normalizeCategory(cat) === target);
        if (hit) matched.push(pack.packKey);
      }
      if (matched.length === 1) {
        return { kind: "active", packKey: matched[0]!, reason: "twitch-category" };
      }
      if (matched.length >= 2) {
        return { kind: "ambiguous", matchingPackKeys: matched, twitchCategory: rawCat };
      }
      // 0 exact matches: fall back cleanly to the user's sticky global active pack if set.
      if (hasValidGlobal) {
        return { kind: "active", packKey: globalKey, reason: "global-active" };
      }
      return { kind: "idle", reason: "no-match" };
    }
    if (hasValidGlobal) {
      return { kind: "active", packKey: globalKey, reason: "global-active" };
    }
    return { kind: "idle", reason: "no-twitch-category" };
  }

  if (hasValidGlobal) {
    return { kind: "active", packKey: globalKey, reason: "global-active" };
  }
  return { kind: "idle", reason: "no-match" };
}

/** Prune any remembered channel preferences referencing a removed pack. */
export function pruneRemovedPackFromPrefs(prefs: Readonly<ChannelPackPrefs>, removedPackKey: string): ChannelPackPrefs {
  const next: ChannelPackPrefs = {};
  for (const [channelKey, packKey] of Object.entries(prefs)) {
    if (packKey !== removedPackKey) next[channelKey] = packKey;
  }
  return next;
}

export interface ManualPackSelectionPlan {
  readonly globalActivePackKey: string;
  readonly tabOverride: string | null;
  readonly nextChannelPrefs: ChannelPackPrefs | null;
}

/**
 * Plan the state updates for an explicit user pack pick (from popup or in-player drawer).
 * - Always updates sticky `globalActivePackKey`.
 * - On Twitch, sets `tabOverride` when resolving an `ambiguous` tie or overriding a `twitch-category`
 *   auto-match so the user's explicit choice takes effect immediately instead of snapping back.
 * - Clears any legacy remembered per-channel pref on the current channel so it cannot silently
 *   override the user's explicit selection.
 */
export function planManualPackSelection(opts: {
  readonly site: WatchSite | null;
  readonly selectedPackKey: string;
  readonly currentState: "active" | "ambiguous" | "idle" | null;
  readonly currentReason: string | null;
  readonly channelKey: string | null;
  readonly channelPrefs: Readonly<ChannelPackPrefs>;
}): ManualPackSelectionPlan {
  const isPause = opts.selectedPackKey === "off";
  const needsTwitchTabOverride =
    !isPause &&
    opts.site === "twitch" &&
    (opts.currentState === "ambiguous" ||
      opts.currentReason === "twitch-category" ||
      opts.currentReason === "tab-override");

  let nextChannelPrefs: ChannelPackPrefs | null = null;
  if (opts.channelKey && Object.prototype.hasOwnProperty.call(opts.channelPrefs, opts.channelKey)) {
    const copy: ChannelPackPrefs = { ...opts.channelPrefs };
    delete copy[opts.channelKey];
    nextChannelPrefs = copy;
  }

  return {
    globalActivePackKey: opts.selectedPackKey,
    tabOverride: needsTwitchTabOverride ? opts.selectedPackKey : null,
    nextChannelPrefs,
  };
}
