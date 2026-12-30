// SPDX-License-Identifier: Apache-2.0
// H7 Stream activation tests:
//   - Twitch exact category match (0 -> idle, 1 -> active, >=2 -> ambiguous/idle)
//   - YouTube NEVER auto-activates from titles in v0.1 (manual per-tab or per-channel only)

import { describe, expect, it } from "vitest";

import { BUILTIN_TOY_PACK_KEY } from "../src/constants.js";
import { readScopedTwitchCategory, readScopedYouTubeChannel } from "../src/page-selectors.js";
import {
  isActiveWatchPage,
  type MatchablePack,
  planManualPackSelection,
  pruneRemovedPackFromPrefs,
  resolveStreamActivation,
  twitchChannelKey,
  twitchNavigationKey,
  youtubeChannelKey,
} from "../src/stream-match.js";

const PACK_A: MatchablePack = {
  packKey: "url:aaa",
  displayName: "Alpha TCG",
  enabled: true,
  twitchCategories: ["Alpha Card Game"],
};

const PACK_B: MatchablePack = {
  packKey: "url:bbb",
  displayName: "Beta Hijack",
  enabled: true,
  twitchCategories: ["Alpha Card Game", "Beta TCG"],
};

describe("stream-match: H7 Twitch exact match & YouTube manual-only policy", () => {
  it("activates on Twitch ONLY for exact normalized category match (rejects substrings)", () => {
    const exact = resolveStreamActivation({
      site: "twitch",
      packs: [PACK_A],
      twitchCategory: "  alpha card game ",
      channelKey: "tw:streamer1",
      tabOverride: null,
      channelPrefs: {},
    });
    expect(exact).toEqual({ kind: "active", packKey: "url:aaa", reason: "twitch-category" });

    // Partial substring must NOT match!
    const partial = resolveStreamActivation({
      site: "twitch",
      packs: [PACK_A],
      twitchCategory: "Alpha Card Game Deluxe",
      channelKey: "tw:streamer1",
      tabOverride: null,
      channelPrefs: {},
    });
    expect(partial).toEqual({ kind: "idle", reason: "no-match" });
  });

  it("stays idle (ambiguous) when >= 2 enabled packs match the same Twitch category", () => {
    const tie = resolveStreamActivation({
      site: "twitch",
      packs: [PACK_A, PACK_B],
      twitchCategory: "Alpha Card Game",
      channelKey: "tw:streamer1",
      tabOverride: null,
      channelPrefs: {},
    });
    expect(tie).toEqual({
      kind: "ambiguous",
      matchingPackKeys: ["url:aaa", "url:bbb"],
      twitchCategory: "Alpha Card Game",
    });

    // Disabling the colliding pack resolves cleanly back to active.
    const resolved = resolveStreamActivation({
      site: "twitch",
      packs: [PACK_A, { ...PACK_B, enabled: false }],
      twitchCategory: "Alpha Card Game",
      channelKey: "tw:streamer1",
      tabOverride: null,
      channelPrefs: {},
    });
    expect(resolved).toEqual({ kind: "active", packKey: "url:aaa", reason: "twitch-category" });
  });

  it("NEVER silently auto-activates on YouTube (requires manual per-tab or per-channel pref)", () => {
    const ytIdle = resolveStreamActivation({
      site: "youtube",
      packs: [PACK_A],
      twitchCategory: "Alpha Card Game",
      channelKey: "yt:@cardcreator",
      tabOverride: null,
      channelPrefs: {},
    });
    expect(ytIdle).toEqual({ kind: "idle", reason: "youtube-manual-only" });

    // Legacy channelPrefs from earlier builds must NEVER hijack YouTube or override global "off".
    const ytLegacyIgnored = resolveStreamActivation({
      site: "youtube",
      packs: [PACK_A],
      twitchCategory: null,
      channelKey: "yt:@cardcreator",
      tabOverride: null,
      channelPrefs: { "yt:@cardcreator": "url:aaa" },
      globalActivePackKey: "off",
    });
    expect(ytLegacyIgnored).toEqual({ kind: "idle", reason: "forced-off" });

    const ytLegacyNoGlobal = resolveStreamActivation({
      site: "youtube",
      packs: [PACK_A],
      twitchCategory: null,
      channelKey: "yt:@cardcreator",
      tabOverride: null,
      channelPrefs: { "yt:@cardcreator": "url:aaa" },
    });
    expect(ytLegacyNoGlobal).toEqual({ kind: "idle", reason: "youtube-manual-only" });

    const ytTabOverride = resolveStreamActivation({
      site: "youtube",
      packs: [PACK_A, PACK_B],
      twitchCategory: null,
      channelKey: "yt:@cardcreator",
      tabOverride: "url:bbb",
      channelPrefs: { "yt:@cardcreator": "url:aaa" },
    });
    expect(ytTabOverride).toEqual({ kind: "active", packKey: "url:bbb", reason: "tab-override" });

    // Stale BUILTIN_TOY_PACK_KEY from earlier versions must never activate on YouTube or Twitch.
    expect(
      resolveStreamActivation({
        site: "youtube",
        packs: [PACK_A],
        twitchCategory: null,
        channelKey: "yt:@cardcreator",
        tabOverride: null,
        channelPrefs: {},
        globalActivePackKey: BUILTIN_TOY_PACK_KEY,
      }),
    ).toEqual({ kind: "idle", reason: "youtube-manual-only" });
    expect(
      resolveStreamActivation({
        site: "youtube",
        packs: [PACK_A],
        twitchCategory: null,
        channelKey: "yt:@cardcreator",
        tabOverride: BUILTIN_TOY_PACK_KEY,
        channelPrefs: { "yt:@cardcreator": BUILTIN_TOY_PACK_KEY },
      }),
    ).toEqual({ kind: "idle", reason: "youtube-manual-only" });

    const ytForcedOff = resolveStreamActivation({
      site: "youtube",
      packs: [PACK_A],
      twitchCategory: null,
      channelKey: "yt:@cardcreator",
      tabOverride: "off",
      channelPrefs: { "yt:@cardcreator": "url:aaa" },
    });
    expect(ytForcedOff).toEqual({ kind: "idle", reason: "forced-off" });
  });

  it("parses canonical channel keys and prunes removed packs from channelPrefs", () => {
    expect(youtubeChannelKey("/@TabletopCV/videos")).toBe("yt:@tabletopcv");
    expect(youtubeChannelKey("/channel/UC1234567890abcdef")).toBe("yt:UC1234567890abcdef");
    expect(twitchChannelKey("/MyChannel")).toBe("tw:mychannel");
    expect(twitchChannelKey("/directory")).toBeNull();
    expect(twitchChannelKey("/videos/123456")).toBeNull();

    const pruned = pruneRemovedPackFromPrefs({ "yt:@a": "url:aaa", "yt:@b": "url:bbb" }, "url:aaa");
    expect(pruned).toEqual({ "yt:@b": "url:bbb" });
  });

  it("keeps sticky globalActivePackKey active across YouTube videos until switched or paused", () => {
    const ytGlobal = resolveStreamActivation({
      site: "youtube",
      packs: [PACK_A],
      twitchCategory: null,
      channelKey: "yt:@anycreator",
      tabOverride: null,
      channelPrefs: {},
      globalActivePackKey: "url:aaa",
    });
    expect(ytGlobal).toEqual({ kind: "active", packKey: "url:aaa", reason: "global-active" });

    // Disabled global pack must not activate.
    const ytDisabled = resolveStreamActivation({
      site: "youtube",
      packs: [{ ...PACK_A, enabled: false }],
      twitchCategory: null,
      channelKey: "yt:@anycreator",
      tabOverride: null,
      channelPrefs: {},
      globalActivePackKey: "url:aaa",
    });
    expect(ytDisabled).toEqual({ kind: "idle", reason: "youtube-manual-only" });

    // Global "off" pauses both YouTube and Twitch (even when Twitch category matches).
    const twPaused = resolveStreamActivation({
      site: "twitch",
      packs: [PACK_A],
      twitchCategory: "Alpha Card Game",
      channelKey: "tw:streamer1",
      tabOverride: null,
      channelPrefs: {},
      globalActivePackKey: "off",
      twitchAutoMatch: true,
    });
    expect(twPaused).toEqual({ kind: "idle", reason: "forced-off" });

    // On Twitch with auto-match on, exact category match wins over a different global pack;
    // unmatched categories fall back to the sticky global active pack.
    const packC: MatchablePack = {
      packKey: "url:ccc",
      displayName: "Gamma TCG",
      enabled: true,
      twitchCategories: ["Gamma TCG"],
    };
    const twAutoWins = resolveStreamActivation({
      site: "twitch",
      packs: [PACK_A, packC],
      twitchCategory: "Gamma TCG",
      channelKey: "tw:streamer2",
      tabOverride: null,
      channelPrefs: {},
      globalActivePackKey: "url:aaa",
      twitchAutoMatch: true,
    });
    expect(twAutoWins).toEqual({ kind: "active", packKey: "url:ccc", reason: "twitch-category" });

    const twFallbackGlobal = resolveStreamActivation({
      site: "twitch",
      packs: [PACK_A, packC],
      twitchCategory: "Just Chatting",
      channelKey: "tw:streamer2",
      tabOverride: null,
      channelPrefs: {},
      globalActivePackKey: "url:aaa",
      twitchAutoMatch: true,
    });
    expect(twFallbackGlobal).toEqual({ kind: "active", packKey: "url:aaa", reason: "global-active" });

    // When twitchAutoMatch is disabled, sticky global pack wins even if another pack matches the Twitch category.
    const twAutoOff = resolveStreamActivation({
      site: "twitch",
      packs: [PACK_A, packC],
      twitchCategory: "Gamma TCG",
      channelKey: "tw:streamer2",
      tabOverride: null,
      channelPrefs: {},
      globalActivePackKey: "url:aaa",
      twitchAutoMatch: false,
    });
    expect(twAutoOff).toEqual({ kind: "active", packKey: "url:aaa", reason: "global-active" });
  });

  it("planManualPackSelection resolves Twitch ambiguous ties, overrides Twitch category, and clears legacy channelPrefs", () => {
    // 1. Twitch ambiguous tie -> sets tabOverride AND globalActivePackKey so tie immediately resolves!
    const tiePlan = planManualPackSelection({
      site: "twitch",
      selectedPackKey: "url:aaa",
      currentState: "ambiguous",
      currentReason: "multiple-packs-match",
      channelKey: "tw:streamer1",
      channelPrefs: {},
    });
    expect(tiePlan).toEqual({
      globalActivePackKey: "url:aaa",
      tabOverride: "url:aaa",
      nextChannelPrefs: null,
    });
    const resolvedTie = resolveStreamActivation({
      site: "twitch",
      packs: [PACK_A, PACK_B],
      twitchCategory: "Alpha Card Game",
      channelKey: "tw:streamer1",
      tabOverride: tiePlan.tabOverride,
      channelPrefs: {},
      globalActivePackKey: tiePlan.globalActivePackKey,
      twitchAutoMatch: true,
    });
    expect(resolvedTie).toEqual({ kind: "active", packKey: "url:aaa", reason: "tab-override" });

    // 2. Manual switch on 1-match Twitch category stream -> sets tabOverride so it does not snap back.
    const overridePlan = planManualPackSelection({
      site: "twitch",
      selectedPackKey: "url:bbb",
      currentState: "active",
      currentReason: "twitch-category",
      channelKey: "tw:streamer1",
      channelPrefs: {},
    });
    expect(overridePlan.tabOverride).toBe("url:bbb");

    // 3. Explicit pick on a channel with legacy channelPrefs clears that channel entry cleanly.
    const legacyPlan = planManualPackSelection({
      site: "youtube",
      selectedPackKey: "url:aaa",
      currentState: "idle",
      currentReason: "forced-off",
      channelKey: "yt:@legacy",
      channelPrefs: { "yt:@legacy": "off", "yt:@other": "url:bbb" },
    });
    expect(legacyPlan).toEqual({
      globalActivePackKey: "url:aaa",
      tabOverride: null,
      nextChannelPrefs: { "yt:@other": "url:bbb" },
    });

    // 4. Pausing ("off") never sets a tabOverride.
    const pausePlan = planManualPackSelection({
      site: "twitch",
      selectedPackKey: "off",
      currentState: "active",
      currentReason: "twitch-category",
      channelKey: "tw:streamer1",
      channelPrefs: {},
    });
    expect(pausePlan.tabOverride).toBeNull();
    expect(pausePlan.globalActivePackKey).toBe("off");
  });

  it("keeps tabOverride on a second consecutive manual switch on Twitch (category match and ambiguous tie)", () => {
    const packC: MatchablePack = {
      packKey: "url:ccc",
      displayName: "Gamma TCG",
      enabled: true,
      twitchCategories: ["Gamma TCG"],
    };

    // 1. Category matches Pack A -> user picks Pack B -> user switches again to Pack C.
    const first = planManualPackSelection({
      site: "twitch",
      selectedPackKey: "url:bbb",
      currentState: "active",
      currentReason: "twitch-category",
      channelKey: "tw:streamer1",
      channelPrefs: {},
    });
    const afterFirst = resolveStreamActivation({
      site: "twitch",
      packs: [PACK_A, packC, { ...PACK_B, twitchCategories: ["Beta TCG"] }],
      twitchCategory: "Alpha Card Game",
      channelKey: "tw:streamer1",
      tabOverride: first.tabOverride,
      channelPrefs: {},
      globalActivePackKey: first.globalActivePackKey,
      twitchAutoMatch: true,
    });
    expect(afterFirst).toEqual({ kind: "active", packKey: "url:bbb", reason: "tab-override" });

    const second = planManualPackSelection({
      site: "twitch",
      selectedPackKey: "url:ccc",
      currentState: afterFirst.kind,
      currentReason: afterFirst.kind === "active" ? afterFirst.reason : null,
      channelKey: "tw:streamer1",
      channelPrefs: {},
    });
    expect(second.tabOverride).toBe("url:ccc");
    const afterSecond = resolveStreamActivation({
      site: "twitch",
      packs: [PACK_A, packC, { ...PACK_B, twitchCategories: ["Beta TCG"] }],
      twitchCategory: "Alpha Card Game",
      channelKey: "tw:streamer1",
      tabOverride: second.tabOverride,
      channelPrefs: {},
      globalActivePackKey: second.globalActivePackKey,
      twitchAutoMatch: true,
    });
    expect(afterSecond).toEqual({ kind: "active", packKey: "url:ccc", reason: "tab-override" });

    // 2. Ambiguous tie (A & B both match) -> user picks A -> user switches to B.
    const tieFirst = planManualPackSelection({
      site: "twitch",
      selectedPackKey: "url:aaa",
      currentState: "ambiguous",
      currentReason: "multiple-packs-match",
      channelKey: "tw:streamer1",
      channelPrefs: {},
    });
    const afterTieFirst = resolveStreamActivation({
      site: "twitch",
      packs: [PACK_A, PACK_B],
      twitchCategory: "Alpha Card Game",
      channelKey: "tw:streamer1",
      tabOverride: tieFirst.tabOverride,
      channelPrefs: {},
      globalActivePackKey: tieFirst.globalActivePackKey,
      twitchAutoMatch: true,
    });
    expect(afterTieFirst).toEqual({ kind: "active", packKey: "url:aaa", reason: "tab-override" });

    const tieSecond = planManualPackSelection({
      site: "twitch",
      selectedPackKey: "url:bbb",
      currentState: afterTieFirst.kind,
      currentReason: afterTieFirst.kind === "active" ? afterTieFirst.reason : null,
      channelKey: "tw:streamer1",
      channelPrefs: {},
    });
    expect(tieSecond.tabOverride).toBe("url:bbb");
    const afterTieSecond = resolveStreamActivation({
      site: "twitch",
      packs: [PACK_A, PACK_B],
      twitchCategory: "Alpha Card Game",
      channelKey: "tw:streamer1",
      tabOverride: tieSecond.tabOverride,
      channelPrefs: {},
      globalActivePackKey: tieSecond.globalActivePackKey,
      twitchAutoMatch: true,
    });
    expect(afterTieSecond).toEqual({ kind: "active", packKey: "url:bbb", reason: "tab-override" });
  });

  it("distinguishes Twitch VODs, clips, and channels via twitchNavigationKey and gates non-watch routes", () => {
    expect(twitchNavigationKey("/videos/111")).toBe("vod:111");
    expect(twitchNavigationKey("/videos/222")).toBe("vod:222");
    expect(twitchNavigationKey("/videos/111")).not.toBe(twitchNavigationKey("/videos/222"));
    expect(twitchNavigationKey("/streamer/clip/abc")).toBe("clip:streamer:abc");
    expect(twitchNavigationKey("/streamer/clip/def")).toBe("clip:streamer:def");
    expect(twitchNavigationKey("/Streamer/")).toBe("tw:streamer");

    expect(isActiveWatchPage({ pathname: "/watch" }, { active: true, site: "youtube", route: "yt-watch" })).toBe(true);
    expect(isActiveWatchPage({ pathname: "/" }, { active: false })).toBe(false);
    expect(isActiveWatchPage({ pathname: "/shorts/abc" }, { active: false })).toBe(false);
    expect(isActiveWatchPage({ pathname: "/videos/123" }, { active: true, site: "twitch", route: "tw-video" })).toBe(true);
    expect(isActiveWatchPage({ pathname: "/streamer" }, { active: true, site: "twitch", route: "tw-channel" })).toBe(true);
    for (const nonWatch of [
      "/",
      "/directory",
      "/directory/category/magic",
      "/settings",
      "/payments",
      "/wallet",
      "/search",
      "/subscriptions",
      "/inventory",
      "/following",
      "/downloads",
      "/turbo",
      "/p/about",
      "/jobs",
      "/bits",
      "/broadcast",
      "/creatorcamp",
      "/drops",
      "/friends",
      "/messages",
      "/moderator/streamer",
      "/popout/streamer/chat",
      "/prime",
      "/privacy",
      "/products",
      "/store",
      "/u/streamer",
    ]) {
      expect(isActiveWatchPage({ pathname: nonWatch }, { active: true, site: "twitch", route: "tw-other" }), nonWatch).toBe(false);
    }
    expect(isActiveWatchPage({ pathname: "/collections/abc123" }, { active: true, site: "twitch", route: "tw-other" })).toBe(true);
    expect(isActiveWatchPage({ pathname: "/team/cardteam" }, { active: true, site: "twitch", route: "tw-other" })).toBe(true);
  });

  it("scopes Twitch category and YouTube channel selectors away from sidebars and feeds", () => {
    const sidebarLink = {
      textContent: "Unrelated Sidebar Game",
      closest: () => ({}),
    };
    const mainLink = {
      textContent: "Riftbound",
      closest: () => null,
    };
    const mockTwitchDoc = {
      querySelectorAll(sel: string) {
        if (sel === 'a[data-a-target="stream-game-link"]') return [sidebarLink, mainLink];
        return [];
      },
    } as unknown as Pick<Document, "querySelectorAll">;
    expect(readScopedTwitchCategory(mockTwitchDoc)).toBe("Riftbound");

    const sidebarOnlyDoc = {
      querySelectorAll() {
        return [sidebarLink];
      },
    } as unknown as Pick<Document, "querySelectorAll">;
    expect(readScopedTwitchCategory(sidebarOnlyDoc)).toBeNull();

    let capturedSel = "";
    const mockYtDoc = {
      querySelector(sel: string) {
        capturedSel = sel;
        return { getAttribute: () => "/@CardCreator", textContent: "Card Creator", href: "/@CardCreator" };
      },
    } as unknown as Pick<Document, "querySelector">;
    expect(readScopedYouTubeChannel(mockYtDoc)).toEqual({ key: "yt:@cardcreator", label: "Card Creator" });
    expect(capturedSel).not.toMatch(/(?:^|,)\s*ytd-channel-name\s+a\[href\]/);
  });
});
