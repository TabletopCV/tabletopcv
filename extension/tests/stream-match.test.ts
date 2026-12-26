// SPDX-License-Identifier: Apache-2.0
// H7 Stream activation tests:
//   - Twitch exact category match (0 -> idle, 1 -> active, >=2 -> ambiguous/idle)
//   - YouTube NEVER auto-activates from titles in v0.1 (manual per-tab or per-channel only)

import { describe, expect, it } from "vitest";

import { BUILTIN_TOY_PACK_KEY } from "../src/constants.js";
import {
  type MatchablePack,
  pruneRemovedPackFromPrefs,
  resolveStreamActivation,
  twitchChannelKey,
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

    const ytRemembered = resolveStreamActivation({
      site: "youtube",
      packs: [PACK_A],
      twitchCategory: null,
      channelKey: "yt:@cardcreator",
      tabOverride: null,
      channelPrefs: { "yt:@cardcreator": "url:aaa" },
    });
    expect(ytRemembered).toEqual({ kind: "active", packKey: "url:aaa", reason: "channel-pref" });

    const ytTabOverride = resolveStreamActivation({
      site: "youtube",
      packs: [PACK_A],
      twitchCategory: null,
      channelKey: "yt:@cardcreator",
      tabOverride: BUILTIN_TOY_PACK_KEY,
      channelPrefs: { "yt:@cardcreator": "url:aaa" },
    });
    expect(ytTabOverride).toEqual({ kind: "active", packKey: BUILTIN_TOY_PACK_KEY, reason: "tab-override" });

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
});
