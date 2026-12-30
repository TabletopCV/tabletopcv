// SPDX-License-Identifier: Apache-2.0
// Scoped DOM metadata readers for YouTube and Twitch watch pages.
// Avoids global sidebar, navigation, and recommendation links that belong to unrelated channels.

import { youtubeChannelKey } from "./stream-match.js";

const EXCLUDED_TWITCH_CHROME =
  'nav, aside, [data-a-target="side-nav-bar"], [data-a-target="recommended-channels"], [data-test-selector="side-nav"]';

/** Read current Twitch category strictly from main watch/channel/VOD metadata containers. */
export function readScopedTwitchCategory(doc: Pick<Document, "querySelectorAll">): string | null {
  const selectors = [
    'main a[data-a-target="stream-game-link"]',
    '#live-channel-stream-information a[data-a-target="stream-game-link"]',
    '[data-a-target="video-info-game-boxart-link"]',
    '[data-a-target="watch-mode-info"] a[data-a-target="stream-game-link"]',
    'main [data-target="channel-header-right"] a[href^="/directory/category/"]',
    'main [data-target="channel-header-right"] a[href^="/directory/game/"]',
    '#live-channel-stream-information a[href^="/directory/category/"]',
    '#live-channel-stream-information a[href^="/directory/game/"]',
    '[data-a-target="watch-mode-info"] a[href^="/directory/category/"]',
    '[data-a-target="watch-mode-info"] a[href^="/directory/game/"]',
    'a[data-a-target="stream-game-link"]',
  ];
  for (const sel of selectors) {
    const nodes = doc.querySelectorAll(sel);
    for (let i = 0; i < nodes.length; i += 1) {
      const el = nodes[i] as Element | undefined;
      if (!el) continue;
      if (typeof el.closest === "function" && el.closest(EXCLUDED_TWITCH_CHROME)) continue;
      const text = el.textContent?.trim();
      if (text) return text;
    }
  }
  return null;
}

/** Read canonical YouTube channel handle/ID strictly from watch metadata containers. */
export function readScopedYouTubeChannel(doc: Pick<Document, "querySelector">): {
  key: string | null;
  label: string | null;
} {
  const link = doc.querySelector<HTMLAnchorElement>(
    'ytd-watch-metadata ytd-video-owner-renderer a[href*="/@"], ytd-watch-metadata ytd-video-owner-renderer a[href*="/channel/"], ytd-video-owner-renderer a[href*="/@"], ytd-video-owner-renderer a[href*="/channel/"], ytd-watch-metadata ytd-channel-name a[href]',
  );
  if (!link) return { key: null, label: null };
  const key = youtubeChannelKey(link.getAttribute("href") ?? link.href);
  const label = link.textContent?.trim() || null;
  return { key, label };
}
