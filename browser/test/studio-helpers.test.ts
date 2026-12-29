// SPDX-License-Identifier: Apache-2.0
// Unit tests for pure Studio helpers (`site/studio/studio-helpers.ts`): native video controls
// guard, adaptive loop floor, rotated quad hit-testing, cursor states, decklist boost parsing,
// URL validation, CSV neutralization, and pack/card slugification.
import { describe, expect, it } from "vitest";

import {
  adaptiveLoopDelayMs,
  csvCell,
  cursorForStageHit,
  deriveCardFromFilename,
  findReplayFrameAtTime,
  formatBytes,
  formatCardListText,
  formatShortTime,
  formatTimestamp,
  formatYoutubeTimestamps,
  groupDecklistEntries,
  groupTimelineEntries,
  hitTestStageBoxes,
  isInVideoControlsBand,
  MIN_LOOP_DELAY_MS,
  parseDecklistBoostLines,
  parseSampleReplay,
  reconcileSelectedBoxIndex,
  safeHttpsUrl,
  safeMediaUrl,
  slugifyPackId,
  stripQtyPrefix,
  VIDEO_CONTROLS_BAND_PX,
} from "../../site/studio/studio-helpers.js";

describe("studio-helpers", () => {
  describe("isInVideoControlsBand", () => {
    const rect = { top: 100, height: 400, bottom: 500 };

    it("returns true only inside the bottom native controls strip in video mode", () => {
      expect(isInVideoControlsBand(500, rect, "video")).toBe(true);
      expect(isInVideoControlsBand(500 - VIDEO_CONTROLS_BAND_PX, rect, "video")).toBe(true);
      expect(isInVideoControlsBand(500 - VIDEO_CONTROLS_BAND_PX - 1, rect, "video")).toBe(false);
      expect(isInVideoControlsBand(150, rect, "video")).toBe(false);
      expect(isInVideoControlsBand(501, rect, "video")).toBe(false);
      expect(isInVideoControlsBand(99, rect, "video")).toBe(false);
    });

    it("returns false for non-video modes, hidden controls, and empty/non-finite rects", () => {
      expect(isInVideoControlsBand(490, rect, "video", false)).toBe(false);
      expect(isInVideoControlsBand(490, rect, "sample")).toBe(false);
      expect(isInVideoControlsBand(490, rect, "image")).toBe(false);
      expect(isInVideoControlsBand(490, rect, "webcam")).toBe(false);
      expect(isInVideoControlsBand(490, rect, "none")).toBe(false);
      expect(isInVideoControlsBand(490, { top: 100, height: 0, bottom: 100 }, "video")).toBe(false);
      expect(isInVideoControlsBand(Number.NaN, rect, "video")).toBe(false);
    });

    it("computes bottom from top + height when bottom is omitted and caps short videos", () => {
      expect(isInVideoControlsBand(490, { top: 100, height: 400 }, "video")).toBe(true);
      expect(isInVideoControlsBand(420, { top: 100, height: 400 }, "video")).toBe(false);
      expect(isInVideoControlsBand(120, { top: 100, height: 30 }, "video")).toBe(true);
    });
  });

  describe("reconcileSelectedBoxIndex", () => {
    it("follows selectedCardId across index shifts and clears when missing", () => {
      const boxes = [{ cardId: "CARD-B" }, { cardId: "CARD-A" }, { cardId: null }];
      expect(reconcileSelectedBoxIndex(boxes, "CARD-A")).toBe(1);
      expect(reconcileSelectedBoxIndex(boxes, "CARD-C")).toBeNull();
      expect(reconcileSelectedBoxIndex(boxes, null)).toBeNull();
    });
  });

  describe("adaptiveLoopDelayMs", () => {
    it("enforces at least a 250ms idle floor even on slow frames", () => {
      expect(adaptiveLoopDelayMs(2000)).toBe(MIN_LOOP_DELAY_MS);
      expect(adaptiveLoopDelayMs(500)).toBe(MIN_LOOP_DELAY_MS);
      expect(adaptiveLoopDelayMs(300)).toBe(MIN_LOOP_DELAY_MS);
      expect(adaptiveLoopDelayMs(100)).toBe(400);
      expect(adaptiveLoopDelayMs(0)).toBe(500);
      expect(adaptiveLoopDelayMs(-40)).toBe(500);
      expect(adaptiveLoopDelayMs(Number.NaN)).toBe(500);
    });
  });

  describe("hitTestStageBoxes and cursorForStageHit", () => {
    const boxes = [
      {
        state: "lock" as const,
        quad: [
          [10, 10],
          [110, 10],
          [110, 160],
          [10, 160],
        ] as const,
      },
      {
        state: "rot" as const,
        quad: [
          [60, 40],
          [160, 40],
          [160, 190],
          [60, 190],
        ] as const,
      },
      {
        state: "hand" as const,
        quad: [
          [0, 0],
          [200, 0],
          [200, 200],
          [0, 200],
        ] as const,
      },
    ];

    it("returns the top-most non-hand quad and ignores hand boxes", () => {
      expect(hitTestStageBoxes(boxes, 25, 25)).toBe(0);
      expect(hitTestStageBoxes(boxes, 80, 80)).toBe(1);
      expect(hitTestStageBoxes(boxes, 190, 190)).toBeNull();
      expect(hitTestStageBoxes(boxes, Number.NaN, 80)).toBeNull();
    });

    it("returns pointer only for active card hits outside the controls band", () => {
      expect(cursorForStageHit(0, false)).toBe("pointer");
      expect(cursorForStageHit(0, true)).toBe("");
      expect(cursorForStageHit(null, false)).toBe("");
      expect(cursorForStageHit(null, true)).toBe("");
    });
  });

  describe("decklist boost parsing", () => {
    it("strips quantity prefixes and ignores blank/comment lines", () => {
      expect(stripQtyPrefix("4 Lightning Bolt")).toBe("Lightning Bolt");
      expect(stripQtyPrefix("2x Sol Ring")).toBe("Sol Ring");
      expect(stripQtyPrefix("3 x OGN-042")).toBe("OGN-042");
      expect(stripQtyPrefix("1000x Card")).toBe("1000x Card");
      expect(stripQtyPrefix("2 x")).toBe("2 x");
      expect(stripQtyPrefix("Plain Name")).toBe("Plain Name");

      expect(
        parseDecklistBoostLines("# maindeck\n\n// sideboard\n4 Lightning Bolt\n2x Sol Ring\n3 x OGN-042\n"),
      ).toEqual(["Lightning Bolt", "Sol Ring", "OGN-042"]);
    });
  });

  describe("URL safety checks", () => {
    it("accepts only traversal-free /media/* paths", () => {
      expect(safeMediaUrl("games/riftbound/still.webp")).toBe("/media/games/riftbound/still.webp");
      expect(safeMediaUrl("/media/games/riftbound/sample-clip.mp4")).toBe("/media/games/riftbound/sample-clip.mp4");
      expect(safeMediaUrl("/media/../secret.txt")).toBeNull();
      expect(safeMediaUrl("https://evil.example/a.webp")).toBeNull();
      expect(safeMediaUrl(null)).toBeNull();
    });

    it("accepts only clean HTTPS URLs without credentials or localhost", () => {
      expect(safeHttpsUrl("https://riftsight.gg/cards")).toBe("https://riftsight.gg/cards");
      expect(safeHttpsUrl("http://riftsight.gg")).toBeNull();
      const withCreds = new URL("https://example.test/card.webp");
      withCreds.username = "alice";
      expect(safeHttpsUrl(withCreds.href)).toBeNull();
      expect(safeHttpsUrl("https://localhost/x")).toBeNull();
      expect(safeHttpsUrl("javascript:alert(1)")).toBeNull();
      expect(safeHttpsUrl("https://riftsight.gg/<script>")).toBeNull();
    });
  });

  describe("formatting, CSV escaping, and slug helpers", () => {
    it("formats bytes, timestamps, CSV cells, slugs, and filenames cleanly", () => {
      expect(formatBytes(512)).toBe("512 B");
      expect(formatBytes(2048)).toBe("2.0 KB");
      expect(formatBytes(2 * 1024 * 1024)).toBe("2.00 MB");
      expect(formatTimestamp(65)).toBe("01:05");
      expect(formatTimestamp(3661)).toBe("1:01:01");
      expect(csvCell("=SUM(A1)")).toBe("'=SUM(A1)");
      expect(csvCell('Blue, "Eyes"')).toBe('"Blue, ""Eyes"""');
      expect(slugifyPackId("My Awesome TCG!")).toBe("my-awesome-tcg");
      expect(slugifyPackId("tabletopcv")).toBe("tabletopcv-pack");
      expect(slugifyPackId("?")).toBe("custom-tcg-pack");
      expect(deriveCardFromFilename("pikachu_001.png", 0)).toEqual({ id: "PIKACHU-001", name: "Pikachu" });
      expect(formatShortTime(9)).toBe("0:09");
      expect(formatShortTime(125)).toBe("2:05");
      expect(formatShortTime(3661)).toBe("1:01:01");
      expect(formatShortTime(Number.NaN)).toBe("0:00");
    });
  });

  describe("timeline grouping, decklist merging, and YouTube timestamps", () => {
    const mkApp = (cardId: string, name: string, tFirstSec: number, sightings: number, bestScore: number) => ({
      cardId,
      name,
      tFirstSec,
      tLastSec: tFirstSec + 2,
      sightings,
      bestScore,
      box: { x: 0.1, y: 0.1, width: 0.2, height: 0.3 },
      boxes: [{ tSec: tFirstSec, score: bestScore, box: { x: 0.1, y: 0.1, width: 0.2, height: 0.3 } }],
      active: false,
    });

    const sampleApps = [
      mkApp("VEN-068", "Jayce, Brilliant Inventor", 0.02, 20, 0.95),
      mkApp("VEN-068A", "Jayce, Brilliant Inventor", 0.02, 10, 0.84),
      mkApp("OGN-089", "Mind Rune", 0.02, 25, 0.92),
      mkApp("OGS-021", "Lux, Lady of Luminosity", 0.5, 24, 0.91),
      mkApp("SFD-189", "Ornn, Fire Below the Mountain", 3.5, 18, 0.62),
      mkApp("OGN-114", "Progress Day", 6.0, 13, 0.82),
      mkApp("OGN-089", "Mind Rune", 8.0, 5, 0.88),
    ];

    it("folds multiple opening cards into one 0:00 row and deduplicates printings", () => {
      const rows = groupTimelineEntries(sampleApps);
      expect(rows).toHaveLength(3);
      expect(rows[0]?.kind).toBe("opening");
      if (rows[0]?.kind === "opening") {
        expect(rows[0].uniqueCount).toBe(3);
        expect(rows[0].tSec).toBe(0);
        expect(rows[0].summaryNames).toContain("3 cards");
      }
      expect(rows[1]?.kind).toBe("card");
      if (rows[1]?.kind === "card") {
        expect(rows[1].appearance.cardId).toBe("SFD-189");
        expect(rows[1].lowConfidence).toBe(true);
      }
      expect(rows[2]?.kind).toBe("card");
      if (rows[2]?.kind === "card") {
        expect(rows[2].appearance.cardId).toBe("OGN-114");
        expect(rows[2].lowConfidence).toBe(false);
      }
    });

    it("merges duplicate printings in Decklist with combined sightings and highest-score ID", () => {
      const deck = groupDecklistEntries(sampleApps);
      expect(deck).toHaveLength(5);
      const jayce = deck.find((d) => d.name === "Jayce, Brilliant Inventor");
      expect(jayce?.cardId).toBe("VEN-068");
      expect(jayce?.sightings).toBe(30);
      expect(jayce?.bestScore).toBe(0.95);
    });

    it("formats clean YouTube timestamps and still-photo card lists", () => {
      const yt = formatYoutubeTimestamps(sampleApps);
      expect(yt).toContain("0:00 On the table at start:");
      expect(yt).toContain("0:03 Ornn, Fire Below the Mountain");
      expect(yt).toContain("0:06 Progress Day");
      expect(yt.split("\n")).toHaveLength(3);

      // When no card appears in the opening window, prepend 0:00 Match start without altering card time.
      const delayedYt = formatYoutubeTimestamps([
        mkApp("SFD-189", "Ornn, Fire Below the Mountain", 5.2, 4, 0.88),
        mkApp("OGN-114", "Progress Day", 12.1, 3, 0.85),
      ]);
      expect(delayedYt).toBe("0:00 Match start\n0:05 Ornn, Fire Below the Mountain\n0:12 Progress Day");

      // Single card inside the opening window stays a single card row at 0:00.
      const singleOpen = groupTimelineEntries([mkApp("VEN-068", "Jayce, Brilliant Inventor", 0.2, 5, 0.91)]);
      expect(singleOpen).toHaveLength(1);
      expect(singleOpen[0]?.kind).toBe("card");
      expect(formatYoutubeTimestamps([mkApp("VEN-068", "Jayce, Brilliant Inventor", 0.2, 5, 0.91)])).toBe(
        "0:00 Jayce, Brilliant Inventor",
      );

      const list = formatCardListText([
        { cardId: "OGN-089", name: "Mind Rune" },
        { cardId: "OGN-089", name: "Mind Rune" },
        { cardId: "VEN-068", name: "Jayce, Brilliant Inventor" },
        { cardId: null, name: null },
      ]);
      expect(list).toBe("2x Mind Rune (OGN-089)\n1x Jayce, Brilliant Inventor (VEN-068)");
    });
  });

  describe("sample replay parser and frame lookup", () => {
    const allowedHosts = new Set(["assets.riftsight.gg", "assets.tcgdex.net"]);

    it("validates a well-formed sample replay and strips untrusted art hosts", () => {
      const parsed = parseSampleReplay(
        {
          schemaVersion: 1,
          game: "riftbound",
          durationSec: 12.08,
          frameWidth: 1280,
          frameHeight: 720,
          artTemplate: {
            mode: "template",
            urlTemplate: "https://evil.example/{cardId}.webp",
            attribution: "Untrusted",
          },
          externalIds: { "VEN-068": { tcgdexPath: "en/sv1" } },
          appearances: [
            {
              cardId: "VEN-068",
              name: "Jayce, Brilliant Inventor",
              tFirstSec: 0,
              tLastSec: 12,
              sightings: 25,
              bestScore: 0.95,
              box: { x: 0.1, y: 0.1, width: 0.2, height: 0.3 },
            },
          ],
          frames: [
            {
              t: 0,
              boxes: [{ q: [[0.1, 0.1], [0.2, 0.1], [0.2, 0.3], [0.1, 0.3]], s: "lock", id: "VEN-068", n: "Jayce", p: 95, a: 3 }],
              hands: [[[0.0, 0.5], [0.2, 0.5], [0.2, 0.9], [0.0, 0.9]]],
            },
            {
              t: 3.5,
              boxes: [{ q: [[0.3, 0.2], [0.4, 0.2], [0.4, 0.4], [0.3, 0.4]], s: "hold", id: "SFD-189", n: "Ornn", p: 65, a: 2 }],
              hands: [],
            },
          ],
        },
        allowedHosts,
      );
      expect(parsed).not.toBeNull();
      expect(parsed?.artTemplate).toBeNull();
      expect(parsed?.frames).toHaveLength(2);
      expect(findReplayFrameAtTime(parsed!.frames, 0)?.t).toBe(0);
      expect(findReplayFrameAtTime(parsed!.frames, 2.0)?.t).toBe(0);
      expect(findReplayFrameAtTime(parsed!.frames, 3.5)?.t).toBe(3.5);
      expect(findReplayFrameAtTime(parsed!.frames, 12.0)?.t).toBe(3.5);
    });

    it("rejects malformed, credentialed, or unsafe payloads", () => {
      expect(parseSampleReplay({ schemaVersion: 2 }, allowedHosts)).toBeNull();
      expect(parseSampleReplay({ schemaVersion: 1, game: "x", durationSec: 10, frames: [] }, allowedHosts)).toBeNull();
      expect(findReplayFrameAtTime([], 5)).toBeNull();

      const credUrl = new URL("https://assets.riftsight.gg/cards/{cardId}.webp");
      credUrl.username = "user";
      const hardened = parseSampleReplay(
        {
          schemaVersion: 1,
          game: "riftbound",
          durationSec: 10,
          artTemplate: { mode: "template", urlTemplate: credUrl.href, attribution: "Bad" },
          externalIds: { "VEN-068": { __proto__: "polluted", constructor: "bad", tcgdexPath: "en/sv1" } },
          thumbs: {
            "VEN-068": "/media/games/riftbound/thumbs/VEN-068.webp",
            "BAD-URL": "https://evil.example/x.webp",
            "TRAV": "/media/../secret.webp",
          },
          appearances: [
            { cardId: "../evil", name: "Bad", tFirstSec: 0, tLastSec: 1, sightings: 1, bestScore: 0.9 },
            { cardId: "VEN-068", name: "Jayce", tFirstSec: 0, tLastSec: 1, sightings: 1, bestScore: 0.9 },
          ],
          frames: [
            {
              t: 0,
              boxes: [
                { q: [[0.1, 0.1], [0.2, 0.1], [0.2, 0.3], [0.1, 0.3]], s: "lock", id: "../evil", n: "Bad", p: 90, a: 0 },
                { q: [[0.1, 0.1], [0.2, 0.1], [0.2, 0.3], [0.1, 0.3]], s: "lock", id: "VEN-068", n: "Jayce", p: 90, a: 0 },
              ],
              hands: [],
            },
          ],
        },
        allowedHosts,
      );
      expect(hardened).not.toBeNull();
      expect(hardened?.artTemplate).toBeNull();
      expect(hardened?.appearances.map((a) => a.cardId)).toEqual(["VEN-068"]);
      expect(hardened?.frames[0]?.boxes.map((b) => b.cardId)).toEqual(["VEN-068"]);
      const ext = hardened?.externalIds.get("VEN-068");
      expect(ext).toBeDefined();
      expect(Object.getPrototypeOf(ext)).toBeNull();
      expect(ext?.tcgdexPath).toBe("en/sv1");
      expect("constructor" in ext!).toBe(false);
      expect(hardened?.thumbs.get("VEN-068")).toBe("/media/games/riftbound/thumbs/VEN-068.webp");
      expect(hardened?.thumbs.has("BAD-URL")).toBe(false);
      expect(hardened?.thumbs.has("TRAV")).toBe(false);
    });
  });
});
