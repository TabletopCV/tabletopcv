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
  formatBytes,
  formatTimestamp,
  hitTestStageBoxes,
  isInVideoControlsBand,
  MIN_LOOP_DELAY_MS,
  parseDecklistBoostLines,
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
    });
  });
});
