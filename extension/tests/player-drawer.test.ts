// SPDX-License-Identifier: Apache-2.0
// Unit tests for UX redesign contracts:
//   - Ephemeral recent-card deduplication & capping
//   - Hover card size clamping & snapping
//   - Consent activation gating & strict URL-only featured pack matching
//   - Background serialized packRevision monotonicity & authoritative art-origin derivation
//   - Modal dialog accessibility & Palette #1 hygiene

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import type { PackManifestV1 } from "@tabletopcv/pack";
import { describe, expect, it } from "vitest";

import { applyPackArtToggle, bumpPackRevision, createMutationQueue, type StorageLike } from "../src/background.js";
import { CARD_SIZE_DEFAULT, CARD_SIZE_MAX, CARD_SIZE_MIN, clampCardSizePct, FEATURED_REFERENCE_PACKS, STORAGE_KEYS } from "../src/constants.js";
import { matchFeaturedInstalledPack, shouldActivateAfterInstall } from "../src/pack-verify.js";
import { recordRecentCard } from "../src/player-drawer.js";

const extRoot = fileURLToPath(new URL("..", import.meta.url));

function makeManifestWithArt(urlTemplate: string | null): PackManifestV1 {
  return {
    schemaVersion: 1,
    packId: "demo",
    displayName: "Demo Pack",
    shortName: "Demo",
    version: "1.0.0",
    cardFormat: "standard",
    languages: ["en"],
    catalog: { url: "https://example.com/catalog.json", sha256: "a".repeat(64), bytes: 100, cardCount: 1 },
    banks: [
      {
        modelProfile: "universal-v0.24",
        recognizerId: "univ-occ-v4b-soup50-dinov2-s",
        dim: 256,
        url: "https://example.com/bank.bin",
        sha256: "b".repeat(64),
        bytes: 100,
        acceptTau: 0.56,
        acceptDelta: 0.05,
        rotationRetry: true,
      },
    ],
    art: urlTemplate
      ? { mode: "template", urlTemplate, attribution: "Art via Example" }
      : { mode: "namesOnly" },
    streamMatchers: { twitchCategories: [], youtubeTitlePatterns: [] },
    homepage: null,
    license: "Apache-2.0",
  };
}

describe("player-drawer & UX helpers", () => {
  it("deduplicates and caps ephemeral recent hovered cards newest-first", () => {
    let list = recordRecentCard([], { cardId: "A", name: "Alpha" }, 3);
    list = recordRecentCard(list, { cardId: "B", name: "Beta" }, 3);
    list = recordRecentCard(list, { cardId: "A", name: "Alpha" }, 3);
    expect(list.map((x) => x.cardId)).toEqual(["A", "B"]);

    list = recordRecentCard(list, { cardId: "C", name: "Gamma" }, 3);
    list = recordRecentCard(list, { cardId: "D", name: "Delta" }, 3);
    expect(list.map((x) => x.cardId)).toEqual(["D", "C", "A"]);
  });

  it("clamps and snaps hover card size percentage safely", () => {
    expect(clampCardSizePct(undefined)).toBe(CARD_SIZE_DEFAULT);
    expect(clampCardSizePct("bad")).toBe(CARD_SIZE_DEFAULT);
    expect(clampCardSizePct(Number.NaN)).toBe(CARD_SIZE_DEFAULT);
    expect(clampCardSizePct(20)).toBe(CARD_SIZE_MIN);
    expect(clampCardSizePct(300)).toBe(CARD_SIZE_MAX);
    expect(clampCardSizePct(114)).toBe(110);
    expect(clampCardSizePct(116)).toBe(120);
  });

  it("honors explicit consent activation checkbox and never marks a disabled pack active", () => {
    expect(shouldActivateAfterInstall({ activateAfter: true, enabled: true })).toBe(true);
    expect(shouldActivateAfterInstall({ activateAfter: false, enabled: true })).toBe(false);
    expect(shouldActivateAfterInstall({ activateAfter: true, enabled: false })).toBe(false);
    expect(shouldActivateAfterInstall({ activateAfter: false, enabled: false })).toBe(false);
  });

  it("matches Featured Reference Packs strictly by canonical manifestUrl (never self-asserted packId)", () => {
    const refUrl = FEATURED_REFERENCE_PACKS[0]!.manifestUrl;
    const spoofedLocal = { packKey: "local:123", packId: "riftbound", canonicalUrl: null };
    const spoofedThirdParty = { packKey: "url:evil", packId: "riftbound", canonicalUrl: "https://evil.example/riftbound-pack.json" };
    const official = { packKey: "url:ok", packId: "riftbound", canonicalUrl: refUrl };

    expect(matchFeaturedInstalledPack([spoofedLocal, spoofedThirdParty], refUrl)).toBeNull();
    expect(matchFeaturedInstalledPack([spoofedLocal, official], refUrl)).toBe(official);
  });

  it("serializes concurrent packRevision bumps and derives art origin strictly from stored manifest", async () => {
    const mem: Record<string, unknown> = { [STORAGE_KEYS.packRevision]: 5, [STORAGE_KEYS.activePackKey]: "url:p1" };
    const writtenRevs: number[] = [];
    const storage: StorageLike = {
      async get(keys) {
        await new Promise((r) => setTimeout(r, 5));
        const out: Record<string, unknown> = {};
        for (const k of keys) out[k] = mem[k];
        return out;
      },
      async set(items) {
        Object.assign(mem, items);
        const revVal = items[STORAGE_KEYS.packRevision];
        if (typeof revVal === "number") {
          writtenRevs.push(revVal);
        }
      },
    };

    const enqueue = createMutationQueue();
    const [r1, r2, r3] = await Promise.all([
      enqueue(() => bumpPackRevision(storage)),
      enqueue(() => bumpPackRevision(storage)),
      enqueue(() => bumpPackRevision(storage, "url:p1")),
    ]);
    expect([r1, r2, r3]).toEqual([6, 7, 8]);
    expect(writtenRevs).toEqual([6, 7, 8]);
    expect(mem[STORAGE_KEYS.activePackKey]).toBeNull();

    // Authoritative art-origin derivation from manifest in extension-origin DB:
    const saved: Array<{ key: string; enabled: boolean; origin: string | null }> = [];
    const fakeDb = {
      async getPack(packKey: string) {
        if (packKey === "url:art") return { manifest: makeManifestWithArt("https://cdn.example.com/cards/{cardId}.png") };
        if (packKey === "url:names") return { manifest: makeManifestWithArt(null) };
        return null;
      },
      async setPackArtEnabled(key: string, enabled: boolean, origin: string | null) {
        saved.push({ key, enabled, origin });
      },
    };

    const onRes = await applyPackArtToggle(fakeDb, storage, "url:art", true);
    expect(onRes).toEqual({ ok: true, artEnabled: true, approvedArtOrigin: "https://cdn.example.com" });

    const namesRes = await applyPackArtToggle(fakeDb, storage, "url:names", true);
    expect(namesRes).toEqual({ ok: true, artEnabled: false, approvedArtOrigin: null });

    const missingRes = await applyPackArtToggle(fakeDb, storage, "url:missing", true);
    expect(missingRes).toEqual({ ok: false, artEnabled: false, approvedArtOrigin: null });

    expect(saved).toEqual([
      { key: "url:art", enabled: true, origin: "https://cdn.example.com" },
      { key: "url:names", enabled: false, origin: null },
    ]);
  });

  it("lists all 6 featured reference packs with valid HTTPS manifest URLs", () => {
    expect(FEATURED_REFERENCE_PACKS).toHaveLength(6);
    for (const ref of FEATURED_REFERENCE_PACKS) {
      expect(ref.manifestUrl.startsWith("https://")).toBe(true);
      expect(ref.manifestUrl.endsWith("-pack.json")).toBe(true);
    }
  });

  it("uses native modal dialog without redundant role/aria-modal, single h1, zero green hexes in drawer CSS, and keeps active pack sticky on YouTube SPA nav", () => {
    const managerHtml = readFileSync(join(extRoot, "static", "manager.html"), "utf-8");
    expect(managerHtml).toContain('<dialog id="consent-dialog"');
    expect(managerHtml).toContain('closedby="any"');
    expect(managerHtml).not.toContain('role="dialog"');
    expect(managerHtml).not.toContain("aria-modal");
    expect((managerHtml.match(/<h1[\s>]/g) ?? []).length).toBe(1);

    const contentTs = readFileSync(join(extRoot, "src", "content.ts"), "utf-8");
    expect(contentTs).toContain("createPlayerDrawer(");
    expect(contentTs).toContain("planManualPackSelection(");

    const drawerTs = readFileSync(join(extRoot, "src", "player-drawer.ts"), "utf-8");
    const greenCheck = /#[0-9a-f]{6}\b/gi;
    for (const m of drawerTs.matchAll(greenCheck)) {
      const hex = m[0].slice(1);
      const r = parseInt(hex.slice(0, 2), 16);
      const g = parseInt(hex.slice(2, 4), 16);
      const b = parseInt(hex.slice(4, 6), 16);
      expect(g > r + 20 && g > b + 20, `player-drawer.ts uses green hex #${hex}`).toBe(false);
    }
    expect(drawerTs).not.toContain("\u2014");
  });
});
