// SPDX-License-Identifier: Apache-2.0
// Unit tests for origin-locked opt-in card art resolution inside the isolated tooltip iframe.

import type { PackManifestV1 } from "@tabletopcv/pack";
import { describe, expect, it } from "vitest";

import { createLatestAsyncGuard, parseCatalogExternalIds, resolveApprovedCardArt } from "../src/art-resolver.js";

function makeManifest(art: PackManifestV1["art"]): PackManifestV1 {
  return {
    schemaVersion: 1,
    packId: "demo-game",
    displayName: "Demo Game",
    shortName: "Demo",
    version: "1.0.0",
    cardFormat: "standard",
    languages: ["en"],
    catalog: {
      url: "https://cdn.example.com/catalog.json",
      sha256: "a".repeat(64),
      bytes: 128,
      cardCount: 2,
    },
    banks: [
      {
        modelProfile: "universal-v0.24",
        recognizerId: "universal-dinov2-s-spatial",
        dim: 256,
        url: "https://cdn.example.com/bank.bin",
        sha256: "b".repeat(64),
        bytes: 1024,
        acceptTau: 0.56,
        acceptDelta: 0.05,
        rotationRetry: true,
      },
    ],
    art,
    streamMatchers: { twitchCategories: [], youtubeTitlePatterns: [] },
    homepage: null,
    license: "Apache-2.0",
  };
}

describe("parseCatalogExternalIds", () => {
  it("extracts clean string externalIds and strips prototype pollution keys", () => {
    const raw = JSON.parse(
      '{"cards":[{"id":"C1","name":"One","externalIds":{"scryfallId":"abcd1234","__proto__":"evil","constructor":"bad","prototype":"bad2","badNum":42}},{"id":"C2","name":"Two"}]}',
    ) as unknown;
    const map = parseCatalogExternalIds(raw);
    expect(map.size).toBe(1);
    expect(map.get("C1")?.scryfallId).toBe("abcd1234");
    expect(Object.prototype.hasOwnProperty.call(map.get("C1"), "__proto__")).toBe(false);
    expect(Object.prototype.hasOwnProperty.call(map.get("C1"), "constructor")).toBe(false);
    expect(Object.prototype.hasOwnProperty.call(map.get("C1"), "prototype")).toBe(false);
    expect(map.get("C2")).toBeUndefined();
  });

  it("handles malformed or non-object catalog inputs safely", () => {
    expect(parseCatalogExternalIds(null).size).toBe(0);
    expect(parseCatalogExternalIds([]).size).toBe(0);
    expect(parseCatalogExternalIds({ cards: "bad" }).size).toBe(0);
  });
});

describe("resolveApprovedCardArt", () => {
  const scryfallManifest = makeManifest({
    mode: "template",
    urlTemplate: "https://cards.scryfall.io/normal/front/{ext.scryfallId:0:1}/{ext.scryfallId:1:2}/{ext.scryfallId}.jpg",
    attribution: "Card art via Scryfall",
    attributionUrl: "https://scryfall.com",
  });

  const riftboundManifest = makeManifest({
    mode: "template",
    urlTemplate: "https://assets.riftsight.gg/cards/{cardId}.webp",
    attribution: "Card art via RiftSight",
    attributionUrl: "https://riftsight.gg",
  });

  const extMap = parseCatalogExternalIds({
    cards: [{ id: "MTG-001", name: "Lightning Bolt", externalIds: { scryfallId: "a1b2c3d4-0000" } }],
  });

  it("resolves HTTPS art URLs when artEnabled is true and origin matches approvedArtOrigin", () => {
    expect(
      resolveApprovedCardArt({
        manifest: scryfallManifest,
        artEnabled: true,
        approvedArtOrigin: "https://cards.scryfall.io",
        cardId: "MTG-001",
        externalIdsByCardId: extMap,
      }),
    ).toEqual({
      url: "https://cards.scryfall.io/normal/front/a/1/a1b2c3d4-0000.jpg",
      attribution: "Card art via Scryfall",
    });

    expect(
      resolveApprovedCardArt({
        manifest: riftboundManifest,
        artEnabled: true,
        approvedArtOrigin: "https://assets.riftsight.gg",
        cardId: "VEN-068A",
        externalIdsByCardId: new Map(),
      }),
    ).toEqual({
      url: "https://assets.riftsight.gg/cards/VEN-068A.webp",
      attribution: "Card art via RiftSight",
    });
  });

  it("returns null when artEnabled is false, approvedArtOrigin is null, or origin mismatches", () => {
    expect(
      resolveApprovedCardArt({
        manifest: riftboundManifest,
        artEnabled: false,
        approvedArtOrigin: "https://assets.riftsight.gg",
        cardId: "VEN-068A",
        externalIdsByCardId: new Map(),
      }),
    ).toBeNull();

    expect(
      resolveApprovedCardArt({
        manifest: riftboundManifest,
        artEnabled: true,
        approvedArtOrigin: null,
        cardId: "VEN-068A",
        externalIdsByCardId: new Map(),
      }),
    ).toBeNull();

    expect(
      resolveApprovedCardArt({
        manifest: riftboundManifest,
        artEnabled: true,
        approvedArtOrigin: "https://cards.scryfall.io",
        cardId: "VEN-068A",
        externalIdsByCardId: new Map(),
      }),
    ).toBeNull();
  });

  it("returns null for namesOnly manifests, missing externalIds, or unsafe cardId traversal", () => {
    expect(
      resolveApprovedCardArt({
        manifest: makeManifest({ mode: "namesOnly" }),
        artEnabled: true,
        approvedArtOrigin: "https://assets.riftsight.gg",
        cardId: "VEN-068A",
        externalIdsByCardId: new Map(),
      }),
    ).toBeNull();

    expect(
      resolveApprovedCardArt({
        manifest: scryfallManifest,
        artEnabled: true,
        approvedArtOrigin: "https://cards.scryfall.io",
        cardId: "UNKNOWN-ID",
        externalIdsByCardId: extMap,
      }),
    ).toBeNull();

    expect(
      resolveApprovedCardArt({
        manifest: riftboundManifest,
        artEnabled: true,
        approvedArtOrigin: "https://assets.riftsight.gg",
        cardId: "../secret",
        externalIdsByCardId: new Map(),
      }),
    ).toBeNull();
  });
});

describe("createLatestAsyncGuard (overlapping ON->OFF art context reload race)", () => {
  it("prevents a slow earlier ON reload from overwriting a faster later OFF reload", async () => {
    const guard = createLatestAsyncGuard();
    let applied: string[] = [];

    let resolveSlowOn!: () => void;
    const slowOn = (async () => {
      const gen = guard.next();
      await new Promise<void>((r) => {
        resolveSlowOn = r;
      });
      if (!guard.isCurrent(gen)) return;
      applied.push("ON");
    })();

    const fastOff = (async () => {
      const gen = guard.next();
      await Promise.resolve();
      if (!guard.isCurrent(gen)) return;
      applied.push("OFF");
    })();

    await fastOff;
    resolveSlowOn();
    await slowOn;
    expect(applied).toEqual(["OFF"]);
  });
});
