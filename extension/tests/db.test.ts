// SPDX-License-Identifier: Apache-2.0
// Atomic IndexedDB tests:
//   - H6: packId collision across origins (keyed by url:<sha256>, never overwrites another pack)
//   - H8: atomic staging-then-swap + corrupt update rollback + orphan blob sweep + Remove

import type { PackBankEntry, PackManifestV1 } from "@tabletopcv/pack";
import { describe, expect, it } from "vitest";

import { type InstalledPackRecord, openPackDb } from "../src/db.js";
import { remotePackKey } from "../src/pack-verify.js";

/** Minimal in-memory IDBFactory implementing transactional rollback & compound keyPaths. */
function createMemoryIdbFactory(): IDBFactory {
  const databases = new Map<string, Map<string, { keyPath: string | string[]; rows: Map<string, unknown> }>>();

  const keyOf = (keyPath: string | string[], value: unknown): string => {
    const obj = value as Record<string, unknown>;
    if (Array.isArray(keyPath)) return JSON.stringify(keyPath.map((k) => obj[k]));
    return JSON.stringify(obj[keyPath]);
  };
  const keyArg = (k: unknown): string => JSON.stringify(k);

  const makeReq = <T>(run: () => T): IDBRequest<T> => {
    const req: Record<string, unknown> = { result: undefined, error: null, onsuccess: null, onerror: null };
    queueMicrotask(() => {
      try {
        req.result = run();
        (req.onsuccess as (() => void) | null)?.();
      } catch (err) {
        req.error = err;
        (req.onerror as (() => void) | null)?.();
      }
    });
    return req as unknown as IDBRequest<T>;
  };

  return {
    open(name: string): IDBOpenDBRequest {
      let stores = databases.get(name);
      const needsUpgrade = !stores;
      if (!stores) {
        stores = new Map();
        databases.set(name, stores);
      }
      const dbStores = stores;
      const dbObj = {
        objectStoreNames: {
          contains: (n: string) => dbStores.has(n),
        },
        createObjectStore(n: string, opts?: { keyPath?: string | string[] }) {
          dbStores.set(n, { keyPath: opts?.keyPath ?? "id", rows: new Map() });
          return {} as IDBObjectStore;
        },
        transaction(names: string[], _mode?: IDBTransactionMode): IDBTransaction {
          // Snapshot involved stores so tx.abort() rolls back every write cleanly!
          const snapshots = new Map<string, Map<string, unknown>>();
          for (const n of names) {
            const st = dbStores.get(n);
            if (st) snapshots.set(n, new Map(st.rows));
          }
          let aborted = false;
          const tx: Record<string, unknown> = {
            error: null,
            oncomplete: null,
            onabort: null,
            onerror: null,
            abort() {
              if (aborted) return;
              aborted = true;
              for (const [n, snap] of snapshots) {
                const st = dbStores.get(n);
                if (st) st.rows = snap;
              }
              tx.error = new Error("Transaction aborted");
              queueMicrotask(() => (tx.onabort as (() => void) | null)?.());
            },
            objectStore(n: string) {
              const st = dbStores.get(n);
              if (!st) throw new Error(`missing store ${n}`);
              return {
                get: (k: unknown) => makeReq(() => st.rows.get(keyArg(k))),
                getAll: () => makeReq(() => [...st.rows.values()]),
                put: (v: unknown) =>
                  makeReq(() => {
                    if (!aborted) st.rows.set(keyOf(st.keyPath, v), v);
                    return undefined;
                  }),
                delete: (k: unknown) =>
                  makeReq(() => {
                    if (!aborted) st.rows.delete(keyArg(k));
                    return undefined;
                  }),
              };
            },
          };
          // Resolve oncomplete after pending microtasks drain.
          setTimeout(() => {
            if (!aborted) (tx.oncomplete as (() => void) | null)?.();
          }, 0);
          return tx as unknown as IDBTransaction;
        },
        close() {},
      };

      const openReq: Record<string, unknown> = { result: dbObj, error: null, onupgradeneeded: null, onsuccess: null, onerror: null };
      queueMicrotask(() => {
        if (needsUpgrade) (openReq.onupgradeneeded as (() => void) | null)?.();
        (openReq.onsuccess as (() => void) | null)?.();
      });
      return openReq as unknown as IDBOpenDBRequest;
    },
  } as unknown as IDBFactory;
}

const dummyBank: PackBankEntry = {
  modelProfile: "universal-v0.24",
  recognizerId: "universal-dinov2-s-spatial",
  dim: 4,
  url: "https://cdn.example.com/bank.bin",
  sha256: "a".repeat(64),
  bytes: 12,
  acceptTau: 0.56,
  acceptDelta: 0.05,
};

function makeRecord(overrides: Partial<InstalledPackRecord>): InstalledPackRecord {
  const manifest: PackManifestV1 = {
    schemaVersion: 1,
    packId: overrides.packId ?? "game-a",
    displayName: overrides.displayName ?? "Game A",
    shortName: "Game A",
    version: overrides.version ?? "1.0.0",
    cardFormat: "standard",
    languages: ["en"],
    catalog: { url: "https://cdn.example.com/catalog.json", sha256: "b".repeat(64), bytes: 10, cardCount: 2 },
    banks: [dummyBank],
    art: { mode: "namesOnly" },
    streamMatchers: { twitchCategories: ["Game A"], youtubeTitlePatterns: [] },
    homepage: null,
    license: "Apache-2.0",
  };
  return {
    packKey: overrides.packKey ?? "url:1111",
    source: overrides.source ?? "remote",
    canonicalUrl: overrides.canonicalUrl ?? "https://a.example.com/tabletopcv-pack.json",
    packId: overrides.packId ?? "game-a",
    displayName: overrides.displayName ?? "Game A",
    shortName: "Game A",
    version: overrides.version ?? "1.0.0",
    homepage: null,
    license: "Apache-2.0",
    cardCount: 2,
    twitchCategories: ["Game A"],
    consentedOrigins: ["https://a.example.com"],
    consentedMatchers: ["Game A"],
    manifest,
    bank: dummyBank,
    hasSpatial: false,
    activeGen: overrides.activeGen ?? 1,
    totalBytes: 30,
    installedAt: 1000,
    updatedAt: 1000,
    enabled: true,
    ...overrides,
  };
}

function makeStagedFiles(tag: string) {
  return [
    { fileName: "tabletopcv-pack.json" as const, bytes: tag.length, sha256: "1".repeat(64), blob: new Blob([`m:${tag}`]) },
    { fileName: "catalog.json" as const, bytes: tag.length, sha256: "2".repeat(64), blob: new Blob([`c:${tag}`]) },
    { fileName: "bank.bin" as const, bytes: tag.length, sha256: "3".repeat(64), blob: new Blob([`b:${tag}`]) },
  ];
}

describe("PackDatabase (IndexedDB atomic staging-then-swap)", () => {
  it("H6: keys remote packs by sha256(canonicalPackUrl) so identical packId from another origin never overwrites", async () => {
    const db = await openPackDb(createMemoryIdbFactory());
    const key1 = await remotePackKey("https://trusted.example.com/toy/tabletopcv-pack.json");
    const key2 = await remotePackKey("https://evil.example.com/spoof/tabletopcv-pack.json");
    expect(key1).not.toBe(key2);

    await db.stagePackFiles(key1, 1, makeStagedFiles("trusted"));
    await db.commitPack(makeRecord({ packKey: key1, packId: "toy-game", displayName: "Trusted Toy", activeGen: 1 }));

    await db.stagePackFiles(key2, 1, makeStagedFiles("hostile"));
    await db.commitPack(makeRecord({ packKey: key2, packId: "toy-game", displayName: "Hostile Spoof", activeGen: 1 }));

    const list = await db.listPacks();
    expect(list).toHaveLength(2);
    const trustedFiles = await db.getActivePackFiles(key1);
    expect(await trustedFiles?.bankBlob.text()).toBe("b:trusted");
  });

  it("H8: failed/incomplete update leaves activeGen intact and sweepOrphanBlobs reclaims uncommitted gen", async () => {
    const db = await openPackDb(createMemoryIdbFactory());
    const key = await remotePackKey("https://cdn.example.com/pack/tabletopcv-pack.json");

    // Install gen 1.
    await db.stagePackFiles(key, 1, makeStagedFiles("v1"));
    await db.commitPack(makeRecord({ packKey: key, version: "1.0.0", activeGen: 1 }));

    // Begin corrupt update for gen 2 (missing bank.bin).
    await db.stagePackFiles(key, 2, [makeStagedFiles("v2-corrupt")[0]!]);
    await expect(db.commitPack(makeRecord({ packKey: key, version: "2.0.0", activeGen: 2 }))).rejects.toThrow(/missing staged/);

    // Gen 1 remains completely untouched and readable.
    const active = await db.getActivePackFiles(key);
    expect(active?.record.version).toBe("1.0.0");
    expect(active?.record.activeGen).toBe(1);
    expect(await active?.bankBlob.text()).toBe("b:v1");

    // Orphan sweep removes uncommitted gen 2 blob while preserving gen 1.
    const swept = await db.sweepOrphanBlobs();
    expect(swept).toBe(1);
    expect(await (await db.getActivePackFiles(key))?.bankBlob.text()).toBe("b:v1");

    // Clean gen 2 update atomically swaps pointer and prunes gen 1.
    await db.stagePackFiles(key, 2, makeStagedFiles("v2-good"));
    await db.commitPack(makeRecord({ packKey: key, version: "2.0.0", activeGen: 2 }));
    const active2 = await db.getActivePackFiles(key);
    expect(active2?.record.version).toBe("2.0.0");
    expect(await active2?.bankBlob.text()).toBe("b:v2-good");
    expect(await db.sweepOrphanBlobs()).toBe(0);

    // Remove deletes pack and all blobs.
    expect(await db.removePack(key)).toBe(true);
    expect(await db.getActivePackFiles(key)).toBeNull();
    expect(await db.listPacks()).toHaveLength(0);
  });

  it("persists opt-in card art preference and clears approvedArtOrigin when disabled", async () => {
    const db = await openPackDb(createMemoryIdbFactory());
    const key = await remotePackKey("https://cdn.example.com/art-pack/tabletopcv-pack.json");
    await db.stagePackFiles(key, 1, makeStagedFiles("v1"));
    await db.commitPack(
      makeRecord({
        packKey: key,
        artEnabled: true,
        approvedArtOrigin: "https://cards.scryfall.io",
      }),
    );

    const installed = await db.getPack(key);
    expect(installed?.artEnabled).toBe(true);
    expect(installed?.approvedArtOrigin).toBe("https://cards.scryfall.io");

    const disabled = await db.setPackArtEnabled(key, false, "https://cards.scryfall.io");
    expect(disabled?.artEnabled).toBe(false);
    expect(disabled?.approvedArtOrigin).toBeNull();

    const reEnabled = await db.setPackArtEnabled(key, true, "https://cards.scryfall.io");
    expect(reEnabled?.artEnabled).toBe(true);
    expect(reEnabled?.approvedArtOrigin).toBe("https://cards.scryfall.io");
  });
});
