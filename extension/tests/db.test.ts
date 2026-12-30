// SPDX-License-Identifier: Apache-2.0
// Atomic IndexedDB tests:
//   - H6: packId collision across origins (keyed by url:<sha256>, never overwrites another pack)
//   - H8: atomic staging-then-swap + corrupt update rollback + orphan blob sweep + Remove

import type { PackBankEntry, PackManifestV1 } from "@tabletopcv/pack";
import { describe, expect, it } from "vitest";

import { type InstalledPackRecord, openPackDb, PACK_DB_LOCK_NAME, withPackDbLock } from "../src/db.js";
import { remotePackKey } from "../src/pack-verify.js";

/** Minimal in-memory IDBFactory implementing transactional rollback & compound keyPaths. */
function createMemoryIdbFactory(): IDBFactory & {
  readonly blobGetAllCalls: number;
  readonly blobGetAllKeysQueries: unknown[];
} {
  const databases = new Map<string, Map<string, { keyPath: string | string[]; rows: Map<string, unknown> }>>();

  const keyOf = (keyPath: string | string[], value: unknown): string => {
    const obj = value as Record<string, unknown>;
    if (Array.isArray(keyPath)) return JSON.stringify(keyPath.map((k) => obj[k]));
    return JSON.stringify(obj[keyPath]);
  };
  const keyArg = (k: unknown): string => JSON.stringify(k);

  let blobGetAllCalls = 0;
  const blobGetAllKeysQueries: unknown[] = [];
  const parseKey = (serialized: string): unknown => JSON.parse(serialized);
  const cmp = (a: unknown, b: unknown): number => {
    if (Array.isArray(a) && Array.isArray(b)) {
      const len = Math.min(a.length, b.length);
      for (let i = 0; i < len; i += 1) {
        const d = cmp(a[i], b[i]);
        if (d !== 0) return d;
      }
      return a.length - b.length;
    }
    if (typeof a === "number" && typeof b === "number") return a - b;
    if (typeof a === "string" && typeof b === "string") return a < b ? -1 : a > b ? 1 : 0;
    return String(a) < String(b) ? -1 : String(a) > String(b) ? 1 : 0;
  };
  const inRange = (k: unknown, range: unknown): boolean => {
    if (range === undefined || range === null) return true;
    const r = range as { lower?: unknown; upper?: unknown; lowerOpen?: boolean; upperOpen?: boolean };
    if ("lower" in r && r.lower !== undefined) {
      const d = cmp(k, r.lower);
      if (d < 0 || (d === 0 && r.lowerOpen)) return false;
    }
    if ("upper" in r && r.upper !== undefined) {
      const d = cmp(k, r.upper);
      if (d > 0 || (d === 0 && r.upperOpen)) return false;
    }
    return true;
  };

  return {
    get blobGetAllCalls() {
      return blobGetAllCalls;
    },
    get blobGetAllKeysQueries() {
      return blobGetAllKeysQueries;
    },
    open(name: string): IDBOpenDBRequest {
      let stores = databases.get(name);
      const needsUpgrade = !stores;
      if (!stores) {
        stores = new Map();
        databases.set(name, stores);
      }
      const dbStores = stores;
      let rwTail: Promise<void> = Promise.resolve();
      const dbObj = {
        onversionchange: null as (() => void) | null,
        objectStoreNames: {
          contains: (n: string) => dbStores.has(n),
        },
        createObjectStore(n: string, opts?: { keyPath?: string | string[] }) {
          dbStores.set(n, { keyPath: opts?.keyPath ?? "id", rows: new Map() });
          return {} as IDBObjectStore;
        },
        transaction(names: string[], mode: IDBTransactionMode = "readonly"): IDBTransaction {
          // Real IndexedDB serializes overlapping readwrite transactions strictly.
          let releaseLock!: () => void;
          const gate = mode === "readwrite" ? rwTail : Promise.resolve();
          if (mode === "readwrite") {
            rwTail = new Promise<void>((resolve) => {
              releaseLock = resolve;
            });
          }
          const snapshots = new Map<string, Map<string, unknown>>();
          let snapshotsTaken = false;
          const ensureSnapshots = () => {
            if (snapshotsTaken) return;
            snapshotsTaken = true;
            for (const n of names) {
              const st = dbStores.get(n);
              if (st) snapshots.set(n, new Map(st.rows));
            }
          };
          let aborted = false;
          let released = false;
          let completed = false;
          let pending = 0;
          let finishTimer: ReturnType<typeof setTimeout> | null = null;
          const unlock = () => {
            if (mode === "readwrite" && !released) {
              released = true;
              releaseLock();
            }
          };
          const scheduleComplete = () => {
            if (aborted || completed) return;
            if (finishTimer !== null) clearTimeout(finishTimer);
            finishTimer = setTimeout(() => {
              if (aborted || completed || pending > 0) return;
              completed = true;
              (tx.oncomplete as (() => void) | null)?.();
              unlock();
            }, 0);
          };
          const gatedReq = <T>(run: () => T): IDBRequest<T> => {
            pending += 1;
            const req: Record<string, unknown> = { result: undefined, error: null, onsuccess: null, onerror: null };
            void gate.then(() => {
              ensureSnapshots();
              queueMicrotask(() => {
                pending -= 1;
                try {
                  req.result = run();
                  (req.onsuccess as (() => void) | null)?.();
                } catch (err) {
                  req.error = err;
                  (req.onerror as (() => void) | null)?.();
                }
                scheduleComplete();
              });
            });
            return req as unknown as IDBRequest<T>;
          };
          const tx: Record<string, unknown> = {
            error: null,
            oncomplete: null,
            onabort: null,
            onerror: null,
            abort() {
              if (aborted) return;
              aborted = true;
              if (finishTimer !== null) clearTimeout(finishTimer);
              if (snapshotsTaken) {
                for (const [n, snap] of snapshots) {
                  const st = dbStores.get(n);
                  if (st) st.rows = snap;
                }
              }
              tx.error = new Error("Transaction aborted");
              queueMicrotask(() => {
                (tx.onabort as (() => void) | null)?.();
                unlock();
              });
            },
            objectStore(n: string) {
              const st = dbStores.get(n);
              if (!st) throw new Error(`missing store ${n}`);
              return {
                get: (k: unknown) => gatedReq(() => st.rows.get(keyArg(k))),
                getAll: () =>
                  gatedReq(() => {
                    if (n === "blobs") blobGetAllCalls += 1;
                    return [...st.rows.values()];
                  }),
                getAllKeys: (query?: unknown) =>
                  gatedReq(() => {
                    if (n === "blobs") blobGetAllKeysQueries.push(query);
                    const out: unknown[] = [];
                    for (const serialized of st.rows.keys()) {
                      const k = parseKey(serialized);
                      if (inRange(k, query)) out.push(k);
                    }
                    return out;
                  }),
                put: (v: unknown) =>
                  gatedReq(() => {
                    if (!aborted) st.rows.set(keyOf(st.keyPath, v), v);
                    return undefined;
                  }),
                delete: (k: unknown) =>
                  gatedReq(() => {
                    if (!aborted) st.rows.delete(keyArg(k));
                    return undefined;
                  }),
              };
            },
          };
          void gate.then(() => scheduleComplete());
          return tx as unknown as IDBTransaction;
        },
        close() {},
      };

      const openReq: Record<string, unknown> = {
        result: dbObj,
        error: null,
        onupgradeneeded: null,
        onsuccess: null,
        onerror: null,
        onblocked: null,
      };
      queueMicrotask(() => {
        if (needsUpgrade) (openReq.onupgradeneeded as (() => void) | null)?.();
        (openReq.onsuccess as (() => void) | null)?.();
      });
      return openReq as unknown as IDBOpenDBRequest;
    },
  } as unknown as IDBFactory & {
    readonly blobGetAllCalls: number;
    readonly blobGetAllKeysQueries: unknown[];
  };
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

  it("uses key-only queries on blobs store with bounded packKeyRange instead of getAll()", async () => {
    const prevKeyRange = Object.getOwnPropertyDescriptor(globalThis, "IDBKeyRange");
    Object.defineProperty(globalThis, "IDBKeyRange", {
      configurable: true,
      value: { bound: (lower: unknown, upper: unknown) => ({ lower, upper }) },
    });
    try {
      const factory = createMemoryIdbFactory();
      const db = await openPackDb(factory);
      const key = await remotePackKey("https://cdn.example.com/key-only/tabletopcv-pack.json");
      await db.stagePackFiles(key, 1, makeStagedFiles("v1"));
      await db.commitPack(makeRecord({ packKey: key, activeGen: 1 }));
      await db.stagePackFiles(key, 2, makeStagedFiles("v2"));
      await db.commitPack(makeRecord({ packKey: key, activeGen: 2 }));
      await db.sweepOrphanBlobs();
      await db.removePack(key);
      expect(factory.blobGetAllCalls).toBe(0);
      expect(factory.blobGetAllKeysQueries).toEqual([
        { lower: [key, -Infinity, ""], upper: [key, Infinity, "\uffff"] },
        { lower: [key, -Infinity, ""], upper: [key, Infinity, "\uffff"] },
        undefined,
        { lower: [key, -Infinity, ""], upper: [key, Infinity, "\uffff"] },
      ]);
    } finally {
      if (prevKeyRange) Object.defineProperty(globalThis, "IDBKeyRange", prevKeyRange);
      else Reflect.deleteProperty(globalThis, "IDBKeyRange");
    }
  });

  it("commitValidatedPackFiles aborts instead of resurrecting a pack removed before update finishes", async () => {
    const factory = createMemoryIdbFactory();
    const db = await openPackDb(factory);
    const key = await remotePackKey("https://cdn.example.com/removed-mid-update/tabletopcv-pack.json");
    const baseManifest: PackManifestV1 = makeRecord({ packKey: key }).manifest;
    await expect(
      db.commitValidatedPackFiles({
        packKey: key,
        source: "remote",
        canonicalUrl: "https://cdn.example.com/removed-mid-update/tabletopcv-pack.json",
        homepage: null,
        manifest: baseManifest,
        bank: dummyBank,
        cardCount: 2,
        consentedOrigins: ["https://cdn.example.com"],
        consentedMatchers: ["Game A"],
        artEnabled: false,
        approvedArtOrigin: null,
        hasSpatial: false,
        requireExisting: true,
        files: makeStagedFiles("v2"),
      }),
    ).rejects.toThrow(/removed before update finished/i);
    expect(await db.getPack(key)).toBeNull();
    expect(await db.sweepOrphanBlobs()).toBe(0);
  });

  it("commitValidatedPackFiles stages, swaps, and prunes in one transaction without colliding with concurrent commits or sweeps", async () => {
    const factory = createMemoryIdbFactory();
    const db = await openPackDb(factory);
    const key = await remotePackKey("https://cdn.example.com/atomic/tabletopcv-pack.json");

    const baseManifest: PackManifestV1 = makeRecord({ packKey: key }).manifest;
    const [r1, r2, swept] = await Promise.all([
      db.commitValidatedPackFiles({
        packKey: key,
        source: "remote",
        canonicalUrl: "https://cdn.example.com/atomic/tabletopcv-pack.json",
        homepage: null,
        manifest: { ...baseManifest, version: "1.0.0" },
        bank: dummyBank,
        cardCount: 2,
        consentedOrigins: ["https://cdn.example.com"],
        consentedMatchers: ["Game A"],
        artEnabled: false,
        approvedArtOrigin: null,
        hasSpatial: false,
        files: makeStagedFiles("v1"),
      }),
      db.commitValidatedPackFiles({
        packKey: key,
        source: "remote",
        canonicalUrl: "https://cdn.example.com/atomic/tabletopcv-pack.json",
        homepage: null,
        manifest: { ...baseManifest, version: "2.0.0" },
        bank: dummyBank,
        cardCount: 2,
        consentedOrigins: ["https://cdn.example.com"],
        consentedMatchers: ["Game A"],
        artEnabled: false,
        approvedArtOrigin: null,
        hasSpatial: false,
        files: makeStagedFiles("v2"),
      }),
      db.sweepOrphanBlobs(),
    ]);

    expect(r1.activeGen).not.toBe(r2.activeGen);
    expect(swept).toBe(0);
    const active = await db.getActivePackFiles(key);
    expect(active).not.toBeNull();
    expect(active?.record.activeGen).toBe(Math.max(r1.activeGen, r2.activeGen));
    expect(await active?.bankBlob.text()).toBe(r2.activeGen > r1.activeGen ? "b:v2" : "b:v1");
    expect(await db.sweepOrphanBlobs()).toBe(0);
    expect(factory.blobGetAllCalls).toBe(0);
  });

  it("withPackDbLock uses Web Locks API when present and falls back cleanly without it", async () => {
    const order: string[] = [];
    let chain = Promise.resolve();
    const fakeLocks = {
      request: async <T>(name: string, cb: () => Promise<T>): Promise<T> => {
        expect(name).toBe(PACK_DB_LOCK_NAME);
        const run = chain.then(cb, cb);
        chain = run.then(
          () => undefined,
          () => undefined,
        );
        return run;
      },
    } as unknown as Pick<LockManager, "request">;

    await Promise.all([
      withPackDbLock(async () => {
        order.push("a-start");
        await Promise.resolve();
        order.push("a-end");
      }, fakeLocks),
      withPackDbLock(async () => {
        order.push("b-start");
        order.push("b-end");
      }, fakeLocks),
    ]);
    expect(order).toEqual(["a-start", "a-end", "b-start", "b-end"]);

    expect(await withPackDbLock(async () => 42, undefined)).toBe(42);
  });

  it("openPackDb closes connection on versionchange and rejects on blocked upgrade", async () => {
    let closed = false;
    let capturedDb: { onversionchange: (() => void) | null; close: () => void } | null = null;
    const versionChangeFactory = {
      open() {
        const dbObj = {
          onversionchange: null as (() => void) | null,
          objectStoreNames: { contains: () => true },
          createObjectStore: () => ({}),
          close() {
            closed = true;
          },
        };
        capturedDb = dbObj;
        const req: Record<string, unknown> = { result: dbObj, onsuccess: null, onerror: null, onupgradeneeded: null, onblocked: null };
        queueMicrotask(() => (req.onsuccess as (() => void) | null)?.());
        return req as unknown as IDBOpenDBRequest;
      },
    } as unknown as IDBFactory;

    await openPackDb(versionChangeFactory);
    expect(capturedDb).not.toBeNull();
    capturedDb!.onversionchange?.();
    expect(closed).toBe(true);

    const blockedFactory = {
      open() {
        const req: Record<string, unknown> = { onsuccess: null, onerror: null, onupgradeneeded: null, onblocked: null };
        queueMicrotask(() => (req.onblocked as (() => void) | null)?.());
        return req as unknown as IDBOpenDBRequest;
      },
    } as unknown as IDBFactory;

    await expect(openPackDb(blockedFactory)).rejects.toThrow(/blocked/i);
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
