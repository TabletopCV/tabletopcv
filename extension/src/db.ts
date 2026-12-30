// SPDX-License-Identifier: Apache-2.0
// Atomic IndexedDB-only storage for installed TabletopCV Game Packs (no OPFS).
//
// Keys packs by `packKey = "url:" + sha256(canonicalPackUrl)` (remote) or `"local:" + uuid`
// (local folder) — NEVER by self-asserted `packId`, so a hostile pack cannot overwrite another
// pack or the built-in Toy Game.
//
// Updates stage verified Blobs under `gen = activeGen + 1` first, then execute a single
// readwrite transaction swapping `activeGen` and removing superseded generations. On any failure
// or crash mid-update, the prior generation remains intact and `sweepOrphanBlobs()` reclaims
// uncommitted blobs.

import type { PackBankEntry, PackManifestV1 } from "@tabletopcv/pack";

export const PACK_DB_NAME = "tabletopcv-packs-v1";
export const PACK_DB_VERSION = 1;
export const PACK_DB_LOCK_NAME = "tabletopcv-pack-db";
const PACKS_STORE = "packs";
const BLOBS_STORE = "blobs";
const META_STORE = "meta";

/** Run an async pack DB mutation under a cross-tab Web Lock when supported. */
export async function withPackDbLock<T>(
  fn: () => Promise<T>,
  locksApi: Pick<LockManager, "request"> | undefined = typeof navigator !== "undefined" ? navigator.locks : undefined,
): Promise<T> {
  if (typeof locksApi?.request === "function") {
    return locksApi.request(PACK_DB_LOCK_NAME, () => fn());
  }
  return fn();
}

function packKeyRange(packKey: string): IDBKeyRange | undefined {
  if (typeof IDBKeyRange !== "undefined" && typeof IDBKeyRange.bound === "function") {
    return IDBKeyRange.bound([packKey, -Infinity, ""], [packKey, Infinity, "\uffff"]);
  }
  return undefined;
}

export type PackFileName = "tabletopcv-pack.json" | "catalog.json" | "bank.bin" | "spatial.bin";

export interface InstalledPackRecord {
  readonly packKey: string;
  readonly source: "remote" | "local";
  readonly canonicalUrl: string | null;
  readonly packId: string;
  readonly displayName: string;
  readonly shortName: string;
  readonly version: string;
  readonly homepage: string | null;
  readonly license: string;
  readonly cardCount: number;
  readonly twitchCategories: readonly string[];
  readonly consentedOrigins: readonly string[];
  readonly consentedMatchers: readonly string[];
  readonly manifest: PackManifestV1;
  readonly bank: PackBankEntry;
  readonly hasSpatial: boolean;
  readonly activeGen: number;
  readonly totalBytes: number;
  readonly installedAt: number;
  readonly updatedAt: number;
  readonly enabled: boolean;
  readonly artEnabled?: boolean;
  readonly approvedArtOrigin?: string | null;
}

export interface StagedBlobEntry {
  readonly packKey: string;
  readonly gen: number;
  readonly fileName: PackFileName;
  readonly bytes: number;
  readonly sha256: string;
  readonly blob: Blob;
}

export interface ActivePackFiles {
  readonly record: InstalledPackRecord;
  readonly manifestBlob: Blob;
  readonly catalogBlob: Blob;
  readonly bankBlob: Blob;
  readonly spatialBlob: Blob | null;
}

export interface StorageUsageSummary {
  readonly packCount: number;
  readonly totalPackBytes: number;
  readonly quotaBytes: number | null;
  readonly browserUsageBytes: number | null;
}

function reqPromise<T>(req: IDBRequest<T>): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error("IndexedDB request failed"));
  });
}

function txDone(tx: IDBTransaction): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onabort = () => reject(tx.error ?? new Error("IndexedDB transaction aborted"));
    tx.onerror = () => reject(tx.error ?? new Error("IndexedDB transaction error"));
  });
}

export class PackDatabase {
  constructor(private readonly db: IDBDatabase) {}

  close(): void {
    this.db.close();
  }

  async listPacks(): Promise<InstalledPackRecord[]> {
    const tx = this.db.transaction([PACKS_STORE], "readonly");
    const all = await reqPromise(tx.objectStore(PACKS_STORE).getAll() as IDBRequest<InstalledPackRecord[]>);
    await txDone(tx);
    return all.sort((a, b) => a.displayName.localeCompare(b.displayName));
  }

  async getPack(packKey: string): Promise<InstalledPackRecord | null> {
    const tx = this.db.transaction([PACKS_STORE], "readonly");
    const rec = await reqPromise(tx.objectStore(PACKS_STORE).get(packKey) as IDBRequest<InstalledPackRecord | undefined>);
    await txDone(tx);
    return rec ?? null;
  }

  /**
   * Stage verified Blobs under `gen` without modifying `packs.activeGen`.
   * If the caller aborts or crashes before `commitPack`, the existing `activeGen` stays intact.
   */
  async stagePackFiles(packKey: string, gen: number, files: readonly Omit<StagedBlobEntry, "packKey" | "gen">[]): Promise<void> {
    const tx = this.db.transaction([BLOBS_STORE], "readwrite");
    const store = tx.objectStore(BLOBS_STORE);
    for (const f of files) {
      const entry: StagedBlobEntry = {
        packKey,
        gen,
        fileName: f.fileName,
        bytes: f.bytes,
        sha256: f.sha256,
        blob: f.blob,
      };
      store.put(entry);
    }
    await txDone(tx);
  }

  /**
   * Atomically swap `packs[packKey]` to `record` (pointing at `record.activeGen`) and prune any
   * superseded generations for `packKey` inside a single readwrite transaction.
   */
  async commitPack(record: InstalledPackRecord): Promise<void> {
    const tx = this.db.transaction([PACKS_STORE, BLOBS_STORE, META_STORE], "readwrite");
    const packsStore = tx.objectStore(PACKS_STORE);
    const blobsStore = tx.objectStore(BLOBS_STORE);
    const metaStore = tx.objectStore(META_STORE);

    // Ensure all required blobs for `record.activeGen` are present before swapping the pointer.
    const requiredFiles: PackFileName[] = ["tabletopcv-pack.json", "catalog.json", "bank.bin"];
    if (record.hasSpatial) requiredFiles.push("spatial.bin");
    for (const fileName of requiredFiles) {
      const found = await reqPromise(blobsStore.get([record.packKey, record.activeGen, fileName]) as IDBRequest<StagedBlobEntry | undefined>);
      if (!found) {
        tx.abort();
        throw new Error(`cannot commit ${record.packKey} gen ${record.activeGen}: missing staged ${fileName}`);
      }
    }

    packsStore.put(record);
    metaStore.put({ key: "lastCommitAt", value: record.updatedAt });

    // Prune older generations for this packKey using key-only range lookup.
    const keys = await reqPromise(blobsStore.getAllKeys(packKeyRange(record.packKey)));
    for (const key of keys) {
      if (Array.isArray(key) && key[0] === record.packKey && key[1] !== record.activeGen) {
        blobsStore.delete(key);
      }
    }
    await txDone(tx);
  }

  /**
   * Stage verified blobs, compute the next generation, swap `packs[packKey]`, and prune older
   * generations for that packKey inside a single atomic readwrite transaction. Prevents orphan
   * sweeps or concurrent tabs from deleting in-flight blobs or colliding on `nextGen`.
   */
  async commitValidatedPackFiles(opts: {
    readonly packKey: string;
    readonly source: "remote" | "local";
    readonly canonicalUrl: string | null;
    readonly homepage: string | null;
    readonly manifest: PackManifestV1;
    readonly bank: PackBankEntry;
    readonly cardCount: number;
    readonly consentedOrigins: readonly string[];
    readonly consentedMatchers: readonly string[];
    readonly artEnabled: boolean;
    readonly approvedArtOrigin: string | null;
    readonly hasSpatial: boolean;
    readonly requireExisting?: boolean;
    readonly files: readonly Omit<StagedBlobEntry, "packKey" | "gen">[];
  }): Promise<InstalledPackRecord> {
    const tx = this.db.transaction([PACKS_STORE, BLOBS_STORE, META_STORE], "readwrite");
    const packsStore = tx.objectStore(PACKS_STORE);
    const blobsStore = tx.objectStore(BLOBS_STORE);
    const metaStore = tx.objectStore(META_STORE);

    const existing = await reqPromise(packsStore.get(opts.packKey) as IDBRequest<InstalledPackRecord | undefined>);
    if (opts.requireExisting && !existing) {
      tx.abort();
      throw new Error(`cannot update ${opts.packKey}: pack was removed before update finished`);
    }
    const nextGen = (existing?.activeGen ?? 0) + 1;
    for (const f of opts.files) {
      const entry: StagedBlobEntry = {
        packKey: opts.packKey,
        gen: nextGen,
        fileName: f.fileName,
        bytes: f.bytes,
        sha256: f.sha256,
        blob: f.blob,
      };
      blobsStore.put(entry);
    }

    const now = Date.now();
    const totalBytes = opts.files.reduce((sum, f) => sum + f.bytes, 0);
    const record: InstalledPackRecord = {
      packKey: opts.packKey,
      source: opts.source,
      canonicalUrl: opts.canonicalUrl,
      packId: opts.manifest.packId,
      displayName: opts.manifest.displayName,
      shortName: opts.manifest.shortName,
      version: opts.manifest.version,
      homepage: opts.homepage,
      license: opts.manifest.license,
      cardCount: opts.cardCount,
      twitchCategories: [...opts.consentedMatchers],
      consentedOrigins: [...opts.consentedOrigins],
      consentedMatchers: [...opts.consentedMatchers],
      manifest: opts.manifest,
      bank: opts.bank,
      hasSpatial: opts.hasSpatial,
      activeGen: nextGen,
      totalBytes,
      installedAt: existing?.installedAt ?? now,
      updatedAt: now,
      enabled: existing?.enabled ?? true,
      artEnabled: opts.artEnabled,
      approvedArtOrigin: opts.artEnabled ? opts.approvedArtOrigin : null,
    };

    packsStore.put(record);
    metaStore.put({ key: "lastCommitAt", value: record.updatedAt });

    const keys = await reqPromise(blobsStore.getAllKeys(packKeyRange(opts.packKey)));
    for (const key of keys) {
      if (Array.isArray(key) && key[0] === opts.packKey && key[1] !== nextGen) {
        blobsStore.delete(key);
      }
    }
    await txDone(tx);
    return record;
  }

  /** Delete any staged blobs that do not match an installed pack's `activeGen`. */
  async sweepOrphanBlobs(): Promise<number> {
    const tx = this.db.transaction([PACKS_STORE, BLOBS_STORE], "readwrite");
    const packs = await reqPromise(tx.objectStore(PACKS_STORE).getAll() as IDBRequest<InstalledPackRecord[]>);
    const activeGenByKey = new Map<string, number>();
    for (const p of packs) activeGenByKey.set(p.packKey, p.activeGen);

    const blobsStore = tx.objectStore(BLOBS_STORE);
    const keys = await reqPromise(blobsStore.getAllKeys());
    let deleted = 0;
    for (const key of keys) {
      if (Array.isArray(key) && typeof key[0] === "string" && typeof key[1] === "number" && activeGenByKey.get(key[0]) !== key[1]) {
        blobsStore.delete(key);
        deleted += 1;
      }
    }
    await txDone(tx);
    return deleted;
  }

  /** Read the active generation Blobs for `packKey`, or null if missing/corrupt. */
  async getActivePackFiles(packKey: string): Promise<ActivePackFiles | null> {
    const tx = this.db.transaction([PACKS_STORE, BLOBS_STORE], "readonly");
    const record = await reqPromise(tx.objectStore(PACKS_STORE).get(packKey) as IDBRequest<InstalledPackRecord | undefined>);
    if (!record) {
      await txDone(tx);
      return null;
    }
    const blobsStore = tx.objectStore(BLOBS_STORE);
    const manifestEntry = await reqPromise(blobsStore.get([packKey, record.activeGen, "tabletopcv-pack.json"]) as IDBRequest<StagedBlobEntry | undefined>);
    const catalogEntry = await reqPromise(blobsStore.get([packKey, record.activeGen, "catalog.json"]) as IDBRequest<StagedBlobEntry | undefined>);
    const bankEntry = await reqPromise(blobsStore.get([packKey, record.activeGen, "bank.bin"]) as IDBRequest<StagedBlobEntry | undefined>);
    const spatialEntry = record.hasSpatial
      ? await reqPromise(blobsStore.get([packKey, record.activeGen, "spatial.bin"]) as IDBRequest<StagedBlobEntry | undefined>)
      : undefined;
    await txDone(tx);

    if (!manifestEntry || !catalogEntry || !bankEntry) return null;
    if (record.hasSpatial && !spatialEntry) return null;
    return {
      record,
      manifestBlob: manifestEntry.blob,
      catalogBlob: catalogEntry.blob,
      bankBlob: bankEntry.blob,
      spatialBlob: spatialEntry?.blob ?? null,
    };
  }

  async setPackEnabled(packKey: string, enabled: boolean): Promise<InstalledPackRecord | null> {
    const tx = this.db.transaction([PACKS_STORE], "readwrite");
    const store = tx.objectStore(PACKS_STORE);
    const existing = await reqPromise(store.get(packKey) as IDBRequest<InstalledPackRecord | undefined>);
    if (!existing) {
      await txDone(tx);
      return null;
    }
    const updated: InstalledPackRecord = { ...existing, enabled, updatedAt: Date.now() };
    store.put(updated);
    await txDone(tx);
    return updated;
  }

  async setPackArtEnabled(
    packKey: string,
    artEnabled: boolean,
    approvedArtOrigin: string | null,
  ): Promise<InstalledPackRecord | null> {
    const tx = this.db.transaction([PACKS_STORE], "readwrite");
    const store = tx.objectStore(PACKS_STORE);
    const existing = await reqPromise(store.get(packKey) as IDBRequest<InstalledPackRecord | undefined>);
    if (!existing) {
      await txDone(tx);
      return null;
    }
    const updated: InstalledPackRecord = {
      ...existing,
      artEnabled,
      approvedArtOrigin: artEnabled ? approvedArtOrigin : null,
      updatedAt: Date.now(),
    };
    store.put(updated);
    await txDone(tx);
    return updated;
  }

  /** Atomically remove a pack and all of its blobs across all generations. */
  async removePack(packKey: string): Promise<boolean> {
    const tx = this.db.transaction([PACKS_STORE, BLOBS_STORE], "readwrite");
    const packsStore = tx.objectStore(PACKS_STORE);
    const blobsStore = tx.objectStore(BLOBS_STORE);
    const existing = await reqPromise(packsStore.get(packKey) as IDBRequest<InstalledPackRecord | undefined>);
    packsStore.delete(packKey);
    const keys = await reqPromise(blobsStore.getAllKeys(packKeyRange(packKey)));
    for (const key of keys) {
      if (Array.isArray(key) && key[0] === packKey) {
        blobsStore.delete(key);
      }
    }
    await txDone(tx);
    return existing !== undefined;
  }

  async getStorageUsage(): Promise<StorageUsageSummary> {
    const packs = await this.listPacks();
    const totalPackBytes = packs.reduce((sum, p) => sum + p.totalBytes, 0);
    let quotaBytes: number | null = null;
    let browserUsageBytes: number | null = null;
    try {
      const est = await navigator.storage?.estimate?.();
      if (typeof est?.quota === "number") quotaBytes = est.quota;
      if (typeof est?.usage === "number") browserUsageBytes = est.usage;
    } catch {
      // StorageManager unavailable in test environment
    }
    return {
      packCount: packs.length,
      totalPackBytes,
      quotaBytes,
      browserUsageBytes,
    };
  }
}

export function openPackDb(idbFactory: IDBFactory = indexedDB): Promise<PackDatabase> {
  return new Promise<PackDatabase>((resolve, reject) => {
    const req = idbFactory.open(PACK_DB_NAME, PACK_DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(PACKS_STORE)) {
        db.createObjectStore(PACKS_STORE, { keyPath: "packKey" });
      }
      if (!db.objectStoreNames.contains(BLOBS_STORE)) {
        db.createObjectStore(BLOBS_STORE, { keyPath: ["packKey", "gen", "fileName"] });
      }
      if (!db.objectStoreNames.contains(META_STORE)) {
        db.createObjectStore(META_STORE, { keyPath: "key" });
      }
    };
    req.onsuccess = () => {
      const db = req.result;
      db.onversionchange = () => {
        db.close();
      };
      resolve(new PackDatabase(db));
    };
    req.onblocked = () => reject(new Error("IndexedDB pack store upgrade is blocked by another open tab"));
    req.onerror = () => reject(req.error ?? new Error("failed to open IndexedDB pack store"));
  });
}
