// SPDX-License-Identifier: Apache-2.0
// Hardened ZIP archive reader tests for local Game Pack v1 imports:
//   - STORE .zip bundles generated directly by buildBrowserPack (3-file and 4-file with spatial.bin)
//   - DEFLATE .zip bundles (node:zlib.deflateRawSync), data descriptor LFH (flag 0x08),
//     single top-level wrapper folder stripping, and benign macOS metadata ignoring
//   - Selective manifest-first extraction (unreferenced corrupt/huge entries never inflated)
//   - Adversarial rejections: ZIP bombs (exceeding declared size or cap), truncated DEFLATE,
//     CRC-32 tampering, path traversal, backslashes, leading slash, Windows drives, NUL/control
//     chars, nested subdirectories, duplicate normalized names, encrypted flag, symlinks,
//     ZIP64 sentinels/locator, multi-disk headers, >64 files, >128 CD records, oversized archive,
//     garbage/truncated bytes, unsupported compression methods, and LFH mismatches.

import { deflateRawSync } from "node:zlib";

import { PACK_LIMITS } from "@tabletopcv/pack";
import { describe, expect, it } from "vitest";

import { buildBrowserPack, type ZipEntryInput } from "../../browser/src/bank-writer.js";
import { validateUntrustedPackPayload } from "../src/parse-worker-core.js";
import {
  crc32,
  extractPackZipAssets,
  extractPackZipManifest,
  extractZipEntry,
  indexPackZip,
} from "../src/zip-reader.js";

const ENC = new TextEncoder();

interface CustomZipEntry {
  readonly name: string;
  readonly data: Uint8Array;
  readonly method?: number;
  readonly flags?: number;
  readonly lfhFlags?: number;
  readonly lfhMethod?: number;
  readonly lfhName?: string;
  readonly lfhSig?: number;
  readonly lfhDataZeroed?: boolean;
  readonly compressedOverride?: Uint8Array;
  readonly declaredUncompressed?: number;
  readonly declaredCompressed?: number;
  readonly crcOverride?: number;
  readonly externalAttrs?: number;
  readonly diskStart?: number;
  readonly cdExtra?: Uint8Array;
}

interface CustomZipOpts {
  readonly diskNumber?: number;
  readonly cdStartDisk?: number;
  readonly entriesOnDisk?: number;
  readonly totalEntriesOverride?: number;
  readonly cdSizeOverride?: number;
  readonly cdOffsetOverride?: number;
  readonly eocdComment?: Uint8Array;
  readonly prependZip64Locator?: boolean;
}

function concatBytes(...parts: Uint8Array[]): Uint8Array {
  const total = parts.reduce((sum, p) => sum + p.byteLength, 0);
  const out = new Uint8Array(total);
  let pos = 0;
  for (const p of parts) {
    out.set(p, pos);
    pos += p.byteLength;
  }
  return out;
}

function toArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return copy.buffer;
}

function buildCustomZip(entries: readonly CustomZipEntry[], opts: CustomZipOpts = {}): Uint8Array {
  const localParts: Uint8Array[] = [];
  const cdParts: Uint8Array[] = [];
  let localOffset = 0;

  for (const e of entries) {
    const method = e.method ?? 0;
    const flags = e.flags ?? 0x0800;
    const lfhFlags = e.lfhFlags ?? flags;
    const lfhMethod = e.lfhMethod ?? method;
    const nameBytes = ENC.encode(e.name);
    const lfhNameBytes = ENC.encode(e.lfhName ?? e.name);
    const compressed =
      e.compressedOverride ??
      (method === 8 ? new Uint8Array(deflateRawSync(e.data)) : e.data);
    const entryCrc = e.crcOverride ?? crc32(e.data);
    const compSize = e.declaredCompressed ?? compressed.byteLength;
    const uncompSize = e.declaredUncompressed ?? e.data.byteLength;

    const lfh = new Uint8Array(30 + lfhNameBytes.byteLength);
    const lfhView = new DataView(lfh.buffer);
    lfhView.setUint32(0, e.lfhSig ?? 0x04034b50, true);
    lfhView.setUint16(4, 20, true);
    lfhView.setUint16(6, lfhFlags, true);
    lfhView.setUint16(8, lfhMethod, true);
    lfhView.setUint16(10, 0, true);
    lfhView.setUint16(12, 0x0021, true);
    lfhView.setUint32(14, e.lfhDataZeroed ? 0 : entryCrc, true);
    lfhView.setUint32(18, e.lfhDataZeroed ? 0 : compSize, true);
    lfhView.setUint32(22, e.lfhDataZeroed ? 0 : uncompSize, true);
    lfhView.setUint16(26, lfhNameBytes.byteLength, true);
    lfhView.setUint16(28, 0, true);
    lfh.set(lfhNameBytes, 30);

    const extraBytes = e.cdExtra ?? new Uint8Array(0);
    const cd = new Uint8Array(46 + nameBytes.byteLength + extraBytes.byteLength);
    const cdView = new DataView(cd.buffer);
    cdView.setUint32(0, 0x02014b50, true);
    cdView.setUint16(4, 0x0314, true); // Unix
    cdView.setUint16(6, 20, true);
    cdView.setUint16(8, flags, true);
    cdView.setUint16(10, method, true);
    cdView.setUint16(12, 0, true);
    cdView.setUint16(14, 0x0021, true);
    cdView.setUint32(16, entryCrc, true);
    cdView.setUint32(20, compSize, true);
    cdView.setUint32(24, uncompSize, true);
    cdView.setUint16(28, nameBytes.byteLength, true);
    cdView.setUint16(30, extraBytes.byteLength, true);
    cdView.setUint16(32, 0, true);
    cdView.setUint16(34, e.diskStart ?? 0, true);
    cdView.setUint16(36, 0, true);
    cdView.setUint32(38, e.externalAttrs ?? 0, true);
    cdView.setUint32(42, localOffset, true);
    cd.set(nameBytes, 46);
    cd.set(extraBytes, 46 + nameBytes.byteLength);

    localParts.push(lfh, compressed);
    cdParts.push(cd);
    localOffset += lfh.byteLength + compressed.byteLength;
  }

  const cdBytes = concatBytes(...cdParts);
  const zip64Locator = opts.prependZip64Locator ? new Uint8Array(20) : new Uint8Array(0);
  if (opts.prependZip64Locator) {
    new DataView(zip64Locator.buffer).setUint32(0, 0x07064b50, true);
  }
  const comment = opts.eocdComment ?? new Uint8Array(0);
  const eocd = new Uint8Array(22 + comment.byteLength);
  const eocdView = new DataView(eocd.buffer);
  eocdView.setUint32(0, 0x06054b50, true);
  eocdView.setUint16(4, opts.diskNumber ?? 0, true);
  eocdView.setUint16(6, opts.cdStartDisk ?? 0, true);
  eocdView.setUint16(8, opts.entriesOnDisk ?? entries.length, true);
  eocdView.setUint16(10, opts.totalEntriesOverride ?? entries.length, true);
  eocdView.setUint32(12, opts.cdSizeOverride ?? cdBytes.byteLength, true);
  eocdView.setUint32(16, opts.cdOffsetOverride ?? localOffset, true);
  eocdView.setUint16(20, comment.byteLength, true);
  eocd.set(comment, 22);

  return concatBytes(...localParts, cdBytes, zip64Locator, eocd);
}

function makeSolidCardPixels(r: number, g: number, b: number) {
  const width = 16;
  const height = 16;
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i += 1) {
    data[i * 4] = r;
    data[i * 4 + 1] = g;
    data[i * 4 + 2] = b;
    data[i * 4 + 3] = 255;
  }
  return { data, width, height };
}

async function buildSamplePack(withSpatial: boolean) {
  const dim = 256;
  const channels = 16;
  const gridH = 16;
  const gridW = 16;
  return buildBrowserPack({
    packId: withSpatial ? "sample-spatial" : "sample-vec",
    displayName: withSpatial ? "Sample Spatial Pack" : "Sample Vector Pack",
    shortName: "Sample",
    dim,
    preprocessing: "dinov2_224",
    spatial: withSpatial ? { preset: "dinov2", layer: "patch_tokens", required: true } : "off",
    items: [
      { id: "S-001", name: "Amber Card", imageData: makeSolidCardPixels(200, 120, 40) },
      { id: "S-002", name: "Violet Card", imageData: makeSolidCardPixels(140, 100, 240) },
    ],
    embedder: {
      async embedBatch(_data, n) {
        const out = new Float32Array(n * dim);
        for (let i = 0; i < n; i += 1) out[i * dim + (i % dim)] = 1;
        return out;
      },
      async embedBatchWithSpatial(_data, n) {
        const embeddings = new Float32Array(n * dim);
        const spatial = new Float32Array(n * channels * gridH * gridW);
        for (let i = 0; i < n; i += 1) {
          embeddings[i * dim + (i % dim)] = 1;
          const base = i * channels * gridH * gridW;
          for (let k = 0; k < channels * gridH * gridW; k += 1) {
            spatial[base + k] = ((k + i * 7) % 13) - 6;
          }
        }
        return { embeddings, spatial, channels, gridH, gridW, layer: "patch_tokens" };
      },
    },
  });
}

describe("zip-reader: valid STORE and DEFLATE Pack v1 archives", () => {
  it("extracts a 3-file STORE .zip produced by buildBrowserPack and passes isolated validation", async () => {
    const built = await buildSamplePack(false);
    expect(built.spatialBytes).toBeNull();

    const manRes = await extractPackZipManifest(built.zipBytes);
    expect(manRes.ok).toBe(true);
    if (!manRes.ok) return;
    expect(manRes.index.strippedPrefix).toBeNull();
    expect(manRes.index.entries.size).toBe(3);

    const assetsRes = await extractPackZipAssets(
      built.zipBytes,
      manRes.index,
      {
        catalogPath: built.manifest.catalog.path,
        bankPath: built.manifest.banks[0]!.path,
      },
      { manifestBytesConsumed: manRes.manifestBytes.byteLength },
    );
    expect(assetsRes.ok).toBe(true);
    if (!assetsRes.ok) return;
    expect(assetsRes.spatialBytes).toBeNull();

    const parsed = await validateUntrustedPackPayload({
      id: 1,
      expectedMode: "local",
      manifestBytes: toArrayBuffer(manRes.manifestBytes),
      catalogBytes: toArrayBuffer(assetsRes.catalogBytes),
      bankBytes: toArrayBuffer(assetsRes.bankBytes),
      spatialBytes: null,
    });
    expect(parsed.ok, JSON.stringify(parsed)).toBe(true);
  });

  it("extracts a 4-file STORE .zip (with spatial.bin) produced by buildBrowserPack and passes isolated validation", async () => {
    const built = await buildSamplePack(true);
    expect(built.spatialBytes).not.toBeNull();

    const manRes = await extractPackZipManifest(built.zipBytes);
    expect(manRes.ok).toBe(true);
    if (!manRes.ok) return;
    expect(manRes.index.entries.size).toBe(4);

    const assetsRes = await extractPackZipAssets(
      built.zipBytes,
      manRes.index,
      {
        catalogPath: built.manifest.catalog.path,
        bankPath: built.manifest.banks[0]!.path,
        spatialPath: built.manifest.banks[0]!.spatialPath,
      },
      { manifestBytesConsumed: manRes.manifestBytes.byteLength },
    );
    expect(assetsRes.ok).toBe(true);
    if (!assetsRes.ok) return;
    expect(assetsRes.spatialBytes).not.toBeNull();

    const parsed = await validateUntrustedPackPayload({
      id: 2,
      expectedMode: "local",
      manifestBytes: toArrayBuffer(manRes.manifestBytes),
      catalogBytes: toArrayBuffer(assetsRes.catalogBytes),
      bankBytes: toArrayBuffer(assetsRes.bankBytes),
      spatialBytes: assetsRes.spatialBytes ? toArrayBuffer(assetsRes.spatialBytes) : null,
    });
    expect(parsed.ok, JSON.stringify(parsed)).toBe(true);
  });

  it("extracts DEFLATE .zip with single wrapper folder, data descriptors, and strips __MACOSX / .DS_Store / AppleDouble", async () => {
    const built = await buildSamplePack(true);
    const wrap = "my-game-pack";
    const entries: CustomZipEntry[] = [
      { name: `${wrap}/`, data: new Uint8Array(0), method: 0 },
      { name: `${wrap}/.DS_Store`, data: ENC.encode("finder"), method: 0 },
      { name: `${wrap}/._tabletopcv-pack.json`, data: ENC.encode("appledouble"), method: 0 },
      { name: `__MACOSX/${wrap}/._bank.bin`, data: ENC.encode("resourcefork"), method: 8 },
      { name: `${wrap}/tabletopcv-pack.json`, data: built.manifestBytes, method: 8, lfhFlags: 0x0808, lfhDataZeroed: true },
      { name: `${wrap}/catalog.json`, data: built.catalogBytes, method: 8, lfhFlags: 0x0808, lfhDataZeroed: true },
      { name: `${wrap}/bank.bin`, data: built.bankBytes, method: 8 },
      { name: `${wrap}/spatial.bin`, data: built.spatialBytes!, method: 8 },
      // Extraneous file with intentionally corrupt DEFLATE bytes must NEVER be decompressed.
      {
        name: `${wrap}/README.txt`,
        data: ENC.encode("ignored"),
        method: 8,
        compressedOverride: new Uint8Array([0xff, 0xff, 0xff, 0xff]),
      },
    ];
    const zipBytes = buildCustomZip(entries, { eocdComment: ENC.encode("rezipped pack") });

    const manRes = await extractPackZipManifest(zipBytes);
    expect(manRes.ok, JSON.stringify(manRes)).toBe(true);
    if (!manRes.ok) return;
    expect(manRes.index.strippedPrefix).toBe(wrap);
    expect(manRes.index.ignoredEntries).toContain(`${wrap}/.DS_Store`);
    expect(manRes.index.ignoredEntries).toContain(`${wrap}/._tabletopcv-pack.json`);
    expect(manRes.index.ignoredEntries).toContain(`__MACOSX/${wrap}/._bank.bin`);
    expect(manRes.index.entries.has("README.txt")).toBe(true);

    const assetsRes = await extractPackZipAssets(
      zipBytes,
      manRes.index,
      {
        catalogPath: "catalog.json",
        bankPath: "bank.bin",
        spatialPath: "spatial.bin",
      },
      { manifestBytesConsumed: manRes.manifestBytes.byteLength },
    );
    expect(assetsRes.ok, JSON.stringify(assetsRes)).toBe(true);
    if (!assetsRes.ok) return;

    const parsed = await validateUntrustedPackPayload({
      id: 3,
      expectedMode: "local",
      manifestBytes: toArrayBuffer(manRes.manifestBytes),
      catalogBytes: toArrayBuffer(assetsRes.catalogBytes),
      bankBytes: toArrayBuffer(assetsRes.bankBytes),
      spatialBytes: assetsRes.spatialBytes ? toArrayBuffer(assetsRes.spatialBytes) : null,
    });
    expect(parsed.ok, JSON.stringify(parsed)).toBe(true);
  });

  it("enforces cumulative extracted byte caps across manifest and assets", async () => {
    const manifestBytes = ENC.encode("{}");
    const catBytes = new Uint8Array(64).fill(0x61);
    const bankBytes = new Uint8Array(64).fill(0x62);
    const zipBytes = buildCustomZip([
      { name: "tabletopcv-pack.json", data: manifestBytes, method: 0 },
      { name: "catalog.json", data: catBytes, method: 0 },
      { name: "bank.bin", data: bankBytes, method: 0 },
    ]);
    const manRes = await extractPackZipManifest(zipBytes);
    expect(manRes.ok).toBe(true);
    if (!manRes.ok) return;
    const assetsRes = await extractPackZipAssets(
      zipBytes,
      manRes.index,
      { catalogPath: "catalog.json", bankPath: "bank.bin" },
      { manifestBytesConsumed: manifestBytes.byteLength, maxTotalExtractedBytes: 100 },
    );
    expect(assetsRes.ok).toBe(false);
    if (!assetsRes.ok) expect(assetsRes.issue.code).toBe("BYTE_CAP_EXCEEDED");
  });
});

describe("zip-reader: adversarial security invariants", () => {
  it("aborts DEFLATE ZIP bomb exceeding declared uncompressed size before allocating full payload", async () => {
    const bombPlain = new Uint8Array(512 * 1024); // compresses to ~550 bytes
    const bombZip = buildCustomZip([
      {
        name: "tabletopcv-pack.json",
        data: bombPlain,
        method: 8,
        declaredUncompressed: 1024, // spoofed tiny declared size (below PACK_LIMITS.manifestBytes)
      },
    ]);
    expect(bombZip.byteLength).toBeLessThan(4096);

    const res = await extractPackZipManifest(bombZip);
    expect(res.ok).toBe(false);
    if (!res.ok) {
      expect(res.issue.code).toBe("ALLOCATION_BOMB");
      expect(res.issue.message).toMatch(/declared size/i);
    }
  });

  it("aborts DEFLATE ZIP bomb exceeding per-file cap even when declared size is spoofed below cap", async () => {
    const bombPlain = new Uint8Array(PACK_LIMITS.manifestBytes + 128 * 1024);
    const bombZip = buildCustomZip([
      {
        name: "tabletopcv-pack.json",
        data: bombPlain,
        method: 8,
        declaredUncompressed: PACK_LIMITS.manifestBytes, // spoofed right at cap
      },
    ]);
    expect(bombZip.byteLength).toBeLessThan(8192);

    const res = await extractPackZipManifest(bombZip);
    expect(res.ok).toBe(false);
    if (!res.ok) {
      expect(res.issue.code).toBe("BYTE_CAP_EXCEEDED");
    }
  });

  it("rejects declared uncompressed size over per-file cap and truncated DEFLATE payloads", async () => {
    const declaredTooBig = buildCustomZip([
      {
        name: "tabletopcv-pack.json",
        data: ENC.encode("{}"),
        method: 8,
        declaredUncompressed: PACK_LIMITS.manifestBytes + 1,
      },
    ]);
    const bigRes = await extractPackZipManifest(declaredTooBig);
    expect(bigRes.ok).toBe(false);
    if (!bigRes.ok) expect(bigRes.issue.code).toBe("BYTE_CAP_EXCEEDED");

    const truncated = buildCustomZip([
      {
        name: "tabletopcv-pack.json",
        data: ENC.encode("{}"),
        method: 8,
        declaredUncompressed: 100, // actual output is 2 bytes
      },
    ]);
    const truncRes = await extractPackZipManifest(truncated);
    expect(truncRes.ok).toBe(false);
    if (!truncRes.ok) expect(truncRes.issue.code).toBe("BYTE_MISMATCH");
  });

  it("catches CRC-32 corruption on both STORE and DEFLATE entries", async () => {
    for (const method of [0, 8] as const) {
      const zipBytes = buildCustomZip([
        { name: "tabletopcv-pack.json", data: ENC.encode('{"ok":true}'), method, crcOverride: 0xdeadbeef },
      ]);
      const res = await extractPackZipManifest(zipBytes);
      expect(res.ok, `method=${method}`).toBe(false);
      if (!res.ok) {
        expect(res.issue.code).toBe("ASSET_MISMATCH");
        expect(res.issue.message).toMatch(/CRC-32/i);
      }
    }
  });

  it("rejects path traversal, backslashes, absolute paths, drive letters, control chars, and nested subdirs", () => {
    const badPaths = [
      "../tabletopcv-pack.json",
      "wrap/../tabletopcv-pack.json",
      "__MACOSX/../../evil",
      "./tabletopcv-pack.json",
      "wrap//tabletopcv-pack.json",
      "wrap\\..\\tabletopcv-pack.json",
      "/tabletopcv-pack.json",
      "C:tabletopcv-pack.json",
      "bad\0name.json",
    ];
    for (const name of badPaths) {
      const zipBytes = buildCustomZip([{ name, data: ENC.encode("{}") }]);
      const res = indexPackZip(zipBytes);
      expect(res.ok, JSON.stringify(name)).toBe(false);
      if (!res.ok) expect(res.issue.code, JSON.stringify(name)).toBe("PATH_TRAVERSAL");
    }

    const nestedWithRoot = buildCustomZip([
      { name: "tabletopcv-pack.json", data: ENC.encode("{}") },
      { name: "sub/extra.json", data: ENC.encode("{}") },
    ]);
    expect(indexPackZip(nestedWithRoot).ok).toBe(false);

    const nestedWrapper = buildCustomZip([
      { name: "wrap/tabletopcv-pack.json", data: ENC.encode("{}") },
      { name: "wrap/sub/extra.json", data: ENC.encode("{}") },
    ]);
    expect(indexPackZip(nestedWrapper).ok).toBe(false);

    const twoFolders = buildCustomZip([
      { name: "alpha/tabletopcv-pack.json", data: ENC.encode("{}") },
      { name: "beta/catalog.json", data: ENC.encode("{}") },
    ]);
    expect(indexPackZip(twoFolders).ok).toBe(false);

    const mixedDepth = buildCustomZip([
      { name: "wrap/tabletopcv-pack.json", data: ENC.encode("{}") },
      { name: "catalog.json", data: ENC.encode("{}") },
    ]);
    expect(indexPackZip(mixedDepth).ok).toBe(false);
  });

  it("rejects duplicate normalized filenames, encrypted entries, symlinks, and unsupported compression methods", () => {
    const dupFlat = buildCustomZip([
      { name: "tabletopcv-pack.json", data: ENC.encode("{}") },
      { name: "tabletopcv-pack.json", data: ENC.encode("{}") },
    ]);
    const dupRes = indexPackZip(dupFlat);
    expect(dupRes.ok).toBe(false);
    if (!dupRes.ok) expect(dupRes.issue.message).toMatch(/duplicate/i);

    const encCd = buildCustomZip([{ name: "tabletopcv-pack.json", data: ENC.encode("{}"), flags: 0x0801 }]);
    expect(indexPackZip(encCd).ok).toBe(false);

    const encLfh = buildCustomZip([
      { name: "tabletopcv-pack.json", data: ENC.encode("{}"), flags: 0x0800, lfhFlags: 0x0801 },
    ]);
    expect(indexPackZip(encLfh).ok).toBe(false);

    const symlink = buildCustomZip([
      { name: "tabletopcv-pack.json", data: ENC.encode("catalog.json"), externalAttrs: (0o120777 << 16) >>> 0 },
    ]);
    const symRes = indexPackZip(symlink);
    expect(symRes.ok).toBe(false);
    if (!symRes.ok) expect(symRes.issue.code).toBe("PATH_TRAVERSAL");

    const badMethod = buildCustomZip([{ name: "tabletopcv-pack.json", data: ENC.encode("{}"), method: 12 }]);
    const methRes = indexPackZip(badMethod);
    expect(methRes.ok).toBe(false);
    if (!methRes.ok) expect(methRes.issue.message).toMatch(/compression method/i);
  });

  it("rejects ZIP64 sentinels/locator, multi-disk headers, LFH mismatches, >64 files, oversized zip, and garbage bytes", async () => {
    const zip64Count = buildCustomZip([{ name: "tabletopcv-pack.json", data: ENC.encode("{}") }], {
      totalEntriesOverride: 0xffff,
    });
    expect(indexPackZip(zip64Count).ok).toBe(false);

    const zip64Offset = buildCustomZip([{ name: "tabletopcv-pack.json", data: ENC.encode("{}") }], {
      cdOffsetOverride: 0xffffffff,
    });
    expect(indexPackZip(zip64Offset).ok).toBe(false);

    const zip64Locator = buildCustomZip([{ name: "tabletopcv-pack.json", data: ENC.encode("{}") }], {
      prependZip64Locator: true,
    });
    expect(indexPackZip(zip64Locator).ok).toBe(false);

    const multiDisk = buildCustomZip([{ name: "tabletopcv-pack.json", data: ENC.encode("{}") }], {
      diskNumber: 1,
    });
    expect(indexPackZip(multiDisk).ok).toBe(false);

    const multiDiskCd = buildCustomZip([{ name: "tabletopcv-pack.json", data: ENC.encode("{}") }], {
      cdStartDisk: 1,
    });
    expect(indexPackZip(multiDiskCd).ok).toBe(false);

    const multiDiskEntry = buildCustomZip([{ name: "tabletopcv-pack.json", data: ENC.encode("{}"), diskStart: 1 }]);
    expect(indexPackZip(multiDiskEntry).ok).toBe(false);

    const badLfhSig = buildCustomZip([{ name: "tabletopcv-pack.json", data: ENC.encode("{}"), lfhSig: 0xdeadbeef }]);
    expect(indexPackZip(badLfhSig).ok).toBe(false);

    const badLfhName = buildCustomZip([
      { name: "tabletopcv-pack.json", data: ENC.encode("{}"), lfhName: "other-pack-file.json" },
    ]);
    const nameRes = indexPackZip(badLfhName);
    expect(nameRes.ok).toBe(false);
    if (!nameRes.ok) expect(nameRes.issue.code).toBe("PATH_TRAVERSAL");

    const tooManyFiles: CustomZipEntry[] = Array.from({ length: 65 }, (_, i) => ({
      name: `file-${i}.json`,
      data: ENC.encode("{}"),
    }));
    const manyRes = indexPackZip(buildCustomZip(tooManyFiles));
    expect(manyRes.ok).toBe(false);
    if (!manyRes.ok) expect(manyRes.issue.code).toBe("ALLOCATION_BOMB");

    const tooManyDirs: CustomZipEntry[] = Array.from({ length: 129 }, (_, i) => ({
      name: `dir-${i}/`,
      data: new Uint8Array(0),
    }));
    const manyCdRes = indexPackZip(buildCustomZip(tooManyDirs));
    expect(manyCdRes.ok).toBe(false);
    if (!manyCdRes.ok) expect(manyCdRes.issue.code).toBe("ALLOCATION_BOMB");

    const smallZip = buildCustomZip([{ name: "tabletopcv-pack.json", data: ENC.encode("{}") }]);
    const overRes = indexPackZip(smallZip, { maxZipBytes: smallZip.byteLength - 1 });
    expect(overRes.ok).toBe(false);
    if (!overRes.ok) expect(overRes.issue.code).toBe("BYTE_CAP_EXCEEDED");

    const garbageRes = indexPackZip(ENC.encode("not a zip archive at all, just random bytes"));
    expect(garbageRes.ok).toBe(false);
    if (!garbageRes.ok) expect(garbageRes.issue.code).toBe("INVALID_SCHEMA");

    const tinyRes = indexPackZip(new Uint8Array(10));
    expect(tinyRes.ok).toBe(false);
    if (!tinyRes.ok) expect(tinyRes.issue.code).toBe("INVALID_SCHEMA");

    // Smoke-check direct extractZipEntry cap refusal.
    const validIdx = indexPackZip(smallZip);
    expect(validIdx.ok).toBe(true);
    if (validIdx.ok) {
      const entry = validIdx.index.entries.get("tabletopcv-pack.json")!;
      const capped = await extractZipEntry(smallZip, entry, { maxBytes: 1 });
      expect(capped.ok).toBe(false);
      if (!capped.ok) expect(capped.issue.code).toBe("BYTE_CAP_EXCEEDED");
    }
  });
});
