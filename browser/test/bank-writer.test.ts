// SPDX-License-Identifier: Apache-2.0
// Unit tests for browser-side CVBANK v1 writer, IEEE fp16 encoder, STORE-only ZIP writer,
// and `buildBrowserPack()` validation + `externalIds` passthrough.

import { describe, expect, it } from "vitest";

import { decodeFp16, parseBankBinary } from "../src/bank.js";
import {
  buildBrowserPack,
  buildZipBytes,
  crc32,
  encodeBankBinary,
  encodeFp16,
  encodeFp16Vector,
  l2NormalizeFloat32,
} from "../src/bank-writer.js";
import type { BatchEmbedder } from "../src/embedder.js";
import {
  validatePackBankBytes,
  validatePackCatalog,
  validatePackManifest,
  validatePackSpatialBytes,
} from "../src/pack.js";
import { parseSpatialIndex, SPATIAL_FORMAT_VERSION, SPATIAL_FORMAT_VERSION_V2 } from "../src/spatial/index.js";
import { SpatialStage } from "../src/spatial/stage.js";
import { sha256HexWebCrypto } from "../src/release.js";

function parseZipEntries(zip: Uint8Array): Map<string, { crc: number; bytes: Uint8Array; flags: number; method: number }> {
  const view = new DataView(zip.buffer, zip.byteOffset, zip.byteLength);
  // Locate EOCD at the end (no archive comment).
  const eocdOffset = zip.byteLength - 22;
  expect(view.getUint32(eocdOffset, true)).toBe(0x06054b50);
  const entryCount = view.getUint16(eocdOffset + 10, true);
  const centralSize = view.getUint32(eocdOffset + 12, true);
  const centralOffset = view.getUint32(eocdOffset + 16, true);
  expect(centralOffset + centralSize).toBe(eocdOffset);

  const out = new Map<string, { crc: number; bytes: Uint8Array; flags: number; method: number }>();
  const dec = new TextDecoder("utf-8", { fatal: true });
  let pos = centralOffset;
  for (let i = 0; i < entryCount; i += 1) {
    expect(view.getUint32(pos, true)).toBe(0x02014b50);
    const flags = view.getUint16(pos + 8, true);
    const method = view.getUint16(pos + 10, true);
    const crc = view.getUint32(pos + 16, true);
    const compSize = view.getUint32(pos + 20, true);
    const uncompSize = view.getUint32(pos + 24, true);
    const nameLen = view.getUint16(pos + 28, true);
    const localOffset = view.getUint32(pos + 42, true);
    const name = dec.decode(zip.subarray(pos + 46, pos + 46 + nameLen));
    expect(compSize).toBe(uncompSize);

    expect(view.getUint32(localOffset, true)).toBe(0x04034b50);
    const localNameLen = view.getUint16(localOffset + 26, true);
    const localExtraLen = view.getUint16(localOffset + 28, true);
    const dataStart = localOffset + 30 + localNameLen + localExtraLen;
    const data = zip.subarray(dataStart, dataStart + uncompSize);
    expect(crc32(data)).toBe(crc);
    out.set(name, { crc, bytes: data, flags, method });
    pos += 46 + nameLen;
  }
  return out;
}

describe("encodeFp16 & l2NormalizeFloat32", () => {
  it("encodes exact IEEE 754 binary16 bit patterns including subnormals, overflow, signed zero, and round-to-even", () => {
    expect(encodeFp16(0)).toBe(0x0000);
    expect(encodeFp16(-0)).toBe(0x8000);
    expect(encodeFp16(1)).toBe(0x3c00);
    expect(encodeFp16(-1)).toBe(0xbc00);
    expect(encodeFp16(0.5)).toBe(0x3800);
    expect(encodeFp16(65504)).toBe(0x7bff);
    expect(encodeFp16(65520)).toBe(0x7c00); // overflow -> +Inf
    expect(encodeFp16(-70000)).toBe(0xfc00); // overflow -> -Inf
    expect(encodeFp16(2 ** -24)).toBe(0x0001); // smallest positive subnormal
    expect(encodeFp16(Number.NaN) & 0x7c00).toBe(0x7c00);
    expect(encodeFp16(Number.NaN) & 0x03ff).not.toBe(0);

    // Round-to-nearest-even at halfway between 1.0 (0x3c00) and 1.0 + 2^-10 (0x3c01).
    expect(encodeFp16(1 + 2 ** -11)).toBe(0x3c00);
    // Round-to-nearest-even at halfway between 1.0 + 2^-10 (0x3c01) and 1.0 + 2^-9 (0x3c02).
    expect(encodeFp16(1 + 2 ** -10 + 2 ** -11)).toBe(0x3c02);

    const sample = new Float32Array([0.125, -0.375, 0.75, -0.0005]);
    const encoded = encodeFp16Vector(sample);
    const decoded = decodeFp16(encoded, 0, sample.length);
    for (let i = 0; i < sample.length; i += 1) {
      expect(Math.abs(decoded[i]! - sample[i]!)).toBeLessThan(1e-3);
    }
    expect(() => encodeFp16Vector([Number.NaN])).toThrow(/finite/);
    expect(() => l2NormalizeFloat32([0, 0, 0])).toThrow(/zero/);
  });
});

describe("encodeBankBinary", () => {
  it("writes CVBANK v1 bytes that round-trip identically through parseBankBinary", () => {
    const dim = 8;
    const rawVecs = new Float32Array([
      3, 4, 0, 0, 0, 0, 0, 0,
      0, 0, 1, 2, 2, 0, 0, 0,
      0, 0, 0, 0, 0, 5, 12, 0,
    ]);
    const ids = ["CARD-001", "CARD-002", "CARD-001"];
    const artVs = ["0123456789abcdef", null, "fedcba9876543210"];
    const bytes = encodeBankBinary({
      ids,
      vectors: rawVecs,
      dim,
      model: "univ-occ-v4b-soup50-dinov2-s",
      preprocessing: "dinov2_224",
      version: 3,
      game: "custom-tcg",
      locale: "en",
      tau: 0.58,
      views: 1,
      artVs,
    });

    // Magic header: CVBANK\0\x01 + u32le header length.
    expect(Array.from(bytes.subarray(0, 8))).toEqual([0x43, 0x56, 0x42, 0x41, 0x4e, 0x4b, 0x00, 0x01]);
    const headerLen = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(8, true);
    const headerText = new TextDecoder().decode(bytes.subarray(12, 12 + headerLen));
    const header = JSON.parse(headerText) as Record<string, unknown>;
    expect(header.kind).toBe("embedding-bank");
    expect(header.dtype).toBe("fp16");
    expect(header.cardCount).toBe(2);
    expect(header.entryCount).toBe(3);
    expect(header.cardIds).toEqual(ids);
    expect(header.artVs).toEqual(artVs);
    expect("entries" in header).toBe(false);
    expect(bytes.byteLength).toBe(12 + headerLen + ids.length * dim * 2);

    const parsed = parseBankBinary(bytes);
    expect(parsed).not.toBeNull();
    expect(parsed!.ids).toEqual(ids);
    expect(parsed!.dim).toBe(dim);
    expect(parsed!.version).toBe(3);
    expect(parsed!.model).toBe("univ-occ-v4b-soup50-dinov2-s");
    expect(parsed!.preprocessing).toBe("dinov2_224");
    expect(parsed!.tau).toBe(0.58);

    // Every parsed row is unit length and matches the normalized source row to fp16 tolerance.
    for (let r = 0; r < ids.length; r += 1) {
      const want = l2NormalizeFloat32(rawVecs.subarray(r * dim, (r + 1) * dim));
      let normSq = 0;
      for (let k = 0; k < dim; k += 1) {
        const got = parsed!.matrix[r * dim + k]!;
        normSq += got * got;
        expect(Math.abs(got - want[k]!)).toBeLessThan(1e-3);
      }
      expect(Math.abs(Math.sqrt(normSq) - 1)).toBeLessThan(1e-5);
    }
  });

  it("omits artVs when every entry is null and rejects invalid inputs", () => {
    const bytes = encodeBankBinary({
      ids: ["A"],
      vectors: [[1, 0, 0, 0]],
      dim: 4,
      model: "m",
      preprocessing: "dinov2_224",
      artVs: [null],
    });
    const headerLen = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(8, true);
    const header = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + headerLen))) as Record<string, unknown>;
    expect("artVs" in header).toBe(false);

    expect(() =>
      encodeBankBinary({
        ids: ["A"],
        vectors: [[1, 0, 0, 0]],
        dim: 4,
        model: "m",
        preprocessing: "dinov2_224",
        artVs: ["not-hex"],
      }),
    ).toThrow(/16 lowercase hex/);
    expect(() =>
      encodeBankBinary({ ids: [], vectors: [], dim: 4, model: "m", preprocessing: "dinov2_224" }),
    ).toThrow(/entry count/);
  });
});

describe("buildZipBytes & crc32", () => {
  it("computes the standard IEEE CRC-32 check value and emits valid deterministic STORE-only ZIP archives", () => {
    expect(crc32(new TextEncoder().encode("123456789"))).toBe(0xcbf43926);

    const enc = new TextEncoder();
    const files = [
      { name: "tabletopcv-pack.json", bytes: enc.encode('{"schemaVersion":1}\n') },
      { name: "catalog.json", bytes: enc.encode('{"cards":[{"name":"Pokémon"}]}\n') },
      { name: "bank.bin", bytes: new Uint8Array([0x43, 0x56, 0x42, 0x41, 0x4e, 0x4b, 0x00, 0x01]) },
    ];
    const zipA = buildZipBytes(files);
    const zipB = buildZipBytes(files);
    expect(zipA).toEqual(zipB);

    const parsed = parseZipEntries(zipA);
    expect([...parsed.keys()]).toEqual(["tabletopcv-pack.json", "catalog.json", "bank.bin"]);
    for (const f of files) {
      const entry = parsed.get(f.name)!;
      expect(entry.method).toBe(0);
      expect(entry.flags & 0x0800).toBe(0x0800);
      expect(entry.bytes).toEqual(f.bytes);
    }

    expect(() => buildZipBytes([{ name: "../escape.txt", bytes: new Uint8Array([1]) }])).toThrow(/unsafe/);
    expect(() =>
      buildZipBytes([
        { name: "a.txt", bytes: new Uint8Array([1]) },
        { name: "a.txt", bytes: new Uint8Array([2]) },
      ]),
    ).toThrow(/duplicate/);
  });
});

describe("buildBrowserPack", () => {
  it("embeds batches, preserves externalIds under extra, validates Pack v1, and emits a verified ZIP", async () => {
    const dim = 256;
    let callIdx = 0;
    const mockEmbedder: BatchEmbedder = {
      async embedBatch(_data, n) {
        const out = new Float32Array(n * dim);
        for (let i = 0; i < n; i += 1) {
          const axis = (callIdx * 10 + i) % dim;
          out[i * dim + axis] = 2.5;
        }
        callIdx += 1;
        return out;
      },
    };

    const progress: Array<[number, number]> = [];
    const solid = (r: number, g: number, b: number) => {
      const data = new Uint8ClampedArray(4 * 4 * 4);
      for (let i = 0; i < data.length; i += 4) {
        data[i] = r;
        data[i + 1] = g;
        data[i + 2] = b;
        data[i + 3] = 255;
      }
      return { data, width: 4, height: 4 };
    };

    const built = await buildBrowserPack({
      embedder: mockEmbedder,
      packId: "my-custom-tcg",
      displayName: "My Custom TCG",
      shortName: "Custom",
      cardFormat: "standard",
      languages: ["en"],
      batchSize: 2,
      streamMatchers: {
        twitchCategories: ["My Custom TCG"],
        youtubeTitlePatterns: ["custom tcg"],
      },
      items: [
        {
          id: "CST-001",
          name: "Solar Dragon",
          imageData: solid(200, 40, 20),
          externalIds: { scryfall: "abc-123", collector: "001" },
        },
        {
          id: "CST-002",
          name: "Lunar Fox",
          rgba: solid(40, 80, 210).data,
          width: 4,
          height: 4,
        },
        {
          id: "CST-003",
          name: "Astral Mage",
          imageData: solid(160, 120, 240),
        },
      ],
      onProgress: (done, total) => progress.push([done, total]),
    });

    expect(progress).toEqual([
      [2, 3],
      [3, 3],
    ]);
    expect(built.issues).toEqual([]);

    // Re-validate emitted bytes independently via Pack v1 validators.
    const val = validatePackManifest(built.manifest, { expectedMode: "local", modelProfile: "universal-v0.24" });
    expect(val.ok).toBe(true);
    const catRes = await validatePackCatalog(built.catalogBytes, built.manifest.catalog);
    expect(catRes.issues).toEqual([]);
    const bankIssues = await validatePackBankBytes(built.bankBytes, built.manifest.banks[0]!, {
      catalogCardIds: catRes.cardIds!,
    });
    expect(bankIssues).toEqual([]);

    // Verify externalIds landed at top-level card.externalIds (NOT card.extra.externalIds) while art stays null.
    const catalogJson = JSON.parse(new TextDecoder().decode(built.catalogBytes)) as {
      cards: Array<{ id: string; art: string | null; externalIds?: Record<string, string>; extra?: Record<string, unknown> }>;
    };
    expect(catalogJson.cards[0]!.art).toBeNull();
    expect(catalogJson.cards[0]!.externalIds).toEqual({ scryfall: "abc-123", collector: "001" });
    expect(catalogJson.cards[0]!.extra).toBeUndefined();

    // Verify ZIP entries match emitted bytes bit-for-bit.
    const zipEntries = parseZipEntries(built.zipBytes);
    expect(zipEntries.get("tabletopcv-pack.json")!.bytes).toEqual(built.manifestBytes);
    expect(zipEntries.get("catalog.json")!.bytes).toEqual(built.catalogBytes);
    expect(zipEntries.get("bank.bin")!.bytes).toEqual(built.bankBytes);
  });

  it("streams lazy loadPixels callbacks batch-by-batch instead of decoding all images up front", async () => {
    const events: string[] = [];
    const mockEmbedder: BatchEmbedder = {
      async embedBatch(_data, n) {
        events.push(`embed:${n}`);
        const out = new Float32Array(n * 256);
        for (let i = 0; i < n; i += 1) out[i * 256 + i] = 1;
        return out;
      },
    };
    const makePixels = () => ({ data: new Uint8ClampedArray(2 * 2 * 4), width: 2, height: 2 });
    const built = await buildBrowserPack({
      embedder: mockEmbedder,
      packId: "lazy-stream-test",
      displayName: "Lazy Stream Test",
      shortName: "Lazy",
      batchSize: 2,
      items: [0, 1, 2, 3].map((i) => ({
        id: `LZ-${i}`,
        name: `Card ${i}`,
        loadPixels: async () => {
          events.push(`load:${i}`);
          return makePixels();
        },
      })),
    });
    expect(built.issues).toEqual([]);
    expect(events).toEqual([
      "load:0",
      "load:1",
      "embed:2",
      "load:2",
      "load:3",
      "embed:2",
    ]);
  });

  it("rejects invalid manifest, hostile externalIds, non-finite tau, and oversized ZIP names before embedding", async () => {
    let embedCalls = 0;
    const mockEmbedder: BatchEmbedder = {
      async embedBatch(_data, n) {
        embedCalls += 1;
        return new Float32Array(n * 256);
      },
    };
    const px = { data: new Uint8ClampedArray(16), width: 2, height: 2 };

    await expect(
      buildBrowserPack({
        embedder: mockEmbedder,
        packId: "tabletopcv",
        displayName: "Reserved",
        shortName: "Res",
        items: [{ id: "A-1", name: "One", imageData: px }],
      }),
    ).rejects.toThrow(/reserved/i);

    await expect(
      buildBrowserPack({
        embedder: mockEmbedder,
        packId: "bad-ext",
        displayName: "Bad Ext",
        shortName: "Bad",
        items: [{ id: "A-1", name: "One", imageData: px, externalIds: { bad: "<script>x</script>" } }],
      }),
    ).rejects.toThrow(/externalIds/i);

    expect(embedCalls).toBe(0);

    expect(() =>
      encodeBankBinary({
        ids: ["A"],
        vectors: [[1, 0, 0, 0]],
        dim: 4,
        model: "m",
        preprocessing: "dinov2_224",
        tau: Number.NaN,
      }),
    ).toThrow(/tau/);

    expect(() =>
      buildZipBytes([{ name: "a".repeat(0x10000), bytes: new Uint8Array([1]) }]),
    ).toThrow(/65535/);
  });

  it("supports AbortSignal cancellation cleanly", async () => {
    const ac = new AbortController();
    ac.abort();
    const mockEmbedder: BatchEmbedder = {
      async embedBatch(_data, n) {
        return new Float32Array(n * 256);
      },
    };
    await expect(
      buildBrowserPack({
        embedder: mockEmbedder,
        packId: "abort-test",
        displayName: "Abort Test",
        shortName: "Abort",
        signal: ac.signal,
        items: [{ id: "A-1", name: "One", rgba: new Uint8ClampedArray(16), width: 2, height: 2 }],
      }),
    ).rejects.toThrow(/cancelled/i);
  });

  it("captures single-pass CVSPAT v2 dinov2 spatial.bin, binds bankSha256, validates, zips, and scores highest in SpatialStage", async () => {
    const dim = 256;
    const channels = 384;
    const gridH = 16;
    const gridW = 16;
    const cardMaps: Float32Array[] = [];
    for (let i = 0; i < 4; i += 1) {
      const m = new Float32Array(channels * gridH * gridW);
      let s = (4000 + i * 97) >>> 0;
      for (let k = 0; k < m.length; k += 1) {
        s = (Math.imul(1664525, s) + 1013904223) >>> 0;
        m[k] = (s / 0xffffffff) * 2 - 1;
      }
      cardMaps.push(m);
    }

    let plainCalls = 0;
    let spatialCalls = 0;
    let seen = 0;
    const spatialEmbedder: BatchEmbedder & { spatialShape: readonly [number, number, number] } = {
      spatialShape: [channels, gridH, gridW],
      async embedBatch() {
        plainCalls += 1;
        throw new Error("embedBatch must not be called when spatial single-pass runs");
      },
      async embedBatchWithSpatial(_data, n) {
        spatialCalls += 1;
        const embeddings = new Float32Array(n * dim);
        const spatial = new Float32Array(n * channels * gridH * gridW);
        for (let i = 0; i < n; i += 1) {
          embeddings[i * dim + ((seen + i) % dim)] = 1;
          spatial.set(cardMaps[seen + i]!, i * channels * gridH * gridW);
        }
        seen += n;
        return { embeddings, spatial, channels, gridH, gridW, layer: "patch_tokens" };
      },
    };

    const px = { data: new Uint8ClampedArray(16), width: 2, height: 2 };
    const built = await buildBrowserPack({
      embedder: spatialEmbedder,
      packId: "spatial-pack-test",
      displayName: "Spatial Pack Test",
      shortName: "Spatial",
      batchSize: 2,
      items: cardMaps.map((_, i) => ({
        id: `SP-${i}`,
        name: `Card ${i}`,
        imageData: px,
        artV: i === 0 ? "0123456789abcdef" : null,
      })),
    });

    expect(plainCalls).toBe(0);
    expect(spatialCalls).toBe(2);
    expect(built.spatialBytes).not.toBeNull();

    const bankRef = built.manifest.banks[0]!;
    const bankSha = await sha256HexWebCrypto(built.bankBytes.buffer.slice(built.bankBytes.byteOffset, built.bankBytes.byteOffset + built.bankBytes.byteLength) as ArrayBuffer);
    expect(bankRef.spatialPath).toBe("spatial.bin");
    expect(bankRef.spatialBytes).toBe(built.spatialBytes!.byteLength);
    expect(bankRef.spatialSha256).toBe(
      await sha256HexWebCrypto(
        built.spatialBytes!.buffer.slice(built.spatialBytes!.byteOffset, built.spatialBytes!.byteOffset + built.spatialBytes!.byteLength) as ArrayBuffer,
      ),
    );
    expect(await validatePackSpatialBytes(built.spatialBytes!, bankRef)).toEqual([]);

    const zipEntries = parseZipEntries(built.zipBytes);
    expect(zipEntries.get("spatial.bin")!.bytes).toEqual(built.spatialBytes);

    const parsed = parseSpatialIndex(built.spatialBytes!);
    expect(parsed.formatVersion).toBe(SPATIAL_FORMAT_VERSION_V2);
    expect(parsed.bankSha256).toBe(bankSha);
    expect(parsed.header.layer).toBe("patch_tokens");
    expect(parsed.stride).toBe(4608);
    expect(parsed.header.artVs).toEqual(["0123456789abcdef", null, null, null]);

    const stage = new SpatialStage(parsed);
    const ranked = [
      { cardId: "SP-0", cosine: 0.55 },
      { cardId: "SP-1", cosine: 0.55 },
      { cardId: "SP-2", cosine: 0.55 },
      { cardId: "SP-3", cosine: 0.55 },
    ];
    const verified = stage.verifyFeatures(cardMaps[2]!, ranked, 0, gridH, gridW);
    const sp2 = verified.candidates.find((c) => c.cardId === "SP-2")!;
    const others = verified.candidates.filter((c) => c.cardId !== "SP-2");
    expect(sp2.evidence).toBeGreaterThan(0.5);
    for (const other of others) {
      expect(sp2.evidence - other.evidence).toBeGreaterThan(0.4);
    }
  });

  it("handles spatial off, non-spatial fallback, 7x7 v1 fallback, required errors, and PACK_LIMITS cap", async () => {
    const px = { data: new Uint8ClampedArray(16), width: 2, height: 2 };
    const baseInput = {
      packId: "spatial-modes",
      displayName: "Spatial Modes",
      shortName: "Modes",
      items: [
        { id: "M-0", name: "Zero", imageData: px },
        { id: "M-1", name: "One", imageData: px },
      ],
    };

    // 1. spatial: "off" skips embedBatchWithSpatial completely.
    let spCalls = 0;
    let plainCalls = 0;
    const offRes = await buildBrowserPack({
      ...baseInput,
      spatial: "off",
      embedder: {
        async embedBatch(_d, n) {
          plainCalls += 1;
          const out = new Float32Array(n * 256);
          for (let i = 0; i < n; i += 1) out[i * 256 + i] = 1;
          return out;
        },
        async embedBatchWithSpatial() {
          spCalls += 1;
          throw new Error("should not be called");
        },
      },
    });
    expect(spCalls).toBe(0);
    expect(plainCalls).toBe(1);
    expect(offRes.spatialBytes).toBeNull();
    expect(offRes.manifest.banks[0]!.spatialPath).toBeUndefined();
    expect(parseZipEntries(offRes.zipBytes).has("spatial.bin")).toBe(false);

    // 2. spatialShape: null falls back cleanly in "auto" mode and throws when required: true.
    const nullShapeEmbedder: BatchEmbedder & { spatialShape: null } = {
      spatialShape: null,
      async embedBatch(_d, n) {
        const out = new Float32Array(n * 256);
        for (let i = 0; i < n; i += 1) out[i * 256 + i] = 1;
        return out;
      },
      async embedBatchWithSpatial() {
        throw new Error('recognizer model has no "spatial" output');
      },
    };
    const autoNull = await buildBrowserPack({ ...baseInput, embedder: nullShapeEmbedder });
    expect(autoNull.spatialBytes).toBeNull();
    await expect(
      buildBrowserPack({ ...baseInput, embedder: nullShapeEmbedder, spatial: { required: true } }),
    ).rejects.toThrow(/does not expose a spatial output/i);

    // 3. Mock without spatialShape that throws "has no spatial output" on batch 0 falls back seamlessly.
    let fallbackPlainCalls = 0;
    const throwingRes = await buildBrowserPack({
      ...baseInput,
      batchSize: 1,
      embedder: {
        async embedBatch(_d, n) {
          fallbackPlainCalls += 1;
          const out = new Float32Array(n * 256);
          for (let i = 0; i < n; i += 1) out[i * 256 + fallbackPlainCalls - 1] = 1;
          return out;
        },
        async embedBatchWithSpatial() {
          throw new Error('recognizer model has no "spatial" output');
        },
      },
    });
    expect(throwingRes.spatialBytes).toBeNull();
    expect(fallbackPlainCalls).toBe(2);

    // 4. Non-divisible 7x7 grid in "auto" mode falls back to single-scale CVSPAT v1 2-bit with patch_tokens threshold.
    const v1Res = await buildBrowserPack({
      ...baseInput,
      preprocessing: "full128",
      embedder: {
        spatialShape: [16, 7, 7] as const,
        async embedBatch() {
          throw new Error("should use single-pass");
        },
        async embedBatchWithSpatial(_d, n) {
          const embeddings = new Float32Array(n * 256);
          const spatial = new Float32Array(n * 16 * 49);
          for (let i = 0; i < n; i += 1) {
            embeddings[i * 256 + i] = 1;
            spatial[i * 16 * 49 + i] = 1;
          }
          return { embeddings, spatial, channels: 16, gridH: 7, gridW: 7, layer: "patch_tokens" };
        },
      } as BatchEmbedder & { spatialShape: readonly [number, number, number] },
    });
    expect(v1Res.spatialBytes).not.toBeNull();
    const parsedV1 = parseSpatialIndex(v1Res.spatialBytes!);
    expect(parsedV1.formatVersion).toBe(SPATIAL_FORMAT_VERSION);
    expect(parsedV1.bits).toBe(2);
    expect(parsedV1.gridH).toBe(7);
    expect(parsedV1.gridW).toBe(7);
    expect(parsedV1.threshold).toBe(0.05);
    expect(parsedV1.header.layer).toBe("patch_tokens");

    // 5. Incompatible explicit preset throws when required: true, skips cleanly when required is false.
    const nonDivEmbedder = {
      spatialShape: [16, 7, 7] as const,
      async embedBatch(_d: Float32Array, n: number) {
        const out = new Float32Array(n * 256);
        for (let i = 0; i < n; i += 1) out[i * 256 + i] = 1;
        return out;
      },
      async embedBatchWithSpatial() {
        throw new Error("must not call");
      },
    };
    const skippedPreset = await buildBrowserPack({
      ...baseInput,
      embedder: nonDivEmbedder,
      spatial: { preset: "dinov2" },
    });
    expect(skippedPreset.spatialBytes).toBeNull();
    await expect(
      buildBrowserPack({
        ...baseInput,
        embedder: nonDivEmbedder,
        spatial: { preset: "dinov2", required: true },
      }),
    ).rejects.toThrow(/evenly divide/i);

    // 6. Exceeding PACK_LIMITS.spatialBytes (with 0 float32 1-bit retention) skips cleanly in "auto" and throws RangeError when required: true.
    // 16x16x2048 at 2-bit = 131,072 B/card, 0 B float32 retention -> 325 cards = 42.6 MiB > 40 MiB cap.
    const capItems = Array.from({ length: 325 }, (_, i) => ({
      id: `H-${i}`,
      name: `Huge ${i}`,
      imageData: px,
    }));
    let capPlainCalls = 0;
    const cap2bEmbedder = {
      spatialShape: [2048, 16, 16] as const,
      async embedBatch(_d: Float32Array, n: number) {
        capPlainCalls += 1;
        const out = new Float32Array(n * 256);
        for (let i = 0; i < n; i += 1) out[i * 256 + (i % 256)] = 1;
        return out;
      },
      async embedBatchWithSpatial() {
        throw new Error("must skip before calling embedBatchWithSpatial");
      },
    };
    const pure2bScale = [{ gridH: 16, gridW: 16, bits: 2 as const, threshold: 0.05, weight: 1 }];
    const capAuto = await buildBrowserPack({
      ...baseInput,
      items: capItems,
      batchSize: 163,
      embedder: cap2bEmbedder,
      spatial: { scales: pure2bScale },
    });
    expect(capAuto.spatialBytes).toBeNull();
    expect(capPlainCalls).toBe(2);
    await expect(
      buildBrowserPack({
        ...baseInput,
        items: capItems,
        batchSize: 163,
        embedder: cap2bEmbedder,
        spatial: { scales: pure2bScale, required: true },
      }),
    ).rejects.toThrow(/exceeds Pack v1 cap/);

    // 7. Real runtime errors on batch 0 and missing-spatial errors on batch > 0 must NOT be swallowed in "auto" mode.
    await expect(
      buildBrowserPack({
        ...baseInput,
        batchSize: 1,
        embedder: {
          async embedBatch() {
            throw new Error("must not swallow WebGPU runtime errors");
          },
          async embedBatchWithSpatial() {
            throw new Error("WebGPU device lost");
          },
        },
      }),
    ).rejects.toThrow(/WebGPU device lost/);

    let spatialBatchCalls = 0;
    await expect(
      buildBrowserPack({
        ...baseInput,
        batchSize: 1,
        embedder: {
          async embedBatch() {
            throw new Error("must not fall back after batch 0");
          },
          async embedBatchWithSpatial(_d, n) {
            spatialBatchCalls += 1;
            if (spatialBatchCalls > 1) {
              throw new Error('recognizer model has no "spatial" output');
            }
            const embeddings = new Float32Array(n * 256);
            embeddings[0] = 1;
            const spatial = new Float32Array(n * 16 * 49);
            spatial[0] = 1;
            return { embeddings, spatial, channels: 16, gridH: 7, gridW: 7, layer: "spatial" };
          },
        },
      }),
    ).rejects.toThrow(/has no "spatial" output/);

    // 8. Non-finite spatial outputs and inconsistent layer names on batch > 0 must fail fast.
    await expect(
      buildBrowserPack({
        ...baseInput,
        batchSize: 1,
        embedder: {
          spatialShape: [16, 7, 7] as const,
          async embedBatch() {
            throw new Error("should not call");
          },
          async embedBatchWithSpatial(_d, n) {
            const embeddings = new Float32Array(n * 256);
            embeddings[0] = 1;
            const spatial = new Float32Array(n * 16 * 49);
            spatial[0] = Number.NaN;
            return { embeddings, spatial, channels: 16, gridH: 7, gridW: 7, layer: "spatial" };
          },
        } as BatchEmbedder & { spatialShape: readonly [number, number, number] },
      }),
    ).rejects.toThrow(/finite/);

    let layerBatchCalls = 0;
    await expect(
      buildBrowserPack({
        ...baseInput,
        batchSize: 1,
        embedder: {
          async embedBatch() {
            throw new Error("should not call");
          },
          async embedBatchWithSpatial(_d, n) {
            layerBatchCalls += 1;
            const embeddings = new Float32Array(n * 256);
            embeddings[0] = 1;
            const spatial = new Float32Array(n * 16 * 49);
            spatial[0] = 1;
            return {
              embeddings,
              spatial,
              channels: 16,
              gridH: 7,
              gridW: 7,
              layer: layerBatchCalls === 1 ? "spatial" : "patch_tokens",
            };
          },
        },
      }),
    ).rejects.toThrow(/layer.*changed/i);

    // 9. Auto v2 on full128 CNN spatial map uses DEFAULT_Q2_THRESHOLD (0.14) instead of DINOv2's 0.05.
    const cnnAutoRes = await buildBrowserPack({
      ...baseInput,
      preprocessing: "full128",
      embedder: {
        spatialShape: [16, 8, 8] as const,
        async embedBatch() {
          throw new Error("should use single-pass");
        },
        async embedBatchWithSpatial(_d, n) {
          const embeddings = new Float32Array(n * 256);
          const spatial = new Float32Array(n * 16 * 64);
          for (let i = 0; i < n; i += 1) {
            embeddings[i * 256 + i] = 1;
            spatial[i * 16 * 64 + i] = 1;
          }
          return { embeddings, spatial, channels: 16, gridH: 8, gridW: 8, layer: "spatial" };
        },
      } as BatchEmbedder & { spatialShape: readonly [number, number, number] },
    });
    expect(cnnAutoRes.spatialBytes).not.toBeNull();
    const parsedCnn = parseSpatialIndex(cnnAutoRes.spatialBytes!);
    expect(parsedCnn.scales[0]?.threshold).toBe(0.14);
  });
});
