// SPDX-License-Identifier: Apache-2.0
// Browser-side CVBANK v1 binary bank writer, zero-dependency STORE-only ZIP encoder, and
// Game Pack v1 builder (`buildBrowserPack`) reusing any `BatchEmbedder` (`Embedder`).
// Matches `browser/src/bank.ts` and `cardvision/core/bank_binary.py` bit-for-bit.

import {
  BANK_BINARY_VERSION,
  BANK_KIND,
  MAX_BANK_DIM,
  MAX_BANK_ENTRIES,
  MAX_BANK_HEADER_BYTES,
  MAX_BANK_PAYLOAD_BYTES,
} from "./bank.js";
import type { BatchEmbedder } from "./embedder.js";
import {
  DEFAULT_Q2_THRESHOLD,
  MAX_SPATIAL_CHANNELS,
  MAX_SPATIAL_GRID_SIDE,
  MAX_SPATIAL_HEADER_BYTES,
  MAX_SPATIAL_SCALES,
  MAX_SPATIAL_STRIDE,
  normalizeSpatialChw,
  poolSpatialCells,
  type SpatialBits,
  spatialBytesPerCard,
} from "./spatial/index.js";
import {
  assembleSpatialV1,
  assembleSpatialV2,
  DEFAULT_DINOV2_Q2_THRESHOLD,
  quantizeSpatialCards,
  quantizeSpatialDirectInto,
  type QuantizedSpatialScale,
  SPATIAL_PRESETS,
  type SpatialPresetName,
  type SpatialScaleSpec,
  validateScaleSpec,
} from "./spatial/writer.js";
import {
  PACK_LIMITS,
  PACK_SCHEMA_VERSION,
  type PackBankEntry,
  type PackCardFormat,
  type PackIssue,
  type PackManifestV1,
  type PackStreamMatchers,
  UNIVERSAL_MODEL_PROFILE,
  validatePackBankBytes,
  validatePackCatalog,
  validatePackManifest,
  validatePackSpatialBytes,
} from "./pack.js";
import { PREPROCESSING, type PreprocessingId, toContractTensor } from "./preprocess.js";
import { externalIdsError, sha256HexWebCrypto } from "./release.js";

const BANK_MAGIC_PREFIX = [0x43, 0x56, 0x42, 0x41, 0x4e, 0x4b, 0x00] as const;
const ART_VERSION_RE = /^[0-9a-f]{16}$/;
const DEFAULT_RECOGNIZER_ID = "univ-occ-v4b-soup50-dinov2-s";
const DEFAULT_PREPROCESSING: PreprocessingId = "dinov2_224";
const DEFAULT_DIM = 256;
const DEFAULT_BATCH_SIZE = 8;
/** Cap on retained float32 pooled patch buffers for 1-bit global median computation (256 MiB). */
const MAX_SPATIAL_FLOAT32_RETENTION_BYTES = 256 * 1024 * 1024;
const NO_SPATIAL_ERROR_RE = /has no "?(?:spatial|patch_tokens)"? output|does not expose a spatial output/i;

// Reusable scratch buffers for IEEE 754 float32 -> binary16 conversion.
const FLOAT_SCRATCH = new Float32Array(1);
const WORD_SCRATCH = new Uint32Array(FLOAT_SCRATCH.buffer);

/** Convert one IEEE 754 float32 number to its nearest-even little-endian binary16 bit pattern (uint16). */
export function encodeFp16(value: number): number {
  FLOAT_SCRATCH[0] = value;
  const bits = WORD_SCRATCH[0]!;
  const sign = (bits >>> 16) & 0x8000;
  const exp = (bits >>> 23) & 0xff;
  const mant = bits & 0x007fffff;

  if (exp === 0xff) {
    // NaN keeps a quiet payload; Infinity stays signed Infinity.
    return mant ? sign | 0x7e00 : sign | 0x7c00;
  }

  const halfExp = exp - 127 + 15;
  if (halfExp >= 0x1f) {
    return sign | 0x7c00;
  }
  if (halfExp <= 0) {
    if (halfExp < -10) return sign;
    const shift = 14 - halfExp;
    const sub = mant | 0x00800000;
    const half = sub >>> shift;
    const rem = sub & ((1 << shift) - 1);
    const halfway = 1 << (shift - 1);
    const roundUp = rem > halfway || (rem === halfway && (half & 1) === 1);
    return sign | (half + (roundUp ? 1 : 0));
  }

  const halfMant = mant >>> 13;
  const rem = mant & 0x1fff;
  const roundUp = rem > 0x1000 || (rem === 0x1000 && (halfMant & 1) === 1);
  const rounded = (halfExp << 10) | halfMant;
  return sign | (rounded + (roundUp ? 1 : 0));
}

/** Scale a finite non-zero vector to unit L2 length in float32. */
export function l2NormalizeFloat32(vec: Float32Array | readonly number[]): Float32Array {
  const n = vec.length;
  if (n === 0) throw new RangeError("cannot normalize an empty vector");
  let sumSq = 0;
  for (let i = 0; i < n; i += 1) {
    const v = vec[i]!;
    if (!Number.isFinite(v)) throw new RangeError(`vector element ${i} is not finite`);
    sumSq += v * v;
  }
  const norm = Math.sqrt(sumSq);
  if (!(norm > 0) || !Number.isFinite(norm)) throw new RangeError("cannot normalize a zero or non-finite vector");
  const out = new Float32Array(n);
  for (let i = 0; i < n; i += 1) out[i] = vec[i]! / norm;
  return out;
}

/** Encode one vector as little-endian IEEE 754 fp16 bytes (rejecting NaN/Infinity). */
export function encodeFp16Vector(vec: Float32Array | readonly number[]): Uint8Array {
  const out = new Uint8Array(vec.length * 2);
  for (let i = 0; i < vec.length; i += 1) {
    const v = vec[i]!;
    if (!Number.isFinite(v)) throw new RangeError(`vector element ${i} is not finite`);
    const h = encodeFp16(v);
    out[i * 2] = h & 0xff;
    out[i * 2 + 1] = (h >>> 8) & 0xff;
  }
  return out;
}

export interface EncodeBankBinaryInput {
  /** Card ID per row, in row order. */
  readonly ids: readonly string[];
  /** Row-major float32 matrix of length `ids.length * dim` (or array of rows). */
  readonly vectors: Float32Array | readonly (Float32Array | readonly number[])[];
  /** Embedding dimension per row. */
  readonly dim: number;
  /** Recognizer identifier recorded in `header.model`. */
  readonly model: string;
  /** Preprocessing contract id recorded in `header.preprocessing`. */
  readonly preprocessing: PreprocessingId;
  /** Bank version integer (positive, default `1`). */
  readonly version?: number;
  /** Optional game slug recorded in the header. */
  readonly game?: string;
  /** Optional BCP-47 locale tag recorded in the header. */
  readonly locale?: string;
  /** Optional accept threshold recorded in the header. */
  readonly tau?: number;
  /** Optional view count metadata recorded in the header. */
  readonly views?: number;
  /** Optional aggregation label recorded in the header (default `"mean"`). */
  readonly aggregation?: string;
  /** Optional 16-hex `artV` per row (omitted when all entries are null/undefined). */
  readonly artVs?: readonly (string | null | undefined)[];
  /** Whether to L2-normalize each row before fp16 encoding (default `true`). */
  readonly normalize?: boolean;
}

/** Encode an embedding bank as exact `CVBANK` v1 binary bytes (`parseBankBinary` / Python compatible). */
export function encodeBankBinary(input: EncodeBankBinaryInput): Uint8Array {
  const { ids, dim, model, preprocessing } = input;
  if (!Number.isInteger(dim) || dim <= 0 || dim > MAX_BANK_DIM) {
    throw new RangeError(`bank dim ${dim} must be an integer in 1..${MAX_BANK_DIM}`);
  }
  if (ids.length === 0 || ids.length > MAX_BANK_ENTRIES) {
    throw new RangeError(`bank entry count ${ids.length} must be in 1..${MAX_BANK_ENTRIES}`);
  }
  if (typeof model !== "string" || model.trim().length === 0) {
    throw new TypeError("bank model must be a non-empty string");
  }
  const version = input.version ?? 1;
  if (!Number.isInteger(version) || version <= 0) {
    throw new RangeError(`bank version ${version} must be a positive integer`);
  }
  if (input.tau !== undefined && !Number.isFinite(input.tau)) {
    throw new RangeError(`bank tau ${String(input.tau)} must be a finite number`);
  }
  const payloadBytes = ids.length * dim * 2;
  if (payloadBytes > MAX_BANK_PAYLOAD_BYTES) {
    throw new RangeError(`bank payload ${payloadBytes} bytes exceeds maximum ${MAX_BANK_PAYLOAD_BYTES}`);
  }
  const isFlat = input.vectors instanceof Float32Array;
  if (isFlat) {
    if (input.vectors.length !== ids.length * dim) {
      throw new RangeError(`flat vector buffer length ${input.vectors.length} != ${ids.length} * ${dim}`);
    }
  } else if (input.vectors.length !== ids.length) {
    throw new RangeError(`vector row count ${input.vectors.length} != ${ids.length} ids`);
  }
  if (input.artVs !== undefined && input.artVs.length !== ids.length) {
    throw new RangeError(`artVs length ${input.artVs.length} != ${ids.length} ids`);
  }

  let normalizedArtVs: (string | null)[] | undefined;
  if (input.artVs !== undefined) {
    let anyPresent = false;
    normalizedArtVs = input.artVs.map((val, i) => {
      if (val === null || val === undefined) return null;
      if (!ART_VERSION_RE.test(val)) {
        throw new RangeError(`artVs[${i}] (${JSON.stringify(val)}) must be 16 lowercase hex digits`);
      }
      anyPresent = true;
      return val;
    });
    if (!anyPresent) normalizedArtVs = undefined;
  }

  const contract = PREPROCESSING[preprocessing];
  const headerObj: Record<string, unknown> = {
    schemaVersion: 1,
    kind: BANK_KIND,
    ...(input.game !== undefined ? { game: input.game } : {}),
    ...(input.locale !== undefined ? { locale: input.locale } : {}),
    version,
    model,
    dim,
    dtype: "fp16",
    preprocessing: contract,
    centerMask: contract.centerMask,
    ...(input.tau !== undefined ? { tau: input.tau } : {}),
    ...(input.views !== undefined ? { views: input.views } : {}),
    aggregation: input.aggregation ?? "mean",
    cardCount: new Set(ids).size,
    entryCount: ids.length,
    cardIds: [...ids],
    ...(normalizedArtVs !== undefined ? { artVs: normalizedArtVs } : {}),
  };

  const headerBytes = new TextEncoder().encode(JSON.stringify(headerObj));
  if (headerBytes.byteLength > MAX_BANK_HEADER_BYTES) {
    throw new RangeError(`bank header ${headerBytes.byteLength} bytes exceeds maximum ${MAX_BANK_HEADER_BYTES}`);
  }

  const totalBytes = BANK_MAGIC_PREFIX.length + 1 + 4 + headerBytes.byteLength + payloadBytes;
  const out = new Uint8Array(totalBytes);
  for (let i = 0; i < BANK_MAGIC_PREFIX.length; i += 1) out[i] = BANK_MAGIC_PREFIX[i]!;
  out[BANK_MAGIC_PREFIX.length] = BANK_BINARY_VERSION;
  new DataView(out.buffer, out.byteOffset, out.byteLength).setUint32(BANK_MAGIC_PREFIX.length + 1, headerBytes.byteLength, true);
  out.set(headerBytes, BANK_MAGIC_PREFIX.length + 1 + 4);

  const normalize = input.normalize !== false;
  let offset = BANK_MAGIC_PREFIX.length + 1 + 4 + headerBytes.byteLength;
  for (let i = 0; i < ids.length; i += 1) {
    const rawRow = isFlat
      ? input.vectors.subarray(i * dim, (i + 1) * dim)
      : input.vectors[i]!;
    if (rawRow.length !== dim) {
      throw new RangeError(`row ${i} has length ${rawRow.length}, expected ${dim}`);
    }
    const row = normalize ? l2NormalizeFloat32(rawRow) : rawRow;
    for (let k = 0; k < dim; k += 1) {
      const v = row[k]!;
      if (!Number.isFinite(v)) throw new RangeError(`row ${i} element ${k} is not finite`);
      const h = encodeFp16(v);
      out[offset] = h & 0xff;
      out[offset + 1] = (h >>> 8) & 0xff;
      offset += 2;
    }
  }
  return out;
}

// IEEE CRC-32 lookup table (polynomial 0xEDB88320).
const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i += 1) {
    let c = i;
    for (let j = 0; j < 8; j += 1) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

/** Standard IEEE CRC-32 checksum returned as an unsigned 32-bit integer. */
export function crc32(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.length; i += 1) {
    crc = CRC32_TABLE[(crc ^ bytes[i]!) & 0xff]! ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

export interface ZipEntryInput {
  /** Flat or forward-slash relative path inside the archive (no leading slash, no `..`, no backslashes). */
  readonly name: string;
  readonly bytes: Uint8Array;
}

const DOS_EPOCH_TIME = 0x0000;
const DOS_EPOCH_DATE = 0x0021; // 1980-01-01
const ZIP_UTF8_FLAG = 0x0800;

function validateZipEntryName(name: string): void {
  if (typeof name !== "string" || name.length === 0) {
    throw new TypeError("ZIP entry name must be a non-empty string");
  }
  if (name.startsWith("/") || name.includes("\\") || name.includes("\0")) {
    throw new RangeError(`unsafe ZIP entry name: ${JSON.stringify(name)}`);
  }
  for (const seg of name.split("/")) {
    if (!seg || seg === "." || seg === "..") {
      throw new RangeError(`unsafe ZIP entry path segment in ${JSON.stringify(name)}`);
    }
  }
}

/** Build a deterministic, zero-dependency STORE-only (uncompressed) ZIP archive with UTF-8 filenames and CRC-32. */
export function buildZipBytes(entries: readonly ZipEntryInput[]): Uint8Array {
  if (entries.length >= 0xffff) {
    throw new RangeError(`ZIP entry count ${entries.length} exceeds ZIP32 uint16 limit (65534)`);
  }
  const enc = new TextEncoder();
  const seen = new Set<string>();
  const prepared = entries.map((entry) => {
    validateZipEntryName(entry.name);
    if (seen.has(entry.name)) {
      throw new RangeError(`duplicate ZIP entry name: ${JSON.stringify(entry.name)}`);
    }
    seen.add(entry.name);
    const nameBytes = enc.encode(entry.name);
    if (nameBytes.byteLength > 0xffff) {
      throw new RangeError(`ZIP entry name length ${nameBytes.byteLength} exceeds ZIP32 uint16 limit (65535)`);
    }
    const size = entry.bytes.byteLength;
    if (size > 0xffffffff) {
      throw new RangeError(`ZIP entry ${JSON.stringify(entry.name)} exceeds 4 GiB ZIP32 limit`);
    }
    return { nameBytes, data: entry.bytes, crc: crc32(entry.bytes), size };
  });

  let localTotal = 0;
  let centralTotal = 0;
  for (const item of prepared) {
    localTotal += 30 + item.nameBytes.byteLength + item.size;
    centralTotal += 46 + item.nameBytes.byteLength;
  }
  const totalBytes = localTotal + centralTotal + 22;
  if (totalBytes > 0xffffffff) {
    throw new RangeError("ZIP archive exceeds 4 GiB ZIP32 limit");
  }

  const out = new Uint8Array(totalBytes);
  const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
  const offsets: number[] = [];

  let pos = 0;
  for (const item of prepared) {
    offsets.push(pos);
    // Local file header (30 bytes + name).
    view.setUint32(pos, 0x04034b50, true);
    view.setUint16(pos + 4, 20, true); // version needed to extract (2.0)
    view.setUint16(pos + 6, ZIP_UTF8_FLAG, true);
    view.setUint16(pos + 8, 0, true); // method: STORE
    view.setUint16(pos + 10, DOS_EPOCH_TIME, true);
    view.setUint16(pos + 12, DOS_EPOCH_DATE, true);
    view.setUint32(pos + 14, item.crc, true);
    view.setUint32(pos + 18, item.size, true);
    view.setUint32(pos + 22, item.size, true);
    view.setUint16(pos + 26, item.nameBytes.byteLength, true);
    view.setUint16(pos + 28, 0, true);
    out.set(item.nameBytes, pos + 30);
    pos += 30 + item.nameBytes.byteLength;
    out.set(item.data, pos);
    pos += item.size;
  }

  const centralStart = pos;
  for (let i = 0; i < prepared.length; i += 1) {
    const item = prepared[i]!;
    view.setUint32(pos, 0x02014b50, true);
    view.setUint16(pos + 4, 20, true); // version made by
    view.setUint16(pos + 6, 20, true); // version needed
    view.setUint16(pos + 8, ZIP_UTF8_FLAG, true);
    view.setUint16(pos + 10, 0, true); // method: STORE
    view.setUint16(pos + 12, DOS_EPOCH_TIME, true);
    view.setUint16(pos + 14, DOS_EPOCH_DATE, true);
    view.setUint32(pos + 16, item.crc, true);
    view.setUint32(pos + 20, item.size, true);
    view.setUint32(pos + 24, item.size, true);
    view.setUint16(pos + 28, item.nameBytes.byteLength, true);
    view.setUint16(pos + 30, 0, true); // extra length
    view.setUint16(pos + 32, 0, true); // comment length
    view.setUint16(pos + 34, 0, true); // disk start
    view.setUint16(pos + 36, 0, true); // internal attrs
    view.setUint32(pos + 38, 0, true); // external attrs
    view.setUint32(pos + 42, offsets[i]!, true);
    out.set(item.nameBytes, pos + 46);
    pos += 46 + item.nameBytes.byteLength;
  }

  const centralSize = pos - centralStart;
  view.setUint32(pos, 0x06054b50, true);
  view.setUint16(pos + 4, 0, true);
  view.setUint16(pos + 6, 0, true);
  view.setUint16(pos + 8, prepared.length, true);
  view.setUint16(pos + 10, prepared.length, true);
  view.setUint32(pos + 12, centralSize, true);
  view.setUint32(pos + 16, centralStart, true);
  view.setUint16(pos + 20, 0, true);
  return out;
}

export interface RgbaImagePixels {
  readonly data: Uint8ClampedArray | Uint8Array;
  readonly width: number;
  readonly height: number;
}

export interface BrowserPackItem {
  readonly id: string;
  readonly name: string;
  /** Lazy per-item RGBA decoder invoked batch-by-batch so large folders avoid OOM. */
  readonly loadPixels?: () => Promise<RgbaImagePixels>;
  /** Standard `ImageData` (or `{ data, width, height }`). Provide `loadPixels`, `imageData`, or `rgba` + `width` + `height`. */
  readonly imageData?: RgbaImagePixels;
  readonly rgba?: Uint8ClampedArray | Uint8Array;
  readonly width?: number;
  readonly height?: number;
  readonly printingOf?: string | null;
  readonly artV?: string | null;
  /** Optional external catalog identifiers emitted at top-level `card.externalIds`. */
  readonly externalIds?: Readonly<Record<string, string>>;
  /** Optional extra card metadata preserved under `card.extra`. */
  readonly extra?: Readonly<Record<string, unknown>>;
}

export interface BrowserPackSpatialOptions {
  readonly preset?: SpatialPresetName;
  readonly scales?: readonly SpatialScaleSpec[];
  readonly layer?: string;
  readonly required?: boolean;
}

export interface BuildBrowserPackInput {
  readonly embedder: BatchEmbedder;
  readonly items: readonly BrowserPackItem[];
  readonly packId: string;
  readonly displayName: string;
  readonly shortName: string;
  readonly version?: string;
  readonly cardFormat?: PackCardFormat;
  readonly languages?: readonly string[];
  readonly license?: string;
  readonly homepage?: string | null;
  readonly modelProfile?: string;
  readonly recognizerId?: string;
  readonly dim?: number;
  readonly preprocessing?: PreprocessingId;
  readonly acceptTau?: number;
  readonly acceptDelta?: number;
  readonly rotationRetry?: boolean;
  readonly streamMatchers?: PackStreamMatchers;
  readonly batchSize?: number;
  /** Optional `spatial.bin` generation mode (default `"auto"`). */
  readonly spatial?: "auto" | "off" | BrowserPackSpatialOptions;
  readonly onProgress?: (done: number, total: number, elapsedMs: number) => void;
  readonly signal?: AbortSignal;
  readonly digestSha256Hex?: (buf: ArrayBuffer) => Promise<string>;
}

export interface BuiltBrowserPack {
  readonly manifest: PackManifestV1;
  readonly manifestBytes: Uint8Array;
  readonly catalogBytes: Uint8Array;
  readonly bankBytes: Uint8Array;
  readonly spatialBytes: Uint8Array | null;
  readonly zipBytes: Uint8Array;
  readonly issues: readonly PackIssue[];
}

interface NormalizedSpatialOption {
  readonly enabled: boolean;
  readonly required: boolean;
  readonly explicitScales: readonly { gridH: number; gridW: number; bits: SpatialBits; threshold: number; weight: number }[] | null;
  readonly layer?: string;
}

interface SpatialScaleAccumulator {
  readonly gridH: number;
  readonly gridW: number;
  readonly bits: SpatialBits;
  readonly threshold: number;
  readonly weight: number;
  readonly stride: number;
  packed: Uint8Array | null;
  float32: Float32Array | null;
}

interface SpatialCapturePlan {
  readonly mode: "v1" | "v2";
  readonly channels: number;
  readonly gridH: number;
  readonly gridW: number;
  readonly layer: string;
  readonly scales: SpatialScaleAccumulator[];
}

function normalizeSpatialOption(raw: BuildBrowserPackInput["spatial"]): NormalizedSpatialOption {
  if (raw === undefined || raw === "auto") {
    return { enabled: true, required: false, explicitScales: null };
  }
  if (raw === "off") {
    return { enabled: false, required: false, explicitScales: null };
  }
  if (raw.preset !== undefined && raw.scales !== undefined) {
    throw new TypeError("spatial option accepts either preset or scales, not both");
  }
  let explicitScales: NormalizedSpatialOption["explicitScales"] = null;
  if (raw.preset !== undefined) {
    if (!Object.hasOwn(SPATIAL_PRESETS, raw.preset)) {
      throw new RangeError(`unknown spatial preset ${JSON.stringify(raw.preset)}`);
    }
    explicitScales = SPATIAL_PRESETS[raw.preset].map((sc) => validateScaleSpec(sc));
  } else if (raw.scales !== undefined) {
    if (raw.scales.length === 0 || raw.scales.length > MAX_SPATIAL_SCALES) {
      throw new RangeError(`spatial scales count ${raw.scales.length} must be in 1..${MAX_SPATIAL_SCALES}`);
    }
    explicitScales = raw.scales.map((sc) => validateScaleSpec(sc));
  }
  if (raw.layer !== undefined && (typeof raw.layer !== "string" || raw.layer.length === 0)) {
    throw new TypeError("spatial.layer must be a non-empty string when provided");
  }
  return {
    enabled: true,
    required: raw.required === true,
    explicitScales,
    ...(raw.layer !== undefined ? { layer: raw.layer } : {}),
  };
}

function estimateSpatialHeaderBytes(
  cardIds: readonly string[],
  scales: readonly { bits: SpatialBits; channels: number }[],
  artVs: readonly (string | null)[],
): number {
  const enc = new TextEncoder();
  let bytes = 512;
  for (let i = 0; i < cardIds.length; i += 1) {
    bytes += enc.encode(cardIds[i]!).byteLength + 3;
    if (artVs[i] !== null) bytes += enc.encode(artVs[i]!).byteLength + 3;
  }
  for (const sc of scales) {
    bytes += 128;
    if (sc.bits === 1) bytes += sc.channels * 12;
  }
  return bytes;
}

function planSpatialCapture(
  shape: readonly [number, number, number],
  cardIds: readonly string[],
  artVs: readonly (string | null)[],
  layer: string,
  opt: NormalizedSpatialOption,
  preprocessing: PreprocessingId,
): SpatialCapturePlan | null {
  const [channels, gridH, gridW] = shape;
  const failOrSkip = (err: Error): null => {
    if (opt.required) throw err;
    return null;
  };
  if (
    !Number.isInteger(channels) ||
    channels <= 0 ||
    channels > MAX_SPATIAL_CHANNELS ||
    !Number.isInteger(gridH) ||
    gridH <= 0 ||
    gridH > MAX_SPATIAL_GRID_SIDE ||
    !Number.isInteger(gridW) ||
    gridW <= 0 ||
    gridW > MAX_SPATIAL_GRID_SIDE
  ) {
    return failOrSkip(new RangeError(`invalid recognizer spatial shape [${shape.join(", ")}]`));
  }

  let mode: "v1" | "v2";
  let specs: { gridH: number; gridW: number; bits: SpatialBits; threshold: number; weight: number }[];
  if (opt.explicitScales !== null) {
    mode = "v2";
    specs = [];
    for (const sc of opt.explicitScales) {
      if (gridH % sc.gridH !== 0 || gridW % sc.gridW !== 0) {
        return failOrSkip(
          new RangeError(`spatial scale ${sc.gridH}x${sc.gridW} does not evenly divide recognizer grid ${gridH}x${gridW}`),
        );
      }
      if (sc.bits === 2 && channels % 4 !== 0) {
        return failOrSkip(new RangeError(`2-bit spatial scale requires channels divisible by 4, got ${channels}`));
      }
      if (sc.bits === 1 && channels % 8 !== 0) {
        return failOrSkip(new RangeError(`1-bit spatial scale requires channels divisible by 8, got ${channels}`));
      }
      specs.push({ ...sc });
    }
  } else if (gridH % 8 === 0 && gridW % 8 === 0 && channels % 8 === 0) {
    mode = "v2";
    const autoThreshold =
      layer === "patch_tokens" || preprocessing === "dinov2_224"
        ? DEFAULT_DINOV2_Q2_THRESHOLD
        : DEFAULT_Q2_THRESHOLD;
    specs = SPATIAL_PRESETS.dinov2.map((sc) =>
      validateScaleSpec({ ...sc, threshold: autoThreshold }),
    );
  } else if (channels % 4 === 0) {
    mode = "v1";
    const threshold =
      layer === "patch_tokens" || preprocessing === "dinov2_224"
        ? DEFAULT_DINOV2_Q2_THRESHOLD
        : DEFAULT_Q2_THRESHOLD;
    specs = [{ gridH, gridW, bits: 2, threshold, weight: 1 }];
  } else {
    return failOrSkip(
      new RangeError(`recognizer spatial shape [${shape.join(", ")}] is incompatible with 1-bit or 2-bit spatial packing`),
    );
  }

  const total = cardIds.length;
  let cardStride = 0;
  let float32Bytes = 0;
  const strides: number[] = [];
  for (const sc of specs) {
    const stride = spatialBytesPerCard(sc.gridH, sc.gridW, channels, sc.bits);
    if (stride > MAX_SPATIAL_STRIDE) {
      return failOrSkip(new RangeError(`spatial scale stride ${stride} exceeds maximum ${MAX_SPATIAL_STRIDE}`));
    }
    cardStride += stride;
    if (cardStride > MAX_SPATIAL_STRIDE) {
      return failOrSkip(new RangeError(`spatial card stride ${cardStride} exceeds maximum ${MAX_SPATIAL_STRIDE}`));
    }
    strides.push(stride);
    if (sc.bits === 1) {
      float32Bytes += total * sc.gridH * sc.gridW * channels * 4;
    }
  }

  const headerEst = estimateSpatialHeaderBytes(
    cardIds,
    specs.map((sc) => ({ bits: sc.bits, channels })),
    artVs,
  );
  if (headerEst > MAX_SPATIAL_HEADER_BYTES) {
    return failOrSkip(
      new RangeError(`estimated spatial.bin header ${headerEst} bytes exceeds maximum ${MAX_SPATIAL_HEADER_BYTES}`),
    );
  }
  const totalBytesEst = total * cardStride + headerEst;
  if (totalBytesEst > PACK_LIMITS.spatialBytes) {
    return failOrSkip(
      new RangeError(`estimated spatial.bin size ${totalBytesEst} bytes exceeds Pack v1 cap ${PACK_LIMITS.spatialBytes}`),
    );
  }
  if (float32Bytes > MAX_SPATIAL_FLOAT32_RETENTION_BYTES) {
    return failOrSkip(
      new RangeError(`1-bit spatial median buffer ${float32Bytes} bytes exceeds safe cap ${MAX_SPATIAL_FLOAT32_RETENTION_BYTES}`),
    );
  }

  const scales: SpatialScaleAccumulator[] = specs.map((sc, i) => {
    const stride = strides[i]!;
    if (sc.bits === 1) {
      return {
        ...sc,
        stride,
        packed: null,
        float32: new Float32Array(total * sc.gridH * sc.gridW * channels),
      };
    }
    return {
      ...sc,
      stride,
      packed: new Uint8Array(total * stride),
      float32: null,
    };
  });

  return { mode, channels, gridH, gridW, layer, scales };
}

function recordSpatialBatch(
  plan: SpatialCapturePlan,
  spatialData: Float32Array,
  count: number,
  startIdx: number,
): void {
  const { channels, gridH, gridW } = plan;
  const cropStride = channels * gridH * gridW;
  if (spatialData.length !== count * cropStride) {
    throw new Error(`embedder returned ${spatialData.length} spatial floats for ${count} cards (expected ${count * cropStride})`);
  }
  for (let i = 0; i < spatialData.length; i += 1) {
    if (!Number.isFinite(spatialData[i]!)) {
      throw new RangeError(`embedder returned non-finite spatial feature at index ${i}`);
    }
  }
  for (let j = 0; j < count; j += 1) {
    const cells = normalizeSpatialChw(spatialData, channels, gridH, gridW, j * cropStride);
    const cardIdx = startIdx + j;
    for (const slot of plan.scales) {
      const pooled = poolSpatialCells(cells, gridH, gridW, slot.gridH, slot.gridW, channels);
      if (slot.bits === 1) {
        const cellVals = slot.gridH * slot.gridW * channels;
        slot.float32!.set(pooled, cardIdx * cellVals);
      } else {
        quantizeSpatialDirectInto(
          pooled,
          slot.gridH * slot.gridW,
          channels,
          slot.bits,
          slot.threshold,
          slot.packed!,
          cardIdx * slot.stride,
        );
      }
    }
  }
}

function toArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  if (bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength && bytes.buffer instanceof ArrayBuffer) {
    return bytes.buffer;
  }
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return copy.buffer;
}

async function resolveItemPixels(item: BrowserPackItem, index: number): Promise<RgbaImagePixels> {
  const src = item.loadPixels
    ? await item.loadPixels()
    : (item.imageData ?? (item.rgba !== undefined && item.width !== undefined && item.height !== undefined
        ? { data: item.rgba, width: item.width, height: item.height }
        : null));
  if (!src) {
    throw new TypeError(`pack item ${index} (${JSON.stringify(item.id)}) needs loadPixels, imageData, or rgba+width+height`);
  }
  if (!Number.isInteger(src.width) || !Number.isInteger(src.height) || src.width <= 0 || src.height <= 0) {
    throw new RangeError(`pack item ${index} (${JSON.stringify(item.id)}) has invalid dimensions ${src.width}x${src.height}`);
  }
  if (src.data.length !== src.width * src.height * 4) {
    throw new RangeError(`pack item ${index} (${JSON.stringify(item.id)}) RGBA length ${src.data.length} != ${src.width * src.height * 4}`);
  }
  return src;
}

/**
 * Embed a list of card images locally with `embedder`, encode a verified `CVBANK` v1 `bank.bin`,
 * emit `catalog.json` + local `tabletopcv-pack.json`, validate all three with the Pack v1 rules,
 * and bundle them into a deterministic STORE-only `.zip`.
 */
export async function buildBrowserPack(input: BuildBrowserPackInput): Promise<BuiltBrowserPack> {
  if (input.items.length === 0) {
    throw new RangeError("cannot build a pack with zero cards");
  }
  const preprocessing = input.preprocessing ?? DEFAULT_PREPROCESSING;
  const contract = PREPROCESSING[preprocessing];
  const dim = input.dim ?? DEFAULT_DIM;
  const recognizerId = input.recognizerId ?? DEFAULT_RECOGNIZER_ID;
  const modelProfile = input.modelProfile ?? UNIVERSAL_MODEL_PROFILE;
  const batchSize = Math.max(1, Math.floor(input.batchSize ?? DEFAULT_BATCH_SIZE));
  const digest = input.digestSha256Hex ?? sha256HexWebCrypto;
  const languages = input.languages && input.languages.length > 0 ? [...input.languages] : ["en"];
  const locale = languages[0]!;
  const acceptTau = input.acceptTau ?? 0.56;
  const acceptDelta = input.acceptDelta ?? 0.05;
  const rotationRetry = input.rotationRetry ?? true;
  const cardFormat = input.cardFormat ?? "standard";
  const license = input.license ?? "Apache-2.0";
  const homepage = input.homepage ?? null;
  const streamMatchers: PackStreamMatchers = input.streamMatchers ?? {
    twitchCategories: [],
    youtubeTitlePatterns: [],
  };
  const spatialOpt = normalizeSpatialOption(input.spatial);

  // Pre-flight manifest validation before running expensive GPU/WASM embedding batches.
  const preflightSha = "0".repeat(64);
  const preflightManifest: PackManifestV1 = {
    schemaVersion: PACK_SCHEMA_VERSION,
    packId: input.packId,
    displayName: input.displayName,
    shortName: input.shortName,
    version: input.version ?? `1.0.0+${preflightSha.slice(0, 8)}`,
    cardFormat,
    languages,
    catalog: {
      path: "catalog.json",
      sha256: preflightSha,
      bytes: 1,
      cardCount: input.items.length,
    },
    banks: [
      {
        modelProfile,
        recognizerId,
        dim,
        path: "bank.bin",
        sha256: preflightSha,
        bytes: 1,
        acceptTau,
        acceptDelta,
        rotationRetry,
      },
    ],
    art: { mode: "namesOnly" },
    streamMatchers,
    homepage,
    license,
  };
  const preflightCheck = validatePackManifest(preflightManifest, {
    expectedMode: "local",
    modelProfile,
  });
  if (!preflightCheck.ok) {
    const summary = preflightCheck.issues.map((i) => `${i.code} at ${i.path}: ${i.message}`).join("; ");
    throw new Error(`Invalid pack manifest before embedding: ${summary}`);
  }

  // Validate unique non-empty ids and top-level externalIds up front before embedding.
  const seenIds = new Set<string>();
  const catalogCards = input.items.map((item, i) => {
    const id = item.id.trim();
    const name = item.name.trim();
    if (!id) throw new TypeError(`pack item ${i} has an empty id`);
    if (!name) throw new TypeError(`pack item ${i} (${JSON.stringify(id)}) has an empty name`);
    if (seenIds.has(id)) throw new RangeError(`duplicate card id ${JSON.stringify(id)}`);
    seenIds.add(id);
    const hasExt = item.externalIds !== undefined && Object.keys(item.externalIds).length > 0;
    if (hasExt) {
      const extErr = externalIdsError(item.externalIds, `pack item ${i} (${JSON.stringify(id)})`);
      if (extErr !== null) throw new Error(extErr);
      for (const [extKey, extVal] of Object.entries(item.externalIds!)) {
        if (/[<>]|\b(?:javascript|vbscript|data)\s*:/i.test(extVal)) {
          throw new Error(`pack item ${i} (${JSON.stringify(id)}): externalIds.${extKey} contains forbidden markup or URI scheme`);
        }
      }
    }
    return {
      id,
      name,
      art: null as null,
      printingOf: item.printingOf ?? null,
      ...(hasExt ? { externalIds: { ...item.externalIds } } : {}),
      ...(item.extra !== undefined ? { extra: { ...item.extra } } : {}),
    };
  });

  const startedAt = typeof performance !== "undefined" ? performance.now() : Date.now();
  const nowMs = () => (typeof performance !== "undefined" ? performance.now() : Date.now()) - startedAt;

  const total = input.items.length;
  const plane = 3 * contract.size * contract.size;
  const flatVectors = new Float32Array(total * dim);
  const ids = catalogCards.map((c) => c.id);
  const artVs = input.items.map((it) => it.artV ?? null);

  let spatialActive = spatialOpt.enabled;
  let spatialPlan: SpatialCapturePlan | null = null;
  if (spatialActive) {
    const hasSpatialFn = typeof input.embedder.embedBatchWithSpatial === "function";
    const declaredShape =
      "spatialShape" in input.embedder
        ? (input.embedder as { spatialShape?: readonly [number, number, number] | null }).spatialShape
        : undefined;
    if (!hasSpatialFn || declaredShape === null) {
      if (spatialOpt.required) {
        throw new Error("recognizer model does not expose a spatial output");
      }
      spatialActive = false;
    } else if (declaredShape !== undefined) {
      spatialPlan = planSpatialCapture(
        declaredShape,
        ids,
        artVs,
        spatialOpt.layer ?? "spatial",
        spatialOpt,
        preprocessing,
      );
      if (spatialPlan === null) spatialActive = false;
    }
  }

  for (let start = 0; start < total; start += batchSize) {
    if (input.signal?.aborted) {
      throw new DOMException("Pack build cancelled", "AbortError");
    }
    const end = Math.min(total, start + batchSize);
    const count = end - start;
    const batchTensor = new Float32Array(count * plane);
    for (let j = 0; j < count; j += 1) {
      if (input.signal?.aborted) {
        throw new DOMException("Pack build cancelled", "AbortError");
      }
      const idx = start + j;
      const pixels = await resolveItemPixels(input.items[idx]!, idx);
      const cropTensor = toContractTensor(pixels.data, pixels.width, pixels.height, contract);
      batchTensor.set(cropTensor, j * plane);
    }
    if (input.signal?.aborted) {
      throw new DOMException("Pack build cancelled", "AbortError");
    }
    let embedded: Float32Array;
    if (spatialActive && typeof input.embedder.embedBatchWithSpatial === "function") {
      try {
        const sp = await input.embedder.embedBatchWithSpatial(batchTensor, count);
        embedded = sp.embeddings;
        if (embedded.length !== count * dim) {
          throw new Error(`embedder returned ${embedded.length} floats for ${count} cards (expected ${count * dim})`);
        }
        const batchLayer = spatialOpt.layer ?? sp.layer ?? "spatial";
        if (spatialPlan === null) {
          spatialPlan = planSpatialCapture(
            [sp.channels, sp.gridH, sp.gridW],
            ids,
            artVs,
            batchLayer,
            spatialOpt,
            preprocessing,
          );
          if (spatialPlan === null) {
            spatialActive = false;
          }
        } else {
          if (
            sp.channels !== spatialPlan.channels ||
            sp.gridH !== spatialPlan.gridH ||
            sp.gridW !== spatialPlan.gridW
          ) {
            throw new Error(
              `spatial output shape [${sp.channels}, ${sp.gridH}, ${sp.gridW}] changed from [${spatialPlan.channels}, ${spatialPlan.gridH}, ${spatialPlan.gridW}]`,
            );
          }
          if (spatialOpt.layer === undefined && sp.layer !== undefined && spatialPlan.layer !== sp.layer) {
            if (start > 0) {
              throw new Error(`spatial output layer "${sp.layer}" changed from "${spatialPlan.layer}"`);
            }
            if (
              spatialOpt.explicitScales === null &&
              sp.layer === "patch_tokens" &&
              preprocessing !== "dinov2_224"
            ) {
              spatialPlan = {
                ...spatialPlan,
                layer: sp.layer,
                scales: spatialPlan.scales.map((slot) => ({ ...slot, threshold: DEFAULT_DINOV2_Q2_THRESHOLD })),
              };
            } else {
              spatialPlan = { ...spatialPlan, layer: sp.layer };
            }
          }
        }
        if (spatialPlan !== null) {
          recordSpatialBatch(spatialPlan, sp.spatial, count, start);
        }
      } catch (err) {
        if (!spatialOpt.required && start === 0 && err instanceof Error && NO_SPATIAL_ERROR_RE.test(err.message)) {
          spatialActive = false;
          spatialPlan = null;
          embedded = await input.embedder.embedBatch(batchTensor, count);
        } else {
          throw err;
        }
      }
    } else {
      embedded = await input.embedder.embedBatch(batchTensor, count);
    }
    if (embedded.length !== count * dim) {
      throw new Error(`embedder returned ${embedded.length} floats for ${count} cards (expected ${count * dim})`);
    }
    flatVectors.set(embedded, start * dim);
    input.onProgress?.(end, total, nowMs());
    if (end < total) {
      await new Promise<void>((resolve) => {
        setTimeout(resolve, 0);
      });
    }
  }

  const bankBytes = encodeBankBinary({
    ids,
    vectors: flatVectors,
    dim,
    model: recognizerId,
    preprocessing,
    version: 1,
    game: input.packId,
    locale,
    tau: acceptTau,
    views: 1,
    aggregation: "mean",
    artVs,
    normalize: true,
  });

  const catalogDoc = {
    game: input.packId,
    locale,
    identity: "name",
    cards: catalogCards,
  };
  const catalogBytes = new TextEncoder().encode(`${JSON.stringify(catalogDoc, null, 2)}\n`);

  const [catalogSha256, bankSha256] = await Promise.all([
    digest(toArrayBuffer(catalogBytes)),
    digest(toArrayBuffer(bankBytes)),
  ]);

  let spatialBytes: Uint8Array | null = null;
  let spatialSha256: string | null = null;
  if (spatialPlan !== null) {
    const quantizedScales: QuantizedSpatialScale[] = [];
    for (const slot of spatialPlan.scales) {
      if (slot.bits === 1) {
        const buf = slot.float32!;
        const q = quantizeSpatialCards(buf, {
          cardCount: total,
          cellsPerCard: slot.gridH * slot.gridW,
          channels: spatialPlan.channels,
          bits: 1,
          threshold: slot.threshold,
        });
        slot.float32 = null;
        quantizedScales.push({
          gridH: slot.gridH,
          gridW: slot.gridW,
          channels: spatialPlan.channels,
          bits: 1,
          threshold: slot.threshold,
          weight: slot.weight,
          stride: slot.stride,
          payload: q.payload,
          channelMedian: q.channelMedian,
        });
      } else {
        const packed = slot.packed!;
        slot.packed = null;
        quantizedScales.push({
          gridH: slot.gridH,
          gridW: slot.gridW,
          channels: spatialPlan.channels,
          bits: slot.bits,
          threshold: slot.threshold,
          weight: slot.weight,
          stride: slot.stride,
          payload: packed,
          channelMedian: null,
        });
      }
    }
    const spatialMeta = {
      layer: spatialPlan.layer,
      model: recognizerId,
      preprocessing: contract,
      bankSha256,
      artVs,
    };
    const encoded =
      spatialPlan.mode === "v1"
        ? assembleSpatialV1(ids, quantizedScales[0]!, spatialMeta)
        : assembleSpatialV2(ids, quantizedScales, spatialMeta);
    if (encoded.byteLength > PACK_LIMITS.spatialBytes) {
      if (spatialOpt.required) {
        throw new RangeError(`spatial.bin ${encoded.byteLength} bytes exceeds Pack v1 cap ${PACK_LIMITS.spatialBytes}`);
      }
    } else {
      spatialBytes = encoded;
      spatialSha256 = await digest(toArrayBuffer(encoded));
    }
  }

  const bankEntry: PackBankEntry = {
    modelProfile,
    recognizerId,
    dim,
    path: "bank.bin",
    sha256: bankSha256,
    bytes: bankBytes.byteLength,
    ...(spatialBytes !== null && spatialSha256 !== null
      ? {
          spatialPath: "spatial.bin",
          spatialSha256,
          spatialBytes: spatialBytes.byteLength,
        }
      : {}),
    acceptTau,
    acceptDelta,
    rotationRetry,
  };

  const version = input.version ?? `1.0.0+${bankSha256.slice(0, 8)}`;
  const rawManifest: PackManifestV1 = {
    schemaVersion: PACK_SCHEMA_VERSION,
    packId: input.packId,
    displayName: input.displayName,
    shortName: input.shortName,
    version,
    cardFormat,
    languages,
    catalog: {
      path: "catalog.json",
      sha256: catalogSha256,
      bytes: catalogBytes.byteLength,
      cardCount: catalogCards.length,
    },
    banks: [bankEntry],
    art: { mode: "namesOnly" },
    streamMatchers,
    homepage,
    license,
  };

  const manifestCheck = validatePackManifest(rawManifest, {
    expectedMode: "local",
    modelProfile,
  });
  const issues: PackIssue[] = [...manifestCheck.issues];
  if (manifestCheck.ok && manifestCheck.manifest) {
    const catCheck = await validatePackCatalog(catalogBytes, manifestCheck.manifest.catalog, digest);
    issues.push(...catCheck.issues);
    issues.push(
      ...(await validatePackBankBytes(bankBytes, manifestCheck.manifest.banks[0]!, {
        ...(catCheck.cardIds ? { catalogCardIds: catCheck.cardIds } : {}),
        digestSha256Hex: digest,
      })),
    );
    if (spatialBytes !== null) {
      issues.push(...(await validatePackSpatialBytes(spatialBytes, manifestCheck.manifest.banks[0]!, digest)));
    }
  }

  if (issues.length > 0 || !manifestCheck.manifest) {
    const summary = issues.map((i) => `${i.code} at ${i.path}: ${i.message}`).join("; ");
    throw new Error(`Generated pack failed Pack v1 validation: ${summary}`);
  }

  const manifestBytes = new TextEncoder().encode(`${JSON.stringify(manifestCheck.manifest, null, 2)}\n`);
  if (manifestBytes.byteLength > PACK_LIMITS.manifestBytes) {
    throw new RangeError(`manifest ${manifestBytes.byteLength} bytes exceeds cap ${PACK_LIMITS.manifestBytes}`);
  }

  const zipEntries: ZipEntryInput[] = [
    { name: "tabletopcv-pack.json", bytes: manifestBytes },
    { name: "catalog.json", bytes: catalogBytes },
    { name: "bank.bin", bytes: bankBytes },
  ];
  if (spatialBytes !== null) {
    zipEntries.push({ name: "spatial.bin", bytes: spatialBytes });
  }
  const zipBytes = buildZipBytes(zipEntries);

  return {
    manifest: manifestCheck.manifest,
    manifestBytes,
    catalogBytes,
    bankBytes,
    spatialBytes,
    zipBytes,
    issues: [],
  };
}
