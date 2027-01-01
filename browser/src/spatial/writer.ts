// SPDX-License-Identifier: Apache-2.0
// Browser-side `spatial.bin` binary writer (`CVSPAT\0\x01` and multi-scale `CVSPAT\0\x02`).
// Matches `cardvision/spatial/index.py` layout and quantization bit for bit.

import { roundHalfEven } from "../detector/quad.js";
import {
  DEFAULT_Q2_THRESHOLD,
  MAX_SPATIAL_CARDS,
  MAX_SPATIAL_CHANNELS,
  MAX_SPATIAL_GRID_SIDE,
  MAX_SPATIAL_HEADER_BYTES,
  MAX_SPATIAL_SCALES,
  MAX_SPATIAL_STRIDE,
  MAX_SPATIAL_TOTAL_BYTES,
  SPATIAL_FORMAT_VERSION,
  SPATIAL_FORMAT_VERSION_V2,
  SPATIAL_KIND,
  SPATIAL_MAGIC_PREFIX,
  type SpatialBits,
  spatialBytesPerCard,
} from "./index.js";

/** Default 2-bit quantization threshold for DINOv2 / ViT patch tokens. */
export const DEFAULT_DINOV2_Q2_THRESHOLD = 0.05;

export type SpatialPresetName = "dinov2" | "dinov2-hq" | "dinov2-compact";

export interface SpatialScaleSpec {
  readonly gridH: number;
  readonly gridW: number;
  readonly bits: SpatialBits;
  readonly threshold?: number;
  readonly weight?: number;
}

/** Multi-scale presets matching `SPATIAL_PRESETS` in `cardvision/spatial/index.py`. */
export const SPATIAL_PRESETS: Readonly<Record<SpatialPresetName, readonly SpatialScaleSpec[]>> = Object.freeze({
  dinov2: Object.freeze([
    Object.freeze({ gridH: 4, gridW: 4, bits: 2 as const, threshold: DEFAULT_DINOV2_Q2_THRESHOLD, weight: 0.5 }),
    Object.freeze({ gridH: 8, gridW: 8, bits: 1 as const, threshold: DEFAULT_DINOV2_Q2_THRESHOLD, weight: 0.5 }),
  ]),
  "dinov2-hq": Object.freeze([
    Object.freeze({ gridH: 4, gridW: 4, bits: 2 as const, threshold: DEFAULT_DINOV2_Q2_THRESHOLD, weight: 0.5 }),
    Object.freeze({ gridH: 16, gridW: 16, bits: 1 as const, threshold: DEFAULT_DINOV2_Q2_THRESHOLD, weight: 0.5 }),
  ]),
  "dinov2-compact": Object.freeze([
    Object.freeze({ gridH: 8, gridW: 8, bits: 1 as const, threshold: DEFAULT_DINOV2_Q2_THRESHOLD, weight: 1.0 }),
  ]),
});

export interface QuantizeSpatialCardsOptions {
  readonly cardCount: number;
  readonly cellsPerCard: number;
  readonly channels: number;
  readonly bits?: SpatialBits;
  readonly threshold?: number;
  readonly channelMedian?: Float32Array | readonly number[] | null;
}

export interface QuantizedSpatialCards {
  readonly payload: Uint8Array;
  readonly channelMedian: Float32Array | null;
}

export interface EncodeSpatialV1Input {
  readonly cardIds: readonly string[];
  readonly cells: Float32Array;
  readonly gridH: number;
  readonly gridW: number;
  readonly channels: number;
  readonly layer: string;
  readonly model?: string;
  readonly preprocessing?: string | Readonly<Record<string, unknown>>;
  readonly bankSha256?: string | null;
  readonly bits?: SpatialBits;
  readonly threshold?: number;
  readonly channelMedian?: Float32Array | readonly number[] | null;
  readonly artVs?: readonly (string | null | undefined)[];
}

export interface SpatialScaleCells {
  readonly spec: SpatialScaleSpec;
  readonly cells: Float32Array;
  readonly channels: number;
  readonly channelMedian?: Float32Array | readonly number[] | null;
}

export interface EncodeSpatialV2Input {
  readonly cardIds: readonly string[];
  readonly scales: readonly SpatialScaleCells[];
  readonly layer: string;
  readonly model?: string;
  readonly preprocessing?: string | Readonly<Record<string, unknown>>;
  readonly bankSha256?: string | null;
  readonly artVs?: readonly (string | null | undefined)[];
}

/** Pre-quantized scale entry used by `assembleSpatialV2` (and streaming `buildBrowserPack`). */
export interface QuantizedSpatialScale {
  readonly gridH: number;
  readonly gridW: number;
  readonly channels: number;
  readonly bits: SpatialBits;
  readonly threshold: number;
  readonly weight: number;
  readonly stride: number;
  readonly payload: Uint8Array;
  readonly channelMedian: Float32Array | null;
}

interface NormalizedScaleSpec {
  readonly gridH: number;
  readonly gridW: number;
  readonly bits: SpatialBits;
  readonly threshold: number;
  readonly weight: number;
}

function validateCardIds(cardIds: readonly string[]): string[] {
  if (cardIds.length === 0 || cardIds.length > MAX_SPATIAL_CARDS) {
    throw new RangeError(`spatial card count ${cardIds.length} must be in 1..${MAX_SPATIAL_CARDS}`);
  }
  const out = new Array<string>(cardIds.length);
  for (let i = 0; i < cardIds.length; i += 1) {
    const id = cardIds[i];
    if (typeof id !== "string" || id.length === 0) {
      throw new TypeError(`spatial cardIds[${i}] must be a non-empty string`);
    }
    out[i] = id;
  }
  return out;
}

function normalizeArtVs(
  cardCount: number,
  artVs: readonly (string | null | undefined)[] | undefined,
): (string | null)[] | undefined {
  if (artVs === undefined) return undefined;
  if (artVs.length !== cardCount) {
    throw new RangeError(`spatial artVs length ${artVs.length} != ${cardCount} cardIds`);
  }
  let anyPresent = false;
  const out = new Array<string | null>(cardCount);
  for (let i = 0; i < cardCount; i += 1) {
    const v = artVs[i];
    if (v === null || v === undefined) {
      out[i] = null;
    } else if (typeof v === "string") {
      anyPresent = true;
      out[i] = v;
    } else {
      throw new TypeError(`spatial artVs[${i}] must be a string, null, or undefined`);
    }
  }
  return anyPresent ? out : undefined;
}

function validateLayer(layer: string): string {
  if (typeof layer !== "string" || layer.length === 0) {
    throw new TypeError("spatial layer must be a non-empty string");
  }
  return layer;
}

function validateBankSha256(bankSha256: string | null | undefined): string | undefined {
  if (bankSha256 === null || bankSha256 === undefined) return undefined;
  if (typeof bankSha256 !== "string" || bankSha256.length === 0) {
    throw new TypeError("spatial bankSha256 must be a non-empty string when provided");
  }
  return bankSha256;
}

function validateGridAndChannels(gridH: number, gridW: number, channels: number): void {
  if (!Number.isInteger(gridH) || gridH <= 0 || gridH > MAX_SPATIAL_GRID_SIDE) {
    throw new RangeError(`spatial gridH ${gridH} must be an integer in 1..${MAX_SPATIAL_GRID_SIDE}`);
  }
  if (!Number.isInteger(gridW) || gridW <= 0 || gridW > MAX_SPATIAL_GRID_SIDE) {
    throw new RangeError(`spatial gridW ${gridW} must be an integer in 1..${MAX_SPATIAL_GRID_SIDE}`);
  }
  if (!Number.isInteger(channels) || channels <= 0 || channels > MAX_SPATIAL_CHANNELS) {
    throw new RangeError(`spatial channels ${channels} must be an integer in 1..${MAX_SPATIAL_CHANNELS}`);
  }
}

export function validateScaleSpec(spec: SpatialScaleSpec): NormalizedScaleSpec {
  const { gridH, gridW, bits } = spec;
  if (!Number.isInteger(gridH) || gridH <= 0 || gridH > MAX_SPATIAL_GRID_SIDE) {
    throw new RangeError(`spatial scale gridH ${gridH} must be an integer in 1..${MAX_SPATIAL_GRID_SIDE}`);
  }
  if (!Number.isInteger(gridW) || gridW <= 0 || gridW > MAX_SPATIAL_GRID_SIDE) {
    throw new RangeError(`spatial scale gridW ${gridW} must be an integer in 1..${MAX_SPATIAL_GRID_SIDE}`);
  }
  if (bits !== 1 && bits !== 2 && bits !== 8) {
    throw new RangeError(`spatial scale bits must be 1, 2, or 8, got ${String(bits)}`);
  }
  const threshold = spec.threshold ?? DEFAULT_Q2_THRESHOLD;
  if (typeof threshold !== "number" || !Number.isFinite(threshold) || threshold <= 0) {
    throw new RangeError(`spatial scale threshold must be a positive finite number, got ${String(threshold)}`);
  }
  const weight = spec.weight ?? 1;
  if (typeof weight !== "number" || !Number.isFinite(weight) || weight <= 0) {
    throw new RangeError(`spatial scale weight must be a positive finite number, got ${String(weight)}`);
  }
  return { gridH, gridW, bits, threshold, weight };
}

function validateChannelMedian(raw: Float32Array | readonly number[], channels: number): Float32Array {
  if (raw.length !== channels) {
    throw new RangeError(`spatial channelMedian length ${raw.length} != ${channels} channels`);
  }
  const out = new Float32Array(channels);
  for (let i = 0; i < channels; i += 1) {
    const v = raw[i]!;
    if (typeof v !== "number" || !Number.isFinite(v)) {
      throw new RangeError(`spatial channelMedian[${i}] must be finite`);
    }
    out[i] = v;
  }
  return out;
}

function validateChannelAlignment(channels: number, bits: SpatialBits): void {
  if (bits === 2 && channels % 4 !== 0) {
    throw new RangeError(`2-bit quantization requires channels divisible by 4, got ${channels}`);
  }
  if (bits === 1 && channels % 8 !== 0) {
    throw new RangeError(`1-bit quantization requires channels divisible by 8, got ${channels}`);
  }
}

function q2Code(value: number, posThresh: number, negThresh: number): number {
  if (!Number.isFinite(value)) {
    throw new RangeError(`spatial cell value must be finite, got ${value}`);
  }
  if (value >= posThresh) return 3;
  if (value >= 0) return 2;
  if (value >= negThresh) return 1;
  return 0;
}

/** Quantize one card's (or batch's) L2-normalized `[rows, channels]` float32 cells into `dst`
 *  for `bits === 2` or `bits === 8`. Zero intermediate allocations. */
export function quantizeSpatialDirectInto(
  cells: Float32Array,
  rowCount: number,
  channels: number,
  bits: 2 | 8,
  threshold: number,
  dst: Uint8Array,
  dstOffset: number,
): void {
  if (!Number.isInteger(rowCount) || rowCount < 0) {
    throw new RangeError(`spatial rowCount must be a non-negative integer, got ${rowCount}`);
  }
  if (!Number.isInteger(channels) || channels <= 0) {
    throw new RangeError(`spatial channels must be a positive integer, got ${channels}`);
  }
  if (typeof threshold !== "number" || !Number.isFinite(threshold) || threshold <= 0) {
    throw new RangeError(`spatial threshold must be a positive finite number, got ${String(threshold)}`);
  }
  const totalVals = rowCount * channels;
  if (cells.length < totalVals) {
    throw new RangeError(`spatial cells length ${cells.length} < ${rowCount} * ${channels}`);
  }
  if (!Number.isInteger(dstOffset) || dstOffset < 0) {
    throw new RangeError(`spatial dstOffset must be a non-negative integer, got ${dstOffset}`);
  }
  if (bits === 2) {
    validateChannelAlignment(channels, 2);
    const outBytes = (totalVals * 2) / 8;
    if (dstOffset + outBytes > dst.byteLength) {
      throw new RangeError(`spatial dst buffer length ${dst.byteLength} < ${dstOffset + outBytes}`);
    }
    const posThresh = Math.fround(threshold);
    const negThresh = Math.fround(-threshold);
    let outIdx = dstOffset;
    for (let r = 0; r < rowCount; r += 1) {
      const base = r * channels;
      for (let b = 0; b < channels; b += 4) {
        const c0 = q2Code(cells[base + b]!, posThresh, negThresh);
        const c1 = q2Code(cells[base + b + 1]!, posThresh, negThresh);
        const c2 = q2Code(cells[base + b + 2]!, posThresh, negThresh);
        const c3 = q2Code(cells[base + b + 3]!, posThresh, negThresh);
        dst[outIdx++] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
      }
    }
    return;
  }
  if (dstOffset + totalVals > dst.byteLength) {
    throw new RangeError(`spatial dst buffer length ${dst.byteLength} < ${dstOffset + totalVals}`);
  }
  for (let i = 0; i < totalVals; i += 1) {
    const v = cells[i]!;
    if (!Number.isFinite(v)) {
      throw new RangeError(`spatial cell value must be finite, got ${v}`);
    }
    const scaled = Math.fround(v * 127);
    const rounded = roundHalfEven(scaled, 0);
    const clamped = rounded < -127 ? -127 : rounded > 127 ? 127 : rounded;
    dst[dstOffset + i] = clamped & 0xff;
  }
}

/**
 * Quantize L2-normalized `[cardCount, cellsPerCard, channels]` float32 cells into packed
 * `spatial.bin` bytes matching Python `cardvision.spatial.index.quantize_cards`.
 */
export function quantizeSpatialCards(
  cells: Float32Array,
  opts: QuantizeSpatialCardsOptions,
): QuantizedSpatialCards {
  const { cardCount, cellsPerCard, channels } = opts;
  if (!Number.isInteger(cardCount) || cardCount <= 0 || cardCount > MAX_SPATIAL_CARDS) {
    throw new RangeError(`spatial cardCount ${cardCount} must be an integer in 1..${MAX_SPATIAL_CARDS}`);
  }
  if (!Number.isInteger(cellsPerCard) || cellsPerCard <= 0) {
    throw new RangeError(`spatial cellsPerCard ${cellsPerCard} must be a positive integer`);
  }
  if (!Number.isInteger(channels) || channels <= 0 || channels > MAX_SPATIAL_CHANNELS) {
    throw new RangeError(`spatial channels ${channels} must be an integer in 1..${MAX_SPATIAL_CHANNELS}`);
  }
  const bits = opts.bits ?? 2;
  if (bits !== 1 && bits !== 2 && bits !== 8) {
    throw new RangeError(`unsupported spatial bits ${String(bits)} (expected 1, 2, or 8)`);
  }
  const threshold = opts.threshold ?? DEFAULT_Q2_THRESHOLD;
  if (typeof threshold !== "number" || !Number.isFinite(threshold) || threshold <= 0) {
    throw new RangeError(`spatial threshold must be a positive finite number, got ${String(threshold)}`);
  }
  validateChannelAlignment(channels, bits);
  const stride = spatialBytesPerCard(1, cellsPerCard, channels, bits);
  if (stride > MAX_SPATIAL_STRIDE) {
    throw new RangeError(`spatial stride ${stride} exceeds maximum ${MAX_SPATIAL_STRIDE}`);
  }
  const totalBytes = cardCount * stride;
  if (!Number.isSafeInteger(totalBytes) || totalBytes > MAX_SPATIAL_TOTAL_BYTES) {
    throw new RangeError(`spatial payload ${totalBytes} bytes exceeds maximum ${MAX_SPATIAL_TOTAL_BYTES}`);
  }
  const rows = cardCount * cellsPerCard;
  const expectedVals = rows * channels;
  if (cells.length !== expectedVals) {
    throw new RangeError(`spatial cells length ${cells.length} != ${cardCount} * ${cellsPerCard} * ${channels}`);
  }

  const payload = new Uint8Array(totalBytes);
  if (bits === 2 || bits === 8) {
    quantizeSpatialDirectInto(cells, rows, channels, bits, threshold, payload, 0);
    return { payload, channelMedian: null };
  }

  for (let i = 0; i < expectedVals; i += 1) {
    if (!Number.isFinite(cells[i]!)) {
      throw new RangeError(`spatial cell value at index ${i} must be finite, got ${cells[i]}`);
    }
  }

  // bits === 1: compute per-channel median across all N*P cells (matching float32 np.median).
  let med: Float32Array;
  if (opts.channelMedian !== undefined && opts.channelMedian !== null) {
    med = validateChannelMedian(opts.channelMedian, channels);
  } else {
    med = new Float32Array(channels);
    const col = new Float32Array(rows);
    const mid = rows >> 1;
    const isEven = (rows & 1) === 0;
    for (let c = 0; c < channels; c += 1) {
      for (let r = 0; r < rows; r += 1) {
        col[r] = cells[r * channels + c]!;
      }
      col.sort();
      med[c] = isEven ? Math.fround(Math.fround(col[mid - 1]! + col[mid]!) * 0.5) : col[mid]!;
    }
  }

  let outIdx = 0;
  for (let r = 0; r < rows; r += 1) {
    const base = r * channels;
    for (let b = 0; b < channels; b += 8) {
      let byte = 0;
      for (let k = 0; k < 8; k += 1) {
        if (cells[base + b + k]! > med[b + k]!) {
          byte |= 1 << (7 - k);
        }
      }
      payload[outIdx++] = byte;
    }
  }
  return { payload, channelMedian: med };
}

function roundMedianHeader(med: Float32Array): number[] {
  const out = new Array<number>(med.length);
  for (let i = 0; i < med.length; i += 1) {
    out[i] = roundHalfEven(med[i]!, 6);
  }
  return out;
}

function writeSpatialContainer(version: 1 | 2, headerObj: Record<string, unknown>, payload: Uint8Array): Uint8Array {
  const headerBytes = new TextEncoder().encode(JSON.stringify(headerObj));
  if (headerBytes.byteLength > MAX_SPATIAL_HEADER_BYTES) {
    throw new RangeError(`spatial header ${headerBytes.byteLength} bytes exceeds maximum ${MAX_SPATIAL_HEADER_BYTES}`);
  }
  const totalBytes = 12 + headerBytes.byteLength + payload.byteLength;
  if (!Number.isSafeInteger(totalBytes) || totalBytes > MAX_SPATIAL_TOTAL_BYTES) {
    throw new RangeError(`spatial index ${totalBytes} bytes exceeds maximum ${MAX_SPATIAL_TOTAL_BYTES}`);
  }
  const out = new Uint8Array(totalBytes);
  for (let i = 0; i < SPATIAL_MAGIC_PREFIX.length; i += 1) {
    out[i] = SPATIAL_MAGIC_PREFIX.charCodeAt(i);
  }
  out[SPATIAL_MAGIC_PREFIX.length] = version;
  new DataView(out.buffer, out.byteOffset, out.byteLength).setUint32(8, headerBytes.byteLength, true);
  out.set(headerBytes, 12);
  out.set(payload, 12 + headerBytes.byteLength);
  return out;
}

/** Wrap a pre-quantized single-scale payload into a `CVSPAT\0\x01` container. */
export function assembleSpatialV1(
  cardIdsInput: readonly string[],
  scale: Omit<QuantizedSpatialScale, "weight">,
  meta: {
    readonly layer: string;
    readonly model?: string;
    readonly preprocessing?: string | Readonly<Record<string, unknown>>;
    readonly bankSha256?: string | null;
    readonly artVs?: readonly (string | null | undefined)[];
  },
): Uint8Array {
  const cardIds = validateCardIds(cardIdsInput);
  const layer = validateLayer(meta.layer);
  const bankSha256 = validateBankSha256(meta.bankSha256);
  const artVs = normalizeArtVs(cardIds.length, meta.artVs);
  validateGridAndChannels(scale.gridH, scale.gridW, scale.channels);
  const normSpec = validateScaleSpec({
    gridH: scale.gridH,
    gridW: scale.gridW,
    bits: scale.bits,
    threshold: scale.threshold,
    weight: 1,
  });
  validateChannelAlignment(scale.channels, normSpec.bits);
  const expectedStride = spatialBytesPerCard(scale.gridH, scale.gridW, scale.channels, scale.bits);
  if (scale.stride !== expectedStride) {
    throw new RangeError(`spatial stride ${scale.stride} != expected ${expectedStride}`);
  }
  if (scale.stride > MAX_SPATIAL_STRIDE) {
    throw new RangeError(`spatial stride ${scale.stride} exceeds maximum ${MAX_SPATIAL_STRIDE}`);
  }
  if (scale.payload.byteLength !== cardIds.length * scale.stride) {
    throw new RangeError(`spatial payload has ${scale.payload.byteLength} bytes, expected ${cardIds.length * scale.stride}`);
  }
  const header: Record<string, unknown> = {
    kind: SPATIAL_KIND,
    version: SPATIAL_FORMAT_VERSION,
    bits: normSpec.bits,
    grid: [normSpec.gridH, normSpec.gridW],
    channels: scale.channels,
    layer,
    model: meta.model ?? "",
    preprocessing: meta.preprocessing ?? "full128",
    threshold: normSpec.threshold,
    cardCount: cardIds.length,
    cardIds,
  };
  if (bankSha256 !== undefined) header.bankSha256 = bankSha256;
  if (scale.channelMedian !== null) {
    header.channelMedian = roundMedianHeader(validateChannelMedian(scale.channelMedian, scale.channels));
  }
  if (artVs !== undefined) header.artVs = artVs;
  return writeSpatialContainer(SPATIAL_FORMAT_VERSION, header, scale.payload);
}

/** Encode L2-normalized `[N, H*W, C]` float32 cells into a single-scale `CVSPAT\0\x01` buffer. */
export function encodeSpatialV1(input: EncodeSpatialV1Input): Uint8Array {
  const cardIds = validateCardIds(input.cardIds);
  validateGridAndChannels(input.gridH, input.gridW, input.channels);
  const bits = input.bits ?? 2;
  if (bits !== 1 && bits !== 2 && bits !== 8) {
    throw new RangeError(`unsupported spatial bits ${String(bits)} (expected 1, 2, or 8)`);
  }
  const threshold = input.threshold ?? DEFAULT_Q2_THRESHOLD;
  const { payload, channelMedian } = quantizeSpatialCards(input.cells, {
    cardCount: cardIds.length,
    cellsPerCard: input.gridH * input.gridW,
    channels: input.channels,
    bits,
    threshold,
    channelMedian: input.channelMedian,
  });
  const stride = spatialBytesPerCard(input.gridH, input.gridW, input.channels, bits);
  return assembleSpatialV1(
    cardIds,
    {
      gridH: input.gridH,
      gridW: input.gridW,
      channels: input.channels,
      bits,
      threshold,
      stride,
      payload,
      channelMedian,
    },
    {
      layer: input.layer,
      ...(input.model !== undefined ? { model: input.model } : {}),
      ...(input.preprocessing !== undefined ? { preprocessing: input.preprocessing } : {}),
      ...(input.bankSha256 !== undefined ? { bankSha256: input.bankSha256 } : {}),
      ...(input.artVs !== undefined ? { artVs: input.artVs } : {}),
    },
  );
}

/** Interleave pre-quantized per-scale payloads into a `CVSPAT\0\x02` container. */
export function assembleSpatialV2(
  cardIdsInput: readonly string[],
  scales: readonly QuantizedSpatialScale[],
  meta: {
    readonly layer: string;
    readonly model?: string;
    readonly preprocessing?: string | Readonly<Record<string, unknown>>;
    readonly bankSha256?: string | null;
    readonly artVs?: readonly (string | null | undefined)[];
  },
): Uint8Array {
  const cardIds = validateCardIds(cardIdsInput);
  const layer = validateLayer(meta.layer);
  const bankSha256 = validateBankSha256(meta.bankSha256);
  const artVs = normalizeArtVs(cardIds.length, meta.artVs);
  if (scales.length === 0 || scales.length > MAX_SPATIAL_SCALES) {
    throw new RangeError(`spatial v2 scale count ${scales.length} must be in 1..${MAX_SPATIAL_SCALES}`);
  }

  let cardStride = 0;
  const scaleHeaders: Record<string, unknown>[] = [];
  for (let s = 0; s < scales.length; s += 1) {
    const sc = scales[s]!;
    validateGridAndChannels(sc.gridH, sc.gridW, sc.channels);
    const normSpec = validateScaleSpec({
      gridH: sc.gridH,
      gridW: sc.gridW,
      bits: sc.bits,
      threshold: sc.threshold,
      weight: sc.weight,
    });
    validateChannelAlignment(sc.channels, normSpec.bits);
    const expectedStride = spatialBytesPerCard(sc.gridH, sc.gridW, sc.channels, sc.bits);
    if (sc.stride !== expectedStride) {
      throw new RangeError(`scale ${s} stride ${sc.stride} != expected ${expectedStride}`);
    }
    if (sc.stride > MAX_SPATIAL_STRIDE) {
      throw new RangeError(`scale ${s} stride ${sc.stride} exceeds maximum ${MAX_SPATIAL_STRIDE}`);
    }
    if (sc.payload.byteLength !== cardIds.length * sc.stride) {
      throw new RangeError(`scale ${s} payload has ${sc.payload.byteLength} bytes, expected ${cardIds.length * sc.stride}`);
    }
    cardStride += sc.stride;
    if (cardStride > MAX_SPATIAL_STRIDE) {
      throw new RangeError(`spatial v2 card stride ${cardStride} exceeds maximum ${MAX_SPATIAL_STRIDE}`);
    }
    const entry: Record<string, unknown> = {
      grid: [normSpec.gridH, normSpec.gridW],
      channels: sc.channels,
      bits: normSpec.bits,
      threshold: normSpec.threshold,
      weight: normSpec.weight,
    };
    if (sc.channelMedian !== null) {
      entry.channelMedian = roundMedianHeader(validateChannelMedian(sc.channelMedian, sc.channels));
    }
    scaleHeaders.push(entry);
  }

  const totalPayload = cardIds.length * cardStride;
  if (!Number.isSafeInteger(totalPayload) || totalPayload > MAX_SPATIAL_TOTAL_BYTES) {
    throw new RangeError(`spatial v2 payload ${totalPayload} bytes exceeds maximum ${MAX_SPATIAL_TOTAL_BYTES}`);
  }
  const payload = new Uint8Array(totalPayload);
  let dst = 0;
  for (let i = 0; i < cardIds.length; i += 1) {
    for (let s = 0; s < scales.length; s += 1) {
      const sc = scales[s]!;
      const srcStart = i * sc.stride;
      payload.set(sc.payload.subarray(srcStart, srcStart + sc.stride), dst);
      dst += sc.stride;
    }
  }

  const header: Record<string, unknown> = {
    kind: SPATIAL_KIND,
    version: SPATIAL_FORMAT_VERSION_V2,
    scales: scaleHeaders,
    layer,
    model: meta.model ?? "",
    preprocessing: meta.preprocessing ?? "full128",
    cardCount: cardIds.length,
    cardIds,
  };
  if (bankSha256 !== undefined) header.bankSha256 = bankSha256;
  if (artVs !== undefined) header.artVs = artVs;
  return writeSpatialContainer(SPATIAL_FORMAT_VERSION_V2, header, payload);
}

/** Encode multi-scale L2-normalized `[N, H*W, C]` float32 cells into a `CVSPAT\0\x02` buffer. */
export function encodeSpatialV2(input: EncodeSpatialV2Input): Uint8Array {
  const cardIds = validateCardIds(input.cardIds);
  if (input.scales.length === 0 || input.scales.length > MAX_SPATIAL_SCALES) {
    throw new RangeError(`spatial v2 scale count ${input.scales.length} must be in 1..${MAX_SPATIAL_SCALES}`);
  }
  const quantized: QuantizedSpatialScale[] = [];
  let cardStride = 0;
  for (let s = 0; s < input.scales.length; s += 1) {
    const item = input.scales[s]!;
    const spec = validateScaleSpec(item.spec);
    validateGridAndChannels(spec.gridH, spec.gridW, item.channels);
    const stride = spatialBytesPerCard(spec.gridH, spec.gridW, item.channels, spec.bits);
    if (stride > MAX_SPATIAL_STRIDE) {
      throw new RangeError(`scale ${s} stride ${stride} exceeds maximum ${MAX_SPATIAL_STRIDE}`);
    }
    cardStride += stride;
    if (cardStride > MAX_SPATIAL_STRIDE) {
      throw new RangeError(`spatial v2 card stride ${cardStride} exceeds maximum ${MAX_SPATIAL_STRIDE}`);
    }
    const { payload, channelMedian } = quantizeSpatialCards(item.cells, {
      cardCount: cardIds.length,
      cellsPerCard: spec.gridH * spec.gridW,
      channels: item.channels,
      bits: spec.bits,
      threshold: spec.threshold,
      channelMedian: item.channelMedian,
    });
    quantized.push({
      gridH: spec.gridH,
      gridW: spec.gridW,
      channels: item.channels,
      bits: spec.bits,
      threshold: spec.threshold,
      weight: spec.weight,
      stride,
      payload,
      channelMedian,
    });
  }
  return assembleSpatialV2(cardIds, quantized, {
    layer: input.layer,
    ...(input.model !== undefined ? { model: input.model } : {}),
    ...(input.preprocessing !== undefined ? { preprocessing: input.preprocessing } : {}),
    ...(input.bankSha256 !== undefined ? { bankSha256: input.bankSha256 } : {}),
    ...(input.artVs !== undefined ? { artVs: input.artVs } : {}),
  });
}
