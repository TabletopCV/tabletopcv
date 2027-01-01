// SPDX-License-Identifier: Apache-2.0
// Hardened zero-dependency ZIP archive reader for local Game Pack v1 bundles.
//
// Supports STORE (method 0) and DEFLATE (method 8 via streaming DecompressionStream("deflate-raw")).
// Enforces archive size, EOCD/CD bounds, entry-count caps, ZIP64/multi-disk/encryption/symlink
// rejections, path-traversal blocking, benign macOS metadata stripping, single top-level wrapper
// folder unwrapping, Local File Header cross-checks, streaming DEFLATE bomb aborts, IEEE CRC-32
// verification, and selective manifest-first extraction so unreferenced entries are never inflated.

import { PACK_LIMITS, type PackIssue, validatePackLocalPath } from "@tabletopcv/pack";

import { MODE_A_PARSE_CEILINGS } from "./constants.js";

const EOCD_SIG = 0x06054b50;
const ZIP64_LOCATOR_SIG = 0x07064b50;
const CD_SIG = 0x02014b50;
const LFH_SIG = 0x04034b50;

const EOCD_MIN_BYTES = 22;
const EOCD_MAX_COMMENT_BYTES = 65535;
const CD_FIXED_BYTES = 46;
const LFH_FIXED_BYTES = 30;

const FLAG_ENCRYPTED = 0x0001;
const METHOD_STORE = 0;
const METHOD_DEFLATE = 8;
const UNIX_FILE_TYPE_MASK = 0o170000;
const UNIX_SYMLINK_TYPE = 0o120000;

export const ZIP_DEFAULT_MAX_ENTRIES = 64;
export const ZIP_DEFAULT_MAX_CD_RECORDS = 128;

const WINDOWS_DRIVE_RE = /^[A-Za-z]:/;
// Reject ASCII control characters (including NUL).
const CONTROL_CHAR_RE = /[\u0000-\u001f\u007f]/;

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i += 1) {
    let c = i;
    for (let j = 0; j < 8; j += 1) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

/** Standard IEEE CRC-32 checksum returned as an unsigned 32-bit integer. */
export function crc32(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.byteLength; i += 1) {
    crc = CRC32_TABLE[(crc ^ bytes[i]!) & 0xff]! ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

export interface ZipEntryMeta {
  readonly name: string;
  readonly rawName: string;
  readonly method: 0 | 8;
  readonly crc32: number;
  readonly compressedSize: number;
  readonly uncompressedSize: number;
  readonly localHeaderOffset: number;
  readonly dataOffset: number;
}

export interface ZipIndex {
  readonly entries: ReadonlyMap<string, ZipEntryMeta>;
  readonly ignoredEntries: readonly string[];
  readonly strippedPrefix: string | null;
}

export interface ZipIndexOptions {
  readonly maxZipBytes?: number;
  readonly maxEntries?: number;
  readonly maxCdRecords?: number;
}

export interface ZipExtractEntryOptions {
  readonly maxBytes: number;
  readonly remainingTotalBytes?: number;
}

export type ZipResult<T> = { readonly ok: true } & T | { readonly ok: false; readonly issue: PackIssue };

function errIssue(code: PackIssue["code"], path: string, message: string): { readonly ok: false; readonly issue: PackIssue } {
  return { ok: false, issue: { code, path, message } };
}

function bytesEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.byteLength !== b.byteLength) return false;
  for (let i = 0; i < a.byteLength; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function isBenignMacMetadata(segments: readonly string[]): boolean {
  if (segments[0] === "__MACOSX") return true;
  const leaf = segments[segments.length - 1] ?? "";
  if (leaf === ".DS_Store") return true;
  if (leaf.startsWith("._") && leaf.length > 2) return true;
  return false;
}

function findEocdOffset(view: DataView, byteLength: number): number {
  const minOffset = Math.max(0, byteLength - EOCD_MIN_BYTES - EOCD_MAX_COMMENT_BYTES);
  for (let pos = byteLength - EOCD_MIN_BYTES; pos >= minOffset; pos -= 1) {
    if (view.getUint32(pos, true) !== EOCD_SIG) continue;
    const commentLen = view.getUint16(pos + 20, true);
    if (pos + EOCD_MIN_BYTES + commentLen === byteLength) {
      return pos;
    }
  }
  return -1;
}

function validateAndSplitZipPath(
  rawName: string,
): { readonly ok: true; readonly isDir: boolean; readonly segments: readonly string[] } | { readonly ok: false; readonly issue: PackIssue } {
  if (rawName.length === 0) {
    return errIssue("PATH_TRAVERSAL", "zip", "ZIP entry has an empty filename");
  }
  if (CONTROL_CHAR_RE.test(rawName)) {
    return errIssue("PATH_TRAVERSAL", "zip", `ZIP entry filename contains control characters: ${JSON.stringify(rawName)}`);
  }
  if (rawName.includes("\\")) {
    return errIssue("PATH_TRAVERSAL", "zip", `ZIP entry filename uses forbidden backslash separator: ${JSON.stringify(rawName)}`);
  }
  if (rawName.startsWith("/")) {
    return errIssue("PATH_TRAVERSAL", "zip", `ZIP entry filename must be relative: ${JSON.stringify(rawName)}`);
  }
  if (WINDOWS_DRIVE_RE.test(rawName)) {
    return errIssue("PATH_TRAVERSAL", "zip", `ZIP entry filename must not include a Windows drive prefix: ${JSON.stringify(rawName)}`);
  }

  const isDir = rawName.endsWith("/");
  const body = isDir ? rawName.slice(0, -1) : rawName;
  if (body.length === 0) {
    return errIssue("PATH_TRAVERSAL", "zip", `invalid ZIP directory entry name: ${JSON.stringify(rawName)}`);
  }
  const segments = body.split("/");
  for (const seg of segments) {
    if (seg.length === 0 || seg === "." || seg === "..") {
      return errIssue("PATH_TRAVERSAL", "zip", `unsafe ZIP path segment in ${JSON.stringify(rawName)}`);
    }
  }
  return { ok: true, isDir, segments };
}

/**
 * Parse and validate the ZIP Central Directory and Local File Headers without decompressing any
 * payload. Rejects ZIP64, multi-disk, encrypted entries, unsupported compression methods, symlinks,
 * traversal paths, excess entries, nested subdirectories, and duplicate normalized names.
 */
export function indexPackZip(zipBytes: Uint8Array, opts: ZipIndexOptions = {}): ZipResult<{ readonly index: ZipIndex }> {
  const maxZipBytes = opts.maxZipBytes ?? MODE_A_PARSE_CEILINGS.maxLocalFolderTotalBytes;
  const maxEntries = opts.maxEntries ?? ZIP_DEFAULT_MAX_ENTRIES;
  const maxCdRecords = opts.maxCdRecords ?? ZIP_DEFAULT_MAX_CD_RECORDS;

  if (zipBytes.byteLength > maxZipBytes) {
    return errIssue(
      "BYTE_CAP_EXCEEDED",
      "zip",
      `ZIP archive (${zipBytes.byteLength} bytes) exceeds maximum pack size (${maxZipBytes} bytes)`,
    );
  }
  if (zipBytes.byteLength < EOCD_MIN_BYTES) {
    return errIssue("INVALID_SCHEMA", "zip", "file is too small to be a valid ZIP archive");
  }

  const view = new DataView(zipBytes.buffer, zipBytes.byteOffset, zipBytes.byteLength);
  const eocdPos = findEocdOffset(view, zipBytes.byteLength);
  if (eocdPos < 0) {
    return errIssue("INVALID_SCHEMA", "zip", "not a valid ZIP archive (end-of-central-directory record not found)");
  }

  if (eocdPos >= 20 && view.getUint32(eocdPos - 20, true) === ZIP64_LOCATOR_SIG) {
    return errIssue("INVALID_SCHEMA", "zip", "ZIP64 archives are not supported for local packs");
  }

  const diskNumber = view.getUint16(eocdPos + 4, true);
  const cdStartDisk = view.getUint16(eocdPos + 6, true);
  const entriesOnDisk = view.getUint16(eocdPos + 8, true);
  const totalEntries = view.getUint16(eocdPos + 10, true);
  const cdSize = view.getUint32(eocdPos + 12, true);
  const cdOffset = view.getUint32(eocdPos + 16, true);

  if (
    diskNumber === 0xffff ||
    cdStartDisk === 0xffff ||
    entriesOnDisk === 0xffff ||
    totalEntries === 0xffff ||
    cdSize === 0xffffffff ||
    cdOffset === 0xffffffff
  ) {
    return errIssue("INVALID_SCHEMA", "zip", "ZIP64 archives are not supported for local packs");
  }
  if (diskNumber !== 0 || cdStartDisk !== 0 || entriesOnDisk !== totalEntries) {
    return errIssue("INVALID_SCHEMA", "zip", "multi-disk ZIP archives are not supported");
  }
  if (totalEntries > maxCdRecords) {
    return errIssue("ALLOCATION_BOMB", "zip", `ZIP central directory has ${totalEntries} records (max ${maxCdRecords})`);
  }
  if (cdOffset > eocdPos || cdSize > eocdPos - cdOffset) {
    return errIssue("INVALID_SCHEMA", "zip", "ZIP central directory bounds are corrupted");
  }

  const decoder = new TextDecoder("utf-8", { fatal: true });
  const cdEnd = cdOffset + cdSize;
  let cdPos = cdOffset;
  let nonDirCount = 0;

  interface RawCandidate {
    readonly rawName: string;
    readonly rawNameBytes: Uint8Array;
    readonly segments: readonly string[];
    readonly method: 0 | 8;
    readonly crc32: number;
    readonly compressedSize: number;
    readonly uncompressedSize: number;
    readonly localHeaderOffset: number;
    readonly dataOffset: number;
  }

  const candidates: RawCandidate[] = [];
  const ignoredEntries: string[] = [];

  for (let i = 0; i < totalEntries; i += 1) {
    if (cdEnd - cdPos < CD_FIXED_BYTES) {
      return errIssue("INVALID_SCHEMA", "zip", "ZIP central directory entry is truncated");
    }
    if (view.getUint32(cdPos, true) !== CD_SIG) {
      return errIssue("INVALID_SCHEMA", "zip", "ZIP central directory entry signature mismatch");
    }

    const flags = view.getUint16(cdPos + 8, true);
    const method = view.getUint16(cdPos + 10, true);
    const entryCrc = view.getUint32(cdPos + 16, true);
    const compressedSize = view.getUint32(cdPos + 20, true);
    const uncompressedSize = view.getUint32(cdPos + 24, true);
    const fnameLen = view.getUint16(cdPos + 28, true);
    const extraLen = view.getUint16(cdPos + 30, true);
    const commentLen = view.getUint16(cdPos + 32, true);
    const diskStart = view.getUint16(cdPos + 34, true);
    const externalAttrs = view.getUint32(cdPos + 38, true);
    const lfhOffset = view.getUint32(cdPos + 42, true);

    const recordLen = CD_FIXED_BYTES + fnameLen + extraLen + commentLen;
    if (recordLen > cdEnd - cdPos) {
      return errIssue("INVALID_SCHEMA", "zip", "ZIP central directory variable fields exceed directory bounds");
    }

    const rawNameBytes = zipBytes.subarray(cdPos + CD_FIXED_BYTES, cdPos + CD_FIXED_BYTES + fnameLen);
    cdPos += recordLen;

    if (
      compressedSize === 0xffffffff ||
      uncompressedSize === 0xffffffff ||
      lfhOffset === 0xffffffff ||
      diskStart === 0xffff
    ) {
      return errIssue("INVALID_SCHEMA", "zip", "ZIP64 entry headers are not supported for local packs");
    }
    if (diskStart !== 0) {
      return errIssue("INVALID_SCHEMA", "zip", "multi-disk ZIP entries are not supported");
    }
    if ((flags & FLAG_ENCRYPTED) !== 0) {
      return errIssue("INVALID_SCHEMA", "zip", "encrypted ZIP entries are not supported");
    }

    let rawName: string;
    try {
      rawName = decoder.decode(rawNameBytes);
    } catch {
      return errIssue("PATH_TRAVERSAL", "zip", "ZIP entry filename is not valid UTF-8");
    }

    const pathCheck = validateAndSplitZipPath(rawName);
    if (!pathCheck.ok) return pathCheck;

    const unixMode = externalAttrs >>> 16;
    if ((unixMode & UNIX_FILE_TYPE_MASK) === UNIX_SYMLINK_TYPE) {
      return errIssue("PATH_TRAVERSAL", "zip", `ZIP archive contains forbidden symbolic link: ${JSON.stringify(rawName)}`);
    }

    if (method !== METHOD_STORE && method !== METHOD_DEFLATE) {
      return errIssue("INVALID_SCHEMA", "zip", `unsupported ZIP compression method (${method}) for ${JSON.stringify(rawName)}`);
    }
    if (method === METHOD_STORE && compressedSize !== uncompressedSize) {
      return errIssue("INVALID_SCHEMA", "zip", `STORE entry ${JSON.stringify(rawName)} has mismatched compressed and uncompressed sizes`);
    }

    if (pathCheck.isDir) {
      continue;
    }

    nonDirCount += 1;
    if (nonDirCount > maxEntries) {
      return errIssue("ALLOCATION_BOMB", "zip", `ZIP archive contains more than ${maxEntries} files`);
    }

    if (isBenignMacMetadata(pathCheck.segments)) {
      ignoredEntries.push(rawName);
      continue;
    }

    // Cross-check Local File Header bounds, signature, flags, method, and filename bytes.
    if (lfhOffset > cdOffset || cdOffset - lfhOffset < LFH_FIXED_BYTES) {
      return errIssue("INVALID_SCHEMA", "zip", `local file header out of bounds for ${JSON.stringify(rawName)}`);
    }
    if (view.getUint32(lfhOffset, true) !== LFH_SIG) {
      return errIssue("INVALID_SCHEMA", "zip", `local file header signature mismatch for ${JSON.stringify(rawName)}`);
    }
    const lfhFlags = view.getUint16(lfhOffset + 6, true);
    const lfhMethod = view.getUint16(lfhOffset + 8, true);
    const lfhNameLen = view.getUint16(lfhOffset + 26, true);
    const lfhExtraLen = view.getUint16(lfhOffset + 28, true);
    if ((lfhFlags & FLAG_ENCRYPTED) !== 0) {
      return errIssue("INVALID_SCHEMA", "zip", `encrypted local file header for ${JSON.stringify(rawName)}`);
    }
    if (lfhMethod !== method) {
      return errIssue("INVALID_SCHEMA", "zip", `local file header compression method mismatch for ${JSON.stringify(rawName)}`);
    }
    if (LFH_FIXED_BYTES + lfhNameLen + lfhExtraLen > cdOffset - lfhOffset) {
      return errIssue("INVALID_SCHEMA", "zip", `local file header overflows central directory for ${JSON.stringify(rawName)}`);
    }
    const lfhNameBytes = zipBytes.subarray(lfhOffset + LFH_FIXED_BYTES, lfhOffset + LFH_FIXED_BYTES + lfhNameLen);
    if (!bytesEqual(lfhNameBytes, rawNameBytes)) {
      return errIssue("PATH_TRAVERSAL", "zip", `local file header filename differs from central directory for ${JSON.stringify(rawName)}`);
    }
    const dataOffset = lfhOffset + LFH_FIXED_BYTES + lfhNameLen + lfhExtraLen;
    if (compressedSize > cdOffset - dataOffset) {
      return errIssue("INVALID_SCHEMA", "zip", `entry payload overflows central directory for ${JSON.stringify(rawName)}`);
    }

    candidates.push({
      rawName,
      rawNameBytes,
      segments: pathCheck.segments,
      method,
      crc32: entryCrc,
      compressedSize,
      uncompressedSize,
      localHeaderOffset: lfhOffset,
      dataOffset,
    });
  }

  if (cdPos !== cdEnd) {
    return errIssue("INVALID_SCHEMA", "zip", "ZIP central directory contains unexpected trailing bytes");
  }
  if (candidates.length === 0) {
    return errIssue("INVALID_SCHEMA", "zip", "ZIP archive contains no pack files");
  }

  const hasRootManifest = candidates.some((c) => c.segments.length === 1 && c.segments[0] === "tabletopcv-pack.json");
  let strippedPrefix: string | null = null;

  if (hasRootManifest) {
    for (const c of candidates) {
      if (c.segments.length !== 1) {
        return errIssue("PATH_TRAVERSAL", "zip", `unexpected nested path inside ZIP: ${JSON.stringify(c.rawName)}`);
      }
    }
  } else {
    const first = candidates[0]!;
    if (first.segments.length !== 2) {
      if (first.segments.length > 2) {
        return errIssue("PATH_TRAVERSAL", "zip", `unexpected nested path inside ZIP: ${JSON.stringify(first.rawName)}`);
      }
      return errIssue("INVALID_SCHEMA", "zip", 'ZIP archive does not contain "tabletopcv-pack.json" at its root');
    }
    const commonTop = first.segments[0]!;
    for (const c of candidates) {
      if (c.segments.length !== 2) {
        return errIssue("PATH_TRAVERSAL", "zip", `ZIP archive mixes depths or has nested subdirectories: ${JSON.stringify(c.rawName)}`);
      }
      if (c.segments[0] !== commonTop) {
        return errIssue("INVALID_SCHEMA", "zip", `ZIP archive files do not share one top-level folder (found ${JSON.stringify(commonTop)} and ${JSON.stringify(c.segments[0])})`);
      }
    }
    strippedPrefix = commonTop;
  }

  const entries = new Map<string, ZipEntryMeta>();
  for (const c of candidates) {
    const name = strippedPrefix !== null ? c.segments[1]! : c.segments[0]!;
    if (entries.has(name)) {
      return errIssue("INVALID_SCHEMA", "zip", `duplicate filename in ZIP after normalization: ${JSON.stringify(name)}`);
    }
    entries.set(name, {
      name,
      rawName: c.rawName,
      method: c.method,
      crc32: c.crc32,
      compressedSize: c.compressedSize,
      uncompressedSize: c.uncompressedSize,
      localHeaderOffset: c.localHeaderOffset,
      dataOffset: c.dataOffset,
    });
  }

  return { ok: true, index: { entries, ignoredEntries, strippedPrefix } };
}

function concatChunks(chunks: readonly Uint8Array[], totalBytes: number): Uint8Array {
  const out = new Uint8Array(totalBytes);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out;
}

/**
 * Extract one indexed ZIP entry with strict per-file and cumulative byte caps, streaming
 * DEFLATE bomb cancellation, exact size enforcement, and IEEE CRC-32 verification.
 */
export async function extractZipEntry(
  zipBytes: Uint8Array,
  entry: ZipEntryMeta,
  opts: ZipExtractEntryOptions,
): Promise<ZipResult<{ readonly bytes: Uint8Array }>> {
  const effectiveCap =
    opts.remainingTotalBytes !== undefined ? Math.min(opts.maxBytes, opts.remainingTotalBytes) : opts.maxBytes;

  if (effectiveCap < 0 || entry.uncompressedSize > effectiveCap) {
    return errIssue(
      "BYTE_CAP_EXCEEDED",
      entry.name,
      `"${entry.name}" (${entry.uncompressedSize} bytes) exceeds cap ${Math.max(0, effectiveCap)} bytes`,
    );
  }

  const payload = zipBytes.subarray(entry.dataOffset, entry.dataOffset + entry.compressedSize);
  let out: Uint8Array;

  if (entry.method === METHOD_STORE) {
    out = payload.slice();
  } else {
    if (typeof DecompressionStream === "undefined") {
      return errIssue("INVALID_SCHEMA", entry.name, "browser does not support DecompressionStream(\"deflate-raw\")");
    }
    const ds = new DecompressionStream("deflate-raw");
    const writer = ds.writable.getWriter();
    const reader = ds.readable.getReader();

    // Write without awaiting before reading so backpressure never deadlocks and bomb aborts unwind cleanly.
    const writePromise = writer
      .write(payload.slice())
      .then(() => writer.close())
      .catch(() => undefined);

    const chunks: Uint8Array[] = [];
    let total = 0;
    let bombCode: "BYTE_CAP_EXCEEDED" | "ALLOCATION_BOMB" | null = null;
    let bombMessage: string | null = null;

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (!value || value.byteLength === 0) continue;
        total += value.byteLength;
        if (total > effectiveCap) {
          bombCode = "BYTE_CAP_EXCEEDED";
          bombMessage = `decompressed "${entry.name}" exceeded byte cap (${effectiveCap} bytes)`;
          await reader.cancel(new Error(bombMessage)).catch(() => undefined);
          await writer.abort(new Error(bombMessage)).catch(() => undefined);
          break;
        }
        if (total > entry.uncompressedSize) {
          bombCode = "ALLOCATION_BOMB";
          bombMessage = `decompressed "${entry.name}" exceeded declared size (${entry.uncompressedSize} bytes)`;
          await reader.cancel(new Error(bombMessage)).catch(() => undefined);
          await writer.abort(new Error(bombMessage)).catch(() => undefined);
          break;
        }
        chunks.push(value);
      }
    } catch (err) {
      await reader.cancel().catch(() => undefined);
      await writer.abort().catch(() => undefined);
      await writePromise;
      return errIssue("INVALID_SCHEMA", entry.name, `DEFLATE decompression failed for "${entry.name}": ${String(err)}`);
    }

    await writePromise;
    if (bombCode !== null && bombMessage !== null) {
      return errIssue(bombCode, entry.name, bombMessage);
    }
    if (total !== entry.uncompressedSize) {
      return errIssue(
        "BYTE_MISMATCH",
        entry.name,
        `decompressed "${entry.name}" size ${total} does not match declared size ${entry.uncompressedSize}`,
      );
    }
    out = concatChunks(chunks, total);
  }

  const actualCrc = crc32(out);
  if (actualCrc !== entry.crc32) {
    return errIssue(
      "ASSET_MISMATCH",
      entry.name,
      `CRC-32 mismatch for "${entry.name}" (expected ${entry.crc32.toString(16).padStart(8, "0")}, got ${actualCrc.toString(16).padStart(8, "0")})`,
    );
  }

  return { ok: true, bytes: out };
}

/**
 * Index a local pack `.zip` and extract ONLY `tabletopcv-pack.json` so the manifest can be
 * validated before extracting any referenced binary assets.
 */
export async function extractPackZipManifest(
  zipBytes: Uint8Array,
  opts: ZipIndexOptions = {},
): Promise<ZipResult<{ readonly index: ZipIndex; readonly manifestBytes: Uint8Array }>> {
  const indexed = indexPackZip(zipBytes, opts);
  if (!indexed.ok) return indexed;

  const entry = indexed.index.entries.get("tabletopcv-pack.json");
  if (!entry) {
    return errIssue("INVALID_SCHEMA", "manifest", 'ZIP archive does not contain "tabletopcv-pack.json" at its root');
  }
  const extracted = await extractZipEntry(zipBytes, entry, {
    maxBytes: PACK_LIMITS.manifestBytes,
    remainingTotalBytes: MODE_A_PARSE_CEILINGS.maxLocalFolderTotalBytes,
  });
  if (!extracted.ok) return extracted;
  return { ok: true, index: indexed.index, manifestBytes: extracted.bytes };
}

/**
 * Selectively extract ONLY the manifest-referenced `catalog.path`, `bank.path`, and optional
 * `bank.spatialPath` entries with their exact `PACK_LIMITS.*` and cumulative size caps.
 */
export async function extractPackZipAssets(
  zipBytes: Uint8Array,
  index: ZipIndex,
  paths: {
    readonly catalogPath: string | undefined;
    readonly bankPath: string | undefined;
    readonly spatialPath?: string | undefined;
  },
  opts: {
    readonly manifestBytesConsumed?: number;
    readonly maxTotalExtractedBytes?: number;
  } = {},
): Promise<
  ZipResult<{
    readonly catalogBytes: Uint8Array;
    readonly bankBytes: Uint8Array;
    readonly spatialBytes: Uint8Array | null;
  }>
> {
  const maxTotal = opts.maxTotalExtractedBytes ?? MODE_A_PARSE_CEILINGS.maxLocalFolderTotalBytes;
  let consumed = opts.manifestBytesConsumed ?? 0;

  const pullOne = async (
    relPath: string | undefined,
    field: string,
    perFileCap: number,
  ): Promise<ZipResult<{ readonly bytes: Uint8Array }>> => {
    if (!relPath) {
      return errIssue("INVALID_SCHEMA", field, `missing local path for ${field}`);
    }
    const pathErr = validatePackLocalPath(relPath, field);
    if (pathErr) return { ok: false, issue: pathErr };
    const entry = index.entries.get(relPath);
    if (!entry) {
      return errIssue("ASSET_MISMATCH", field, `ZIP archive is missing "${relPath}"`);
    }
    const res = await extractZipEntry(zipBytes, entry, {
      maxBytes: perFileCap,
      remainingTotalBytes: maxTotal - consumed,
    });
    if (!res.ok) return res;
    consumed += res.bytes.byteLength;
    return res;
  };

  const catRes = await pullOne(paths.catalogPath, "catalog.path", PACK_LIMITS.catalogBytes);
  if (!catRes.ok) return catRes;

  const bankRes = await pullOne(paths.bankPath, "bank.path", PACK_LIMITS.bankBytes);
  if (!bankRes.ok) return bankRes;

  let spatialBytes: Uint8Array | null = null;
  if (paths.spatialPath !== undefined) {
    const spRes = await pullOne(paths.spatialPath, "bank.spatialPath", PACK_LIMITS.spatialBytes);
    if (!spRes.ok) return spRes;
    spatialBytes = spRes.bytes;
  }

  return {
    ok: true,
    catalogBytes: catRes.bytes,
    bankBytes: bankRes.bytes,
    spatialBytes,
  };
}
