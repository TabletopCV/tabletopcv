// SPDX-License-Identifier: Apache-2.0
// Pure untrusted-pack validation core executed inside the zero-API isolated parse worker
// (and tested directly in unit tests). Enforces Mode A v0.1 defensive pre-allocation bounds
// on top of `@tabletopcv/core`'s Pack v1 validators.

import {
  type PackBankEntry,
  type PackIssue,
  type PackManifestV1,
  type PackMode,
  selectPackBank,
  validatePackBankBytes,
  validatePackCatalog,
  validatePackManifest,
  validatePackSpatialBytes,
} from "@tabletopcv/pack";

import { MODE_A_PARSE_CEILINGS, SUPPORTED_MODEL_PROFILE } from "./constants.js";

export interface ParseWorkerRequest {
  readonly id: number;
  readonly expectedMode: PackMode;
  readonly manifestBytes: ArrayBuffer;
  readonly catalogBytes: ArrayBuffer;
  readonly bankBytes: ArrayBuffer;
  readonly spatialBytes: ArrayBuffer | null;
}

export type ParseWorkerResponse =
  | {
      readonly id: number;
      readonly ok: true;
      readonly manifest: PackManifestV1;
      readonly bank: PackBankEntry;
      readonly cardCount: number;
    }
  | {
      readonly id: number;
      readonly ok: false;
      readonly issues: readonly PackIssue[];
    };

const CVBANK_MAGIC = [0x43, 0x56, 0x42, 0x41, 0x4e, 0x4b, 0x00, 0x01] as const;
const CVSPAT_PREFIX = [0x43, 0x56, 0x53, 0x50, 0x41, 0x54, 0x00] as const;

function startsWith(bytes: Uint8Array, prefix: readonly number[]): boolean {
  if (bytes.byteLength < prefix.length) return false;
  for (let i = 0; i < prefix.length; i += 1) {
    if (bytes[i] !== prefix[i]) return false;
  }
  return true;
}

/** Extra Mode A pre-allocation gate checked BEFORE calling into binary parsers. */
export function checkModeABankCeilings(bytes: Uint8Array): PackIssue | null {
  if (bytes.byteLength > MODE_A_PARSE_CEILINGS.bankBytes) {
    return { code: "BYTE_CAP_EXCEEDED", path: "bank", message: `bank exceeds ${MODE_A_PARSE_CEILINGS.bankBytes} bytes` };
  }
  if (!startsWith(bytes, CVBANK_MAGIC)) return null; // JSON bank checked by validatePackBankBytes
  if (bytes.byteLength < 12) {
    return { code: "ALLOCATION_BOMB", path: "bank", message: "binary bank truncated before header length" };
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLen = view.getUint32(8, true);
  if (headerLen > MODE_A_PARSE_CEILINGS.maxBankHeaderBytes || headerLen > bytes.byteLength - 12) {
    return {
      code: "ALLOCATION_BOMB",
      path: "bank",
      message: `binary bank header length ${headerLen} exceeds Mode A cap ${MODE_A_PARSE_CEILINGS.maxBankHeaderBytes}`,
    };
  }
  let hdr: Record<string, unknown>;
  try {
    const parsed: unknown = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes.subarray(12, 12 + headerLen)));
    if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
      return { code: "ALLOCATION_BOMB", path: "bank", message: "binary bank header is not a JSON object" };
    }
    hdr = parsed as Record<string, unknown>;
  } catch {
    return { code: "ALLOCATION_BOMB", path: "bank", message: "binary bank header is not valid UTF-8 JSON" };
  }
  const dim = hdr.dim;
  const entryCount = hdr.entryCount;
  if (typeof dim !== "number" || !Number.isInteger(dim) || dim <= 0 || dim > MODE_A_PARSE_CEILINGS.maxBankDim) {
    return { code: "ALLOCATION_BOMB", path: "bank.dim", message: `bank dim ${String(dim)} exceeds Mode A cap ${MODE_A_PARSE_CEILINGS.maxBankDim}` };
  }
  if (typeof entryCount !== "number" || !Number.isInteger(entryCount) || entryCount <= 0 || entryCount > MODE_A_PARSE_CEILINGS.maxBankEntries) {
    return {
      code: "ALLOCATION_BOMB",
      path: "bank.entryCount",
      message: `bank entryCount ${String(entryCount)} exceeds Mode A cap ${MODE_A_PARSE_CEILINGS.maxBankEntries}`,
    };
  }
  return null;
}

/** Extra Mode A pre-allocation gate for `spatial.bin` checked BEFORE `parseSpatialIndex`. */
export function checkModeASpatialCeilings(bytes: Uint8Array): PackIssue | null {
  if (bytes.byteLength > MODE_A_PARSE_CEILINGS.spatialBytes) {
    return { code: "BYTE_CAP_EXCEEDED", path: "spatial", message: `spatial index exceeds ${MODE_A_PARSE_CEILINGS.spatialBytes} bytes` };
  }
  if (!startsWith(bytes, CVSPAT_PREFIX) || bytes.byteLength < 12) {
    return { code: "ALLOCATION_BOMB", path: "spatial", message: "spatial index missing CVSPAT magic or truncated" };
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLen = view.getUint32(8, true);
  if (headerLen > MODE_A_PARSE_CEILINGS.maxSpatialHeaderBytes || headerLen > bytes.byteLength - 12) {
    return {
      code: "ALLOCATION_BOMB",
      path: "spatial",
      message: `spatial header length ${headerLen} exceeds Mode A cap ${MODE_A_PARSE_CEILINGS.maxSpatialHeaderBytes}`,
    };
  }
  let hdr: Record<string, unknown>;
  try {
    const parsed: unknown = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes.subarray(12, 12 + headerLen)));
    if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
      return { code: "ALLOCATION_BOMB", path: "spatial", message: "spatial header is not a JSON object" };
    }
    hdr = parsed as Record<string, unknown>;
  } catch {
    return { code: "ALLOCATION_BOMB", path: "spatial", message: "spatial header is not valid UTF-8 JSON" };
  }
  const cardCount = hdr.cardCount;
  if (typeof cardCount !== "number" || !Number.isInteger(cardCount) || cardCount < 0 || cardCount > MODE_A_PARSE_CEILINGS.maxSpatialCards) {
    return {
      code: "ALLOCATION_BOMB",
      path: "spatial.cardCount",
      message: `spatial cardCount ${String(cardCount)} exceeds Mode A cap ${MODE_A_PARSE_CEILINGS.maxSpatialCards}`,
    };
  }
  return null;
}

/** Validate a full untrusted pack payload end-to-end inside an isolated worker context. */
export async function validateUntrustedPackPayload(req: ParseWorkerRequest): Promise<ParseWorkerResponse> {
  const manifestU8 = new Uint8Array(req.manifestBytes);
  if (manifestU8.byteLength > MODE_A_PARSE_CEILINGS.manifestBytes) {
    return {
      id: req.id,
      ok: false,
      issues: [{ code: "BYTE_CAP_EXCEEDED", path: "manifest", message: `manifest exceeds ${MODE_A_PARSE_CEILINGS.manifestBytes} bytes` }],
    };
  }

  let rawManifest: unknown;
  try {
    rawManifest = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(manifestU8));
  } catch (err) {
    return {
      id: req.id,
      ok: false,
      issues: [{ code: "INVALID_SCHEMA", path: "manifest", message: `manifest JSON parse failed: ${String(err)}` }],
    };
  }

  const manifestRes = validatePackManifest(rawManifest, {
    expectedMode: req.expectedMode,
    modelProfile: SUPPORTED_MODEL_PROFILE,
    allowOptInArt: false,
  });
  if (!manifestRes.ok || !manifestRes.manifest) {
    return { id: req.id, ok: false, issues: manifestRes.issues };
  }

  const bankSelection = selectPackBank(manifestRes.manifest, SUPPORTED_MODEL_PROFILE);
  if (!bankSelection.ok) {
    return { id: req.id, ok: false, issues: [bankSelection.issue] };
  }

  const catalogU8 = new Uint8Array(req.catalogBytes);
  const catRes = await validatePackCatalog(catalogU8, manifestRes.manifest.catalog);
  if (catRes.issues.length > 0 || !catRes.cardIds) {
    return { id: req.id, ok: false, issues: catRes.issues };
  }

  const bankU8 = new Uint8Array(req.bankBytes);
  const bankCeilingErr = checkModeABankCeilings(bankU8);
  if (bankCeilingErr) {
    return { id: req.id, ok: false, issues: [bankCeilingErr] };
  }
  const bankIssues = await validatePackBankBytes(bankU8, bankSelection.bank, {
    catalogCardIds: catRes.cardIds,
    expectedPreprocessing: "dinov2_224",
  });
  if (bankIssues.length > 0) {
    return { id: req.id, ok: false, issues: bankIssues };
  }

  const expectsSpatial = Boolean(bankSelection.bank.spatialUrl || bankSelection.bank.spatialPath);
  if (expectsSpatial) {
    if (!req.spatialBytes) {
      return {
        id: req.id,
        ok: false,
        issues: [{ code: "ASSET_MISMATCH", path: "spatial", message: "manifest declares a spatial index, but no spatial bytes were provided" }],
      };
    }
    const spatialU8 = new Uint8Array(req.spatialBytes);
    const spCeilingErr = checkModeASpatialCeilings(spatialU8);
    if (spCeilingErr) {
      return { id: req.id, ok: false, issues: [spCeilingErr] };
    }
    const spIssues = await validatePackSpatialBytes(spatialU8, bankSelection.bank);
    if (spIssues.length > 0) {
      return { id: req.id, ok: false, issues: spIssues };
    }
  } else if (req.spatialBytes !== null) {
    return {
      id: req.id,
      ok: false,
      issues: [{ code: "ASSET_MISMATCH", path: "spatial", message: "unexpected spatial bytes for a pack without a spatial index" }],
    };
  }

  return {
    id: req.id,
    ok: true,
    manifest: manifestRes.manifest,
    bank: bankSelection.bank,
    cardCount: catRes.cardIds.length,
  };
}
