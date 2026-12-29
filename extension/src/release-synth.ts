// SPDX-License-Identifier: Apache-2.0
// Synthesize a valid `VisionRelease` (`release.json`, `identity-groups.json`) + `files` Blob map
// from a verified Game Pack v1 + bundled universal v0.24.0 ONNX weights metadata so `worker.js`
// (`loadRelease(..., { files })`) executes 100% offline with zero network calls.

import { clampPackAccept, type PackBankEntry, type PackManifestV1 } from "@tabletopcv/pack";
import { PREPROCESSING } from "@tabletopcv/preprocess";
import type { ExecutionProvider } from "@tabletopcv/providers";

import { sha256Hex } from "./pack-verify.js";

export interface BundledDetectorMeta {
  readonly tier: "quad-s" | "quad-nano";
  readonly path: string;
  readonly version: string;
  readonly weights: "fp32" | "fp16w" | "int8w";
  readonly sha256: string;
  readonly bytes: number;
  readonly inputWidth: number;
  readonly inputHeight: number;
  readonly inputName: string;
  readonly outputName: string;
  readonly classes: readonly string[];
  readonly quadOutput: boolean;
}

export interface BundledModelsMeta {
  readonly schemaVersion: 1;
  readonly standin: boolean;
  readonly modelProfile: string;
  readonly ortWeb: string;
  readonly recognizer: {
    readonly path: string;
    readonly version: string;
    readonly weights: "fp32" | "fp16w" | "int8w";
    readonly sha256: string;
    readonly bytes: number;
    readonly dim: number;
    readonly inputName: string;
    readonly outputName: string;
    readonly preprocessing: "dinov2_224" | "full128";
  };
  readonly detectors: {
    readonly webgpu: BundledDetectorMeta;
    readonly wasm: BundledDetectorMeta;
  };
}

export interface SynthesizedReleaseBundle {
  readonly releaseUrl: "release.json";
  readonly files: Record<string, Blob>;
  readonly providers: ExecutionProvider[];
  readonly detectorTier: "quad-s" | "quad-nano";
  readonly spatialUrl?: "spatial.bin";
  readonly spatialIndexSha256?: string;
}

const YOLOX_STRIDES = [8, 16, 32] as const;
const QUAD_CORNER_COLUMNS = ["x0", "y0", "x1", "y1", "x2", "y2", "x3", "y3"] as const;

function anchorCount(width: number, height: number): number {
  return YOLOX_STRIDES.reduce((n, s) => n + Math.floor(width / s) * Math.floor(height / s), 0);
}

/** Canonical compact sorted-keys JSON matching `cardvision/bank/release.py` and `browser/src/release.ts`. */
function canonicalJson(value: unknown): string {
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map((item) => canonicalJson(item)).join(",")}]`;
  const obj = value as Record<string, unknown>;
  const keys = Object.keys(obj).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  return `{${keys.map((k) => `${JSON.stringify(k)}:${canonicalJson(obj[k])}`).join(",")}}`;
}

function compareCodeUnits(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

interface ParsedCatalogSlim {
  readonly game: string;
  readonly locale: string;
  readonly identity: "name" | "printing";
  readonly cards: ReadonlyArray<{ readonly id: string; readonly name: string; readonly printingOf: string | null }>;
}

function parseCatalogForIdentity(raw: unknown): ParsedCatalogSlim {
  const obj = raw as Record<string, unknown>;
  const identity = obj.identity === "printing" ? "printing" : "name";
  const rawCards = Array.isArray(obj.cards) ? obj.cards : [];
  const cards = rawCards.map((c) => {
    const row = c as Record<string, unknown>;
    return {
      id: String(row.id),
      name: String(row.name),
      printingOf: typeof row.printingOf === "string" ? row.printingOf : null,
    };
  });
  return {
    game: typeof obj.game === "string" && obj.game.trim() ? obj.game : "pack",
    locale: typeof obj.locale === "string" && obj.locale.trim() ? obj.locale : "en",
    identity,
    cards,
  };
}

function buildIdentityGroupsDoc(
  catalog: ParsedCatalogSlim,
  bankCardIds: readonly string[],
  bankSha256: string,
): Record<string, unknown> {
  const bankSet = new Set(bankCardIds);
  const byKey = new Map<string, string[]>();
  const sortedCards = [...catalog.cards].filter((c) => bankSet.has(c.id)).sort((a, b) => compareCodeUnits(a.id, b.id));
  for (const card of sortedCards) {
    const key = catalog.identity === "printing" ? card.printingOf ?? card.id : card.name;
    const list = byKey.get(key);
    if (list) list.push(card.id);
    else byKey.set(key, [card.id]);
  }
  const groups = [...byKey.values()].filter((g) => g.length >= 2).sort((a, b) => compareCodeUnits(a[0]!, b[0]!));
  const representative: Record<string, string> = {};
  for (const members of groups) {
    const rep = members[0]!;
    for (let i = 1; i < members.length; i += 1) {
      representative[members[i]!] = rep;
    }
  }
  return {
    schemaVersion: 1,
    kind: "identity-groups",
    version: 1,
    bank: { sha256: bankSha256 },
    rule: { level: catalog.identity },
    groups,
    representative,
  };
}

function readBankHeaderMeta(bankBytes: Uint8Array): { version: number; model: string; cardIds: string[]; cardCount: number; entryCount: number } {
  const magic = [0x43, 0x56, 0x42, 0x41, 0x4e, 0x4b, 0x00, 0x01];
  const isBin = bankBytes.byteLength >= 12 && magic.every((b, i) => bankBytes[i] === b);
  if (isBin) {
    const headerLen = new DataView(bankBytes.buffer, bankBytes.byteOffset, bankBytes.byteLength).getUint32(8, true);
    const hdr = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bankBytes.subarray(12, 12 + headerLen))) as {
      version: number;
      model: string;
      cardIds: string[];
      entryCount: number;
    };
    return {
      version: hdr.version,
      model: hdr.model,
      cardIds: hdr.cardIds,
      cardCount: new Set(hdr.cardIds).size,
      entryCount: hdr.entryCount,
    };
  }
  const doc = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bankBytes)) as {
    version: number;
    model: string;
    entries: Array<{ cardId: string }>;
  };
  const cardIds = doc.entries.map((e) => e.cardId);
  return {
    version: doc.version,
    model: doc.model,
    cardIds,
    cardCount: new Set(cardIds).size,
    entryCount: doc.entries.length,
  };
}

/**
 * Assemble an in-memory, 100% offline `release.json` + `files` bundle for `worker.js`.
 * Routes to `yolox_s` when `useWebGpu === true` and `yolox_nano` when `useWebGpu === false`
 * (non-WebGPU devices, GPU-less CWS reviewer VMs, or `?exclude=webgpu` crash recovery).
 */
export async function synthesizePackRelease(params: {
  readonly manifest: PackManifestV1;
  readonly bank: PackBankEntry;
  readonly catalogBlob: Blob;
  readonly bankBlob: Blob;
  readonly spatialBlob: Blob | null;
  readonly models: BundledModelsMeta;
  readonly detectorBlob: Blob;
  readonly recognizerBlob: Blob;
  readonly useWebGpu: boolean;
}): Promise<SynthesizedReleaseBundle> {
  const detMeta = params.useWebGpu ? params.models.detectors.webgpu : params.models.detectors.wasm;
  const recMeta = params.models.recognizer;
  const providers: ExecutionProvider[] = params.useWebGpu ? ["webgpu", "wasm"] : ["wasm"];

  const catalogBytes = new Uint8Array(await params.catalogBlob.arrayBuffer());
  const bankBytes = new Uint8Array(await params.bankBlob.arrayBuffer());
  const catalogParsed = parseCatalogForIdentity(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(catalogBytes)));
  const bankCounts = readBankHeaderMeta(bankBytes);

  const groupsDoc = buildIdentityGroupsDoc(catalogParsed, bankCounts.cardIds, params.bank.sha256);
  const groupsBytes = new TextEncoder().encode(JSON.stringify(groupsDoc));
  const groupsSha = await sha256Hex(groupsBytes);
  const groupsBlob = new Blob([groupsBytes], { type: "application/json" });

  const classes = [...detMeta.classes];
  const columns = detMeta.quadOutput
    ? ["cx", "cy", "w", "h", ...QUAD_CORNER_COLUMNS, "obj", ...classes.map((c) => `cls_${c}`)]
    : ["cx", "cy", "w", "h", "obj", ...classes.map((c) => `cls_${c}`)];

  const { acceptTau: tau, acceptDelta: delta } = clampPackAccept(params.bank.acceptTau, params.bank.acceptDelta);
  const detectorFileName = "detector.onnx";
  const recognizerFileName = "recognizer.onnx";
  const bankFileName = "bank.bin";
  const catalogFileName = "catalog.json";
  const groupsFileName = "identity-groups.json";

  const bodyWithoutId = {
    schemaVersion: 1,
    kind: "vision-release",
    game: catalogParsed.game,
    locale: catalogParsed.locale,
    detector: {
      arm: "yolox",
      version: detMeta.version,
      path: detectorFileName,
      sha256: detMeta.sha256,
      bytes: detMeta.bytes,
      weights: detMeta.weights,
      input: { width: detMeta.inputWidth, height: detMeta.inputHeight },
      decode: {
        inputName: detMeta.inputName,
        outputName: detMeta.outputName,
        layout: "NCHW",
        channels: "BGR",
        scale: "0-255",
        letterbox: {
          width: detMeta.inputWidth,
          height: detMeta.inputHeight,
          pad: 114,
          anchor: "top-left",
          resize: "pillow-bilinear",
          ratio: "min(height / frameHeight, width / frameWidth)",
          size: "round(frame * ratio)",
        },
        output: {
          anchors: anchorCount(detMeta.inputWidth, detMeta.inputHeight),
          columns,
          boxes: "cx, cy, w, h in letterbox px (decoded in the graph); frame px = / ratio",
        },
        classes,
        score: "obj * max(cls)",
        class: "argmax(cls)",
        threshold: 0.3,
        nms: {
          iou: 0.45,
          classAgnostic: true,
          greedy: true,
          ...(detMeta.quadOutput ? { polygon: true } : {}),
        },
        maxProposals: 80,
      },
      faceClass: 0,
      minCropPx: 24,
    },
    recognizer: {
      version: bankCounts.model || recMeta.version,
      path: recognizerFileName,
      sha256: recMeta.sha256,
      bytes: recMeta.bytes,
      weights: recMeta.weights,
      dim: recMeta.dim,
      inputName: recMeta.inputName,
      outputName: recMeta.outputName,
      preprocessing: PREPROCESSING[recMeta.preprocessing],
    },
    bank: {
      version: bankCounts.version,
      path: bankFileName,
      sha256: params.bank.sha256,
      bytes: params.bank.bytes,
      cardCount: bankCounts.cardCount,
      entryCount: bankCounts.entryCount,
      aggregation: "mean",
    },
    identity: {
      level: catalogParsed.identity,
      groups: {
        version: 1,
        path: groupsFileName,
        sha256: groupsSha,
        bytes: groupsBytes.byteLength,
      },
      display: "best-printing",
    },
    catalog: {
      path: catalogFileName,
      sha256: params.manifest.catalog.sha256,
      bytes: params.manifest.catalog.bytes,
      cardCount: catalogParsed.cards.length,
    },
    accept: {
      tau,
      delta,
      rotationRetry: params.bank.rotationRetry !== false,
    },
    hover: {
      selection: "accepted-nms",
      maxAgeMs: 2000,
    },
    runtime: {
      ortWeb: params.models.ortWeb,
      executionProviders: providers,
      wasmThreads: 1,
      analysisWidth: { min: 720, max: 1920 },
    },
  };

  const id = (await sha256Hex(new TextEncoder().encode(canonicalJson(bodyWithoutId)))).slice(0, 16);
  const releaseDoc = { id, ...bodyWithoutId };
  const releaseBlob = new Blob([JSON.stringify(releaseDoc)], { type: "application/json" });

  const files: Record<string, Blob> = {
    "release.json": releaseBlob,
    [detectorFileName]: params.detectorBlob,
    [recognizerFileName]: params.recognizerBlob,
    [catalogFileName]: params.catalogBlob,
    [bankFileName]: params.bankBlob,
    [groupsFileName]: groupsBlob,
  };
  if (params.spatialBlob) {
    files["spatial.bin"] = params.spatialBlob;
  }

  return {
    releaseUrl: "release.json",
    files,
    providers,
    detectorTier: detMeta.tier,
    ...(params.spatialBlob && params.bank.spatialSha256
      ? { spatialUrl: "spatial.bin" as const, spatialIndexSha256: params.bank.spatialSha256 }
      : {}),
  };
}
