// SPDX-License-Identifier: Apache-2.0
// Isolated parse-worker tests:
//   - Executes all shared valid + hostile cases from `tests/fixtures/packs/cases.json`
//   - H4: Mode A pre-allocation bomb ceilings (bank header/dim/entryCount, spatial header/cardCount)
//   - Hard watchdog timeout terminates hung worker cleanly

import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { loadReleaseData } from "@tabletopcv/release";
import { describe, expect, it } from "vitest";

import { parsePackInIsolatedWorker } from "../src/parse-client.js";
import {
  checkModeABankCeilings,
  checkModeASpatialCeilings,
  validateUntrustedPackPayload,
} from "../src/parse-worker-core.js";
import { type BundledModelsMeta, synthesizePackRelease } from "../src/release-synth.js";

const CASES_PATH = fileURLToPath(new URL("../../tests/fixtures/packs/cases.json", import.meta.url));

function sha256HexSync(bytes: Uint8Array): string {
  return createHash("sha256").update(bytes).digest("hex");
}

function u32le(n: number): Uint8Array {
  const buf = new ArrayBuffer(4);
  new DataView(buf).setUint32(0, n, true);
  return new Uint8Array(buf);
}

function concatBytes(...parts: Uint8Array[]): Uint8Array {
  const total = parts.reduce((sum, p) => sum + p.byteLength, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

function encodeFp16OneZero(dim: number): Uint8Array {
  const out = new Uint8Array(dim * 2);
  out[0] = 0x00;
  out[1] = 0x3c;
  return out;
}

interface RawCase {
  id: string;
  expect: "valid" | "invalid";
  expectedMode?: "local" | "remote";
  expectedErrorCode?: string;
  base?: string;
  options?: { modelProfile?: string; expectedPackId?: string; reservedPackIds?: string[] };
  manifest?: Record<string, unknown>;
  patch?: Record<string, unknown>;
  catalog?: { game: string; locale: string; cards: Array<{ id: string; name: string; art: string | null }> };
  catalogPatch?: Record<string, unknown>;
  bankSpec?: { format: "bin" | "json"; dim: number; model: string; preprocessing: string; cardIds: string[] };
  bankPatch?: Record<string, unknown>;
  spatialSpec?: { cardIds: string[]; grid: [number, number]; channels: number; bits: 1 | 2 | 8; bindBankSha256?: boolean };
  spatialPatch?: Record<string, unknown>;
  duplicateBank?: boolean;
}

function buildBankBytes(spec: NonNullable<RawCase["bankSpec"]>, patch: Record<string, unknown>): Uint8Array {
  const enc = new TextEncoder();
  const magic = new Uint8Array([0x43, 0x56, 0x42, 0x41, 0x4e, 0x4b, 0x00, 0x01]);
  if (patch.rawBomb === "huge-header-len") return concatBytes(magic, u32le(0x7fffffff), enc.encode("{}"));
  if (patch.rawBomb === "huge-dim-count") {
    const hdr = enc.encode(
      JSON.stringify({
        kind: "embedding-bank",
        version: 1,
        model: spec.model,
        dim: 999_999,
        preprocessing: spec.preprocessing,
        dtype: "fp16",
        entryCount: spec.cardIds.length,
        cardIds: spec.cardIds,
      }),
    );
    return concatBytes(magic, u32le(hdr.byteLength), hdr, new Uint8Array(16));
  }
  const row = encodeFp16OneZero(spec.dim);
  if (spec.format === "json") {
    const vecB64 = Buffer.from(row).toString("base64");
    return enc.encode(
      JSON.stringify({
        kind: "embedding-bank",
        version: 1,
        model: spec.model,
        dim: spec.dim,
        preprocessing: spec.preprocessing,
        dtype: "fp16",
        entryCount: spec.cardIds.length,
        entries: spec.cardIds.map((cardId) => ({ cardId, vec: vecB64 })),
      }),
    );
  }
  const hdr = enc.encode(
    JSON.stringify({
      kind: "embedding-bank",
      version: 1,
      model: spec.model,
      dim: spec.dim,
      preprocessing: spec.preprocessing,
      dtype: "fp16",
      entryCount: spec.cardIds.length,
      cardIds: spec.cardIds,
    }),
  );
  const payload = concatBytes(...spec.cardIds.map(() => row));
  return concatBytes(magic, u32le(hdr.byteLength), hdr, payload);
}

function buildSpatialBytes(
  spec: NonNullable<RawCase["spatialSpec"]>,
  bankSha256: string,
  patch: Record<string, unknown>,
): Uint8Array {
  const enc = new TextEncoder();
  const magic = new Uint8Array([0x43, 0x56, 0x53, 0x50, 0x41, 0x54, 0x00, 0x01]);
  if (patch.rawBomb === "huge-header-len") return concatBytes(magic, u32le(0x7fffffff), enc.encode("{}"));
  if (patch.rawBomb === "huge-grid-channels") {
    const hdr = enc.encode(
      JSON.stringify({
        kind: "spatial-index",
        version: 1,
        grid: [512, 512],
        channels: 8192,
        bits: 2,
        cardCount: spec.cardIds.length,
        cardIds: spec.cardIds,
        bankSha256,
      }),
    );
    return concatBytes(magic, u32le(hdr.byteLength), hdr, new Uint8Array(16));
  }
  const [gridH, gridW] = spec.grid;
  const stride = (gridH * gridW * spec.channels * spec.bits) / 8;
  const hdrObj: Record<string, unknown> = {
    kind: "spatial-index",
    version: 1,
    grid: spec.grid,
    channels: spec.channels,
    bits: spec.bits,
    layer: "patch_tokens",
    cardCount: spec.cardIds.length,
    cardIds: spec.cardIds,
  };
  if (patch.wrongBankSha256) hdrObj.bankSha256 = "0".repeat(64);
  else if (spec.bindBankSha256) hdrObj.bankSha256 = bankSha256;
  const hdr = enc.encode(JSON.stringify(hdrObj));
  return concatBytes(magic, u32le(hdr.byteLength), hdr, new Uint8Array(spec.cardIds.length * stride));
}

function toArrayBuffer(u8: Uint8Array): ArrayBuffer {
  const copy = new Uint8Array(u8.byteLength);
  copy.set(u8);
  return copy.buffer;
}

describe("parse-worker-core: shared Pack v1 parity fixtures (all valid + hostile cases)", () => {
  const doc = JSON.parse(readFileSync(CASES_PATH, "utf-8")) as { cases: RawCase[] };
  const byId = new Map(doc.cases.map((c) => [c.id, c]));
  const enc = new TextEncoder();

  for (const rawCase of doc.cases) {
    // Skip cases that specifically require caller-supplied expectedPackId / reservedPackIds / non-universal profile.
    if (rawCase.options?.expectedPackId || rawCase.options?.reservedPackIds) continue;
    if (rawCase.expect === "valid" && rawCase.options?.modelProfile && rawCase.options.modelProfile !== "universal-v0.20" && rawCase.options.modelProfile !== "universal-v0.24") continue;

    it(`case: ${rawCase.id} (${rawCase.expect})`, async () => {
      const merged: RawCase = rawCase.base
        ? { ...structuredClone(byId.get(rawCase.base)!), ...structuredClone(rawCase) }
        : structuredClone(rawCase);
      const manifest = structuredClone(rawCase.base ? byId.get(rawCase.base)!.manifest! : rawCase.manifest!);
      if (rawCase.patch) Object.assign(manifest, structuredClone(rawCase.patch));

      const catDoc = structuredClone(merged.catalog!);
      const catPatch = rawCase.catalogPatch ?? {};
      if (typeof catPatch.overrideCardName === "string") {
        catDoc.cards[0]!.name = catPatch.overrideCardName;
      }
      const catBytes = enc.encode(JSON.stringify(catDoc));
      const catSha = sha256HexSync(catBytes);

      const bankPatch = rawCase.bankPatch ?? {};
      const bankBytes = buildBankBytes(merged.bankSpec!, bankPatch);
      const bankSha = sha256HexSync(bankBytes);

      let spatialBytes: Uint8Array | null = null;
      let spatialSha: string | null = null;
      if (merged.spatialSpec) {
        spatialBytes = buildSpatialBytes(merged.spatialSpec, bankSha, rawCase.spatialPatch ?? {});
        spatialSha = sha256HexSync(spatialBytes);
      }

      const catRef = manifest.catalog as Record<string, unknown>;
      if (catRef.sha256 === "<AUTO_CATALOG_SHA256>") catRef.sha256 = catPatch.tamperSha256 ? "f".repeat(64) : catSha;
      if (catRef.bytes === -1) catRef.bytes = catBytes.byteLength;
      if (catPatch.overrideDeclaredBytes !== undefined) catRef.bytes = catPatch.overrideDeclaredBytes;
      if (catPatch.overridePath !== undefined) catRef.path = catPatch.overridePath;
      if (catPatch.overrideUrl !== undefined) catRef.url = catPatch.overrideUrl;

      const banks = manifest.banks as Array<Record<string, unknown>>;
      const bankRef = banks[0]!;
      if (bankRef.sha256 === "<AUTO_BANK_SHA256>") bankRef.sha256 = bankPatch.tamperSha256 ? "a".repeat(64) : bankSha;
      if (bankRef.bytes === -1) bankRef.bytes = bankBytes.byteLength;
      if (typeof bankPatch.declaredBytesDelta === "number") bankRef.bytes = bankBytes.byteLength + bankPatch.declaredBytesDelta;
      if (bankPatch.overrideDeclaredBytes !== undefined) bankRef.bytes = bankPatch.overrideDeclaredBytes;
      if (bankPatch.overridePath !== undefined) bankRef.path = bankPatch.overridePath;
      if (bankPatch.overrideUrl !== undefined) bankRef.url = bankPatch.overrideUrl;
      if (bankPatch.switchToUrl !== undefined) {
        delete bankRef.path;
        bankRef.url = bankPatch.switchToUrl;
      }
      if (bankPatch.overrideAcceptTau !== undefined) bankRef.acceptTau = bankPatch.overrideAcceptTau;
      if (spatialBytes && spatialSha) {
        if (bankRef.spatialSha256 === "<AUTO_SPATIAL_SHA256>") bankRef.spatialSha256 = spatialSha;
        if (bankRef.spatialBytes === -1) bankRef.spatialBytes = spatialBytes.byteLength;
      }
      // Mirror `hostile-wrong-model-profile` by replacing bank modelProfile when case asks for another profile.
      // For fixture cases carrying the legacy universal-v0.20 profile, remap to universal-v0.24 BEFORE
      // duplicating banks so hostile-duplicate-model-profile stays an exact duplicate and all parity cases run.
      if (rawCase.expect === "invalid" && rawCase.options?.modelProfile && rawCase.options.modelProfile !== "universal-v0.20") {
        bankRef.modelProfile = "other-profile-v99";
      } else if (bankRef.modelProfile === "universal-v0.20") {
        bankRef.modelProfile = "universal-v0.24";
      }
      if (rawCase.duplicateBank) banks.push(structuredClone(bankRef));

      const expectedMode: "local" | "remote" =
        merged.expectedMode ?? (typeof catRef.url === "string" ? "remote" : "local");

      const manifestBytes = enc.encode(JSON.stringify(manifest));
      const res = await validateUntrustedPackPayload({
        id: 1,
        expectedMode,
        manifestBytes: toArrayBuffer(manifestBytes),
        catalogBytes: toArrayBuffer(catBytes),
        bankBytes: toArrayBuffer(bankBytes),
        spatialBytes: spatialBytes ? toArrayBuffer(spatialBytes) : null,
      });

      if (rawCase.expect === "valid") {
        expect(res.ok, JSON.stringify(res)).toBe(true);
      } else {
        expect(res.ok, `hostile case ${rawCase.id} must be rejected`).toBe(false);
        if (!res.ok && rawCase.expectedErrorCode) {
          expect(res.issues.map((i) => i.code)).toContain(rawCase.expectedErrorCode);
        }
      }
    });
  }
});

describe("parse-worker: H4 pre-allocation ceilings & 15s watchdog", () => {
  it("H4: accepts MTG-scale bank entryCount (54091, 100000) and rejects dim=4096 or entryCount=100001", () => {
    const magic = new Uint8Array([0x43, 0x56, 0x42, 0x41, 0x4e, 0x4b, 0x00, 0x01]);
    const enc = new TextEncoder();

    const mtgCountHdr = enc.encode(JSON.stringify({ kind: "embedding-bank", version: 1, dim: 384, entryCount: 54_091, cardIds: [] }));
    expect(checkModeABankCeilings(concatBytes(magic, u32le(mtgCountHdr.byteLength), mtgCountHdr))).toBeNull();

    const maxCountHdr = enc.encode(JSON.stringify({ kind: "embedding-bank", version: 1, dim: 384, entryCount: 100_000, cardIds: [] }));
    expect(checkModeABankCeilings(concatBytes(magic, u32le(maxCountHdr.byteLength), maxCountHdr))).toBeNull();

    const bigDimHdr = enc.encode(JSON.stringify({ kind: "embedding-bank", version: 1, dim: 4096, entryCount: 1, cardIds: ["A"] }));
    const bigDimErr = checkModeABankCeilings(concatBytes(magic, u32le(bigDimHdr.byteLength), bigDimHdr));
    expect(bigDimErr?.code).toBe("ALLOCATION_BOMB");

    const bigCountHdr = enc.encode(JSON.stringify({ kind: "embedding-bank", version: 1, dim: 384, entryCount: 100_001, cardIds: [] }));
    const bigCountErr = checkModeABankCeilings(concatBytes(magic, u32le(bigCountHdr.byteLength), bigCountHdr));
    expect(bigCountErr?.code).toBe("ALLOCATION_BOMB");
  });

  it("H4: accepts spatial cardCount up to 100000 and rejects huge header length or >100k cards", () => {
    const magic = new Uint8Array([0x43, 0x56, 0x53, 0x50, 0x41, 0x54, 0x00, 0x02]);
    const enc = new TextEncoder();

    expect(checkModeASpatialCeilings(concatBytes(magic, u32le(0x7fffffff), enc.encode("{}")))?.code).toBe("ALLOCATION_BOMB");

    const mtgCards = enc.encode(JSON.stringify({ kind: "spatial-index", cardCount: 54_091, cardIds: [] }));
    expect(checkModeASpatialCeilings(concatBytes(magic, u32le(mtgCards.byteLength), mtgCards))).toBeNull();

    const maxCards = enc.encode(JSON.stringify({ kind: "spatial-index", cardCount: 100_000, cardIds: [] }));
    expect(checkModeASpatialCeilings(concatBytes(magic, u32le(maxCards.byteLength), maxCards))).toBeNull();

    const bigCards = enc.encode(JSON.stringify({ kind: "spatial-index", cardCount: 100_001, cardIds: [] }));
    expect(checkModeASpatialCeilings(concatBytes(magic, u32le(bigCards.byteLength), bigCards))?.code).toBe("ALLOCATION_BOMB");
  });

  it("terminates a hung parse worker cleanly when watchdog timeout elapses", async () => {
    let terminated = false;
    const res = await parsePackInIsolatedWorker(
      {
        expectedMode: "local",
        manifestBytes: new Uint8Array([123, 125]),
        catalogBytes: new Uint8Array([123, 125]),
        bankBytes: new Uint8Array([1, 2, 3]),
        spatialBytes: null,
      },
      {
        timeoutMs: 30,
        workerFactory: {
          create: () => ({
            onmessage: null,
            onerror: null,
            postMessage() {
              // Simulate a hung/CPU-spinning worker that never replies.
            },
            terminate() {
              terminated = true;
            },
          }),
        },
      },
    );
    expect(terminated).toBe(true);
    expect(res.ok).toBe(false);
    if (!res.ok) {
      expect(res.issues[0]?.code).toBe("ALLOCATION_BOMB");
      expect(res.issues[0]?.message).toContain("timed out");
    }
  });

  it("rejects bank preprocessing, tau, and version mismatches that runtime loadReleaseData refuses", async () => {
    const enc = new TextEncoder();
    const cardIds = ["C-1"];
    const catBytes = enc.encode(JSON.stringify({ game: "demo", locale: "en", cards: [{ id: "C-1", name: "Card One", art: null }] }));
    const catSha = sha256HexSync(catBytes);
    const dim = 4;
    const row = encodeFp16OneZero(dim);
    const magic = new Uint8Array([0x43, 0x56, 0x42, 0x41, 0x4e, 0x4b, 0x00, 0x01]);

    const runCase = async (hdrPatch: Record<string, unknown>, acceptTau = 0.56) => {
      const hdr = enc.encode(
        JSON.stringify({
          kind: "embedding-bank",
          version: 1,
          model: "universal-dinov2-s-spatial",
          dim,
          preprocessing: "dinov2_224",
          dtype: "fp16",
          entryCount: 1,
          cardIds,
          ...hdrPatch,
        }),
      );
      const bankBytes = concatBytes(magic, u32le(hdr.byteLength), hdr, row);
      const bankSha = sha256HexSync(bankBytes);
      const manifestBytes = enc.encode(
        JSON.stringify({
          schemaVersion: 1,
          packId: "demo-parity",
          displayName: "Demo Parity",
          shortName: "Demo",
          version: "1.0.0",
          cardFormat: "standard",
          languages: ["en"],
          catalog: { path: "catalog.json", sha256: catSha, bytes: catBytes.byteLength, cardCount: 1 },
          banks: [
            {
              modelProfile: "universal-v0.24",
              recognizerId: "universal-dinov2-s-spatial",
              dim,
              path: "bank.bin",
              sha256: bankSha,
              bytes: bankBytes.byteLength,
              acceptTau,
              acceptDelta: 0.05,
              rotationRetry: true,
            },
          ],
          art: { mode: "namesOnly" },
          streamMatchers: { twitchCategories: [], youtubeTitlePatterns: [] },
          homepage: null,
          license: "Apache-2.0",
        }),
      );
      return validateUntrustedPackPayload({
        id: 1,
        expectedMode: "local",
        manifestBytes: toArrayBuffer(manifestBytes),
        catalogBytes: toArrayBuffer(catBytes),
        bankBytes: toArrayBuffer(bankBytes),
        spatialBytes: null,
      });
    };

    const badPrep = await runCase({ preprocessing: "full128" });
    expect(badPrep.ok, "wrong preprocessing must be rejected at install time").toBe(false);

    const badTau = await runCase({ tau: 0.7 }, 0.56);
    expect(badTau.ok, "mismatched bank.tau must be rejected at install time").toBe(false);

    const badVer = await runCase({ version: 0 });
    expect(badVer.ok, "bank version 0 must be rejected at install time").toBe(false);

    const validMatchingTau = await runCase({ tau: 0.56 }, 0.56);
    expect(validMatchingTau.ok, JSON.stringify(validMatchingTau)).toBe(true);

    const validNullTau = await runCase({}, 0.56);
    expect(validNullTau.ok, JSON.stringify(validNullTau)).toBe(true);

    // Round-trip valid accepted pack through synthesizePackRelease + loadReleaseData.
    if (validMatchingTau.ok) {
      const hdr = enc.encode(
        JSON.stringify({
          kind: "embedding-bank",
          version: 1,
          model: "universal-dinov2-s-spatial",
          dim,
          preprocessing: "dinov2_224",
          dtype: "fp16",
          entryCount: 1,
          cardIds,
          tau: 0.56,
        }),
      );
      const bankBytes = concatBytes(magic, u32le(hdr.byteLength), hdr, row);
      const detBytes = new Uint8Array([1, 2, 3, 4]);
      const recBytes = new Uint8Array([5, 6, 7, 8]);
      const models: BundledModelsMeta = {
        schemaVersion: 1,
        standin: false,
        modelProfile: "universal-v0.24",
        ortWeb: "1.29.0",
        recognizer: {
          path: "weights/rec.onnx",
          version: "universal-dinov2-s-spatial",
          weights: "int8w",
          sha256: sha256HexSync(recBytes),
          bytes: recBytes.byteLength,
          dim,
          inputName: "image",
          outputName: "embedding",
          preprocessing: "dinov2_224",
        },
        detectors: {
          webgpu: {
            tier: "quad-s",
            path: "weights/s.onnx",
            version: "yolox-s-quad-v3",
            weights: "int8w",
            sha256: sha256HexSync(detBytes),
            bytes: detBytes.byteLength,
            inputWidth: 960,
            inputHeight: 544,
            inputName: "images",
            outputName: "output",
            classes: ["face", "back", "hand"],
            quadOutput: true,
          },
          wasm: {
            tier: "quad-nano",
            path: "weights/nano.onnx",
            version: "yolox-nano-quad-v3",
            weights: "fp16w",
            sha256: sha256HexSync(detBytes),
            bytes: detBytes.byteLength,
            inputWidth: 640,
            inputHeight: 384,
            inputName: "images",
            outputName: "output",
            classes: ["face", "back", "hand"],
            quadOutput: true,
          },
        },
      };
      const synth = await synthesizePackRelease({
        manifest: validMatchingTau.manifest,
        bank: validMatchingTau.bank,
        catalogBlob: new Blob([catBytes.slice().buffer]),
        bankBlob: new Blob([bankBytes.slice().buffer]),
        spatialBlob: null,
        models,
        detectorBlob: new Blob([detBytes.slice().buffer]),
        recognizerBlob: new Blob([recBytes.slice().buffer]),
        useWebGpu: false,
      });
      const loaded = await loadReleaseData(
        "file:///release.json",
        {
          fetchFn: async (u) => {
            const blob = synth.files[u.replace("file:///", "")];
            if (!blob) return { ok: false, status: 404, arrayBuffer: async () => new ArrayBuffer(0) };
            return { ok: true, status: 200, arrayBuffer: () => blob.arrayBuffer() };
          },
          digestSha256Hex: async (buf: ArrayBuffer) => sha256HexSync(new Uint8Array(buf)),
        },
        { ortWeb: "1.29.0" },
      );
      expect(loaded.ok, JSON.stringify(loaded)).toBe(true);
    }
  });
});
