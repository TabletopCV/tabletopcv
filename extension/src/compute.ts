// SPDX-License-Identifier: Apache-2.0
// Hidden extension-origin compute iframe (`compute.html`).
//
// Reads verified pack Blobs from extension-origin IndexedDB (or bundled Toy Game assets) plus
// bundled universal v0.25.0 ONNX weights (capability-routed: yolox_s on WebGPU, yolox_nano on
// CPU WASM or after `?exclude=webgpu` GPU-loss recovery), synthesizes an offline `release.json`,
// and runs `startPushHostCompute` over a nonce-bound private `MessagePort`. Makes ZERO remote
// network requests.

import { type LoadRequest, type PushComputeRuntime, startPushHostCompute, type WorkerLike } from "@cardvision/host-compute";
import { type PackBankEntry, type PackManifestV1, selectPackBank, validatePackManifest } from "@tabletopcv/pack";

import { makeProductConfig } from "./config.js";
import { BUILTIN_TOY_PACK_KEY, SUPPORTED_MODEL_PROFILE } from "./constants.js";
import { openPackDb } from "./db.js";
import { parseExcludedProviders } from "./recovery.js";
import { type BundledModelsMeta, synthesizePackRelease } from "./release-synth.js";

async function probeWebGpuAvailable(): Promise<boolean> {
  try {
    const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
    if (!gpu) return false;
    const adapter = await gpu.requestAdapter();
    if (!adapter) return false;
    const device = await adapter.requestDevice();
    if (!device) return false;
    device.destroy();
    return true;
  } catch {
    return false;
  }
}

async function fetchExtensionBlob(path: string): Promise<Blob> {
  const resp = await fetch(chrome.runtime.getURL(path));
  if (!resp.ok) throw new Error(`missing bundled asset ${path} (HTTP ${resp.status})`);
  return resp.blob();
}

async function fetchExtensionJson<T>(path: string): Promise<T> {
  const resp = await fetch(chrome.runtime.getURL(path));
  if (!resp.ok) throw new Error(`missing bundled asset ${path} (HTTP ${resp.status})`);
  return (await resp.json()) as T;
}

async function loadActivePackBlobs(packKey: string): Promise<{
  manifest: PackManifestV1;
  bank: PackBankEntry;
  catalogBlob: Blob;
  bankBlob: Blob;
  spatialBlob: Blob | null;
}> {
  if (packKey === BUILTIN_TOY_PACK_KEY) {
    const rawManifest = await fetchExtensionJson<unknown>("toy/tabletopcv-pack.json");
    const validated = validatePackManifest(rawManifest, {
      expectedMode: "local",
      modelProfile: SUPPORTED_MODEL_PROFILE,
      allowOptInArt: false,
    });
    if (!validated.ok || !validated.manifest) {
      throw new Error(`built-in toy manifest invalid: ${validated.issues.map((i) => i.message).join("; ")}`);
    }
    const bankRes = selectPackBank(validated.manifest, SUPPORTED_MODEL_PROFILE);
    if (!bankRes.ok) throw new Error(bankRes.issue.message);
    const catalogBlob = await fetchExtensionBlob(`toy/${validated.manifest.catalog.path ?? "catalog.json"}`);
    const bankBlob = await fetchExtensionBlob(`toy/${bankRes.bank.path ?? "bank.bin"}`);
    let spatialBlob: Blob | null = null;
    if (bankRes.bank.spatialPath) {
      spatialBlob = await fetchExtensionBlob(`toy/${bankRes.bank.spatialPath}`);
    }
    return { manifest: validated.manifest, bank: bankRes.bank, catalogBlob, bankBlob, spatialBlob };
  }

  const db = await openPackDb();
  try {
    const active = await db.getActivePackFiles(packKey);
    if (!active) throw new Error(`installed pack ${packKey} is missing or removed`);
    if (!active.record.enabled) throw new Error(`installed pack ${packKey} is disabled`);
    return {
      manifest: active.record.manifest,
      bank: active.record.bank,
      catalogBlob: active.catalogBlob,
      bankBlob: active.bankBlob,
      spatialBlob: active.spatialBlob,
    };
  } finally {
    db.close();
  }
}

function makeRuntimeAdapter(): PushComputeRuntime {
  const listeners = new Map<
    (message: unknown, sender: { id?: string; origin?: string; url?: string }) => void,
    (message: unknown, sender: chrome.runtime.MessageSender, sendResponse: (res?: unknown) => void) => boolean | void
  >();

  return {
    ownExtensionId: chrome.runtime.id,
    addListener(fn) {
      const wrapped = (message: unknown, sender: chrome.runtime.MessageSender): void => {
        fn(message, {
          ...(sender.id !== undefined ? { id: sender.id } : {}),
          ...(sender.origin !== undefined ? { origin: sender.origin } : {}),
          ...(sender.url !== undefined ? { url: sender.url } : {}),
        });
      };
      listeners.set(fn, wrapped);
      chrome.runtime.onMessage.addListener(wrapped);
    },
    removeListener(fn) {
      const wrapped = listeners.get(fn);
      if (!wrapped) return;
      listeners.delete(fn);
      chrome.runtime.onMessage.removeListener(wrapped);
    },
  };
}

const params = new URLSearchParams(window.location.search);
const packKey = params.get("packKey") || BUILTIN_TOY_PACK_KEY;
const excludedProviders = parseExcludedProviders(window.location.search);
const workerUrl = chrome.runtime.getURL("worker.js");
const wasmPaths = chrome.runtime.getURL("");

startPushHostCompute({
  config: makeProductConfig(),
  win: window,
  runtime: makeRuntimeAdapter(),
  createWorker: () => new Worker(workerUrl, { type: "module" }) as unknown as WorkerLike,
  loadRequest: async (): Promise<LoadRequest> => {
    const models = await fetchExtensionJson<BundledModelsMeta>("weights/models.json");
    if (models.standin) {
      throw new Error("Stand-in build has no bundled ONNX weights; run build with real v0.25.0 weights for live inference.");
    }
    const packData = await loadActivePackBlobs(packKey);
    const useWebGpu = !excludedProviders.includes("webgpu") && (await probeWebGpuAvailable());
    const detMeta = useWebGpu ? models.detectors.webgpu : models.detectors.wasm;
    const [detectorBlob, recognizerBlob] = await Promise.all([
      fetchExtensionBlob(detMeta.path),
      fetchExtensionBlob(models.recognizer.path),
    ]);
    const synth = await synthesizePackRelease({
      ...packData,
      models,
      detectorBlob,
      recognizerBlob,
      useWebGpu,
    });
    return {
      kind: "load",
      releaseUrl: synth.releaseUrl,
      files: synth.files,
      wasmPaths,
      providers: synth.providers,
      ...(synth.spatialUrl !== undefined ? { spatialUrl: synth.spatialUrl, spatialLazy: false } : {}),
      ...(synth.spatialIndexSha256 !== undefined ? { spatialIndexSha256: synth.spatialIndexSha256 } : {}),
    };
  },
});
