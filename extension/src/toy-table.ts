// SPDX-License-Identifier: Apache-2.0
// Offline built-in "Test on Toy Table" page (`toy-table.html`).
//
// Works 100% offline and without a GPU (capability-routes to yolox_nano CPU WASM when WebGPU
// is absent, or when the reviewer toggles "Force CPU WASM"). Renders strictly via `textContent`.

import { selectPackBank, validatePackManifest } from "@tabletopcv/pack";

import { SUPPORTED_MODEL_PROFILE } from "./constants.js";
import { type BundledModelsMeta, synthesizePackRelease } from "./release-synth.js";
import { type DrawnToyCard, renderToyTableFrame, TOY_GAME_CARDS, type ToyCardSpec } from "./toy-renderer.js";

function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`missing required element #${id}`);
  return el as T;
}

const canvas = byId<HTMLCanvasElement>("toy-canvas");
const ctx = canvas.getContext("2d");
const outlineEl = byId<HTMLElement>("hover-outline");
const tooltipEl = byId<HTMLElement>("hover-tooltip");
const tooltipName = byId<HTMLElement>("tooltip-name");
const tooltipSub = byId<HTMLElement>("tooltip-sub");
const runtimeStatus = byId<HTMLElement>("runtime-status");
const pauseBtn = byId<HTMLButtonElement>("pause-btn");
const shuffleBtn = byId<HTMLButtonElement>("shuffle-btn");
const cpuToggle = byId<HTMLInputElement>("force-cpu-toggle");
const managerLink = byId<HTMLButtonElement>("open-manager-btn");

let playing = true;
let phaseSec = 0;
let lastTick = performance.now();
let deckOffset = 0;
let drawnCards: DrawnToyCard[] = [];
let pointerFrac: { x: number; y: number } | null = null;
let worker: Worker | null = null;
let workerReady = false;
let standinMode = false;
let inFlight = false;
let requestId = 0;
let lastRecognized: Array<{ name: string; cardId: string; box: { x: number; y: number; width: number; height: number } }> = [];

function currentCards(): ToyCardSpec[] {
  const out: ToyCardSpec[] = [];
  for (let i = 0; i < 6; i += 1) {
    out.push(TOY_GAME_CARDS[(deckOffset + i) % TOY_GAME_CARDS.length]!);
  }
  return out;
}

function hideTooltip(): void {
  outlineEl.hidden = true;
  tooltipEl.hidden = true;
}

function showTooltip(name: string, sub: string, normBox: { x: number; y: number; width: number; height: number }): void {
  const rect = canvas.getBoundingClientRect();
  const left = normBox.x * rect.width;
  const top = normBox.y * rect.height;
  const width = normBox.width * rect.width;
  const height = normBox.height * rect.height;

  outlineEl.style.left = `${left}px`;
  outlineEl.style.top = `${top}px`;
  outlineEl.style.width = `${width}px`;
  outlineEl.style.height = `${height}px`;
  outlineEl.hidden = false;

  tooltipName.textContent = name;
  tooltipSub.textContent = sub;
  tooltipEl.hidden = false;

  const tipW = tooltipEl.offsetWidth || 180;
  const tipLeft = left + width + 12 + tipW <= rect.width ? left + width + 12 : Math.max(8, left - tipW - 12);
  const tipTop = Math.max(8, Math.min(top, rect.height - 60));
  tooltipEl.style.left = `${tipLeft}px`;
  tooltipEl.style.top = `${tipTop}px`;
}

function updateHoverDisplay(): void {
  if (!pointerFrac) {
    hideTooltip();
    return;
  }
  const { x, y } = pointerFrac;

  if (standinMode) {
    const hit = drawnCards.find((c) => x >= c.box.x && x <= c.box.x + c.box.width && y >= c.box.y && y <= c.box.y + c.box.height);
    if (!hit) {
      hideTooltip();
      return;
    }
    showTooltip(hit.card.name, `${hit.card.id} · Toy Game (stand-in offline smoke)`, hit.box);
    return;
  }

  const hit = lastRecognized.find((c) => x >= c.box.x && x <= c.box.x + c.box.width && y >= c.box.y && y <= c.box.y + c.box.height);
  if (!hit) {
    hideTooltip();
    return;
  }
  showTooltip(hit.name, `${hit.cardId} · TabletopCV · names only`, hit.box);
}

async function probeWebGpu(): Promise<boolean> {
  try {
    const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
    if (!gpu) return false;
    return (await gpu.requestAdapter()) !== null;
  } catch {
    return false;
  }
}

async function bootRuntime(): Promise<void> {
  worker?.terminate();
  worker = null;
  workerReady = false;
  inFlight = false;
  lastRecognized = [];
  hideTooltip();

  runtimeStatus.textContent = "Loading bundled Toy Game pack...";
  try {
    const modelsResp = await fetch(chrome.runtime.getURL("weights/models.json"));
    if (!modelsResp.ok) throw new Error(`models.json HTTP ${modelsResp.status}`);
    const models = (await modelsResp.json()) as BundledModelsMeta;

    if (models.standin) {
      standinMode = true;
      runtimeStatus.textContent = "Ready (Toy Game · stand-in dev build — run build:store for live ONNX weights)";
      return;
    }

    standinMode = false;
    const useWebGpu = !cpuToggle.checked && (await probeWebGpu());
    const detMeta = useWebGpu ? models.detectors.webgpu : models.detectors.wasm;

    const rawManifest = (await (await fetch(chrome.runtime.getURL("toy/tabletopcv-pack.json"))).json()) as unknown;
    const valid = validatePackManifest(rawManifest, {
      expectedMode: "local",
      modelProfile: SUPPORTED_MODEL_PROFILE,
      allowOptInArt: false,
    });
    if (!valid.ok || !valid.manifest) throw new Error("built-in Toy Game manifest invalid");
    const bankRes = selectPackBank(valid.manifest, SUPPORTED_MODEL_PROFILE);
    if (!bankRes.ok) throw new Error(bankRes.issue.message);

    const [catalogBlob, bankBlob, spatialBlob, detectorBlob, recognizerBlob] = await Promise.all([
      fetch(chrome.runtime.getURL(`toy/${valid.manifest.catalog.path ?? "catalog.json"}`)).then((r) => r.blob()),
      fetch(chrome.runtime.getURL(`toy/${bankRes.bank.path ?? "bank.bin"}`)).then((r) => r.blob()),
      bankRes.bank.spatialPath ? fetch(chrome.runtime.getURL(`toy/${bankRes.bank.spatialPath}`)).then((r) => r.blob()) : Promise.resolve(null),
      fetch(chrome.runtime.getURL(detMeta.path)).then((r) => r.blob()),
      fetch(chrome.runtime.getURL(models.recognizer.path)).then((r) => r.blob()),
    ]);

    const synth = await synthesizePackRelease({
      manifest: valid.manifest,
      bank: bankRes.bank,
      catalogBlob,
      bankBlob,
      spatialBlob,
      models,
      detectorBlob,
      recognizerBlob,
      useWebGpu,
    });

    const w = new Worker(chrome.runtime.getURL("worker.js"), { type: "module" });
    worker = w;
    w.onmessage = (ev: MessageEvent<Record<string, unknown>>) => {
      const msg = ev.data;
      if (msg.kind === "release-status") {
        if (msg.ok === true) {
          workerReady = true;
          const rel = msg.release as { detector?: { ep?: string }; recognizer?: { ep?: string } } | null;
          const ep = rel?.recognizer?.ep ?? (useWebGpu ? "webgpu" : "wasm");
          runtimeStatus.textContent = `Ready (Toy Game · ${synth.detectorTier} · ${ep.toUpperCase()} · 100% offline)`;
        } else {
          runtimeStatus.textContent = `Load error: ${String(msg.error ?? "unknown")}`;
        }
        return;
      }
      if (msg.kind === "frame-result") {
        inFlight = false;
        const analysis = msg.analysis as { hover?: { cards?: Array<{ cardId: string | null; name: string | null; bounds?: { x: number; y: number; width: number; height: number } }> } } | null;
        const cards = analysis?.hover?.cards ?? [];
        lastRecognized = cards
          .filter((c): c is { cardId: string; name: string; bounds: { x: number; y: number; width: number; height: number } } =>
            typeof c.cardId === "string" && typeof c.name === "string" && c.bounds !== undefined,
          )
          .map((c) => ({ cardId: c.cardId, name: c.name, box: c.bounds }));
        updateHoverDisplay();
      }
    };
    w.onerror = (ev) => {
      runtimeStatus.textContent = `Worker error: ${ev.message || "unknown"}`;
    };

    w.postMessage({
      kind: "load",
      releaseUrl: synth.releaseUrl,
      files: synth.files,
      wasmPaths: chrome.runtime.getURL(""),
      providers: synth.providers,
      ...(synth.spatialUrl !== undefined ? { spatialUrl: synth.spatialUrl, spatialLazy: false } : {}),
      ...(synth.spatialIndexSha256 !== undefined ? { spatialIndexSha256: synth.spatialIndexSha256 } : {}),
    });
  } catch (err) {
    runtimeStatus.textContent = `Failed to initialize Toy Table: ${String(err)}`;
  }
}

let lastAnalyzeAt = 0;
function maybeAnalyzeFrame(now: number): void {
  if (standinMode || !worker || !workerReady || inFlight || !pointerFrac) return;
  if (now - lastAnalyzeAt < 450) return;
  lastAnalyzeAt = now;
  inFlight = true;
  const targetWorker = worker;
  void createImageBitmap(canvas).then(
    (bitmap) => {
      if (targetWorker !== worker) {
        bitmap.close();
        return;
      }
      requestId += 1;
      targetWorker.postMessage(
        {
          kind: "frame",
          bitmap,
          videoTimeSec: phaseSec,
          envelope: { requestId, mediaTimeSec: phaseSec, generation: 1, videoKey: "toy-table" },
          focus: { x: pointerFrac!.x * canvas.width, y: pointerFrac!.y * canvas.height },
          focusOnly: true,
          tracks: false,
        },
        [bitmap],
      );
    },
    () => {
      inFlight = false;
    },
  );
}

function tick(now: number): void {
  const dt = Math.min(0.1, (now - lastTick) / 1000);
  lastTick = now;
  if (playing) phaseSec += dt;
  if (ctx) {
    drawnCards = renderToyTableFrame(ctx, canvas.width, canvas.height, currentCards(), phaseSec);
  }
  updateHoverDisplay();
  maybeAnalyzeFrame(now);
  requestAnimationFrame(tick);
}

canvas.addEventListener("pointermove", (ev) => {
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;
  pointerFrac = {
    x: (ev.clientX - rect.left) / rect.width,
    y: (ev.clientY - rect.top) / rect.height,
  };
  updateHoverDisplay();
});

canvas.addEventListener("pointerleave", () => {
  pointerFrac = null;
  hideTooltip();
});

pauseBtn.addEventListener("click", () => {
  playing = !playing;
  pauseBtn.textContent = playing ? "Pause Motion" : "Resume Motion";
});

shuffleBtn.addEventListener("click", () => {
  deckOffset = (deckOffset + 6) % TOY_GAME_CARDS.length;
  lastRecognized = [];
  hideTooltip();
});

cpuToggle.addEventListener("change", () => {
  void bootRuntime();
});

managerLink.addEventListener("click", () => {
  void chrome.runtime.sendMessage({ type: "open-manager" });
});

requestAnimationFrame(tick);
void bootRuntime();
