// SPDX-License-Identifier: Apache-2.0
// TabletopCV Studio (/studio/): 100% browser-local Analyze + No-Code Game Pack Builder.
// All ML inference, pack validation, spatial reranking, tracking, and pack building run inside
// `studio-worker.ts` so the UI thread, pointer events, and native video controls stay responsive.

import { type Point, type Quad } from "../../browser/src/boxes.js";
import { analysisSize } from "../../browser/src/capture.js";
import {
  PACK_LIMITS,
  type PackArtTemplate,
  resolvePackCardArtUrl,
} from "../../browser/src/pack.js";
import { externalIdsError } from "../../browser/src/release.js";
import type { CardAppearance } from "../../browser/src/scanner.js";
import {
  adaptiveLoopDelayMs,
  csvCell,
  cursorForStageHit,
  deriveCardFromFilename,
  formatBytes,
  formatTimestamp,
  hitTestStageBoxes,
  isInVideoControlsBand,
  LIVE_ANALYSIS_WIDTH,
  parseDecklistBoostLines,
  reconcileSelectedBoxIndex,
  SAFE_CARD_ID_RE,
  safeHttpsUrl,
  safeMediaUrl,
  slugifyPackId,
  STILL_ANALYSIS_WIDTH,
} from "./studio-helpers.js";
import type {
  BoostSummary,
  BuildPackItemMeta,
  EngineMetadata,
  EngineSummary,
  EngineTarget,
  MainToWorkerMessage,
  RemoteGameKey,
  WorkerStageBox,
  WorkerToMainMessage,
} from "./studio-protocol.js";

const DECKLIST_BOOST_DELTA = 0.06;

const REMOTE_GAMES: Readonly<Record<RemoteGameKey, { readonly label: string }>> = {
  riftbound: { label: "Riftbound" },
  pokemon: { label: "Pokémon TCG" },
  mtg: { label: "Magic: The Gathering" },
  lorcana: { label: "Disney Lorcana" },
  onepiece: { label: "One Piece" },
  yugioh: { label: "Yu-Gi-Oh!" },
};

const GAME_ALIASES: Readonly<Record<string, RemoteGameKey>> = {
  riftbound: "riftbound",
  pokemon: "pokemon",
  mtg: "mtg",
  magic: "mtg",
  lorcana: "lorcana",
  onepiece: "onepiece",
  "one-piece": "onepiece",
  yugioh: "yugioh",
  "yu-gi-oh": "yugioh",
};

const ALLOWED_ART_HOSTS: ReadonlySet<string> = new Set([
  "assets.riftsight.gg",
  "cards.scryfall.io",
  "assets.tcgdex.net",
  "cards.lorcast.io",
]);

interface ResolvedCardArt {
  url: string;
  attribution: string | null;
  attributionUrl: string | null;
  landscape?: boolean;
}

interface SampleCardEntry {
  index: number;
  name: string;
  cardId: string;
  state: "locked" | "held" | "rotated";
  angleDeg: number;
  stateLabel: string;
  thumb: string | null;
  landscape: boolean;
  quad: readonly [Point, Point, Point, Point];
}

interface SampleGameEntry {
  id: RemoteGameKey;
  label: string;
  still: string;
  sampleClip: string | null;
  width: number;
  height: number;
  defaultCard: number;
  hands: ReadonlyArray<readonly Point[]>;
  cards: SampleCardEntry[];
  thumbsById: Map<string, { url: string; landscape: boolean }>;
}

interface StageBox extends WorkerStageBox {
  sampleThumb: string | null;
  landscape: boolean;
}

interface ActiveEngineMeta {
  key: string;
  label: string;
  cardCount: number;
  ep: string;
  names: Map<string, string>;
  externalIdsById: Map<string, Record<string, string>>;
  artTemplate: PackArtTemplate | null;
}

interface QueuedCard {
  file: File;
  filename: string;
  id: string;
  name: string;
  externalIds?: Record<string, string>;
}

interface PendingWorkerRequest {
  sessionToken: number;
  resolve: (msg: WorkerToMainMessage) => void;
  reject: (err: Error) => void;
  onProgress?: (message: string) => void;
}

const byId = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing required element #${id}`);
  return el as T;
};

// Shared DOM references.
const tabAnalyze = byId<HTMLButtonElement>("studio-tab-analyze");
const tabBuild = byId<HTMLButtonElement>("studio-tab-build");
const panelAnalyze = byId<HTMLElement>("panel-analyze");
const panelBuild = byId<HTMLElement>("panel-build");

// Analyze DOM.
const gameSelect = byId<HTMLSelectElement>("analyze-game");
const optBuiltPack = byId<HTMLOptionElement>("opt-built-pack");
const localPackInput = byId<HTMLInputElement>("local-pack-input");
const statusWrap = byId<HTMLDivElement>("analyze-status");
const statusDot = byId<HTMLElement>("analyze-status-dot");
const statusText = byId<HTMLSpanElement>("analyze-status-text");
const analyzeStage = byId<HTMLDivElement>("analyze-stage");
const analyzeDrop = byId<HTMLDivElement>("analyze-drop");
const mediaInput = byId<HTMLInputElement>("media-input");
const btnWebcamStart = byId<HTMLButtonElement>("btn-webcam-start");
const btnWebcamStartEmpty = byId<HTMLButtonElement>("btn-webcam-start-empty");
const btnLoadSample = byId<HTMLButtonElement>("btn-load-sample");
const btnLoadSampleEmpty = byId<HTMLButtonElement>("btn-load-sample-empty");
const btnRunLiveSample = byId<HTMLButtonElement>("btn-run-live-sample");
const btnPlaySampleClip = byId<HTMLButtonElement>("btn-play-sample-clip");
const btnPlaySampleClipEmpty = byId<HTMLButtonElement>("btn-play-sample-clip-empty");
const analyzeMediaWrap = byId<HTMLDivElement>("analyze-media-wrap");
const analyzeImg = byId<HTMLImageElement>("analyze-img");
const analyzeVideo = byId<HTMLVideoElement>("analyze-video");
const analyzeCanvas = byId<HTMLCanvasElement>("analyze-canvas");
const hoverPill = byId<HTMLDivElement>("analyze-hover-pill");
const hoverPillArtWrap = byId<HTMLDivElement>("hover-pill-art-wrap");
const hoverPillArt = byId<HTMLImageElement>("hover-pill-art");
const hoverPillName = byId<HTMLElement>("hover-pill-name");
const hoverPillMeta = byId<HTMLSpanElement>("hover-pill-meta");
const hoverPillAttr = byId<HTMLSpanElement>("hover-pill-attr");
const analyzeStageBar = byId<HTMLDivElement>("analyze-stage-bar");
const mediaLabel = byId<HTMLSpanElement>("media-label");
const btnWebcamPause = byId<HTMLButtonElement>("btn-webcam-pause");
const btnWebcamMirror = byId<HTMLButtonElement>("btn-webcam-mirror");
const btnWebcamStop = byId<HTMLButtonElement>("btn-webcam-stop");
const btnAnalyzeClear = byId<HTMLButtonElement>("btn-analyze-clear");
const toggleAllBoxes = byId<HTMLInputElement>("toggle-all-boxes");
const analyzeError = byId<HTMLParagraphElement>("analyze-error");
const selectedStateBadge = byId<HTMLSpanElement>("selected-state-badge");
const selectedCardEmpty = byId<HTMLDivElement>("selected-card-empty");
const selectedCardBody = byId<HTMLDivElement>("selected-card-body");
const selectedArtFrame = byId<HTMLDivElement>("selected-art-frame");
const selectedArtImg = byId<HTMLImageElement>("selected-art-img");
const selectedArtPlaceholder = byId<HTMLDivElement>("selected-art-placeholder");
const selectedArtFallbackName = byId<HTMLElement>("selected-art-fallback-name");
const selectedArtFallbackId = byId<HTMLSpanElement>("selected-art-fallback-id");
const selectedCardName = byId<HTMLElement>("selected-card-name");
const selectedCardMeta = byId<HTMLSpanElement>("selected-card-meta");
const selectedCardAttr = byId<HTMLAnchorElement>("selected-card-attr");
const detectedCount = byId<HTMLSpanElement>("detected-count");
const detectedEmpty = byId<HTMLParagraphElement>("detected-empty");
const detectedList = byId<HTMLUListElement>("detected-list");
const subtabTimeline = byId<HTMLButtonElement>("subtab-timeline");
const subtabDecklist = byId<HTMLButtonElement>("subtab-decklist");
const panelTimeline = byId<HTMLDivElement>("panel-timeline");
const panelDecklist = byId<HTMLDivElement>("panel-decklist");
const timelineCount = byId<HTMLSpanElement>("timeline-count");
const timelineEmpty = byId<HTMLParagraphElement>("timeline-empty");
const timelineList = byId<HTMLUListElement>("timeline-list");
const decklistEmpty = byId<HTMLParagraphElement>("decklist-empty");
const decklistList = byId<HTMLUListElement>("decklist-list");
const btnCopyChapters = byId<HTMLButtonElement>("btn-copy-chapters");
const btnExportCsv = byId<HTMLButtonElement>("btn-export-csv");
const btnExportJson = byId<HTMLButtonElement>("btn-export-json");
const exportNote = byId<HTMLParagraphElement>("export-note");
const decklistBoostBadge = byId<HTMLSpanElement>("decklist-boost-badge");
const decklistBoostInput = byId<HTMLTextAreaElement>("decklist-boost-input");
const btnBoostApply = byId<HTMLButtonElement>("btn-boost-apply");
const btnBoostClear = byId<HTMLButtonElement>("btn-boost-clear");
const decklistBoostStatus = byId<HTMLParagraphElement>("decklist-boost-status");

// Build DOM.
const buildDrop = byId<HTMLDivElement>("build-drop");
const cardFolderInput = byId<HTMLInputElement>("card-folder-input");
const cardFilesInput = byId<HTMLInputElement>("card-files-input");
const csvMapInput = byId<HTMLInputElement>("csv-map-input");
const scryfallFileInput = byId<HTMLInputElement>("scryfall-file-input");
const scryfallSetInput = byId<HTMLInputElement>("scryfall-set-input");
const btnFetchScryfall = byId<HTMLButtonElement>("btn-fetch-scryfall");
const mappingStatus = byId<HTMLParagraphElement>("mapping-status");
const queuedCount = byId<HTMLSpanElement>("queued-count");
const queuedEmpty = byId<HTMLParagraphElement>("queued-empty");
const queuedList = byId<HTMLUListElement>("queued-list");
const packDisplayName = byId<HTMLInputElement>("pack-display-name");
const packShortName = byId<HTMLInputElement>("pack-short-name");
const packFormat = byId<HTMLSelectElement>("pack-format");
const packTwitchCat = byId<HTMLInputElement>("pack-twitch-cat");
const btnBuildPack = byId<HTMLButtonElement>("btn-build-pack");
const btnBuildCancel = byId<HTMLButtonElement>("btn-build-cancel");
const buildProgressWrap = byId<HTMLDivElement>("build-progress-wrap");
const buildProgressBar = byId<HTMLDivElement>("build-progress-bar");
const buildProgressFill = byId<HTMLDivElement>("build-progress-fill");
const buildProgressText = byId<HTMLParagraphElement>("build-progress-text");
const buildError = byId<HTMLParagraphElement>("build-error");
const buildReceipt = byId<HTMLDivElement>("build-receipt");
const receiptPackId = byId<HTMLElement>("receipt-pack-id");
const receiptCardCount = byId<HTMLElement>("receipt-card-count");
const receiptBankSize = byId<HTMLElement>("receipt-bank-size");
const receiptSha = byId<HTMLElement>("receipt-sha");
const btnTestAnalyze = byId<HTMLButtonElement>("btn-test-analyze");
const btnDownloadZip = byId<HTMLButtonElement>("btn-download-zip");

// Worker state.
let studioWorker: Worker | null = null;
let nextRequestId = 1;
const pendingRequests = new Map<number, PendingWorkerRequest>();
let engineLoadToken = 0;
let activeEngineMeta: ActiveEngineMeta | null = null;
let hasBuiltPack = false;
let lastBuiltZipBytes: ArrayBuffer | null = null;
let lastBuiltPackId = "";
let activeBuildToken = 0;
let buildFiles: File[] = [];
let buildDecodeDeadline = 0;

// Analyze UI state.
let boostRawLines: string[] = [];
let lastRawStageBoxes: readonly WorkerStageBox[] = [];
let lastStageBoxes: StageBox[] = [];
let lastStageFrameSize: { width: number; height: number } | null = null;
let lastAppearances: readonly CardAppearance[] = [];
let hoveredBoxIdx: number | null = null;
let selectedBoxIdx: number | null = null;
let selectedCardId: string | null = null;
let activeSampleGames = new Map<RemoteGameKey, SampleGameEntry>();
let activeSampleKey: RemoteGameKey | null = null;
let seekHighlight: {
  box: { x: number; y: number; width: number; height: number };
  cardId: string;
  name: string | null;
  tSec: number;
} | null = null;
let lastHandPolys: ReadonlyArray<readonly Point[]> = [];
let replayTab: "timeline" | "decklist" = "timeline";
let lastTimelineSignature = "";
let lastTimelineTotal = 0;
let lastDecklistUnique = 0;
const lastStateByCardId = new Map<string, { state: "lock" | "rot" | "hold"; tiltDeg: number }>();

// Media state.
let mediaMode: "none" | "sample" | "image" | "video" | "webcam" = "none";
let mediaObjectUrl: string | null = null;
let webcamStream: MediaStream | null = null;
let webcamStartToken = 0;
let webcamPaused = false;
let webcamMirrored = false;
let loopTimer: number | null = null;
let loopGeneration = 0;
let analyzeInFlight = false;
let lastWebcamStartMs = 0;

// Pointer rAF throttling state.
let pointerRafId: number | null = null;
let pendingPointer: { clientX: number; clientY: number } | null = null;
let lastPointerPos: { clientX: number; clientY: number } | null = null;

// Build UI state.
let queuedCards: QueuedCard[] = [];
let buildingPack = false;

const offscreenCanvas = document.createElement("canvas");
const offscreenCtx = offscreenCanvas.getContext("2d", { willReadFrequently: true });

// ---- Utilities ---------------------------------------------------------------

function setStatus(tone: "idle" | "busy" | "ready" | "error", text: string): void {
  statusWrap.dataset.tone = tone;
  statusDot.dataset.tone = tone;
  statusText.textContent = text;
}

function showError(el: HTMLElement, text: string | null): void {
  el.textContent = text ?? "";
  el.hidden = text === null;
}

function currentEngineTarget(): EngineTarget {
  const choice = gameSelect.value;
  if (choice === "built") return { kind: "built" };
  if (choice === "local-pack") return { kind: "local-pack" };
  const key: RemoteGameKey = choice in REMOTE_GAMES ? (choice as RemoteGameKey) : "riftbound";
  return { kind: "remote", key };
}

function applyEngineMetadata(meta: EngineMetadata): ActiveEngineMeta {
  const next: ActiveEngineMeta = {
    key: meta.key,
    label: meta.label,
    cardCount: meta.cardCount,
    ep: meta.ep,
    names: new Map(meta.namesEntries),
    externalIdsById: new Map(meta.externalIdsEntries),
    artTemplate: meta.artTemplate,
  };
  activeEngineMeta = next;
  return next;
}

function updateEngineSummary(summary: EngineSummary): void {
  if (activeEngineMeta && activeEngineMeta.key === summary.key) {
    activeEngineMeta.ep = summary.ep;
    activeEngineMeta.cardCount = summary.cardCount;
    activeEngineMeta.label = summary.label;
  }
}

async function yieldToMainThread(): Promise<void> {
  const nav = globalThis as typeof globalThis & {
    scheduler?: { yield?: () => Promise<void> };
  };
  if (nav.scheduler && typeof nav.scheduler.yield === "function") {
    await nav.scheduler.yield();
  } else {
    await new Promise<void>((resolve) => {
      window.setTimeout(resolve, 0);
    });
  }
}

function renderBoostSummary(boost: BoostSummary): void {
  if (boost.totalLines === 0) {
    decklistBoostBadge.hidden = true;
    decklistBoostStatus.hidden = true;
    decklistBoostStatus.textContent = "";
    return;
  }
  if (!activeEngineMeta || activeEngineMeta.key !== gameSelect.value) {
    decklistBoostBadge.hidden = true;
    decklistBoostStatus.textContent = `${boost.totalLines} line${boost.totalLines === 1 ? "" : "s"} queued · applies once game loads.`;
    decklistBoostStatus.hidden = false;
    return;
  }
  if (boost.boostedCount > 0) {
    decklistBoostBadge.textContent = `${boost.boostedCount} boosted`;
    decklistBoostBadge.hidden = false;
    decklistBoostStatus.textContent = `Matched ${boost.matchedLines} of ${boost.totalLines} lines · +${DECKLIST_BOOST_DELTA.toFixed(2)} soft boost active`;
  } else {
    decklistBoostBadge.hidden = true;
    decklistBoostStatus.textContent = `Matched 0 of ${boost.totalLines} lines in ${activeEngineMeta.label}.`;
  }
  decklistBoostStatus.hidden = false;
}

function previewLocalBoost(): void {
  if (boostRawLines.length === 0) {
    renderBoostSummary({ totalLines: 0, matchedLines: 0, boostedCount: 0 });
    return;
  }
  if (!activeEngineMeta || activeEngineMeta.key !== gameSelect.value) {
    renderBoostSummary({ totalLines: boostRawLines.length, matchedLines: 0, boostedCount: 0 });
    return;
  }
  const idLookup = new Map<string, string>();
  const nameLookup = new Map<string, string[]>();
  for (const [id, name] of activeEngineMeta.names) {
    idLookup.set(id.toLowerCase(), id);
    const key = name.trim().toLowerCase();
    if (key) {
      const list = nameLookup.get(key);
      if (list) list.push(id);
      else nameLookup.set(key, [id]);
    }
  }
  const boosted = new Set<string>();
  let matched = 0;
  for (const line of boostRawLines) {
    const key = line.toLowerCase();
    const idHit = idLookup.get(key);
    if (idHit) {
      boosted.add(idHit);
      matched += 1;
      continue;
    }
    const nameHits = nameLookup.get(key);
    if (nameHits && nameHits.length > 0) {
      for (const hitId of nameHits) boosted.add(hitId);
      matched += 1;
    }
  }
  renderBoostSummary({
    totalLines: boostRawLines.length,
    matchedLines: matched,
    boostedCount: boosted.size,
  });
}

function resolveCardArt(cardId: string | null, sampleHint?: { thumb: string | null; landscape: boolean }): ResolvedCardArt | null {
  if (!cardId) return null;
  const choice = gameSelect.value;
  if (activeEngineMeta && activeEngineMeta.key === choice && activeEngineMeta.artTemplate) {
    const ext = activeEngineMeta.externalIdsById.get(cardId);
    const url = resolvePackCardArtUrl(activeEngineMeta.artTemplate, {
      id: cardId,
      ...(ext ? { externalIds: ext } : {}),
    });
    if (url) {
      try {
        const parsed = new URL(url);
        if (parsed.protocol === "https:" && ALLOWED_ART_HOSTS.has(parsed.hostname.toLowerCase())) {
          return {
            url: parsed.href,
            attribution: activeEngineMeta.artTemplate.attribution,
            attributionUrl: activeEngineMeta.artTemplate.attributionUrl ?? null,
            landscape: Boolean(sampleHint?.landscape),
          };
        }
      } catch {
        // Ignore unparseable resolved URL.
      }
    }
  }
  if (sampleHint?.thumb) {
    const safeLocal = safeMediaUrl(sampleHint.thumb);
    if (safeLocal) {
      return {
        url: safeLocal,
        attribution: null,
        attributionUrl: null,
        landscape: sampleHint.landscape,
      };
    }
  }
  const activeSample = activeSampleKey ? activeSampleGames.get(activeSampleKey) : undefined;
  if (choice === activeSampleKey && activeSample?.thumbsById.has(cardId)) {
    const hit = activeSample.thumbsById.get(cardId)!;
    return {
      url: hit.url,
      attribution: null,
      attributionUrl: null,
      landscape: hit.landscape,
    };
  }
  if (choice === "riftbound" && SAFE_CARD_ID_RE.test(cardId)) {
    return {
      url: `https://assets.riftsight.gg/cards/${encodeURIComponent(cardId)}.webp`,
      attribution: "Card art via RiftSight",
      attributionUrl: "https://riftsight.gg",
      landscape: Boolean(sampleHint?.landscape),
    };
  }
  return null;
}

function syncSampleButtons(): void {
  const key = gameSelect.value in REMOTE_GAMES ? (gameSelect.value as RemoteGameKey) : null;
  const sample = key ? activeSampleGames.get(key) : undefined;
  const hasSample = sample !== undefined;
  const hasSampleClip = Boolean(sample?.sampleClip);
  btnLoadSample.hidden = !hasSample || mediaMode === "sample";
  btnLoadSampleEmpty.hidden = !hasSample;
  btnRunLiveSample.hidden = mediaMode !== "sample";
  btnPlaySampleClip.hidden = !hasSampleClip;
  btnPlaySampleClipEmpty.hidden = !hasSampleClip;
}

function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function resetStageCursor(): void {
  analyzeMediaWrap.style.cursor = "";
}

function cancelPendingPointer(): void {
  if (pointerRafId !== null) {
    window.cancelAnimationFrame(pointerRafId);
    pointerRafId = null;
  }
  pendingPointer = null;
}

// ---- Worker lifecycle --------------------------------------------------------

function postToWorker(msg: MainToWorkerMessage, transfer: Transferable[] = []): void {
  getWorker().postMessage(msg, transfer);
}

function rejectPendingRequests(reason: Error): void {
  for (const [, pending] of pendingRequests) {
    pending.reject(reason);
  }
  pendingRequests.clear();
}

function terminateWorker(): void {
  if (!studioWorker) return;
  const w = studioWorker;
  studioWorker = null;
  activeEngineMeta = null;
  buildFiles = [];
  rejectPendingRequests(new Error("Studio worker terminated."));
  w.terminate();
}

function handleWorkerFailure(worker: Worker, message: string): void {
  if (studioWorker !== worker) return;
  studioWorker = null;
  activeEngineMeta = null;
  buildFiles = [];
  stopLoop();
  rejectPendingRequests(new Error(message));
  try {
    worker.terminate();
  } catch {
    // Already terminated.
  }
  if (buildingPack) {
    buildingPack = false;
    btnBuildCancel.hidden = true;
    btnBuildPack.disabled = queuedCards.length === 0;
    showError(buildError, message);
    buildProgressText.textContent = "Build failed.";
  } else if (mediaMode !== "none") {
    setStatus("error", "Local recognizer worker failed.");
    showError(analyzeError, message);
  }
}

async function handleBuildNeedPixels(buildToken: number, index: number): Promise<void> {
  if (buildToken !== activeBuildToken || !buildingPack) return;
  const file = buildFiles[index];
  if (!file) {
    if (studioWorker) {
      studioWorker.postMessage({
        type: "buildPackPixelError",
        buildToken,
        index,
        message: `Missing queued image at index ${index}.`,
      } satisfies MainToWorkerMessage);
    }
    return;
  }
  try {
    if (performance.now() >= buildDecodeDeadline) {
      await yieldToMainThread();
      buildDecodeDeadline = performance.now() + 50;
    }
    const decoded = await decodeFileToImageData(file);
    if (buildToken !== activeBuildToken || !buildingPack || !studioWorker) return;
    if (performance.now() >= buildDecodeDeadline) {
      await yieldToMainThread();
      buildDecodeDeadline = performance.now() + 50;
    }
    const rgbaBuf = ownedArrayBuffer(decoded.data);
    studioWorker.postMessage(
      {
        type: "buildPackPixels",
        buildToken,
        index,
        width: decoded.width,
        height: decoded.height,
        rgba: rgbaBuf,
      } satisfies MainToWorkerMessage,
      [rgbaBuf],
    );
  } catch (err) {
    if (buildToken !== activeBuildToken || !studioWorker) return;
    studioWorker.postMessage({
      type: "buildPackPixelError",
      buildToken,
      index,
      message: err instanceof Error ? err.message : String(err),
    } satisfies MainToWorkerMessage);
  }
}

function handleWorkerMessage(msg: WorkerToMainMessage): void {
  if (msg.type === "buildPackNeedPixels") {
    void handleBuildNeedPixels(msg.buildToken, msg.index);
    return;
  }
  if (msg.type === "buildPackStatus") {
    if (msg.buildToken === activeBuildToken && buildingPack) {
      buildProgressText.textContent = msg.message;
    }
    return;
  }
  if (msg.type === "buildPackProgress") {
    if (msg.buildToken === activeBuildToken && buildingPack) {
      const pct = Math.round((msg.done / Math.max(1, msg.total)) * 100);
      buildProgressFill.style.width = `${pct}%`;
      buildProgressBar.setAttribute("aria-valuenow", String(pct));
      buildProgressText.textContent = `Embedded ${msg.done} / ${msg.total} cards (${(msg.elapsedMs / 1000).toFixed(1)}s on ${msg.ep})...`;
    }
    return;
  }
  if (msg.type === "buildPackDone") {
    if (msg.buildToken === activeBuildToken) {
      buildingPack = false;
      btnBuildCancel.hidden = true;
      btnBuildPack.disabled = queuedCards.length === 0;
      hasBuiltPack = true;
      lastBuiltZipBytes = msg.zipBytes;
      lastBuiltPackId = msg.packId;
      optBuiltPack.hidden = false;
      optBuiltPack.textContent = `${msg.displayName} (in memory)`;
      receiptPackId.textContent = msg.packId;
      receiptCardCount.textContent = String(msg.cardCount);
      receiptBankSize.textContent = formatBytes(msg.bankSize);
      receiptSha.textContent = msg.sha256.slice(0, 12);
      buildReceipt.hidden = false;
      buildProgressText.textContent = `Done: ${msg.cardCount} cards verified locally.`;
      if (gameSelect.value === "built") applyEngineMetadata(msg.metadata);
    }
    pendingRequests.delete(msg.requestId);
    return;
  }
  if (msg.type === "buildPackCancelled") {
    if (msg.buildToken === activeBuildToken) {
      buildingPack = false;
      btnBuildCancel.hidden = true;
      btnBuildPack.disabled = queuedCards.length === 0;
      buildProgressText.textContent = "Build cancelled.";
    }
    pendingRequests.delete(msg.requestId);
    return;
  }
  if (msg.type === "buildPackError") {
    if (msg.buildToken === activeBuildToken) {
      buildingPack = false;
      btnBuildCancel.hidden = true;
      btnBuildPack.disabled = queuedCards.length === 0;
      showError(buildError, msg.message);
      buildProgressText.textContent = "Build failed.";
    }
    pendingRequests.delete(msg.requestId);
    return;
  }

  const pending = pendingRequests.get(msg.requestId);
  if (!pending) return;

  if (msg.type === "progress") {
    if (msg.sessionToken === pending.sessionToken && msg.sessionToken === engineLoadToken) {
      pending.onProgress?.(msg.message);
    }
    return;
  }

  pendingRequests.delete(msg.requestId);
  if (msg.type === "error") {
    pending.reject(new Error(msg.message));
    return;
  }
  pending.resolve(msg);
}

function getWorker(): Worker {
  if (studioWorker) return studioWorker;
  const worker = new Worker(new URL("./studio-worker.js", import.meta.url), { type: "module" });
  worker.addEventListener("message", (event: MessageEvent<WorkerToMainMessage>) => {
    if (studioWorker !== worker) return;
    handleWorkerMessage(event.data);
  });
  worker.addEventListener("error", (event) => {
    handleWorkerFailure(worker, event.message || "Studio worker failed unexpectedly.");
  });
  worker.addEventListener("messageerror", () => {
    handleWorkerFailure(worker, "Studio worker sent an unreadable message.");
  });
  studioWorker = worker;
  return worker;
}

function sendWorkerRequest<T extends WorkerToMainMessage>(
  msg: MainToWorkerMessage & { readonly requestId: number; readonly sessionToken: number },
  transfer: Transferable[] = [],
  onProgress?: (message: string) => void,
): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    pendingRequests.set(msg.requestId, {
      sessionToken: msg.sessionToken,
      resolve: (reply) => resolve(reply as T),
      reject,
      onProgress,
    });
    postToWorker(msg, transfer);
  });
}

function ownedArrayBuffer(view: Uint8ClampedArray | Uint8Array): ArrayBuffer {
  if (view.byteOffset === 0 && view.byteLength === view.buffer.byteLength && view.buffer instanceof ArrayBuffer) {
    return view.buffer;
  }
  const copy = new Uint8Array(view.byteLength);
  copy.set(view);
  return copy.buffer;
}

// ---- Mode switching ----------------------------------------------------------

function setStudioMode(
  mode: "analyze" | "build",
  updateHash = true,
  opts?: { suppressAutoSample?: boolean },
): void {
  const isAnalyze = mode === "analyze";
  if (!isAnalyze) {
    webcamStartToken += 1;
    if (mediaMode !== "none") {
      stopMedia();
      setStatus("idle", "Choose a photo, clip, or webcam to start.");
    }
  }
  tabAnalyze.setAttribute("aria-selected", String(isAnalyze));
  tabAnalyze.tabIndex = isAnalyze ? 0 : -1;
  tabBuild.setAttribute("aria-selected", String(!isAnalyze));
  tabBuild.tabIndex = isAnalyze ? -1 : 0;
  panelAnalyze.hidden = !isAnalyze;
  panelBuild.hidden = isAnalyze;
  statusWrap.hidden = !isAnalyze;
  if (isAnalyze && mediaMode === "none" && !opts?.suppressAutoSample) {
    const key = gameSelect.value in REMOTE_GAMES ? (gameSelect.value as RemoteGameKey) : null;
    if (key && activeSampleGames.has(key)) openSampleGame(key);
  }
  if (updateHash) {
    const nextHash = isAnalyze ? "#analyze" : "#build";
    if (location.hash !== nextHash) history.replaceState(null, "", nextHash);
  }
}

tabAnalyze.tabIndex = 0;
tabBuild.tabIndex = -1;
tabAnalyze.addEventListener("click", () => setStudioMode("analyze"));
tabBuild.addEventListener("click", () => setStudioMode("build"));
for (const tab of [tabAnalyze, tabBuild]) {
  tab.addEventListener("keydown", (event) => {
    if (event.key === "ArrowRight" || event.key === "ArrowLeft" || event.key === "Home" || event.key === "End") {
      event.preventDefault();
      const target =
        event.key === "Home" ? tabAnalyze
        : event.key === "End" ? tabBuild
        : tab === tabAnalyze ? tabBuild : tabAnalyze;
      setStudioMode(target === tabAnalyze ? "analyze" : "build");
      target.focus();
    }
  });
}
window.addEventListener("hashchange", () => {
  if (location.hash === "#build") setStudioMode("build", false);
  else if (location.hash === "#analyze") setStudioMode("analyze", false);
});

window.addEventListener("blur", () => {
  cancelPendingPointer();
  lastPointerPos = null;
  hoverPill.hidden = true;
  if (hoveredBoxIdx !== null && lastStageFrameSize) {
    hoveredBoxIdx = null;
    drawStageBoxes(lastStageBoxes, lastStageFrameSize.width, lastStageFrameSize.height);
  }
  resetStageCursor();
});

window.addEventListener("pagehide", () => {
  webcamStartToken += 1;
  stopMedia();
  if (buildingPack && studioWorker) {
    studioWorker.postMessage({ type: "buildPackCancel", buildToken: activeBuildToken } satisfies MainToWorkerMessage);
    buildingPack = false;
  }
  terminateWorker();
});

// ---- Engine coordination via worker ------------------------------------------

async function ensureActiveEngine(): Promise<ActiveEngineMeta | null> {
  const token = engineLoadToken;
  const choice = gameSelect.value;
  const target = currentEngineTarget();
  const isCurrent = () => token === engineLoadToken && gameSelect.value === choice;
  if (activeEngineMeta && activeEngineMeta.key === choice) return activeEngineMeta;

  showError(analyzeError, null);
  resetTimelineUi();
  const label =
    target.kind === "remote" ? REMOTE_GAMES[target.key].label
    : choice === "built" ? "built pack"
    : "local pack";
  setStatus("busy", `Loading ${label} & shared models in background worker...`);

  const reply = await sendWorkerRequest<WorkerToMainMessage>(
    {
      type: "ensureEngine",
      requestId: nextRequestId++,
      sessionToken: token,
      target,
      boostLines: boostRawLines,
    },
    [],
    (message) => {
      if (isCurrent()) setStatus("busy", message);
    },
  );
  if (!isCurrent() || reply.type === "stale") return null;
  if (reply.type !== "engineReady") return null;
  const meta = applyEngineMetadata(reply.metadata);
  renderBoostSummary(reply.boost);
  const countText =
    meta.key === "built" || meta.key === "local-pack"
      ? `${meta.cardCount} cards`
      : `${meta.cardCount.toLocaleString()} cards`;
  setStatus("ready", `${meta.label} ready (${countText}, ${meta.ep}).`);
  return meta;
}

gameSelect.addEventListener("change", () => {
  engineLoadToken += 1;
  const token = engineLoadToken;
  stopLoop();
  activeEngineMeta = null;
  lastRawStageBoxes = [];
  lastStageBoxes = [];
  lastHandPolys = [];
  lastStageFrameSize = null;
  lastAppearances = [];
  hoveredBoxIdx = null;
  selectedBoxIdx = null;
  selectedCardId = null;
  seekHighlight = null;
  resetStageCursor();
  resetDecklistBoost();
  resetTimelineUi();
  clearCanvas();
  renderDetectedStageList([]);
  resetSelectedCard();
  if (studioWorker) {
    studioWorker.postMessage({ type: "resetScanner", sessionToken: token, clearEngine: true } satisfies MainToWorkerMessage);
  }

  const choice = gameSelect.value;
  const sampleKey = choice in REMOTE_GAMES ? (choice as RemoteGameKey) : null;
  const isSampleMedia = mediaMode === "sample" || (mediaMode === "video" && activeSampleKey !== null);
  if ((isSampleMedia || mediaMode === "none") && sampleKey && activeSampleGames.has(sampleKey)) {
    openSampleGame(sampleKey);
    return;
  }
  if (isSampleMedia) {
    stopMedia();
    syncSampleButtons();
    setStatus("idle", "Choose a photo, clip, or webcam to analyze with this pack.");
    return;
  }
  syncSampleButtons();
  if (mediaMode !== "none") {
    void ensureActiveEngine()
      .then((meta) => {
        if (!meta || token !== engineLoadToken || gameSelect.value !== choice) return;
        if (mediaMode === "image") void analyzeCurrentImage();
        else if ((mediaMode === "video" || mediaMode === "webcam") && !analyzeVideo.paused && !analyzeVideo.ended) {
          startVideoLoop();
        }
      })
      .catch((err) => {
        if (token !== engineLoadToken || gameSelect.value !== choice) return;
        setStatus("error", "Could not load selected game.");
        showError(analyzeError, err instanceof Error ? err.message : String(err));
      });
  } else {
    setStatus("idle", "Choose a photo, clip, or webcam to start.");
  }
});

// Load a local Pack v1 folder into Analyze mode (validated inside the worker).
localPackInput.addEventListener("change", async () => {
  const files = Array.from(localPackInput.files ?? []);
  localPackInput.value = "";
  if (files.length === 0) return;
  const startToken = engineLoadToken;
  showError(analyzeError, null);
  try {
    const byName = new Map<string, File>();
    for (const f of files) {
      if (!byName.has(f.name)) byName.set(f.name, f);
    }
    const manifestFile = byName.get("tabletopcv-pack.json");
    if (!manifestFile) throw new Error("Selected folder is missing tabletopcv-pack.json.");
    if (manifestFile.size > PACK_LIMITS.manifestBytes) {
      throw new Error(`tabletopcv-pack.json exceeds ${formatBytes(PACK_LIMITS.manifestBytes)} cap.`);
    }
    const manifestRaw = JSON.parse(await manifestFile.text()) as Record<string, unknown>;
    if (engineLoadToken !== startToken) return;
    if (!manifestRaw || typeof manifestRaw !== "object" || Array.isArray(manifestRaw)) {
      throw new Error("tabletopcv-pack.json must be a JSON object.");
    }
    const catPath = typeof (manifestRaw.catalog as { path?: unknown } | undefined)?.path === "string"
      ? (manifestRaw.catalog as { path: string }).path
      : "catalog.json";
    const banksRaw = Array.isArray(manifestRaw.banks) ? manifestRaw.banks : [];
    const bankCandidates = banksRaw
      .map((b) => (b && typeof b === "object" ? (b as { path?: unknown; modelProfile?: unknown }) : null))
      .filter((b): b is { path?: unknown; modelProfile?: unknown } => b !== null);
    const chosenBank =
      bankCandidates.find((b) => b.modelProfile === "universal-v0.24") ??
      bankCandidates.find((b) => b.modelProfile === "universal-v0.20") ??
      bankCandidates[0];
    const bankPath = typeof chosenBank?.path === "string" ? chosenBank.path : "bank.bin";
    const catFile = byName.get(catPath);
    const bankFile = byName.get(bankPath);
    if (!catFile || !bankFile) throw new Error(`Folder must contain ${catPath} and ${bankPath}.`);
    if (catFile.size > PACK_LIMITS.catalogBytes) {
      throw new Error(`${catPath} exceeds ${formatBytes(PACK_LIMITS.catalogBytes)} cap.`);
    }
    if (bankFile.size > PACK_LIMITS.bankBytes) {
      throw new Error(`${bankPath} exceeds ${formatBytes(PACK_LIMITS.bankBytes)} cap.`);
    }

    const [catBytes, bankBytes] = await Promise.all([catFile.arrayBuffer(), bankFile.arrayBuffer()]);
    if (engineLoadToken !== startToken) return;
    if (mediaMode === "sample" || (mediaMode === "video" && activeSampleKey !== null)) {
      stopMedia();
    }
    engineLoadToken += 1;
    const token = engineLoadToken;
    resetDecklistBoost();
    setStatus("busy", "Verifying local pack in background worker...");
    const reply = await sendWorkerRequest<WorkerToMainMessage>(
      {
        type: "registerLocalPack",
        requestId: nextRequestId++,
        sessionToken: token,
        manifestRaw,
        catBytes,
        bankBytes,
        boostLines: boostRawLines,
      },
      [catBytes, bankBytes],
      (message) => {
        if (token === engineLoadToken) setStatus("busy", message);
      },
    );
    if (token !== engineLoadToken || reply.type === "stale") return;
    if (reply.type !== "packRegistered") return;

    let opt = document.getElementById("opt-local-pack") as HTMLOptionElement | null;
    if (!opt) {
      opt = document.createElement("option");
      opt.id = "opt-local-pack";
      opt.value = "local-pack";
      gameSelect.append(opt);
    }
    opt.textContent = `${reply.label} (local folder)`;
    gameSelect.value = "local-pack";
    const meta = applyEngineMetadata(reply.metadata);
    setStatus("ready", `${meta.label} ready (${meta.cardCount} cards, ${meta.ep}).`);
    if (mediaMode === "image") await analyzeCurrentImage();
  } catch (err) {
    setStatus("error", "Local pack rejected.");
    showError(analyzeError, err instanceof Error ? err.message : String(err));
  }
});

// ---- Frame capture, drawing & hover ------------------------------------------

function captureSourceFrame(
  source: HTMLImageElement | HTMLVideoElement,
  target: { width: number; height: number },
): { rgba: ArrayBuffer; width: number; height: number } | null {
  if (!offscreenCtx) return null;
  offscreenCanvas.width = target.width;
  offscreenCanvas.height = target.height;
  offscreenCtx.drawImage(source, 0, 0, target.width, target.height);
  const img = offscreenCtx.getImageData(0, 0, target.width, target.height);
  return { rgba: ownedArrayBuffer(img.data), width: img.width, height: img.height };
}

function clearCanvas(): void {
  const ctx = analyzeCanvas.getContext("2d");
  if (ctx) ctx.clearRect(0, 0, analyzeCanvas.width, analyzeCanvas.height);
  hoverPill.hidden = true;
}

function mirrorQuadX(rawQuad: Quad, frameW: number): Quad {
  if (mediaMode === "webcam" && webcamMirrored) {
    return [
      [frameW - rawQuad[0][0], rawQuad[0][1]],
      [frameW - rawQuad[1][0], rawQuad[1][1]],
      [frameW - rawQuad[2][0], rawQuad[2][1]],
      [frameW - rawQuad[3][0], rawQuad[3][1]],
    ] satisfies readonly [Point, Point, Point, Point];
  }
  return rawQuad;
}

function materializeStageBoxes(rawBoxes: readonly WorkerStageBox[], frameW: number): StageBox[] {
  return rawBoxes.map((b) => ({
    ...b,
    quad: mirrorQuadX(b.quad, frameW),
    sampleThumb: null,
    landscape: false,
  }));
}

function stateBadgeLabel(state: "lock" | "rot" | "hold" | "hand", tiltDeg = 0): string {
  if (state === "rot") return tiltDeg >= 12 ? `Rotated · ${Math.round(tiltDeg)}°` : "Rotated";
  if (state === "hold") return "Held";
  if (state === "hand") return "Hand";
  return "Locked";
}

function canonicalStateLabel(state: "lock" | "rot" | "hold" | "hand"): string {
  if (state === "rot") return "Rotated";
  if (state === "hold") return "Held";
  if (state === "hand") return "Hand";
  return "Locked";
}

function normalizeSampleMetaLine(cardId: string, rawStateLabel: string, state: "lock" | "rot" | "hold"): string {
  const base = canonicalStateLabel(state);
  const scoreMatch = /(?:^|[^0-9])(0\.[0-9]+|1(?:\.0+)?)(?![0-9]|\.[0-9]|\s*°)/.exec(rawStateLabel);
  if (scoreMatch) {
    const val = Number(scoreMatch[1]);
    if (Number.isFinite(val) && val > 0 && val <= 1) {
      return `${cardId} · ${base} · ${Math.round(val * 100)}%`;
    }
  }
  return `${cardId} · ${base}`;
}

function stageBoxesFromSample(sample: SampleGameEntry, w: number, h: number): {
  boxes: StageBox[];
  hands: Point[][];
} {
  const hands: Point[][] = [];
  for (const hand of sample.hands) {
    if (hand.length >= 3) {
      hands.push(hand.map(([nx, ny]) => [nx * w, ny * h] as Point));
    }
  }
  const boxes: StageBox[] = [];
  for (const card of sample.cards) {
    const state: "lock" | "rot" | "hold" =
      card.state === "held" ? "hold" : card.state === "rotated" ? "rot" : "lock";
    const scaledQuad: Quad = [
      [card.quad[0][0] * w, card.quad[0][1] * h],
      [card.quad[1][0] * w, card.quad[1][1] * h],
      [card.quad[2][0] * w, card.quad[2][1] * h],
      [card.quad[3][0] * w, card.quad[3][1] * h],
    ];
    boxes.push({
      quad: scaledQuad,
      state,
      cardId: card.cardId,
      name: card.name,
      confidenceLabel: canonicalStateLabel(state),
      metaLine: normalizeSampleMetaLine(card.cardId, card.stateLabel, state),
      tiltDeg: Math.abs(card.angleDeg),
      sampleThumb: card.thumb,
      landscape: card.landscape,
    });
  }
  return { boxes, hands };
}

function drawStageBoxes(boxes: readonly StageBox[], w: number, h: number): void {
  if (analyzeCanvas.width !== w || analyzeCanvas.height !== h) {
    analyzeCanvas.width = w;
    analyzeCanvas.height = h;
  }
  const ctx = analyzeCanvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, w, h);

  const showAll = toggleAllBoxes.checked;
  const lineScale = Math.max(1.5, Math.min(4, w / 480));

  if (showAll && lastHandPolys.length > 0) {
    for (const poly of lastHandPolys) {
      if (poly.length < 3) continue;
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(poly[0]![0], poly[0]![1]);
      for (let i = 1; i < poly.length; i += 1) ctx.lineTo(poly[i]![0], poly[i]![1]);
      ctx.closePath();
      ctx.fillStyle = "rgba(255, 107, 157, 0.16)";
      ctx.fill();
      ctx.strokeStyle = "rgba(8, 7, 12, 0.78)";
      ctx.lineWidth = lineScale * 2.0;
      ctx.stroke();
      ctx.setLineDash([lineScale * 3, lineScale * 2]);
      ctx.strokeStyle = "#FF6B9D";
      ctx.lineWidth = lineScale * 1.0;
      ctx.stroke();
      ctx.restore();
    }
  }

  boxes.forEach((item, idx) => {
    const isHovered = hoveredBoxIdx === idx;
    const isSelected = selectedBoxIdx === idx;
    if (!showAll && !isHovered && !isSelected) return;
    const pts = item.quad;
    if (pts.length < 3) return;

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(pts[0]![0]!, pts[0]![1]!);
    for (let i = 1; i < pts.length; i += 1) ctx.lineTo(pts[i]![0]!, pts[i]![1]!);
    ctx.closePath();

    const color =
      item.state === "lock" ? "#C4B5FD"
      : item.state === "rot" ? "#5CE1E6"
      : "#FF6B9D";

    ctx.strokeStyle = "rgba(8, 7, 12, 0.78)";
    ctx.lineWidth = lineScale * 2.4;
    ctx.lineJoin = "round";
    ctx.stroke();

    if (item.state === "hand") {
      ctx.fillStyle = "rgba(255, 107, 157, 0.16)";
      ctx.setLineDash([lineScale * 3, lineScale * 2]);
      ctx.fill();
    } else if (item.state === "hold") {
      ctx.fillStyle = "rgba(255, 107, 157, 0.08)";
      ctx.setLineDash([lineScale * 4, lineScale * 2.5]);
      ctx.fill();
    } else {
      ctx.fillStyle = item.state === "rot" ? "rgba(92, 225, 230, 0.10)" : "rgba(196, 181, 253, 0.10)";
      ctx.fill();
    }

    ctx.strokeStyle = color;
    ctx.lineWidth = lineScale * (isHovered || isSelected ? 1.45 : 1.0);
    ctx.stroke();

    if (isHovered || isSelected) {
      ctx.setLineDash([]);
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = lineScale * 0.95;
      ctx.stroke();
    }

    if (item.state !== "hand" && pts.length >= 2) {
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(pts[0]![0]!, pts[0]![1]!);
      ctx.lineTo(pts[1]![0]!, pts[1]![1]!);
      ctx.strokeStyle = color;
      ctx.lineWidth = lineScale * 2.2;
      ctx.lineCap = "round";
      ctx.stroke();
    }

    ctx.restore();
  });

  if (seekHighlight) {
    const b = seekHighlight.box;
    const x = b.x * w;
    const y = b.y * h;
    const bw = b.width * w;
    const bh = b.height * h;
    ctx.save();
    ctx.strokeStyle = "rgba(8, 7, 12, 0.8)";
    ctx.lineWidth = lineScale * 3.0;
    ctx.strokeRect(x, y, bw, bh);
    ctx.strokeStyle = "#FFFFFF";
    ctx.lineWidth = lineScale * 1.4;
    ctx.strokeRect(x, y, bw, bh);
    ctx.restore();
  }
}

function applyLandscapeAwareImage(
  imgEl: HTMLImageElement,
  frameEl: HTMLElement,
  art: ResolvedCardArt | null,
  alt: string,
  onVisibility: (visible: boolean) => void,
): void {
  if (!art) {
    delete frameEl.dataset.activeArt;
    frameEl.classList.remove("studio-art-frame--landscape");
    imgEl.onload = null;
    imgEl.onerror = null;
    imgEl.hidden = true;
    imgEl.removeAttribute("src");
    onVisibility(false);
    return;
  }

  const hintedLandscape = Boolean(art.landscape);
  frameEl.dataset.activeArt = art.url;
  frameEl.classList.toggle("studio-art-frame--landscape", hintedLandscape);
  imgEl.alt = alt;

  const syncAspect = () => {
    if (frameEl.dataset.activeArt !== art.url) return;
    const isNaturalLandscape =
      imgEl.naturalWidth > 0 && imgEl.naturalHeight > 0 && imgEl.naturalWidth > imgEl.naturalHeight;
    frameEl.classList.toggle("studio-art-frame--landscape", hintedLandscape || isNaturalLandscape);
    imgEl.hidden = false;
    onVisibility(true);
  };
  imgEl.onload = syncAspect;
  imgEl.onerror = () => {
    if (frameEl.dataset.activeArt !== art.url) return;
    frameEl.classList.remove("studio-art-frame--landscape");
    imgEl.hidden = true;
    onVisibility(false);
  };

  if (imgEl.getAttribute("src") !== art.url) {
    imgEl.src = art.url;
  }
  if (imgEl.complete) {
    if (imgEl.naturalWidth > 0) syncAspect();
    else {
      imgEl.hidden = true;
      onVisibility(false);
    }
  } else {
    imgEl.hidden = false;
    onVisibility(true);
  }
}

function resetSelectedCard(): void {
  selectedStateBadge.hidden = true;
  selectedCardBody.hidden = true;
  selectedCardEmpty.hidden = false;
  applyLandscapeAwareImage(selectedArtImg, selectedArtFrame, null, "", () => {});
  selectedArtPlaceholder.hidden = false;
  selectedCardAttr.hidden = true;
}

function showSelectedCardInfo(info: {
  name: string;
  cardId: string | null;
  metaLine: string;
  state: "lock" | "rot" | "hold" | "hand";
  tiltDeg?: number;
  sampleThumb?: string | null;
  landscape?: boolean;
}): void {
  selectedCardId = info.cardId;
  selectedCardEmpty.hidden = true;
  selectedCardBody.hidden = false;
  selectedCardName.textContent = info.name;
  selectedCardMeta.textContent = info.metaLine;
  selectedStateBadge.hidden = false;
  selectedStateBadge.dataset.state = info.state;
  selectedStateBadge.textContent = stateBadgeLabel(info.state, info.tiltDeg ?? 0);

  selectedArtFallbackName.textContent = info.name;
  selectedArtFallbackId.textContent = info.cardId ?? "";

  const art = resolveCardArt(info.cardId, {
    thumb: info.sampleThumb ?? null,
    landscape: Boolean(info.landscape),
  });
  applyLandscapeAwareImage(
    selectedArtImg,
    selectedArtFrame,
    art,
    `${info.name}${info.cardId ? ` (${info.cardId})` : ""}`,
    (visible) => {
      selectedArtPlaceholder.hidden = visible;
    },
  );

  if (art?.attribution) {
    selectedCardAttr.textContent = art.attribution;
    const safeLink = safeHttpsUrl(art.attributionUrl, 512);
    if (safeLink) {
      selectedCardAttr.href = safeLink;
      selectedCardAttr.hidden = false;
    } else {
      selectedCardAttr.hidden = true;
    }
  } else {
    selectedCardAttr.hidden = true;
  }
}

function positionHoverPill(clientX: number, clientY: number, rect: DOMRect): void {
  const pillW = hoverPill.offsetWidth || 260;
  const pillH = hoverPill.offsetHeight || 110;
  const maxX = Math.max(8, rect.width - pillW - 8);
  const maxY = Math.max(8, rect.height - pillH - 8);
  const pillX = Math.max(8, Math.min(maxX, clientX - rect.left + 14));
  const pillY = Math.max(8, Math.min(maxY, clientY - rect.top + 14));
  hoverPill.style.left = `${pillX}px`;
  hoverPill.style.top = `${pillY}px`;
}

function updateHoverPillForBox(hit: StageBox, clientX: number, clientY: number, rect: DOMRect): void {
  hoverPill.dataset.state = hit.state;
  hoverPillName.textContent = hit.name ?? hit.cardId ?? "Unrecognized card";
  hoverPillMeta.textContent = hit.metaLine;
  const art = resolveCardArt(hit.cardId, { thumb: hit.sampleThumb, landscape: hit.landscape });
  applyLandscapeAwareImage(hoverPillArt, hoverPillArtWrap, art, hit.name ?? hit.cardId ?? "", (visible) => {
    hoverPillArtWrap.hidden = !visible;
  });
  if (art?.attribution) {
    hoverPillAttr.textContent = art.attribution;
    hoverPillAttr.hidden = false;
  } else {
    hoverPillAttr.hidden = true;
  }
  hoverPill.hidden = false;
  positionHoverPill(clientX, clientY, rect);
}

function renderDetectedStageList(boxes: readonly StageBox[]): void {
  const recognized = boxes
    .map((item, idx) => ({ item, idx }))
    .filter(({ item }) => item.cardId !== null);
  detectedCount.textContent = String(recognized.length);
  detectedList.replaceChildren();
  if (recognized.length === 0) {
    detectedEmpty.hidden = false;
    detectedList.hidden = true;
    return;
  }
  detectedEmpty.hidden = true;
  detectedList.hidden = false;
  for (const { item, idx } of recognized) {
    const li = document.createElement("li");
    li.dataset.selected = String(selectedBoxIdx === idx || (selectedCardId !== null && selectedCardId === item.cardId));
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "studio-item-btn";
    btn.addEventListener("click", () => {
      selectedBoxIdx = idx;
      seekHighlight = null;
      showSelectedCardInfo({
        name: item.name ?? item.cardId!,
        cardId: item.cardId,
        metaLine: item.metaLine,
        state: item.state,
        tiltDeg: item.tiltDeg,
        sampleThumb: item.sampleThumb,
        landscape: item.landscape,
      });
      if (lastStageFrameSize) drawStageBoxes(lastStageBoxes, lastStageFrameSize.width, lastStageFrameSize.height);
      renderDetectedStageList(lastStageBoxes);
    });

    const main = document.createElement("div");
    main.className = "studio-item-main";
    const nameEl = document.createElement("span");
    nameEl.className = "studio-item-name";
    nameEl.textContent = item.name ?? item.cardId!;
    const metaEl = document.createElement("span");
    metaEl.className = "studio-item-meta";
    metaEl.textContent = item.cardId!;
    main.append(nameEl, metaEl);

    const scoreEl = document.createElement("span");
    scoreEl.className = "studio-item-score";
    scoreEl.dataset.state = item.state;
    scoreEl.textContent = item.confidenceLabel;

    btn.append(main, scoreEl);
    li.append(btn);
    detectedList.append(li);
  }
}

function setReplayTab(tab: "timeline" | "decklist"): void {
  replayTab = tab;
  const isTimeline = tab === "timeline";
  subtabTimeline.setAttribute("aria-selected", String(isTimeline));
  subtabTimeline.tabIndex = isTimeline ? 0 : -1;
  subtabDecklist.setAttribute("aria-selected", String(!isTimeline));
  subtabDecklist.tabIndex = isTimeline ? -1 : 0;
  panelTimeline.hidden = !isTimeline;
  panelDecklist.hidden = isTimeline;
  timelineCount.textContent = String(isTimeline ? lastTimelineTotal : lastDecklistUnique);
}

subtabTimeline.tabIndex = 0;
subtabDecklist.tabIndex = -1;
subtabTimeline.addEventListener("click", () => setReplayTab("timeline"));
subtabDecklist.addEventListener("click", () => setReplayTab("decklist"));
for (const tab of [subtabTimeline, subtabDecklist]) {
  tab.addEventListener("keydown", (event) => {
    if (event.key === "ArrowRight" || event.key === "ArrowLeft" || event.key === "Home" || event.key === "End") {
      event.preventDefault();
      const target =
        event.key === "Home" ? subtabTimeline
        : event.key === "End" ? subtabDecklist
        : tab === subtabTimeline ? subtabDecklist : subtabTimeline;
      setReplayTab(target === subtabTimeline ? "timeline" : "decklist");
      target.focus();
    }
  });
}

function seekToAppearance(app: CardAppearance): void {
  const recorded = lastStateByCardId.get(app.cardId);
  const state = recorded?.state ?? "lock";
  const tiltDeg = recorded?.tiltDeg ?? 0;
  showSelectedCardInfo({
    name: app.name ?? app.cardId,
    cardId: app.cardId,
    metaLine: `${app.cardId} · ${canonicalStateLabel(state)} · first seen ${formatTimestamp(app.tFirstSec)} · ${Math.round(app.bestScore * 100)}%`,
    state,
    tiltDeg,
  });
  if (mediaMode === "video") {
    lastRawStageBoxes = [];
    lastStageBoxes = [];
    lastHandPolys = [];
    hoveredBoxIdx = null;
    selectedBoxIdx = null;
    resetStageCursor();
    hoverPill.hidden = true;
    seekHighlight = { box: app.box, cardId: app.cardId, name: app.name, tSec: app.tFirstSec };
    try {
      analyzeVideo.currentTime = Math.max(0, app.tFirstSec);
    } catch {
      // Ignore seek errors before video metadata is ready.
    }
    const w = analyzeVideo.videoWidth || lastStageFrameSize?.width || 1280;
    const h = analyzeVideo.videoHeight || lastStageFrameSize?.height || 720;
    drawStageBoxes([], w, h);
    setStatus("ready", `Jumped to ${app.name ?? app.cardId} at ${formatTimestamp(app.tFirstSec)}.`);
  }
}

function resetTimelineUi(): void {
  lastTimelineSignature = "";
  lastTimelineTotal = 0;
  lastDecklistUnique = 0;
  lastAppearances = [];
  lastStateByCardId.clear();
  timelineCount.textContent = "0";
  timelineList.replaceChildren();
  timelineList.hidden = true;
  timelineEmpty.hidden = false;
  decklistList.replaceChildren();
  decklistList.hidden = true;
  decklistEmpty.hidden = false;
  btnCopyChapters.disabled = true;
  btnExportCsv.disabled = true;
  btnExportJson.disabled = true;
  exportNote.hidden = true;
  seekHighlight = null;
}

function renderTimeline(appearances: readonly CardAppearance[]): void {
  lastAppearances = appearances;
  const sig = appearances
    .map((a) => `${a.cardId}|${a.tFirstSec.toFixed(2)}|${a.tLastSec.toFixed(2)}|${a.sightings}|${a.bestScore.toFixed(3)}`)
    .join(";");
  if (sig === lastTimelineSignature) return;
  lastTimelineSignature = sig;

  const grouped = new Map<string, { app: CardAppearance; sightings: number; firstSec: number; bestScore: number }>();
  for (const app of appearances) {
    const prev = grouped.get(app.cardId);
    if (!prev) {
      grouped.set(app.cardId, { app, sightings: app.sightings, firstSec: app.tFirstSec, bestScore: app.bestScore });
    } else {
      prev.sightings += app.sightings;
      if (app.tFirstSec < prev.firstSec) {
        prev.firstSec = app.tFirstSec;
        prev.app = app;
      }
      prev.bestScore = Math.max(prev.bestScore, app.bestScore);
    }
  }

  lastTimelineTotal = appearances.length;
  lastDecklistUnique = grouped.size;
  timelineCount.textContent = String(replayTab === "timeline" ? lastTimelineTotal : lastDecklistUnique);

  timelineList.replaceChildren();
  decklistList.replaceChildren();
  const hasItems = appearances.length > 0;
  timelineEmpty.hidden = hasItems;
  timelineList.hidden = !hasItems;
  decklistEmpty.hidden = hasItems;
  decklistList.hidden = !hasItems;
  btnCopyChapters.disabled = !hasItems;
  btnExportCsv.disabled = !hasItems;
  btnExportJson.disabled = !hasItems;

  for (const app of appearances) {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "studio-item-btn";
    btn.addEventListener("click", () => seekToAppearance(app));

    const main = document.createElement("div");
    main.className = "studio-item-main";
    const nameEl = document.createElement("span");
    nameEl.className = "studio-item-name";
    nameEl.textContent = app.name ?? app.cardId;
    const metaEl = document.createElement("span");
    metaEl.className = "studio-item-meta";
    metaEl.textContent = `${formatTimestamp(app.tFirstSec)} · ${app.cardId}`;
    main.append(nameEl, metaEl);

    const scoreEl = document.createElement("span");
    scoreEl.className = "studio-item-score";
    scoreEl.textContent = `${app.sightings}x`;
    btn.append(main, scoreEl);
    li.append(btn);
    timelineList.append(li);
  }

  for (const entry of [...grouped.values()].sort((a, b) => a.firstSec - b.firstSec)) {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "studio-item-btn";
    btn.addEventListener("click", () => seekToAppearance(entry.app));

    const main = document.createElement("div");
    main.className = "studio-item-main";
    const nameEl = document.createElement("span");
    nameEl.className = "studio-item-name";
    nameEl.textContent = entry.app.name ?? entry.app.cardId;
    const metaEl = document.createElement("span");
    metaEl.className = "studio-item-meta";
    metaEl.textContent = `First ${formatTimestamp(entry.firstSec)} · ${entry.app.cardId}`;
    main.append(nameEl, metaEl);

    const countEl = document.createElement("span");
    countEl.className = "studio-item-score";
    countEl.textContent = `${entry.sightings}x`;
    btn.append(main, countEl);
    li.append(btn);
    decklistList.append(li);
  }
}

// ---- Hover, cursor & native video controls guard -----------------------------

function processPointerMove(
  clientX: number,
  clientY: number,
  opts?: { forceRefresh?: boolean; skipDraw?: boolean },
): void {
  if (mediaMode === "none" || !lastStageFrameSize || lastStageBoxes.length === 0) {
    hoveredBoxIdx = null;
    hoverPill.hidden = true;
    resetStageCursor();
    return;
  }

  if (mediaMode === "video" && !analyzeVideo.hidden) {
    if (isInVideoControlsBand(clientY, analyzeVideo.getBoundingClientRect(), mediaMode, analyzeVideo.controls)) {
      const changed = hoveredBoxIdx !== null;
      hoveredBoxIdx = null;
      if (changed && !opts?.skipDraw) {
        drawStageBoxes(lastStageBoxes, lastStageFrameSize.width, lastStageFrameSize.height);
      }
      hoverPill.hidden = true;
      resetStageCursor();
      return;
    }
  }

  const rect = analyzeCanvas.getBoundingClientRect();
  if (!(rect.width > 0 && rect.height > 0)) {
    const changed = hoveredBoxIdx !== null;
    hoveredBoxIdx = null;
    if (changed && !opts?.skipDraw) {
      drawStageBoxes(lastStageBoxes, lastStageFrameSize.width, lastStageFrameSize.height);
    }
    hoverPill.hidden = true;
    resetStageCursor();
    return;
  }

  if (clientX < rect.left || clientX > rect.right || clientY < rect.top || clientY > rect.bottom) {
    const changed = hoveredBoxIdx !== null;
    hoveredBoxIdx = null;
    if (changed && !opts?.skipDraw) {
      drawStageBoxes(lastStageBoxes, lastStageFrameSize.width, lastStageFrameSize.height);
    }
    hoverPill.hidden = true;
    resetStageCursor();
    return;
  }

  const fx = ((clientX - rect.left) / rect.width) * lastStageFrameSize.width;
  const fy = ((clientY - rect.top) / rect.height) * lastStageFrameSize.height;
  const hitIdx = hitTestStageBoxes(lastStageBoxes, fx, fy);

  analyzeMediaWrap.style.cursor = cursorForStageHit(hitIdx, false);

  const hitChanged = hitIdx !== hoveredBoxIdx;
  hoveredBoxIdx = hitIdx;
  if (hitChanged && !opts?.skipDraw) {
    drawStageBoxes(lastStageBoxes, lastStageFrameSize.width, lastStageFrameSize.height);
  }

  if (hitIdx === null) {
    hoverPill.hidden = true;
    return;
  }

  const hit = lastStageBoxes[hitIdx]!;
  if (hitChanged || opts?.forceRefresh) {
    updateHoverPillForBox(hit, clientX, clientY, rect);
    if (hit.cardId) {
      showSelectedCardInfo({
        name: hit.name ?? hit.cardId,
        cardId: hit.cardId,
        metaLine: hit.metaLine,
        state: hit.state,
        tiltDeg: hit.tiltDeg,
        sampleThumb: hit.sampleThumb,
        landscape: hit.landscape,
      });
    }
  } else {
    hoverPill.hidden = false;
    positionHoverPill(clientX, clientY, rect);
  }
}

function stageHitAtPointerEvent(event: MouseEvent): number | null {
  if (!lastStageFrameSize || lastStageBoxes.length === 0) return null;
  if (mediaMode === "video" && !analyzeVideo.hidden) {
    if (isInVideoControlsBand(event.clientY, analyzeVideo.getBoundingClientRect(), mediaMode, analyzeVideo.controls)) {
      return null;
    }
  }
  const rect = analyzeCanvas.getBoundingClientRect();
  if (!(rect.width > 0 && rect.height > 0)) return null;
  if (
    event.clientX < rect.left ||
    event.clientX > rect.right ||
    event.clientY < rect.top ||
    event.clientY > rect.bottom
  ) {
    return null;
  }
  const fx = ((event.clientX - rect.left) / rect.width) * lastStageFrameSize.width;
  const fy = ((event.clientY - rect.top) / rect.height) * lastStageFrameSize.height;
  return hitTestStageBoxes(lastStageBoxes, fx, fy);
}

function syncHoverAtLastPointer(opts?: { skipDraw?: boolean }): void {
  if (lastPointerPos) {
    processPointerMove(lastPointerPos.clientX, lastPointerPos.clientY, {
      forceRefresh: true,
      skipDraw: opts?.skipDraw,
    });
    return;
  }
  hoveredBoxIdx = null;
  hoverPill.hidden = true;
  resetStageCursor();
}

analyzeMediaWrap.addEventListener("pointermove", (event) => {
  lastPointerPos = { clientX: event.clientX, clientY: event.clientY };
  pendingPointer = lastPointerPos;
  if (pointerRafId !== null) return;
  pointerRafId = window.requestAnimationFrame(() => {
    pointerRafId = null;
    const latest = pendingPointer;
    pendingPointer = null;
    if (latest) processPointerMove(latest.clientX, latest.clientY);
  });
});

analyzeMediaWrap.addEventListener("click", (event) => {
  const hitIdx = stageHitAtPointerEvent(event);
  if (hitIdx === null || !lastStageFrameSize) return;
  const hit = lastStageBoxes[hitIdx]!;
  if (mediaMode === "video") {
    event.preventDefault();
    event.stopPropagation();
  }
  selectedBoxIdx = hitIdx;
  seekHighlight = null;
  showSelectedCardInfo({
    name: hit.name ?? hit.cardId ?? "Unrecognized card",
    cardId: hit.cardId,
    metaLine: hit.metaLine,
    state: hit.state,
    tiltDeg: hit.tiltDeg,
    sampleThumb: hit.sampleThumb,
    landscape: hit.landscape,
  });
  drawStageBoxes(lastStageBoxes, lastStageFrameSize.width, lastStageFrameSize.height);
  renderDetectedStageList(lastStageBoxes);
});

analyzeMediaWrap.addEventListener("dblclick", (event) => {
  if (mediaMode !== "video") return;
  if (stageHitAtPointerEvent(event) !== null) {
    event.preventDefault();
    event.stopPropagation();
  }
});

analyzeMediaWrap.addEventListener("pointerleave", () => {
  cancelPendingPointer();
  lastPointerPos = null;
  resetStageCursor();
  if (hoveredBoxIdx !== null && lastStageFrameSize) {
    hoveredBoxIdx = null;
    drawStageBoxes(lastStageBoxes, lastStageFrameSize.width, lastStageFrameSize.height);
  }
  hoverPill.hidden = true;
  if (selectedBoxIdx !== null && lastStageBoxes[selectedBoxIdx]?.cardId) {
    const sel = lastStageBoxes[selectedBoxIdx]!;
    showSelectedCardInfo({
      name: sel.name ?? sel.cardId!,
      cardId: sel.cardId,
      metaLine: sel.metaLine,
      state: sel.state,
      tiltDeg: sel.tiltDeg,
      sampleThumb: sel.sampleThumb,
      landscape: sel.landscape,
    });
  } else if (!seekHighlight) {
    resetSelectedCard();
  }
});

toggleAllBoxes.addEventListener("change", () => {
  if (lastStageFrameSize) drawStageBoxes(lastStageBoxes, lastStageFrameSize.width, lastStageFrameSize.height);
});

// ---- Adaptive video loop & media lifecycle -----------------------------------

function stopLoop(): void {
  loopGeneration += 1;
  if (loopTimer !== null) {
    window.clearTimeout(loopTimer);
    loopTimer = null;
  }
}

function scheduleNextFrame(delayMs: number, expectedGen: number): void {
  if (loopTimer !== null) {
    window.clearTimeout(loopTimer);
    loopTimer = null;
  }
  if (expectedGen !== loopGeneration) return;
  if (mediaMode !== "video" && mediaMode !== "webcam") return;
  if (mediaMode === "webcam" && webcamPaused) return;
  if (mediaMode === "video" && (analyzeVideo.paused || analyzeVideo.ended)) return;
  loopTimer = window.setTimeout(() => {
    loopTimer = null;
    void runVideoLoopTick(expectedGen);
  }, delayMs);
}

function startVideoLoop(): void {
  stopLoop();
  if (mediaMode !== "video" && mediaMode !== "webcam") return;
  if (mediaMode === "webcam" && webcamPaused) return;
  if (mediaMode === "video" && (analyzeVideo.paused || analyzeVideo.ended)) return;
  scheduleNextFrame(0, loopGeneration);
}

async function runVideoLoopTick(expectedGen: number): Promise<void> {
  if (expectedGen !== loopGeneration) return;
  if (mediaMode !== "video" && mediaMode !== "webcam") return;
  if (mediaMode === "webcam" && webcamPaused) return;
  if (mediaMode === "video" && (analyzeVideo.paused || analyzeVideo.ended)) return;
  if (analyzeInFlight) {
    scheduleNextFrame(adaptiveLoopDelayMs(0), expectedGen);
    return;
  }
  const startedAt = performance.now();
  await analyzeVideoStep(expectedGen);
  if (expectedGen !== loopGeneration) return;
  const elapsedMs = performance.now() - startedAt;
  scheduleNextFrame(adaptiveLoopDelayMs(elapsedMs), expectedGen);
}

analyzeVideo.addEventListener("seeked", () => {
  if (mediaMode !== "video") return;
  if (seekHighlight) {
    const w = analyzeVideo.videoWidth || lastStageFrameSize?.width || 1280;
    const h = analyzeVideo.videoHeight || lastStageFrameSize?.height || 720;
    drawStageBoxes(lastStageBoxes, w, h);
    return;
  }
  if (analyzeVideo.paused && !analyzeVideo.ended && !analyzeInFlight) {
    void analyzeVideoStep(loopGeneration, { allowPaused: true });
  }
});

analyzeVideo.addEventListener("play", () => {
  if (mediaMode !== "video" && mediaMode !== "webcam") return;
  if (seekHighlight) {
    seekHighlight = null;
    if (lastStageFrameSize) drawStageBoxes(lastStageBoxes, lastStageFrameSize.width, lastStageFrameSize.height);
  }
  startVideoLoop();
});

analyzeVideo.addEventListener("pause", () => {
  if (mediaMode === "video" || mediaMode === "webcam") stopLoop();
});

analyzeVideo.addEventListener("ended", () => {
  if (mediaMode === "video" || mediaMode === "webcam") stopLoop();
});

function stopMedia(): void {
  engineLoadToken += 1;
  webcamStartToken += 1;
  stopLoop();
  cancelPendingPointer();
  lastPointerPos = null;
  resetStageCursor();
  if (studioWorker) {
    studioWorker.postMessage({ type: "resetScanner", sessionToken: engineLoadToken } satisfies MainToWorkerMessage);
  }
  if (webcamStream) {
    for (const track of webcamStream.getTracks()) track.stop();
    webcamStream = null;
  }
  analyzeVideo.onerror = null;
  analyzeVideo.pause();
  analyzeVideo.srcObject = null;
  analyzeVideo.removeAttribute("src");
  analyzeVideo.load();
  analyzeVideo.hidden = true;
  analyzeImg.onload = null;
  analyzeImg.onerror = null;
  analyzeImg.removeAttribute("src");
  analyzeImg.hidden = true;
  if (mediaObjectUrl) {
    URL.revokeObjectURL(mediaObjectUrl);
    mediaObjectUrl = null;
  }
  mediaMode = "none";
  activeSampleKey = null;
  webcamPaused = false;
  hoveredBoxIdx = null;
  selectedBoxIdx = null;
  selectedCardId = null;
  seekHighlight = null;
  lastRawStageBoxes = [];
  lastStageBoxes = [];
  lastHandPolys = [];
  lastStageFrameSize = null;
  clearCanvas();
  renderDetectedStageList([]);
  resetSelectedCard();
  resetTimelineUi();
  analyzeDrop.hidden = false;
  analyzeMediaWrap.hidden = true;
  analyzeStageBar.hidden = true;
  analyzeStage.dataset.empty = "true";
  btnWebcamPause.hidden = true;
  btnWebcamMirror.hidden = true;
  btnWebcamStop.hidden = true;
  syncSampleButtons();
}

function openSampleGame(key: RemoteGameKey): void {
  const sample = activeSampleGames.get(key);
  if (!sample) return;
  showError(analyzeError, null);
  stopMedia();
  mediaMode = "sample";
  activeSampleKey = key;
  gameSelect.value = key;
  mediaLabel.textContent = `Sample: ${sample.label} match frame`;
  analyzeDrop.hidden = true;
  analyzeMediaWrap.hidden = false;
  analyzeStageBar.hidden = false;
  analyzeStage.dataset.empty = "false";
  syncSampleButtons();

  const renderSample = () => {
    if (mediaMode !== "sample" || activeSampleKey !== key) return;
    const w = analyzeImg.naturalWidth || sample.width || 1600;
    const h = analyzeImg.naturalHeight || sample.height || 900;
    lastStageFrameSize = { width: w, height: h };
    const converted = stageBoxesFromSample(sample, w, h);
    lastRawStageBoxes = [];
    lastStageBoxes = converted.boxes;
    lastHandPolys = converted.hands;
    const firstRecognizedIdx = lastStageBoxes.findIndex((b) => b.cardId !== null);
    const defaultTargetIdx =
      sample.defaultCard >= 0 && lastStageBoxes.length > 0
        ? lastStageBoxes.findIndex((b) => b.cardId === sample.cards[sample.defaultCard]?.cardId)
        : firstRecognizedIdx;
    selectedBoxIdx = defaultTargetIdx >= 0 ? defaultTargetIdx : firstRecognizedIdx >= 0 ? firstRecognizedIdx : null;
    drawStageBoxes(lastStageBoxes, w, h);
    renderDetectedStageList(lastStageBoxes);
    if (selectedBoxIdx !== null) {
      const sel = lastStageBoxes[selectedBoxIdx]!;
      showSelectedCardInfo({
        name: sel.name ?? sel.cardId!,
        cardId: sel.cardId,
        metaLine: sel.metaLine,
        state: sel.state,
        tiltDeg: sel.tiltDeg,
        sampleThumb: sel.sampleThumb,
        landscape: sel.landscape,
      });
    }
    setStatus("ready", `${sample.cards.length} sample cards · hover or click to inspect.`);
  };

  analyzeImg.onload = renderSample;
  analyzeImg.onerror = () => {
    if (mediaMode !== "sample" || activeSampleKey !== key) return;
    showError(analyzeError, "Could not load the sample frame.");
    setStatus("error", "Sample unavailable.");
  };
  analyzeImg.src = sample.still;
  analyzeImg.hidden = false;
  if (analyzeImg.complete && analyzeImg.naturalWidth > 0) renderSample();
}

function playSampleClip(key: RemoteGameKey): void {
  const sample = activeSampleGames.get(key);
  const clipUrl = sample?.sampleClip ? safeMediaUrl(sample.sampleClip) : null;
  if (!sample || !clipUrl) return;
  showError(analyzeError, null);
  stopMedia();
  const token = engineLoadToken;
  let clipFailed = false;
  mediaMode = "video";
  activeSampleKey = key;
  gameSelect.value = key;
  mediaLabel.textContent = `Sample clip: ${sample.label}`;
  analyzeDrop.hidden = true;
  analyzeMediaWrap.hidden = false;
  analyzeStageBar.hidden = false;
  analyzeStage.dataset.empty = "false";
  syncSampleButtons();

  const isClipActive = () =>
    !clipFailed &&
    token === engineLoadToken &&
    mediaMode === "video" &&
    activeSampleKey === key &&
    gameSelect.value === key;

  analyzeVideo.onerror = () => {
    if (token !== engineLoadToken || mediaMode !== "video" || activeSampleKey !== key) return;
    clipFailed = true;
    engineLoadToken += 1;
    stopLoop();
    setStatus("error", "Sample clip unavailable.");
    showError(analyzeError, "Could not load or decode the sample video clip.");
  };

  analyzeVideo.addEventListener(
    "loadedmetadata",
    () => {
      if (!isClipActive()) return;
      void ensureActiveEngine()
        .then((meta) => {
          if (!meta || !isClipActive()) return;
          void analyzeVideo.play().catch(() => {
            if (!isClipActive()) return;
            setStatus("ready", `${sample.label} clip ready. Press play to analyze.`);
          });
        })
        .catch((err) => {
          if (!isClipActive()) return;
          setStatus("error", "Could not load models for sample clip.");
          showError(analyzeError, err instanceof Error ? err.message : String(err));
        });
    },
    { once: true },
  );

  analyzeVideo.preload = "auto";
  analyzeVideo.src = clipUrl;
  analyzeVideo.controls = true;
  analyzeVideo.muted = true;
  analyzeVideo.playsInline = true;
  analyzeVideo.loop = false;
  analyzeVideo.dataset.mirror = "false";
  analyzeVideo.hidden = false;
}

btnRunLiveSample.addEventListener("click", () => {
  if (mediaMode !== "sample" || !analyzeImg.naturalWidth) return;
  mediaMode = "image";
  mediaLabel.textContent = `Live check: ${REMOTE_GAMES[activeSampleKey ?? "riftbound"].label} sample`;
  syncSampleButtons();
  void analyzeCurrentImage();
});

btnPlaySampleClip.addEventListener("click", () => {
  const key = gameSelect.value in REMOTE_GAMES ? (gameSelect.value as RemoteGameKey) : "riftbound";
  playSampleClip(key);
});

btnPlaySampleClipEmpty.addEventListener("click", () => {
  const key = gameSelect.value in REMOTE_GAMES ? (gameSelect.value as RemoteGameKey) : "riftbound";
  playSampleClip(key);
});

btnLoadSample.addEventListener("click", () => {
  const key = gameSelect.value in REMOTE_GAMES ? (gameSelect.value as RemoteGameKey) : "riftbound";
  if (activeSampleGames.has(key)) openSampleGame(key);
});

btnLoadSampleEmpty.addEventListener("click", () => {
  const key = gameSelect.value in REMOTE_GAMES ? (gameSelect.value as RemoteGameKey) : "riftbound";
  if (activeSampleGames.has(key)) openSampleGame(key);
});

// ---- Optional decklist boost (Lever 4 soft prior) ---------------------------

function resetDecklistBoost(): void {
  boostRawLines = [];
  decklistBoostInput.value = "";
  decklistBoostBadge.hidden = true;
  decklistBoostStatus.hidden = true;
  decklistBoostStatus.textContent = "";
  if (studioWorker) {
    const token = engineLoadToken;
    void sendWorkerRequest<WorkerToMainMessage>({
      type: "setBoost",
      requestId: nextRequestId++,
      sessionToken: token,
      boostLines: [],
    }).catch(() => undefined);
  }
}

btnBoostApply.addEventListener("click", () => {
  boostRawLines = parseDecklistBoostLines(decklistBoostInput.value);
  previewLocalBoost();
  if (studioWorker && activeEngineMeta && activeEngineMeta.key === gameSelect.value) {
    const token = engineLoadToken;
    void sendWorkerRequest<WorkerToMainMessage>({
      type: "setBoost",
      requestId: nextRequestId++,
      sessionToken: token,
      boostLines: boostRawLines,
    })
      .then((reply) => {
        if (token === engineLoadToken && reply.type === "boostResult") {
          renderBoostSummary(reply.boost);
        }
      })
      .catch(() => undefined);
  }
  if (mediaMode === "image") void analyzeCurrentImage();
});

btnBoostClear.addEventListener("click", () => {
  resetDecklistBoost();
  if (mediaMode === "image") void analyzeCurrentImage();
});

// ---- Worker inference calls --------------------------------------------------

async function analyzeCurrentImage(): Promise<void> {
  if (mediaMode !== "image" || !analyzeImg.naturalWidth) return;
  const token = engineLoadToken;
  const choice = gameSelect.value;
  const target = currentEngineTarget();
  hoveredBoxIdx = null;
  selectedBoxIdx = null;
  selectedCardId = null;
  seekHighlight = null;
  resetStageCursor();
  try {
    const capturedTarget = analysisSize(analyzeImg.naturalWidth, analyzeImg.naturalHeight, STILL_ANALYSIS_WIDTH);
    const frame = captureSourceFrame(analyzeImg, capturedTarget);
    if (!frame) return;
    setStatus("busy", `Analyzing frame in background worker...`);
    const reply = await sendWorkerRequest<WorkerToMainMessage>(
      {
        type: "analyzeImage",
        requestId: nextRequestId++,
        sessionToken: token,
        target,
        width: frame.width,
        height: frame.height,
        rgba: frame.rgba,
        boostLines: boostRawLines,
      },
      [frame.rgba],
      (message) => {
        if (token === engineLoadToken && gameSelect.value === choice && mediaMode === "image") {
          setStatus("busy", message);
        }
      },
    );
    if (token !== engineLoadToken || gameSelect.value !== choice || mediaMode !== "image") return;
    if (reply.type === "stale" || reply.type !== "imageResult") return;

    if (reply.metadata) applyEngineMetadata(reply.metadata);
    else updateEngineSummary(reply.summary);
    renderBoostSummary(reply.boost);

    lastHandPolys = [];
    lastRawStageBoxes = reply.stageBoxes;
    lastStageBoxes = materializeStageBoxes(reply.stageBoxes, reply.frameWidth);
    lastStageFrameSize = { width: reply.frameWidth, height: reply.frameHeight };
    const firstAcceptedIdx = lastStageBoxes.findIndex((b) => b.cardId !== null);
    if (firstAcceptedIdx >= 0) {
      selectedBoxIdx = firstAcceptedIdx;
      const firstAccepted = lastStageBoxes[firstAcceptedIdx]!;
      showSelectedCardInfo({
        name: firstAccepted.name ?? firstAccepted.cardId!,
        cardId: firstAccepted.cardId,
        metaLine: firstAccepted.metaLine,
        state: firstAccepted.state,
        tiltDeg: firstAccepted.tiltDeg,
      });
    } else {
      resetSelectedCard();
    }
    drawStageBoxes(lastStageBoxes, reply.frameWidth, reply.frameHeight);
    renderDetectedStageList(lastStageBoxes);
    setStatus(
      "ready",
      `${reply.hits} card${reply.hits === 1 ? "" : "s"} recognized in ${Math.round(reply.analyzeMs)} ms (${reply.summary.ep}).`,
    );
  } catch (err) {
    if (token !== engineLoadToken || gameSelect.value !== choice || mediaMode !== "image") return;
    setStatus("error", "Analysis failed.");
    showError(analyzeError, err instanceof Error ? err.message : String(err));
  }
}

async function analyzeVideoStep(
  expectedGen: number,
  opts?: { allowPaused?: boolean },
): Promise<void> {
  if (analyzeInFlight || (mediaMode !== "video" && mediaMode !== "webcam")) return;
  if (mediaMode === "webcam" && webcamPaused) return;
  if (mediaMode === "video" && !opts?.allowPaused && (analyzeVideo.paused || analyzeVideo.ended)) return;
  if (!(analyzeVideo.videoWidth > 0 && analyzeVideo.videoHeight > 0)) return;

  const token = engineLoadToken;
  const choice = gameSelect.value;
  const modeAtStart = mediaMode;
  const target = currentEngineTarget();
  analyzeInFlight = true;
  try {
    const size = analysisSize(analyzeVideo.videoWidth, analyzeVideo.videoHeight, LIVE_ANALYSIS_WIDTH);
    const frame = captureSourceFrame(analyzeVideo, size);
    if (!frame) return;
    const tSec =
      mediaMode === "webcam"
        ? (performance.now() - lastWebcamStartMs) / 1000
        : analyzeVideo.currentTime;
    const reply = await sendWorkerRequest<WorkerToMainMessage>(
      {
        type: "pushFrame",
        requestId: nextRequestId++,
        sessionToken: token,
        target,
        width: frame.width,
        height: frame.height,
        rgba: frame.rgba,
        tSec,
        boostLines: boostRawLines,
      },
      [frame.rgba],
      (message) => {
        if (token === engineLoadToken && gameSelect.value === choice && mediaMode === modeAtStart) {
          setStatus("busy", message);
        }
      },
    );
    if (
      token !== engineLoadToken ||
      expectedGen !== loopGeneration ||
      gameSelect.value !== choice ||
      mediaMode !== modeAtStart
    ) {
      return;
    }
    if (reply.type === "stale" || reply.type !== "frameResult") return;

    if (reply.metadata) applyEngineMetadata(reply.metadata);
    else updateEngineSummary(reply.summary);
    renderBoostSummary(reply.boost);

    if (reply.analysisUpdated && reply.stageBoxes) {
      seekHighlight = null;
      lastHandPolys = [];
      lastRawStageBoxes = reply.stageBoxes;
      lastStageBoxes = materializeStageBoxes(reply.stageBoxes, reply.frameWidth);
      lastStageFrameSize = { width: reply.frameWidth, height: reply.frameHeight };
      selectedBoxIdx = reconcileSelectedBoxIndex(lastStageBoxes, selectedCardId);
      syncHoverAtLastPointer({ skipDraw: true });
      drawStageBoxes(lastStageBoxes, reply.frameWidth, reply.frameHeight);
      for (const item of lastStageBoxes) {
        if (item.cardId && item.state !== "hand") {
          lastStateByCardId.set(item.cardId, { state: item.state, tiltDeg: item.tiltDeg });
        }
      }
      renderDetectedStageList(lastStageBoxes);
      if (activeSampleKey !== null && selectedBoxIdx === null && hoveredBoxIdx === null && selectedCardId === null) {
        const firstRecognized = lastStageBoxes.find((b) => b.cardId !== null);
        if (firstRecognized) {
          showSelectedCardInfo({
            name: firstRecognized.name ?? firstRecognized.cardId!,
            cardId: firstRecognized.cardId,
            metaLine: firstRecognized.metaLine,
            state: firstRecognized.state,
            tiltDeg: firstRecognized.tiltDeg,
          });
        }
      }
    }
    renderTimeline(reply.appearances);
    if (reply.analyzeMs !== null) {
      const countText =
        reply.summary.key === "built" || reply.summary.key === "local-pack"
          ? `${reply.summary.cardCount} cards`
          : `${reply.summary.cardCount.toLocaleString()} cards`;
      setStatus("ready", `${reply.summary.label} ready (${countText}, ${reply.summary.ep}, ${Math.round(reply.analyzeMs)} ms/frame).`);
    }
  } catch (err) {
    if (token !== engineLoadToken || gameSelect.value !== choice || mediaMode !== modeAtStart) return;
    setStatus("error", "Frame analysis interrupted.");
    showError(analyzeError, err instanceof Error ? err.message : String(err));
  } finally {
    analyzeInFlight = false;
  }
}

const ALLOWED_VIDEO_MIMES: ReadonlyMap<string, string> = new Map([
  ["video/mp4", "video/mp4"],
  ["video/webm", "video/webm"],
  ["video/quicktime", "video/quicktime"],
]);

const ALLOWED_IMAGE_MIMES: ReadonlyMap<string, string> = new Map([
  ["image/png", "image/png"],
  ["image/jpeg", "image/jpeg"],
  ["image/webp", "image/webp"],
  ["image/gif", "image/gif"],
  ["image/avif", "image/avif"],
  ["image/bmp", "image/bmp"],
]);

function safeMediaMime(file: File): { kind: "video" | "image"; mime: string } | null {
  const rawType = file.type.toLowerCase().trim();
  const videoMime = ALLOWED_VIDEO_MIMES.get(rawType);
  if (videoMime) return { kind: "video", mime: videoMime };
  const imageMime = ALLOWED_IMAGE_MIMES.get(rawType);
  if (imageMime) return { kind: "image", mime: imageMime };
  const lower = file.name.toLowerCase();
  if (lower.endsWith(".mp4")) return { kind: "video", mime: "video/mp4" };
  if (lower.endsWith(".webm")) return { kind: "video", mime: "video/webm" };
  if (lower.endsWith(".mov")) return { kind: "video", mime: "video/quicktime" };
  if (lower.endsWith(".png")) return { kind: "image", mime: "image/png" };
  if (lower.endsWith(".jpg") || lower.endsWith(".jpeg")) return { kind: "image", mime: "image/jpeg" };
  if (lower.endsWith(".webp")) return { kind: "image", mime: "image/webp" };
  if (lower.endsWith(".gif")) return { kind: "image", mime: "image/gif" };
  if (lower.endsWith(".avif")) return { kind: "image", mime: "image/avif" };
  if (lower.endsWith(".bmp")) return { kind: "image", mime: "image/bmp" };
  return null;
}

function openMediaFile(file: File): void {
  showError(analyzeError, null);
  stopMedia();
  const resolved = safeMediaMime(file);
  if (!resolved) {
    showError(analyzeError, "Unsupported file format. Choose a PNG, JPEG, WebP, MP4, or WebM file.");
    setStatus("error", "Unsupported file.");
    return;
  }
  const safeBlob = file.slice(0, file.size, resolved.mime);
  const rawUrl = URL.createObjectURL(safeBlob);
  const blobPrefix = `blob:${window.location.origin}/`;
  const blobId = rawUrl.startsWith(blobPrefix) ? rawUrl.slice(blobPrefix.length) : "";
  if (!/^[a-zA-Z0-9-]+$/.test(blobId)) {
    URL.revokeObjectURL(rawUrl);
    return;
  }
  mediaObjectUrl = `${blobPrefix}${encodeURIComponent(blobId)}`;
  mediaLabel.textContent = file.name || "Pasted image";
  analyzeDrop.hidden = true;
  analyzeMediaWrap.hidden = false;
  analyzeStageBar.hidden = false;
  analyzeStage.dataset.empty = "false";

  if (resolved.kind === "video") {
    const token = engineLoadToken;
    mediaMode = "video";
    syncSampleButtons();
    analyzeVideo.src = mediaObjectUrl;
    analyzeVideo.controls = true;
    analyzeVideo.muted = true;
    analyzeVideo.playsInline = true;
    analyzeVideo.loop = false;
    analyzeVideo.hidden = false;
    analyzeVideo.dataset.mirror = "false";
    analyzeVideo.addEventListener(
      "loadedmetadata",
      () => {
        if (token !== engineLoadToken || mediaMode !== "video") return;
        void ensureActiveEngine().catch((err) => {
          if (token !== engineLoadToken || mediaMode !== "video") return;
          setStatus("error", "Could not load models.");
          showError(analyzeError, err instanceof Error ? err.message : String(err));
        });
      },
      { once: true },
    );
  } else {
    mediaMode = "image";
    syncSampleButtons();
    analyzeImg.onload = () => void analyzeCurrentImage();
    analyzeImg.onerror = () => {
      showError(analyzeError, "Could not decode that image file.");
      setStatus("error", "Image unreadable.");
    };
    analyzeImg.src = mediaObjectUrl;
    analyzeImg.hidden = false;
  }
}

async function startWebcam(): Promise<void> {
  showError(analyzeError, null);
  if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
    showError(analyzeError, "Webcam access is unavailable in this browser or context. Drop a photo or clip instead.");
    setStatus("error", "Webcam unavailable.");
    return;
  }
  stopMedia();
  const startToken = ++webcamStartToken;
  setStatus("busy", "Requesting camera access...");
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    if (startToken !== webcamStartToken || panelAnalyze.hidden) {
      for (const track of stream.getTracks()) track.stop();
      return;
    }
    webcamStream = stream;
    mediaMode = "webcam";
    webcamPaused = false;
    webcamMirrored = false;
    lastWebcamStartMs = performance.now();
    analyzeVideo.srcObject = stream;
    analyzeVideo.controls = false;
    analyzeVideo.muted = true;
    analyzeVideo.dataset.mirror = "false";
    analyzeVideo.hidden = false;
    await analyzeVideo.play();
    if (startToken !== webcamStartToken || panelAnalyze.hidden) {
      stopMedia();
      return;
    }
    mediaLabel.textContent = "Live webcam";
    analyzeDrop.hidden = true;
    analyzeMediaWrap.hidden = false;
    analyzeStageBar.hidden = false;
    analyzeStage.dataset.empty = "false";
    btnWebcamPause.hidden = false;
    btnWebcamPause.textContent = "Pause";
    btnWebcamMirror.hidden = false;
    btnWebcamMirror.setAttribute("aria-pressed", "false");
    btnWebcamStop.hidden = false;
    syncSampleButtons();
    const meta = await ensureActiveEngine();
    if (!meta || startToken !== webcamStartToken || panelAnalyze.hidden) return;
    setStatus("ready", `Webcam active (${meta.ep}, local only).`);
    startVideoLoop();
  } catch (err) {
    if (startToken !== webcamStartToken) return;
    stopMedia();
    const isDenied = err instanceof DOMException && (err.name === "NotAllowedError" || err.name === "PermissionDeniedError");
    showError(
      analyzeError,
      isDenied
        ? "Camera permission was denied. Allow camera access in your browser settings or drop an image or video clip instead."
        : "Could not start the webcam. Check that a camera is connected and not in use by another app.",
    );
    setStatus("error", isDenied ? "Camera permission denied." : "Webcam unavailable.");
  }
}

btnWebcamStart.addEventListener("click", () => void startWebcam());
btnWebcamStartEmpty.addEventListener("click", () => void startWebcam());

btnWebcamPause.addEventListener("click", () => {
  webcamPaused = !webcamPaused;
  btnWebcamPause.textContent = webcamPaused ? "Resume" : "Pause";
  if (webcamPaused) {
    stopLoop();
    analyzeVideo.pause();
    setStatus("idle", "Webcam paused.");
  } else {
    void analyzeVideo.play().catch(() => {});
    setStatus("ready", "Webcam active (local only).");
    startVideoLoop();
  }
});

btnWebcamMirror.addEventListener("click", () => {
  webcamMirrored = !webcamMirrored;
  analyzeVideo.dataset.mirror = String(webcamMirrored);
  btnWebcamMirror.setAttribute("aria-pressed", String(webcamMirrored));
  if (lastRawStageBoxes.length > 0 && lastStageFrameSize) {
    lastStageBoxes = materializeStageBoxes(lastRawStageBoxes, lastStageFrameSize.width);
    drawStageBoxes(lastStageBoxes, lastStageFrameSize.width, lastStageFrameSize.height);
  }
});

btnWebcamStop.addEventListener("click", () => {
  webcamStartToken += 1;
  stopMedia();
  setStatus("idle", "Webcam stopped.");
});

btnAnalyzeClear.addEventListener("click", () => {
  webcamStartToken += 1;
  stopMedia();
  setStatus("idle", "Choose a photo, clip, or webcam to start.");
});

mediaInput.addEventListener("change", () => {
  const file = mediaInput.files?.[0];
  mediaInput.value = "";
  if (file) openMediaFile(file);
});

// Drag & drop + Cmd+V paste for Analyze.
analyzeStage.addEventListener("dragover", (e) => {
  e.preventDefault();
  analyzeStage.dataset.drag = "true";
});
analyzeStage.addEventListener("dragleave", () => {
  delete analyzeStage.dataset.drag;
});
analyzeStage.addEventListener("drop", (e) => {
  e.preventDefault();
  delete analyzeStage.dataset.drag;
  const file = e.dataTransfer?.files?.[0];
  if (file) openMediaFile(file);
});

document.addEventListener("paste", (e) => {
  if (panelAnalyze.hidden) return;
  const items = Array.from(e.clipboardData?.items ?? []);
  const imageItem = items.find((it) => ALLOWED_IMAGE_MIMES.has(it.type.toLowerCase().trim()));
  if (!imageItem) return;
  const file = imageItem.getAsFile();
  const safeMime = ALLOWED_IMAGE_MIMES.get(imageItem.type.toLowerCase().trim());
  if (file && safeMime) {
    e.preventDefault();
    void file.arrayBuffer().then((buf) => {
      openMediaFile(new File([new Uint8Array(buf)], "pasted-image", { type: safeMime }));
    });
  }
});

// Timeline exports.
function showExportNote(text: string): void {
  exportNote.textContent = text;
  exportNote.hidden = false;
  window.setTimeout(() => {
    exportNote.hidden = true;
  }, 2600);
}

btnCopyChapters.addEventListener("click", async () => {
  const apps = lastAppearances;
  if (apps.length === 0) return;
  const seenNames = new Set<string>();
  const lines: string[] = [];
  for (const app of apps) {
    const label = app.name ?? app.cardId;
    if (seenNames.has(label)) continue;
    seenNames.add(label);
    const stamp = lines.length === 0 ? "00:00" : formatTimestamp(app.tFirstSec);
    lines.push(`${stamp} ${label}`);
  }
  try {
    await navigator.clipboard.writeText(lines.join("\n"));
    showExportNote(`Copied ${lines.length} YouTube chapter line${lines.length === 1 ? "" : "s"}.`);
  } catch {
    showExportNote("Could not access clipboard.");
  }
});

btnExportCsv.addEventListener("click", () => {
  const apps = lastAppearances;
  if (apps.length === 0) return;
  const grouped = new Map<string, { name: string; sightings: number; firstSec: number; bestScore: number }>();
  for (const app of apps) {
    const prev = grouped.get(app.cardId);
    if (!prev) {
      grouped.set(app.cardId, {
        name: app.name ?? app.cardId,
        sightings: app.sightings,
        firstSec: app.tFirstSec,
        bestScore: app.bestScore,
      });
    } else {
      prev.sightings += app.sightings;
      prev.firstSec = Math.min(prev.firstSec, app.tFirstSec);
      prev.bestScore = Math.max(prev.bestScore, app.bestScore);
    }
  }
  const rows = [
    ["card_id", "card_name", "appearances", "first_seen", "best_score"].join(","),
    ...[...grouped.entries()].map(([id, info]) =>
      [csvCell(id), csvCell(info.name), String(info.sightings), formatTimestamp(info.firstSec), info.bestScore.toFixed(4)].join(","),
    ),
  ];
  downloadBlob(new Blob([`${rows.join("\n")}\n`], { type: "text/csv;charset=utf-8" }), "tabletopcv-decklist.csv");
  showExportNote("Exported decklist CSV.");
});

btnExportJson.addEventListener("click", () => {
  const apps = lastAppearances;
  if (apps.length === 0) return;
  const payload = {
    game: activeEngineMeta?.label ?? gameSelect.value,
    generatedAt: new Date().toISOString(),
    appearances: apps.map((a) => ({
      cardId: a.cardId,
      name: a.name,
      tFirstSec: Number(a.tFirstSec.toFixed(2)),
      tLastSec: Number(a.tLastSec.toFixed(2)),
      sightings: a.sightings,
      bestScore: Number(a.bestScore.toFixed(4)),
    })),
  };
  downloadBlob(new Blob([`${JSON.stringify(payload, null, 2)}\n`], { type: "application/json" }), "tabletopcv-timeline.json");
  showExportNote("Exported appearance JSON.");
});

// ---- Build a Game Pack mode --------------------------------------------------

function renderQueuedCards(): void {
  queuedCount.textContent = String(queuedCards.length);
  btnBuildPack.disabled = queuedCards.length === 0 || buildingPack;
  queuedList.replaceChildren();
  if (queuedCards.length === 0) {
    queuedEmpty.hidden = false;
    queuedList.hidden = true;
    return;
  }
  queuedEmpty.hidden = true;
  queuedList.hidden = false;
  const preview = queuedCards.slice(0, 120);
  for (let i = 0; i < preview.length; i += 1) {
    const item = preview[i]!;
    const li = document.createElement("li");
    const idEl = document.createElement("span");
    idEl.className = "studio-queue-id";
    idEl.title = item.id;
    idEl.textContent = item.id;
    const nameInput = document.createElement("input");
    nameInput.className = "studio-queue-name";
    nameInput.type = "text";
    nameInput.value = item.name;
    nameInput.setAttribute("aria-label", `Card name for ${item.id}`);
    nameInput.addEventListener("input", () => {
      item.name = nameInput.value;
    });
    li.append(idEl, nameInput);
    queuedList.append(li);
  }
  if (queuedCards.length > preview.length) {
    const more = document.createElement("li");
    const msg = document.createElement("span");
    msg.className = "studio-item-meta";
    msg.textContent = `+ ${queuedCards.length - preview.length} more cards queued`;
    more.append(msg);
    queuedList.append(more);
  }
}

function addImageFiles(files: readonly File[]): void {
  showError(buildError, null);
  const imgs = files
    .filter((f) => f.type.startsWith("image/") || /\.(png|jpe?g|webp|avif)$/i.test(f.name))
    .sort((a, b) => a.name.localeCompare(b.name));
  if (imgs.length === 0) {
    showError(buildError, "No supported image files found (use PNG, JPEG, or WebP).");
    return;
  }
  const usedIds = new Set<string>();
  queuedCards = imgs.map((file, idx) => {
    const derived = deriveCardFromFilename(file.name, idx);
    let id = derived.id;
    let suffix = 2;
    while (usedIds.has(id)) {
      id = `${derived.id}-${suffix}`;
      suffix += 1;
    }
    usedIds.add(id);
    return { file, filename: file.name.toLowerCase(), id, name: derived.name };
  });

  if (!packDisplayName.value.trim()) {
    const folderGuess = (imgs[0]?.webkitRelativePath ?? "").split("/")[0]?.trim() ?? "";
    if (folderGuess) {
      packDisplayName.value = folderGuess;
      packShortName.value = folderGuess.slice(0, 24);
    }
  }
  buildReceipt.hidden = true;
  renderQueuedCards();
}

cardFolderInput.addEventListener("change", () => {
  addImageFiles(Array.from(cardFolderInput.files ?? []));
  cardFolderInput.value = "";
});
cardFilesInput.addEventListener("change", () => {
  addImageFiles(Array.from(cardFilesInput.files ?? []));
  cardFilesInput.value = "";
});
buildDrop.addEventListener("dragover", (e) => {
  e.preventDefault();
  buildDrop.dataset.drag = "true";
});
buildDrop.addEventListener("dragleave", () => {
  delete buildDrop.dataset.drag;
});
buildDrop.addEventListener("drop", (e) => {
  e.preventDefault();
  delete buildDrop.dataset.drag;
  addImageFiles(Array.from(e.dataTransfer?.files ?? []));
});

function parseCsvRows(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = "";
  let inQuotes = false;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i]!;
    if (inQuotes) {
      if (ch === '"' && text[i + 1] === '"') {
        field += '"';
        i += 1;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field.trim());
      field = "";
    } else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i += 1;
      row.push(field.trim());
      field = "";
      if (row.some((cell) => cell.length > 0)) rows.push(row);
      row = [];
    } else {
      field += ch;
    }
  }
  if (field.length > 0 || row.length > 0) {
    row.push(field.trim());
    if (row.some((cell) => cell.length > 0)) rows.push(row);
  }
  return rows;
}

csvMapInput.addEventListener("change", async () => {
  const file = csvMapInput.files?.[0];
  csvMapInput.value = "";
  if (!file) return;
  try {
    const rows = parseCsvRows(await file.text());
    if (rows.length < 2) throw new Error("CSV needs a header row and at least one card row.");
    const headers = rows[0]!.map((h) => h.toLowerCase());
    const idCol = headers.indexOf("id");
    const nameCol = headers.indexOf("name");
    const imgCol = headers.findIndex((h) => h === "image" || h === "filename" || h === "file");
    if (idCol < 0 || nameCol < 0) throw new Error('CSV header must include "id" and "name" columns.');

    const CANONICAL_EXT_HEADERS: Record<string, string> = {
      scryfall_id: "scryfallId",
      scryfallid: "scryfallId",
      oracle_id: "oracleId",
      oracleid: "oracleId",
      tcgplayer_id: "tcgplayerId",
      tcgplayerid: "tcgplayerId",
      ygoprodeck_id: "ygoprodeckId",
      ygoprodeckid: "ygoprodeckId",
      decklog_id: "decklogId",
      decklogid: "decklogId",
    };

    const byKey = new Map<string, { id: string; name: string; externalIds: Record<string, string> }>();
    for (let r = 1; r < rows.length; r += 1) {
      const cells = rows[r]!;
      const id = cells[idCol] ?? "";
      const name = cells[nameCol] ?? "";
      if (!id || !name) continue;
      const ext: Record<string, string> = {};
      for (let c = 0; c < headers.length; c += 1) {
        if (c === idCol || c === nameCol || c === imgCol) continue;
        const val = (cells[c] ?? "").trim();
        if (!val) continue;
        const rawHeader = headers[c] ?? "";
        const key = CANONICAL_EXT_HEADERS[rawHeader] ?? rawHeader.replace(/[^a-zA-Z0-9_.-]+/g, "");
        if (!key) continue;
        const candidate = { ...ext, [key]: val };
        if (externalIdsError(candidate, `CSV row ${r + 1}`) === null) {
          ext[key] = val;
        }
      }
      const entry = { id, name, externalIds: ext };
      byKey.set(id.toLowerCase(), entry);
      if (imgCol >= 0 && cells[imgCol]) {
        byKey.set((cells[imgCol]!.split(/[\\/]/).pop() ?? cells[imgCol]!).toLowerCase(), entry);
      }
    }

    let matched = 0;
    const usedIds = new Set<string>();
    for (const q of queuedCards) {
      const stem = q.filename.replace(/\.[^.]+$/, "");
      const found = byKey.get(q.filename) ?? byKey.get(q.id.toLowerCase()) ?? byKey.get(stem);
      if (found && !usedIds.has(found.id)) {
        q.id = found.id;
        q.name = found.name;
        if (Object.keys(found.externalIds).length > 0) q.externalIds = found.externalIds;
        matched += 1;
      }
      usedIds.add(q.id);
    }
    renderQueuedCards();
    mappingStatus.textContent = `CSV loaded: matched ${matched} of ${queuedCards.length} queued image${queuedCards.length === 1 ? "" : "s"}.`;
    mappingStatus.hidden = false;
  } catch (err) {
    showError(buildError, err instanceof Error ? err.message : String(err));
  }
});

interface ScryfallCard {
  id?: string;
  oracle_id?: string;
  name?: string;
  set?: string;
  collector_number?: string;
}

function applyScryfallCards(cards: readonly ScryfallCard[]): number {
  const byCollector = new Map<string, ScryfallCard>();
  const byName = new Map<string, ScryfallCard>();
  for (const c of cards) {
    if (!c || typeof c.name !== "string") continue;
    if (c.set && c.collector_number) {
      byCollector.set(`${c.set.toUpperCase()}-${c.collector_number.toUpperCase()}`, c);
      byCollector.set(c.collector_number.toLowerCase(), c);
    }
    byName.set(c.name.toLowerCase().replace(/[^a-z0-9]+/g, ""), c);
  }
  let matched = 0;
  for (const q of queuedCards) {
    const stemNorm = q.filename.replace(/\.[^.]+$/, "").toLowerCase().replace(/[^a-z0-9]+/g, "");
    const numMatch = /(\d+[a-z]?)$/.exec(q.filename.replace(/\.[^.]+$/, ""));
    const hit =
      byCollector.get(q.id.toUpperCase()) ??
      (numMatch ? byCollector.get(numMatch[1]!.toLowerCase()) : undefined) ??
      byName.get(stemNorm);
    if (hit && typeof hit.name === "string") {
      q.name = hit.name;
      if (hit.set && hit.collector_number) {
        q.id = `${hit.set.toUpperCase()}-${hit.collector_number.toUpperCase()}`;
      }
      const ext: Record<string, string> = { ...(q.externalIds ?? {}) };
      if (hit.id) ext.scryfallId = hit.id;
      if (hit.oracle_id) ext.oracleId = hit.oracle_id;
      if (Object.keys(ext).length > 0 && externalIdsError(ext, `card ${q.id}`) === null) {
        q.externalIds = ext;
      }
      matched += 1;
    }
  }
  renderQueuedCards();
  return matched;
}

scryfallFileInput.addEventListener("change", async () => {
  const file = scryfallFileInput.files?.[0];
  scryfallFileInput.value = "";
  if (!file) return;
  try {
    const raw = JSON.parse(await file.text()) as { data?: ScryfallCard[] } | ScryfallCard[];
    const list = Array.isArray(raw) ? raw : Array.isArray(raw?.data) ? raw.data : null;
    if (!list) throw new Error("Expected a Scryfall card list or { data: [...] } export.");
    const matched = applyScryfallCards(list);
    mappingStatus.textContent = `Scryfall export loaded: matched ${matched} of ${queuedCards.length} card${queuedCards.length === 1 ? "" : "s"}.`;
    mappingStatus.hidden = false;
  } catch (err) {
    showError(buildError, err instanceof Error ? err.message : String(err));
  }
});

btnFetchScryfall.addEventListener("click", async () => {
  const setCode = scryfallSetInput.value.trim().toLowerCase();
  if (!/^[a-z0-9]{2,10}$/.test(setCode)) {
    showError(buildError, "Enter a valid Scryfall set code (for example: fdn, lea, mh3).");
    return;
  }
  showError(buildError, null);
  mappingStatus.textContent = `Fetching card names for set ${setCode.toUpperCase()}...`;
  mappingStatus.hidden = false;
  try {
    let nextUrl: string | null = `https://api.scryfall.com/cards/search?q=set%3A${encodeURIComponent(setCode)}`;
    const collected: ScryfallCard[] = [];
    for (let page = 0; page < 5 && nextUrl; page += 1) {
      if (!nextUrl.startsWith("https://api.scryfall.com/")) break;
      const resp = await fetch(nextUrl, { credentials: "omit", referrerPolicy: "no-referrer" });
      if (!resp.ok) throw new Error(`Scryfall returned HTTP ${resp.status}.`);
      const json = (await resp.json()) as { data?: ScryfallCard[]; has_more?: boolean; next_page?: string };
      if (Array.isArray(json.data)) collected.push(...json.data);
      nextUrl = json.has_more && typeof json.next_page === "string" ? json.next_page : null;
    }
    const matched = applyScryfallCards(collected);
    mappingStatus.textContent = `Fetched ${collected.length} Scryfall records: matched ${matched} of ${queuedCards.length} queued image${queuedCards.length === 1 ? "" : "s"}.`;
  } catch (err) {
    showError(buildError, err instanceof Error ? err.message : String(err));
    mappingStatus.hidden = true;
  }
});

async function decodeFileToImageData(file: File): Promise<{ data: Uint8ClampedArray; width: number; height: number }> {
  const bitmap = await createImageBitmap(file);
  try {
    const w = bitmap.width;
    const h = bitmap.height;
    if (!offscreenCtx) throw new Error("Canvas 2D context unavailable.");
    offscreenCanvas.width = w;
    offscreenCanvas.height = h;
    offscreenCtx.clearRect(0, 0, w, h);
    offscreenCtx.drawImage(bitmap, 0, 0, w, h);
    const img = offscreenCtx.getImageData(0, 0, w, h);
    return { data: img.data, width: img.width, height: img.height };
  } finally {
    bitmap.close();
  }
}

btnBuildPack.addEventListener("click", () => {
  if (queuedCards.length === 0 || buildingPack) return;
  const displayName = packDisplayName.value.trim() || "Custom Game Pack";
  const shortName = (packShortName.value.trim() || displayName).slice(0, 24);
  const packId = slugifyPackId(displayName);
  const cardFormat = packFormat.value === "japanese" ? "japanese" : "standard";
  const twitchCat = packTwitchCat.value.trim();
  const twitchCategories = twitchCat.length >= 4 && twitchCat.length <= 80 ? [twitchCat] : [];

  showError(buildError, null);
  buildReceipt.hidden = true;
  buildProgressWrap.hidden = false;
  buildProgressFill.style.width = "0%";
  buildProgressBar.setAttribute("aria-valuenow", "0");
  buildProgressText.textContent = "Preparing local recognizer in background worker...";

  buildingPack = true;
  activeBuildToken += 1;
  const buildToken = activeBuildToken;
  buildFiles = queuedCards.map((q) => q.file);
  buildDecodeDeadline = performance.now() + 50;
  btnBuildPack.disabled = true;
  btnBuildCancel.hidden = false;

  const itemsMeta: BuildPackItemMeta[] = queuedCards.map((q) => ({
    id: q.id,
    name: q.name.trim() || q.id,
    ...(q.externalIds ? { externalIds: q.externalIds } : {}),
  }));
  const requestId = nextRequestId++;
  pendingRequests.set(requestId, {
    sessionToken: engineLoadToken,
    resolve: () => undefined,
    reject: () => undefined,
  });
  postToWorker({
    type: "buildPackStart",
    requestId,
    buildToken,
    spec: {
      packId,
      displayName,
      shortName,
      cardFormat,
      twitchCategories,
    },
    itemsMeta,
  });
});

btnBuildCancel.addEventListener("click", () => {
  if (!buildingPack || !studioWorker) return;
  studioWorker.postMessage({ type: "buildPackCancel", buildToken: activeBuildToken } satisfies MainToWorkerMessage);
});

btnDownloadZip.addEventListener("click", () => {
  if (!lastBuiltZipBytes) return;
  const copy = new Uint8Array(lastBuiltZipBytes);
  downloadBlob(
    new Blob([copy], { type: "application/zip" }),
    `${lastBuiltPackId || "tabletopcv"}-pack.zip`,
  );
});

btnTestAnalyze.addEventListener("click", async () => {
  if (!hasBuiltPack) return;
  engineLoadToken += 1;
  const token = engineLoadToken;
  gameSelect.value = "built";
  activeEngineMeta = null;
  resetDecklistBoost();
  setStudioMode("analyze", true, { suppressAutoSample: true });
  try {
    const meta = await ensureActiveEngine();
    if (!meta || token !== engineLoadToken || gameSelect.value !== "built") return;
    if (mediaMode === "image") await analyzeCurrentImage();
  } catch (err) {
    if (token !== engineLoadToken || gameSelect.value !== "built") return;
    setStatus("error", "Could not initialize built pack in Analyze.");
    showError(analyzeError, err instanceof Error ? err.message : String(err));
  }
});

async function loadSampleManifest(): Promise<void> {
  try {
    const resp = await fetch("/media/manifest.json", { credentials: "omit", referrerPolicy: "no-referrer" });
    if (!resp.ok) return;
    const raw = (await resp.json()) as { games?: Array<Record<string, unknown>> };
    if (!Array.isArray(raw?.games)) return;

    const parsed = new Map<RemoteGameKey, SampleGameEntry>();
    for (const g of raw.games) {
      const id = typeof g.id === "string" ? g.id : "";
      if (!(id in REMOTE_GAMES)) continue;
      const key = id as RemoteGameKey;
      const still = safeMediaUrl(g.still);
      if (!still) continue;
      const cards: SampleCardEntry[] = [];
      const thumbsById = new Map<string, { url: string; landscape: boolean }>();
      for (const c of Array.isArray(g.cards) ? (g.cards as Array<Record<string, unknown>>) : []) {
        if (!Array.isArray(c.quad) || c.quad.length !== 4) continue;
        const pts: Point[] = [];
        let ok = true;
        for (const pt of c.quad) {
          if (
            !Array.isArray(pt) ||
            pt.length !== 2 ||
            typeof pt[0] !== "number" ||
            typeof pt[1] !== "number" ||
            !Number.isFinite(pt[0]) ||
            !Number.isFinite(pt[1]) ||
            pt[0] < -0.25 ||
            pt[0] > 1.25 ||
            pt[1] < -0.25 ||
            pt[1] > 1.25
          ) {
            ok = false;
            break;
          }
          pts.push([pt[0], pt[1]]);
        }
        if (!ok || pts.length !== 4) continue;
        const cardId = typeof c.cardId === "string" ? c.cardId : "";
        const thumb = safeMediaUrl(c.thumb);
        const landscape = Boolean(c.landscape);
        if (cardId && thumb) thumbsById.set(cardId, { url: thumb, landscape });
        const rawState = c.state === "held" ? "held" : c.state === "rotated" ? "rotated" : "locked";
        cards.push({
          index: typeof c.index === "number" ? c.index : cards.length + 1,
          name: typeof c.name === "string" && c.name.trim() ? c.name.trim() : cardId || "Recognized card",
          cardId,
          state: rawState,
          angleDeg: typeof c.angleDeg === "number" && Number.isFinite(c.angleDeg) ? c.angleDeg : 0,
          stateLabel: typeof c.stateLabel === "string" ? c.stateLabel : rawState,
          thumb,
          landscape,
          quad: [pts[0]!, pts[1]!, pts[2]!, pts[3]!],
        });
      }
      const hands: Point[][] = [];
      for (const h of Array.isArray(g.hands) ? (g.hands as Array<Record<string, unknown>>) : []) {
        if (!Array.isArray(h.quad) || h.quad.length < 3) continue;
        const hPts: Point[] = [];
        let ok = true;
        for (const pt of h.quad) {
          if (
            !Array.isArray(pt) ||
            pt.length !== 2 ||
            typeof pt[0] !== "number" ||
            typeof pt[1] !== "number" ||
            !Number.isFinite(pt[0]) ||
            !Number.isFinite(pt[1]) ||
            pt[0] < -0.25 ||
            pt[0] > 1.25 ||
            pt[1] < -0.25 ||
            pt[1] > 1.25
          ) {
            ok = false;
            break;
          }
          hPts.push([pt[0], pt[1]]);
        }
        if (ok && hPts.length >= 3) hands.push(hPts);
      }
      parsed.set(key, {
        id: key,
        label: typeof g.label === "string" && g.label.trim() ? g.label.trim() : REMOTE_GAMES[key].label,
        still,
        sampleClip: safeMediaUrl(g.sampleClip),
        width: typeof g.width === "number" && g.width > 0 ? g.width : 1600,
        height: typeof g.height === "number" && g.height > 0 ? g.height : 900,
        defaultCard: typeof g.defaultCard === "number" ? g.defaultCard : 0,
        hands,
        cards,
        thumbsById,
      });
    }
    activeSampleGames = parsed;
    syncSampleButtons();
    if (!panelAnalyze.hidden && mediaMode === "none") {
      const requested = gameSelect.value in REMOTE_GAMES ? (gameSelect.value as RemoteGameKey) : "riftbound";
      if (activeSampleGames.has(requested)) {
        openSampleGame(requested);
      } else if (!resolvedGameParam && activeSampleGames.has("riftbound")) {
        openSampleGame("riftbound");
      }
    }
  } catch {
    // No deployed sample manifest; keep clean empty upload stage.
  }
}

// Apply initial ?game= query parameter aliases and #build deep-link.
const initialGameParam = new URLSearchParams(window.location.search).get("game")?.trim().toLowerCase() ?? "";
const resolvedGameParam = Object.hasOwn(GAME_ALIASES, initialGameParam) ? GAME_ALIASES[initialGameParam] : undefined;
if (resolvedGameParam) {
  gameSelect.value = resolvedGameParam;
}
if (location.hash === "#build") {
  setStudioMode("build", false);
}
void loadSampleManifest();
