// SPDX-License-Identifier: Apache-2.0
// TabletopCV Studio (/studio/): 100% browser-local Analyze Workbench + Game Pack Builder.
// All ML inference, pack validation, spatial reranking, BoardGraph tracking, and pack building run
// inside `studio-worker.ts` so the UI thread, pointer events, and video playback stay responsive.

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
  findReplayFrameAtTime,
  formatBytes,
  formatCardListText,
  formatShortTime,
  formatTimestamp,
  formatYoutubeTimestamps,
  groupDecklistEntries,
  groupTimelineEntries,
  hitTestStageBoxes,
  LIVE_ANALYSIS_WIDTH,
  LOW_CONFIDENCE_THRESHOLD,
  parseDecklistBoostLines,
  parseSampleReplay,
  reconcileSelectedBoxIndex,
  SAFE_CARD_ID_RE,
  safeHttpsUrl,
  safeMediaUrl,
  type SampleReplayData,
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

const REMOTE_GAMES: Readonly<Record<RemoteGameKey, { readonly label: string; readonly countLabel: string }>> = {
  riftbound: { label: "Riftbound", countLabel: "1,534" },
  pokemon: { label: "Pokémon TCG", countLabel: "19,800" },
  mtg: { label: "Magic: The Gathering", countLabel: "54,091" },
  lorcana: { label: "Disney Lorcana", countLabel: "3,515" },
  onepiece: { label: "One Piece", countLabel: "5,316" },
  yugioh: { label: "Yu-Gi-Oh!", countLabel: "14,639" },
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

const OPEN_LOCAL_FOLDER_VALUE = "open-local-folder";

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
  sampleReplay: string | null;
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
  onProgress?: (message: string, loadedBytes?: number, totalBytes?: number) => void;
}

const byId = <T extends Element>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing required element #${id}`);
  return el as unknown as T;
};

// Header & view containers.
const studioTitle = byId<HTMLHeadingElement>("studio-title");
const studioLead = byId<HTMLParagraphElement>("studio-lead");
const studioLiveStatus = byId<HTMLParagraphElement>("studio-live-status");
const panelAnalyze = byId<HTMLElement>("panel-analyze");
const panelBuild = byId<HTMLElement>("panel-build");
const btnOpenBuild = byId<HTMLButtonElement>("btn-open-build");
const btnBackAnalyze = byId<HTMLButtonElement>("btn-back-analyze");

// Source bar DOM.
const gameSelect = byId<HTMLSelectElement>("analyze-game");
const optBuiltPack = byId<HTMLOptionElement>("opt-built-pack");
const optLocalPack = byId<HTMLOptionElement>("opt-local-pack");
const sourceSegment = byId<HTMLDivElement>("source-segment");
const btnSrcSample = byId<HTMLButtonElement>("src-sample");
const srcSampleLabel = byId<HTMLSpanElement>("src-sample-label");
const btnSrcUpload = byId<HTMLButtonElement>("src-upload");
const btnSrcWebcam = byId<HTMLButtonElement>("src-webcam");
const mediaInput = byId<HTMLInputElement>("media-input");
const localPackInput = byId<HTMLInputElement>("local-pack-input");

// Stage & overlays DOM.
const analyzeStage = byId<HTMLDivElement>("analyze-stage");
const stageChip = byId<HTMLSpanElement>("stage-chip");
const stageChipDot = byId<HTMLElement>("stage-chip-dot");
const stageChipText = byId<HTMLSpanElement>("stage-chip-text");
const stageEmptyDrop = byId<HTMLDivElement>("stage-empty-drop");
const dropHeading = byId<HTMLHeadingElement>("drop-heading");
const dropSub = byId<HTMLParagraphElement>("drop-sub");
const dropFallbackWrap = byId<HTMLParagraphElement>("drop-fallback-wrap");
const btnTryRiftboundFallback = byId<HTMLButtonElement>("btn-try-riftbound-fallback");
const btnWebcamFromDrop = byId<HTMLButtonElement>("btn-webcam-from-drop");
const dropDownloadNote = byId<HTMLParagraphElement>("drop-download-note");
const stageEmptyWebcam = byId<HTMLDivElement>("stage-empty-webcam");
const btnWebcamStart = byId<HTMLButtonElement>("btn-webcam-start");
const webcamDownloadNote = byId<HTMLParagraphElement>("webcam-download-note");
const stageEmptyPack = byId<HTMLDivElement>("stage-empty-pack");
const btnBuildFromPack = byId<HTMLButtonElement>("btn-build-from-pack");
const stageLoading = byId<HTMLDivElement>("stage-loading");
const loadingTitle = byId<HTMLHeadingElement>("loading-title");
const loadingSub = byId<HTMLParagraphElement>("loading-sub");
const loadingProgress = byId<HTMLDivElement>("loading-progress");
const loadingProgressFill = byId<HTMLSpanElement>("loading-progress-fill");
const loadingDetail = byId<HTMLSpanElement>("loading-detail");
const btnLoadingCancel = byId<HTMLButtonElement>("btn-loading-cancel");

// Active media & hover DOM.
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

// Transport, webcam bar, caption DOM.
const stageTransport = byId<HTMLDivElement>("stage-transport");
const btnPlayPause = byId<HTMLButtonElement>("btn-play-pause");
const icoPlay = byId<SVGElement>("ico-play");
const icoPause = byId<SVGElement>("ico-pause");
const stageTimecodeCur = byId<HTMLSpanElement>("stage-timecode-cur");
const stageTimecodeDur = byId<HTMLSpanElement>("stage-timecode-dur");
const stageTicks = byId<HTMLDivElement>("stage-ticks");
const stageScrubber = byId<HTMLInputElement>("stage-scrubber");
const toggleAllBoxes = byId<HTMLInputElement>("toggle-all-boxes");
const stageMediaBar = byId<HTMLDivElement>("stage-media-bar");
const toggleAllBoxesAlt = byId<HTMLInputElement>("toggle-all-boxes-alt");
const btnWebcamPause = byId<HTMLButtonElement>("btn-webcam-pause");
const btnWebcamMirror = byId<HTMLButtonElement>("btn-webcam-mirror");
const btnWebcamStop = byId<HTMLButtonElement>("btn-webcam-stop");
const stageCaption = byId<HTMLDivElement>("stage-caption");
const stageCaptionText = byId<HTMLSpanElement>("stage-caption-text");
const btnRunLive = byId<HTMLButtonElement>("btn-run-live");
const btnAnalyzeClear = byId<HTMLButtonElement>("btn-analyze-clear");
const analyzeError = byId<HTMLParagraphElement>("analyze-error");

// Unified right-panel DOM.
const resultPanel = byId<HTMLDivElement>("result-panel");
const whatYouGetPanel = byId<HTMLDivElement>("what-you-get-panel");
const tabTimeline = byId<HTMLButtonElement>("tab-timeline");
const tabDecklist = byId<HTMLButtonElement>("tab-decklist");
const tabOnscreen = byId<HTMLButtonElement>("tab-onscreen");
const decklistCountEl = byId<HTMLElement>("decklist-count");
const detectedCountEl = byId<HTMLElement>("detected-count");
const panelTimeline = byId<HTMLDivElement>("panel-timeline");
const panelDecklist = byId<HTMLDivElement>("panel-decklist");
const panelOnscreen = byId<HTMLDivElement>("panel-onscreen");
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
const selectedStateBadge = byId<HTMLSpanElement>("selected-state-badge");
const timelineEmpty = byId<HTMLParagraphElement>("timeline-empty");
const timelineList = byId<HTMLOListElement>("timeline-list");
const decklistEmpty = byId<HTMLParagraphElement>("decklist-empty");
const decklistList = byId<HTMLOListElement>("decklist-list");
const detectedEmpty = byId<HTMLParagraphElement>("detected-empty");
const detectedList = byId<HTMLOListElement>("detected-list");
const decklistBoostBadge = byId<HTMLSpanElement>("decklist-boost-badge");
const decklistBoostInput = byId<HTMLTextAreaElement>("decklist-boost-input");
const btnBoostApply = byId<HTMLButtonElement>("btn-boost-apply");
const btnBoostClear = byId<HTMLButtonElement>("btn-boost-clear");
const decklistBoostStatus = byId<HTMLParagraphElement>("decklist-boost-status");
const btnCopyPrimary = byId<HTMLButtonElement>("btn-copy-primary");
const btnCopyPrimaryLabel = byId<HTMLSpanElement>("btn-copy-primary-label");
const btnExportCsv = byId<HTMLButtonElement>("btn-export-csv");
const btnExportJson = byId<HTMLButtonElement>("btn-export-json");
const exportNote = byId<HTMLParagraphElement>("export-note");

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
let modelsLoadedOnce = false;
let hasBuiltPack = false;
let lastBuiltZipBytes: ArrayBuffer | null = null;
let lastBuiltPackId = "";
let activeBuildToken = 0;
let buildFiles: File[] = [];
let buildDecodeDeadline = 0;

// Analyze state.
type SourceMode = "sample" | "upload" | "webcam";
type MediaMode = "none" | "recorded-clip" | "sample-photo" | "image" | "video" | "webcam";
type ResultTab = "timeline" | "decklist" | "onscreen";

let sourceMode: SourceMode = "sample";
let mediaMode: MediaMode = "none";
let activeResultTab: ResultTab = "timeline";
let lastRealGameValue = "riftbound";
let activeSampleGames = new Map<RemoteGameKey, SampleGameEntry>();
let sampleReplayCache = new Map<RemoteGameKey, SampleReplayData>();
let activeSampleKey: RemoteGameKey | null = null;
let activeRecordedReplay: SampleReplayData | null = null;
let lastRecordedFrameIdx = -1;
let loadingCancelRestoreSample: RemoteGameKey | null = null;

let boostRawLines: string[] = [];
let lastRawStageBoxes: readonly WorkerStageBox[] = [];
let lastStageBoxes: StageBox[] = [];
let lastStageFrameSize: { width: number; height: number } | null = null;
let lastAppearances: readonly CardAppearance[] = [];
let hoveredBoxIdx: number | null = null;
let selectedBoxIdx: number | null = null;
let selectedCardId: string | null = null;
let seekHighlight: {
  box: { x: number; y: number; width: number; height: number };
  cardId: string;
  name: string | null;
  tSec: number;
} | null = null;
let lastHandPolys: ReadonlyArray<readonly Point[]> = [];
let lastTimelineSignature = "";
const lastStateByCardId = new Map<string, { state: "lock" | "rot" | "hold"; tiltDeg: number }>();

let mediaObjectUrl: string | null = null;
let activeMediaFilename = "";
let webcamStream: MediaStream | null = null;
let webcamStartToken = 0;
let webcamPaused = false;
let webcamMirrored = false;
let loopTimer: number | null = null;
let loopGeneration = 0;
let analyzeInFlight = false;
let lastWebcamStartMs = 0;
let scrubberDragging = false;

let pointerRafId: number | null = null;
let pendingPointer: { clientX: number; clientY: number } | null = null;
let lastPointerPos: { clientX: number; clientY: number } | null = null;

// Build UI state.
let queuedCards: QueuedCard[] = [];
let buildingPack = false;

const offscreenCanvas = document.createElement("canvas");
const offscreenCtx = offscreenCanvas.getContext("2d", { willReadFrequently: true });
const reducedMotionMql = window.matchMedia("(prefers-reduced-motion: reduce)");

// ---- Utilities ---------------------------------------------------------------

function announce(text: string): void {
  studioLiveStatus.textContent = text;
}

function setStageChip(tone: "ready" | "busy" | "error", text: string | null): void {
  if (!text) {
    stageChip.hidden = true;
    return;
  }
  stageChipDot.dataset.tone = tone;
  stageChipText.textContent = text;
  stageChip.hidden = false;
}

function showError(el: HTMLElement, text: string | null): void {
  el.textContent = text ?? "";
  el.hidden = text === null;
}

function isRemoteGame(val: string): val is RemoteGameKey {
  return val in REMOTE_GAMES;
}

function currentGameLabel(): string {
  const val = gameSelect.value;
  if (isRemoteGame(val)) return REMOTE_GAMES[val].label;
  if (val === "built" && optBuiltPack.textContent) return optBuiltPack.textContent.replace(/\s*\(in memory\)$/, "");
  if (val === "local-pack" && optLocalPack.textContent) return optLocalPack.textContent.replace(/\s*\(local folder\)$/, "");
  return "selected game";
}

function currentEngineTarget(): EngineTarget {
  const choice = gameSelect.value;
  if (choice === "built") return { kind: "built" };
  if (choice === "local-pack") return { kind: "local-pack" };
  const key: RemoteGameKey = isRemoteGame(choice) ? choice : "riftbound";
  return { kind: "remote", key };
}

function showOutlinesEnabled(): boolean {
  return toggleAllBoxes.checked;
}

function syncOutlineToggles(checked: boolean): void {
  toggleAllBoxes.checked = checked;
  toggleAllBoxesAlt.checked = checked;
}

function showStageLoading(title: string, sub: string, detail: string, pct: number | null): void {
  loadingTitle.textContent = title;
  loadingSub.textContent = sub;
  loadingDetail.textContent = detail;
  const clamped = pct === null ? 15 : Math.max(4, Math.min(100, Math.round(pct)));
  loadingProgress.setAttribute("aria-valuenow", String(clamped));
  loadingProgressFill.style.width = `${clamped}%`;
  stageLoading.hidden = false;
}

function updateStageLoadingProgress(message: string, loadedBytes?: number, totalBytes?: number): void {
  if (stageLoading.hidden) return;
  if (typeof loadedBytes === "number" && typeof totalBytes === "number" && totalBytes > 0) {
    const loadedMb = (loadedBytes / (1024 * 1024)).toFixed(1);
    const totalMb = (totalBytes / (1024 * 1024)).toFixed(1);
    const pct = Math.max(4, Math.min(99, Math.round((loadedBytes / totalBytes) * 100)));
    loadingProgress.setAttribute("aria-valuenow", String(pct));
    loadingProgressFill.style.width = `${pct}%`;
    loadingDetail.textContent = `${loadedMb} of ${totalMb} MB · one time, then kept on this device`;
  } else {
    loadingDetail.textContent = message;
  }
}

function hideStageLoading(): void {
  stageLoading.hidden = true;
  loadingCancelRestoreSample = null;
}

function updateDownloadFootnotes(): void {
  const readyText = "Card recognizer is ready on this device. Your media never leaves this browser.";
  const coldDrop =
    "First run downloads the card recognizer (31 MB) and this game's card list once. Your file never leaves this device.";
  const coldCam =
    "First run downloads the card recognizer (31 MB) and this game's card list once. Video never leaves this device.";
  dropDownloadNote.textContent = modelsLoadedOnce ? readyText : coldDrop;
  webcamDownloadNote.textContent = modelsLoadedOnce ? readyText : coldCam;
}

function applyEngineMetadata(meta: EngineMetadata): ActiveEngineMeta {
  modelsLoadedOnce = true;
  updateDownloadFootnotes();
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
    decklistBoostBadge.textContent = `${boost.totalLines} queued`;
    decklistBoostBadge.hidden = false;
    decklistBoostStatus.textContent = `${boost.totalLines} line${boost.totalLines === 1 ? "" : "s"} queued · applies when live recognition runs.`;
    decklistBoostStatus.hidden = false;
    return;
  }
  if (boost.boostedCount > 0) {
    decklistBoostBadge.textContent = `${boost.boostedCount} boosted`;
    decklistBoostBadge.hidden = false;
    decklistBoostStatus.textContent = `Matched ${boost.matchedLines} of ${boost.totalLines} lines · soft boost active.`;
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

function resolveCardArt(
  cardId: string | null,
  sampleHint?: { thumb: string | null; landscape: boolean },
): ResolvedCardArt | null {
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

  if (activeRecordedReplay && activeRecordedReplay.game === choice && activeRecordedReplay.artTemplate) {
    const ext = activeRecordedReplay.externalIds.get(cardId);
    const url = resolvePackCardArtUrl(activeRecordedReplay.artTemplate, {
      id: cardId,
      ...(ext ? { externalIds: ext } : {}),
    });
    if (url) {
      try {
        const parsed = new URL(url);
        if (parsed.protocol === "https:" && ALLOWED_ART_HOSTS.has(parsed.hostname.toLowerCase())) {
          return {
            url: parsed.href,
            attribution: activeRecordedReplay.artTemplate.attribution,
            attributionUrl: activeRecordedReplay.artTemplate.attributionUrl ?? null,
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

// ---- Source Controls, Empty States & Right Panel Chrome ----------------------

function sampleForCurrentGame(): SampleGameEntry | null {
  const val = gameSelect.value;
  if (!isRemoteGame(val)) return null;
  return activeSampleGames.get(val) ?? null;
}

function syncSourceControls(): void {
  const isOwnFolder = gameSelect.value === OPEN_LOCAL_FOLDER_VALUE;
  sourceSegment.dataset.disabled = String(isOwnFolder);
  const sample = sampleForCurrentGame();
  const hasSample = sample !== null;
  const hasClip = Boolean(sample?.sampleClip);

  btnSrcSample.hidden = !hasSample;
  srcSampleLabel.textContent = hasClip ? "Sample match" : "Sample photo";

  if (!hasSample && sourceMode === "sample") {
    sourceMode = "upload";
  }

  btnSrcSample.setAttribute("aria-pressed", String(!isOwnFolder && sourceMode === "sample"));
  btnSrcUpload.setAttribute("aria-pressed", String(!isOwnFolder && sourceMode === "upload"));
  btnSrcWebcam.setAttribute("aria-pressed", String(!isOwnFolder && sourceMode === "webcam"));

  // Honest game-aware empty-drop copy (never promise a sample for MTG or Lorcana).
  const gameVal = gameSelect.value;
  if (isRemoteGame(gameVal) && !hasSample) {
    const cfg = REMOTE_GAMES[gameVal];
    dropHeading.textContent = `Drop a ${cfg.label} clip or photo`;
    dropSub.textContent = `There is no sample match for ${cfg.label} yet (${cfg.countLabel} cards ready on your device). Drop a file, paste with Cmd+V / Ctrl+V, or hold a card up to your webcam.`;
    dropFallbackWrap.hidden = !activeSampleGames.has("riftbound");
  } else {
    dropHeading.textContent = "Drop a clip or photo";
    dropSub.textContent = "Or paste a screenshot with Cmd+V / Ctrl+V. MP4, WebM, MOV, PNG, JPG, or WebP.";
    dropFallbackWrap.hidden = true;
  }
}

function syncEmptyOverlays(): void {
  const hasMedia = mediaMode !== "none";
  analyzeStage.dataset.empty = String(!hasMedia);
  analyzeMediaWrap.hidden = !hasMedia;
  resultPanel.hidden = !hasMedia;
  whatYouGetPanel.hidden = hasMedia;

  if (hasMedia) {
    stageEmptyDrop.hidden = true;
    stageEmptyWebcam.hidden = true;
    stageEmptyPack.hidden = true;
    return;
  }

  stageChip.hidden = true;
  stageTransport.hidden = true;
  stageMediaBar.hidden = true;
  stageCaption.hidden = true;
  btnRunLive.hidden = true;
  btnAnalyzeClear.hidden = true;

  const isOwnFolder = gameSelect.value === OPEN_LOCAL_FOLDER_VALUE;
  stageEmptyPack.hidden = !isOwnFolder;
  stageEmptyWebcam.hidden = isOwnFolder || sourceMode !== "webcam";
  stageEmptyDrop.hidden = isOwnFolder || sourceMode === "webcam";
}

function isPhotoMode(): boolean {
  return mediaMode === "sample-photo" || mediaMode === "image";
}

function syncResultChromeForMedia(): void {
  const photo = isPhotoMode();
  tabTimeline.hidden = photo;
  tabDecklist.hidden = photo;
  tabOnscreen.hidden = false;

  if (photo && activeResultTab !== "onscreen") {
    setResultTab("onscreen");
  } else if (!photo && (mediaMode === "recorded-clip" || mediaMode === "video" || mediaMode === "webcam")) {
    // Keep user's selected tab if valid; default to Timeline when entering moving media.
  }

  btnCopyPrimaryLabel.textContent = photo ? "Copy card list" : "Copy YouTube timestamps";
  updateExportButtonState();
}

function setResultTab(tab: ResultTab): void {
  const photo = isPhotoMode();
  const effective: ResultTab = photo ? "onscreen" : tab;
  activeResultTab = effective;

  const pairs: readonly [ResultTab, HTMLButtonElement, HTMLDivElement][] = [
    ["timeline", tabTimeline, panelTimeline],
    ["decklist", tabDecklist, panelDecklist],
    ["onscreen", tabOnscreen, panelOnscreen],
  ];
  for (const [id, btn, panel] of pairs) {
    const selected = id === effective;
    btn.setAttribute("aria-selected", String(selected));
    btn.tabIndex = selected ? 0 : -1;
    panel.hidden = !selected;
  }
}

for (const [id, btn] of [
  ["timeline", tabTimeline],
  ["decklist", tabDecklist],
  ["onscreen", tabOnscreen],
] as const) {
  btn.addEventListener("click", () => setResultTab(id));
  btn.addEventListener("keydown", (event) => {
    const visibleTabs = [tabTimeline, tabDecklist, tabOnscreen].filter((t) => !t.hidden);
    if (visibleTabs.length <= 1) return;
    const cur = visibleTabs.indexOf(btn);
    if (cur < 0) return;
    let nextIdx = -1;
    if (event.key === "ArrowRight") nextIdx = (cur + 1) % visibleTabs.length;
    else if (event.key === "ArrowLeft") nextIdx = (cur - 1 + visibleTabs.length) % visibleTabs.length;
    else if (event.key === "Home") nextIdx = 0;
    else if (event.key === "End") nextIdx = visibleTabs.length - 1;
    if (nextIdx >= 0) {
      event.preventDefault();
      const target = visibleTabs[nextIdx]!;
      const targetId: ResultTab =
        target === tabTimeline ? "timeline" : target === tabDecklist ? "decklist" : "onscreen";
      setResultTab(targetId);
      target.focus();
    }
  });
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
  hideStageLoading();
  rejectPendingRequests(new Error(message));
  try {
    worker.terminate();
  } catch {
    // Already terminated.
  }
  if (buildingPack) {
    buildingPack = false;
    btnBuildCancel.hidden = true;
    syncBuildButtonLabel();
    showError(buildError, message);
    buildProgressText.textContent = "Build failed.";
  } else if (mediaMode !== "none") {
    setStageChip("error", "Recognizer stopped");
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
      syncBuildButtonLabel();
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
      syncBuildButtonLabel();
      buildProgressText.textContent = "Build cancelled.";
    }
    pendingRequests.delete(msg.requestId);
    return;
  }
  if (msg.type === "buildPackError") {
    if (msg.buildToken === activeBuildToken) {
      buildingPack = false;
      btnBuildCancel.hidden = true;
      syncBuildButtonLabel();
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
      pending.onProgress?.(msg.message, msg.loadedBytes, msg.totalBytes);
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
  onProgress?: (message: string, loadedBytes?: number, totalBytes?: number) => void,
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

// ---- Studio View Switching (Analyze vs #build) -------------------------------

function setStudioView(
  view: "analyze" | "build",
  updateHash = true,
  opts?: { suppressAutoSample?: boolean },
): void {
  const isAnalyze = view === "analyze";
  if (!isAnalyze) {
    engineLoadToken += 1;
    webcamStartToken += 1;
    hideStageLoading();
    if (mediaMode !== "none") {
      stopMedia();
    } else if (studioWorker) {
      studioWorker.postMessage({ type: "resetScanner", sessionToken: engineLoadToken } satisfies MainToWorkerMessage);
    }
    studioTitle.textContent = "Build a game pack.";
    studioLead.textContent = "Drop card images, name your game, and build a verified pack right in your browser.";
  } else {
    studioTitle.textContent = "Every card in your match, named and timestamped.";
    studioLead.textContent = "Clip, photo, or webcam in. Timeline, decklist, and YouTube timestamps out.";
  }
  panelAnalyze.hidden = !isAnalyze;
  panelBuild.hidden = isAnalyze;
  if (isAnalyze) {
    if (gameSelect.value === OPEN_LOCAL_FOLDER_VALUE) {
      gameSelect.value = lastRealGameValue;
    }
    syncSourceControls();
    if (mediaMode === "none" && !opts?.suppressAutoSample && sourceMode === "sample") {
      const sample = sampleForCurrentGame();
      if (sample) void openBestSampleForGame(sample.id);
      else syncEmptyOverlays();
    } else {
      syncEmptyOverlays();
    }
  }
  if (updateHash) {
    const nextHash = isAnalyze ? "#analyze" : "#build";
    if (location.hash !== nextHash) history.replaceState(null, "", nextHash);
  }
}

btnOpenBuild.addEventListener("click", () => setStudioView("build"));
btnBuildFromPack.addEventListener("click", () => setStudioView("build"));
btnBackAnalyze.addEventListener("click", () => setStudioView("analyze"));

window.addEventListener("hashchange", () => {
  if (location.hash === "#build") setStudioView("build", false);
  else if (location.hash === "#analyze") setStudioView("analyze", false);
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

// ---- Engine Coordination via Worker ------------------------------------------

async function ensureActiveEngine(
  contextLabel: string,
  restoreSampleOnCancel: RemoteGameKey | null = null,
): Promise<ActiveEngineMeta | null> {
  const token = engineLoadToken;
  const choice = gameSelect.value;
  const target = currentEngineTarget();
  const isCurrent = () => token === engineLoadToken && gameSelect.value === choice;
  if (activeEngineMeta && activeEngineMeta.key === choice) return activeEngineMeta;

  showError(analyzeError, null);
  loadingCancelRestoreSample = restoreSampleOnCancel;
  const label = currentGameLabel();
  showStageLoading(
    modelsLoadedOnce ? `Loading ${label}` : "Getting the card recognizer",
    contextLabel,
    modelsLoadedOnce ? `Loading ${label} card index...` : "Starting download (~31 MB one time)...",
    modelsLoadedOnce ? 35 : 8,
  );
  setStageChip("busy", "Loading recognizer...");

  try {
    const reply = await sendWorkerRequest<WorkerToMainMessage>(
      {
        type: "ensureEngine",
        requestId: nextRequestId++,
        sessionToken: token,
        target,
        boostLines: boostRawLines,
      },
      [],
      (message, loadedBytes, totalBytes) => {
        if (isCurrent()) updateStageLoadingProgress(message, loadedBytes, totalBytes);
      },
    );
    if (!isCurrent() || reply.type === "stale") return null;
    if (reply.type !== "engineReady") return null;
    const meta = applyEngineMetadata(reply.metadata);
    if (boostRawLines.length > 0 && reply.boost.totalLines === 0) {
      previewLocalBoost();
      void sendWorkerRequest<WorkerToMainMessage>({
        type: "setBoost",
        requestId: nextRequestId++,
        sessionToken: token,
        boostLines: boostRawLines,
      })
        .then((boostReply) => {
          if (isCurrent() && boostReply.type === "boostResult") {
            renderBoostSummary(boostReply.boost);
          }
        })
        .catch(() => undefined);
    } else {
      renderBoostSummary(reply.boost);
    }
    hideStageLoading();
    announce(`${meta.label} ready on ${meta.ep}.`);
    return meta;
  } catch (err) {
    if (isCurrent()) hideStageLoading();
    throw err;
  }
}

btnLoadingCancel.addEventListener("click", () => {
  const restoreKey = loadingCancelRestoreSample;
  engineLoadToken += 1;
  webcamStartToken += 1;
  hideStageLoading();
  stopMedia();
  if (restoreKey && activeSampleGames.has(restoreKey)) {
    sourceMode = "sample";
    syncSourceControls();
    void openBestSampleForGame(restoreKey);
  } else {
    syncSourceControls();
    syncEmptyOverlays();
  }
  announce("Loading cancelled.");
});

// ---- Game & Source Switching -------------------------------------------------

gameSelect.addEventListener("change", () => {
  engineLoadToken += 1;
  const token = engineLoadToken;
  const choice = gameSelect.value;

  if (choice === OPEN_LOCAL_FOLDER_VALUE) {
    stopMedia();
    syncSourceControls();
    syncEmptyOverlays();
    return;
  }

  lastRealGameValue = choice;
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

  const wasSampleOrEmpty =
    mediaMode === "none" ||
    mediaMode === "recorded-clip" ||
    mediaMode === "sample-photo" ||
    (mediaMode === "video" && activeSampleKey !== null) ||
    (mediaMode === "image" && activeSampleKey !== null);

  if (wasSampleOrEmpty) {
    stopMedia();
    const sample = sampleForCurrentGame();
    if (sample && sourceMode === "sample") {
      syncSourceControls();
      void openBestSampleForGame(sample.id);
    } else if (sample && sourceMode !== "webcam") {
      sourceMode = "sample";
      syncSourceControls();
      void openBestSampleForGame(sample.id);
    } else {
      if (!sample && sourceMode === "sample") sourceMode = "upload";
      syncSourceControls();
      syncEmptyOverlays();
    }
    return;
  }

  syncSourceControls();
  if (mediaMode === "image") {
    void analyzeCurrentImage();
  } else if (mediaMode === "video" || mediaMode === "webcam") {
    void ensureActiveEngine(`Switching to ${currentGameLabel()}...`)
      .then((meta) => {
        if (!meta || token !== engineLoadToken || gameSelect.value !== choice) return;
        updateLiveStageChip(meta.ep);
        if (!analyzeVideo.paused && !analyzeVideo.ended) startVideoLoop();
      })
      .catch((err) => {
        if (token !== engineLoadToken || gameSelect.value !== choice) return;
        setStageChip("error", "Could not load game");
        showError(analyzeError, err instanceof Error ? err.message : String(err));
      });
  }
});

btnSrcSample.addEventListener("click", () => {
  if (gameSelect.value === OPEN_LOCAL_FOLDER_VALUE) return;
  const sample = sampleForCurrentGame();
  if (!sample) return;
  sourceMode = "sample";
  syncSourceControls();
  void openBestSampleForGame(sample.id);
});

btnSrcUpload.addEventListener("click", () => {
  if (gameSelect.value === OPEN_LOCAL_FOLDER_VALUE) return;
  sourceMode = "upload";
  stopMedia();
  syncSourceControls();
  syncEmptyOverlays();
});

btnSrcWebcam.addEventListener("click", () => {
  if (gameSelect.value === OPEN_LOCAL_FOLDER_VALUE) return;
  sourceMode = "webcam";
  stopMedia();
  syncSourceControls();
  syncEmptyOverlays();
});

btnWebcamFromDrop.addEventListener("click", () => {
  sourceMode = "webcam";
  syncSourceControls();
  void startWebcam();
});

btnTryRiftboundFallback.addEventListener("click", () => {
  if (!activeSampleGames.has("riftbound")) return;
  gameSelect.value = "riftbound";
  lastRealGameValue = "riftbound";
  sourceMode = "sample";
  syncSourceControls();
  void openBestSampleForGame("riftbound");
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
    stopMedia();
    engineLoadToken += 1;
    const token = engineLoadToken;
    resetDecklistBoost();
    showStageLoading(
      "Verifying your pack folder",
      "Checking manifest, catalog, and embedding hashes locally.",
      "Verifying pack...",
      25,
    );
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
      (message, loadedBytes, totalBytes) => {
        if (token === engineLoadToken) updateStageLoadingProgress(message, loadedBytes, totalBytes);
      },
    );
    if (token !== engineLoadToken || reply.type === "stale") return;
    if (reply.type !== "packRegistered") return;

    hideStageLoading();
    optLocalPack.hidden = false;
    optLocalPack.textContent = `${reply.label} (local folder)`;
    gameSelect.value = "local-pack";
    lastRealGameValue = "local-pack";
    sourceMode = "upload";
    applyEngineMetadata(reply.metadata);
    syncSourceControls();
    syncEmptyOverlays();
    announce(`${reply.label} loaded with ${reply.cardCount} cards.`);
  } catch (err) {
    hideStageLoading();
    showError(analyzeError, err instanceof Error ? err.message : String(err));
  }
});

// ---- Frame Capture, Drawing & Hover ------------------------------------------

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

function canonicalStateLabel(state: "lock" | "rot" | "hold" | "hand"): string {
  if (state === "rot") return "Rotated";
  if (state === "hold") return "Held";
  if (state === "hand") return "Hand";
  return "Locked";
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
      confidencePct: null,
      metaLine: card.cardId,
      tiltDeg: Math.abs(card.angleDeg),
      sampleThumb: card.thumb,
      landscape: card.landscape,
    });
  }
  return { boxes, hands };
}

function stageBoxesFromRecordedFrame(
  replay: SampleReplayData,
  frameIdx: number,
  w: number,
  h: number,
): { boxes: StageBox[]; hands: Point[][] } {
  const frame = replay.frames[frameIdx];
  if (!frame) return { boxes: [], hands: [] };
  const hands: Point[][] = frame.hands.map((poly) => poly.map(([nx, ny]) => [nx * w, ny * h] as Point));
  const boxes: StageBox[] = frame.boxes.map((b) => {
    const scaledQuad: Quad = [
      [b.quad[0][0] * w, b.quad[0][1] * h],
      [b.quad[1][0] * w, b.quad[1][1] * h],
      [b.quad[2][0] * w, b.quad[2][1] * h],
      [b.quad[3][0] * w, b.quad[3][1] * h],
    ];
    return {
      quad: scaledQuad,
      state: b.state,
      cardId: b.cardId,
      name: b.name,
      confidenceLabel: canonicalStateLabel(b.state),
      confidencePct: b.confidencePct > 0 ? b.confidencePct : null,
      metaLine: b.confidencePct > 0 ? `${b.cardId} · Match ${b.confidencePct}%` : b.cardId,
      tiltDeg: b.tiltDeg,
      sampleThumb: null,
      landscape: false,
    };
  });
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

  const showAll = showOutlinesEnabled();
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
    if (b.width > 0 && b.height > 0) {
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
  selectedStateBadge.textContent = canonicalStateLabel(info.state);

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
  hoverPillMeta.textContent = hit.cardId
    ? `${hit.cardId} · ${canonicalStateLabel(hit.state)}`
    : hit.metaLine;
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

// ---- Result Lists: On Screen, Timeline, Decklist & Scrubber Ticks ------------

function updateExportButtonState(): void {
  if (isPhotoMode()) {
    const hasCards = lastStageBoxes.some((b) => b.cardId !== null);
    btnCopyPrimary.disabled = !hasCards;
    btnExportCsv.disabled = !hasCards;
    btnExportJson.disabled = !hasCards;
    return;
  }
  const hasItems = lastAppearances.length > 0;
  btnCopyPrimary.disabled = !hasItems;
  btnExportCsv.disabled = !hasItems;
  btnExportJson.disabled = !hasItems;
}

function renderDetectedStageList(boxes: readonly StageBox[]): void {
  const recognized = boxes
    .map((item, idx) => ({ item, idx }))
    .filter(({ item }) => item.cardId !== null);
  detectedCountEl.textContent = String(recognized.length);
  detectedList.replaceChildren();
  if (recognized.length === 0) {
    detectedEmpty.hidden = false;
    detectedList.hidden = true;
    updateExportButtonState();
    return;
  }
  detectedEmpty.hidden = true;
  detectedList.hidden = false;
  recognized.forEach(({ item, idx }, order) => {
    const li = document.createElement("li");
    li.dataset.selected = String(selectedBoxIdx === idx || (selectedCardId !== null && selectedCardId === item.cardId));
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "studio-row-btn";
    btn.addEventListener("click", () => {
      selectedBoxIdx = idx;
      seekHighlight = null;
      showSelectedCardInfo({
        name: item.name ?? item.cardId!,
        cardId: item.cardId,
        metaLine: item.metaLine,
        state: item.state,
        sampleThumb: item.sampleThumb,
        landscape: item.landscape,
      });
      if (lastStageFrameSize) drawStageBoxes(lastStageBoxes, lastStageFrameSize.width, lastStageFrameSize.height);
      renderDetectedStageList(lastStageBoxes);
    });

    const lead = document.createElement("span");
    lead.className = "studio-row-lead";
    lead.textContent = `#${order + 1}`;

    const main = document.createElement("div");
    main.className = "studio-row-main";
    const nameEl = document.createElement("span");
    nameEl.className = "studio-row-name";
    nameEl.textContent = item.name ?? item.cardId!;
    const subEl = document.createElement("span");
    subEl.className = "studio-row-sub";
    subEl.textContent = item.cardId!;
    main.append(nameEl, subEl);

    const tag = document.createElement("span");
    tag.className = "studio-state-tag";
    const isLowConf =
      typeof item.confidencePct === "number" &&
      item.confidencePct > 0 &&
      item.confidencePct < Math.round(LOW_CONFIDENCE_THRESHOLD * 100);
    if (isLowConf && item.state === "lock") {
      tag.dataset.state = "check";
      tag.textContent = `Check ${item.confidencePct}%`;
    } else {
      tag.dataset.state = item.state;
      tag.textContent = canonicalStateLabel(item.state);
    }

    btn.append(lead, main, tag);
    li.append(btn);
    detectedList.append(li);
  });
  updateExportButtonState();
}

function renderScrubberTicks(appearances: readonly CardAppearance[]): void {
  stageTicks.replaceChildren();
  const duration = effectiveVideoDuration();
  if (!(duration > 0) || appearances.length === 0) return;
  const rows = groupTimelineEntries(appearances);
  for (const row of rows) {
    if (row.tSec <= 0) continue;
    const pct = Math.max(0, Math.min(100, (row.tSec / duration) * 100));
    const tick = document.createElement("span");
    tick.className = "studio-scrubber-tick";
    tick.style.left = `${pct.toFixed(2)}%`;
    stageTicks.append(tick);
  }
}

function seekToAppearance(app: CardAppearance): void {
  const recorded = lastStateByCardId.get(app.cardId);
  const state = recorded?.state ?? "lock";
  const pct = app.bestScore > 0 ? Math.round(app.bestScore * 100) : null;
  showSelectedCardInfo({
    name: app.name ?? app.cardId,
    cardId: app.cardId,
    metaLine: pct ? `${app.cardId} · Match ${pct}% · ${formatShortTime(app.tFirstSec)}` : app.cardId,
    state,
  });

  if (mediaMode === "recorded-clip" && activeRecordedReplay) {
    seekHighlight = null;
    try {
      analyzeVideo.currentTime = Math.max(0, app.tFirstSec);
    } catch {
      // Video metadata not loaded yet.
    }
    syncRecordedFrameAtTime(app.tFirstSec, app.cardId);
    syncTransportUi();
    announce(`Jumped to ${app.name ?? app.cardId} at ${formatShortTime(app.tFirstSec)}.`);
    return;
  }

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
    syncTransportUi();
    announce(`Jumped to ${app.name ?? app.cardId} at ${formatShortTime(app.tFirstSec)}.`);
  }
}

function resetTimelineUi(): void {
  lastTimelineSignature = "";
  lastAppearances = [];
  lastStateByCardId.clear();
  decklistCountEl.textContent = "0";
  timelineList.replaceChildren();
  timelineList.hidden = true;
  timelineEmpty.hidden = false;
  decklistList.replaceChildren();
  decklistList.hidden = true;
  decklistEmpty.hidden = false;
  stageTicks.replaceChildren();
  exportNote.hidden = true;
  seekHighlight = null;
  updateExportButtonState();
}

function renderTimeline(appearances: readonly CardAppearance[]): void {
  lastAppearances = appearances;
  const sig = appearances
    .map((a) => `${a.cardId}|${a.tFirstSec.toFixed(2)}|${a.tLastSec.toFixed(2)}|${a.sightings}|${a.bestScore.toFixed(3)}`)
    .join(";");
  if (sig === lastTimelineSignature) return;
  lastTimelineSignature = sig;

  const timelineRows = groupTimelineEntries(appearances);
  const deckRows = groupDecklistEntries(appearances);
  decklistCountEl.textContent = String(deckRows.length);

  timelineList.replaceChildren();
  decklistList.replaceChildren();
  const hasItems = appearances.length > 0;
  timelineEmpty.hidden = hasItems;
  timelineList.hidden = !hasItems;
  decklistEmpty.hidden = hasItems;
  decklistList.hidden = !hasItems;

  for (const row of timelineRows) {
    const li = document.createElement("li");
    li.dataset.tSec = row.tSec.toFixed(2);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "studio-row-btn";

    const lead = document.createElement("span");
    lead.className = "studio-row-lead";
    lead.textContent = formatShortTime(row.tSec);

    const main = document.createElement("div");
    main.className = "studio-row-main";
    const nameEl = document.createElement("span");
    nameEl.className = "studio-row-name";
    const subEl = document.createElement("span");
    subEl.className = "studio-row-sub";

    if (row.kind === "opening") {
      nameEl.textContent = "On the table at the start";
      subEl.textContent = row.summaryNames;
      btn.addEventListener("click", () => {
        seekToAppearance(row.primary);
      });
      main.append(nameEl, subEl);
      btn.append(lead, main);
    } else {
      nameEl.textContent = row.appearance.name ?? row.appearance.cardId;
      subEl.textContent = row.appearance.cardId;
      btn.addEventListener("click", () => seekToAppearance(row.appearance));
      main.append(nameEl, subEl);
      if (row.lowConfidence) {
        const tag = document.createElement("span");
        tag.className = "studio-state-tag";
        tag.dataset.state = "check";
        tag.textContent = `Check ${Math.round(row.appearance.bestScore * 100)}%`;
        btn.append(lead, main, tag);
      } else {
        btn.append(lead, main);
      }
    }

    li.append(btn);
    timelineList.append(li);
  }

  for (const entry of deckRows) {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "studio-row-btn";
    btn.addEventListener("click", () => seekToAppearance(entry.appearance));

    const lead = document.createElement("span");
    lead.className = "studio-row-lead";
    lead.textContent = formatShortTime(entry.firstSec);

    const main = document.createElement("div");
    main.className = "studio-row-main";
    const nameEl = document.createElement("span");
    nameEl.className = "studio-row-name";
    nameEl.textContent = entry.name;
    const subEl = document.createElement("span");
    subEl.className = "studio-row-sub";
    subEl.textContent = `${entry.cardId} · ${entry.sightings} ${entry.sightings === 1 ? "frame" : "frames"}`;
    main.append(nameEl, subEl);

    if (entry.lowConfidence) {
      const tag = document.createElement("span");
      tag.className = "studio-state-tag";
      tag.dataset.state = "check";
      tag.textContent = `Check ${Math.round(entry.bestScore * 100)}%`;
      btn.append(lead, main, tag);
    } else {
      btn.append(lead, main);
    }

    li.append(btn);
    decklistList.append(li);
  }

  renderScrubberTicks(appearances);
  updateCurrentTimelineHighlight(analyzeVideo.currentTime || 0);
  updateExportButtonState();
}

function updateCurrentTimelineHighlight(tSec: number): void {
  const items = Array.from(timelineList.children) as HTMLLIElement[];
  if (items.length === 0) return;
  let activeIdx = 0;
  for (let i = 0; i < items.length; i += 1) {
    const itemT = Number(items[i]!.dataset.tSec ?? "0");
    if (itemT <= tSec + 0.15) activeIdx = i;
  }
  items.forEach((li, i) => {
    li.dataset.current = String(i === activeIdx);
  });
}

// ---- Custom Video Transport & Native Range Scrubber --------------------------

function effectiveVideoDuration(): number {
  const vidDur = analyzeVideo.duration;
  if (Number.isFinite(vidDur) && vidDur > 0) return vidDur;
  if (activeRecordedReplay && activeRecordedReplay.durationSec > 0) return activeRecordedReplay.durationSec;
  return 0;
}

function syncPlayPauseButton(): void {
  const playing = !analyzeVideo.paused && !analyzeVideo.ended;
  btnPlayPause.setAttribute("aria-label", playing ? "Pause" : "Play");
  icoPlay.toggleAttribute("hidden", playing);
  icoPause.toggleAttribute("hidden", !playing);
}

function syncTransportUi(): void {
  if (mediaMode !== "recorded-clip" && mediaMode !== "video") return;
  const dur = effectiveVideoDuration();
  const cur = Number.isFinite(analyzeVideo.currentTime) ? analyzeVideo.currentTime : 0;
  const curText = formatShortTime(cur);
  const durText = dur > 0 ? formatShortTime(dur) : "0:00";

  stageTimecodeCur.textContent = curText;
  stageTimecodeDur.textContent = ` / ${durText}`;
  const pct = dur > 0 ? Math.max(0, Math.min(100, (cur / dur) * 100)) : 0;
  if (!scrubberDragging) {
    stageScrubber.value = String(Math.round(pct * 10));
  }
  stageScrubber.style.setProperty("--slider-progress", `${pct.toFixed(2)}%`);
  stageScrubber.setAttribute("aria-valuetext", `${curText} of ${durText}`);
  syncPlayPauseButton();
  updateCurrentTimelineHighlight(cur);
}

btnPlayPause.addEventListener("click", () => {
  if (mediaMode !== "recorded-clip" && mediaMode !== "video") return;
  if (analyzeVideo.paused || analyzeVideo.ended) {
    if (analyzeVideo.ended) analyzeVideo.currentTime = 0;
    void analyzeVideo.play().catch(() => undefined);
  } else {
    analyzeVideo.pause();
  }
});

stageScrubber.addEventListener("pointerdown", () => {
  scrubberDragging = true;
});
stageScrubber.addEventListener("pointerup", () => {
  scrubberDragging = false;
});
stageScrubber.addEventListener("pointercancel", () => {
  scrubberDragging = false;
});

stageScrubber.addEventListener("input", () => {
  const dur = effectiveVideoDuration();
  const frac = Math.max(0, Math.min(1, Number(stageScrubber.value) / 1000));
  stageScrubber.style.setProperty("--slider-progress", `${(frac * 100).toFixed(2)}%`);
  if (dur > 0) {
    const targetSec = frac * dur;
    stageTimecodeCur.textContent = formatShortTime(targetSec);
    stageTimecodeDur.textContent = ` / ${formatShortTime(dur)}`;
    stageScrubber.setAttribute("aria-valuetext", `${formatShortTime(targetSec)} of ${formatShortTime(dur)}`);
    if (mediaMode === "video") {
      seekHighlight = null;
    }
    try {
      analyzeVideo.currentTime = targetSec;
    } catch {
      // Ignore seek before metadata.
    }
    if (mediaMode === "recorded-clip") {
      syncRecordedFrameAtTime(targetSec);
    }
  }
});

stageScrubber.addEventListener("change", () => {
  scrubberDragging = false;
  syncTransportUi();
});

// ---- Hover, Pointer & Click Interaction on Stage -----------------------------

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
  event.preventDefault();
  event.stopPropagation();
  selectedBoxIdx = hitIdx;
  seekHighlight = null;
  showSelectedCardInfo({
    name: hit.name ?? hit.cardId ?? "Unrecognized card",
    cardId: hit.cardId,
    metaLine: hit.metaLine,
    state: hit.state,
    sampleThumb: hit.sampleThumb,
    landscape: hit.landscape,
  });
  drawStageBoxes(lastStageBoxes, lastStageFrameSize.width, lastStageFrameSize.height);
  renderDetectedStageList(lastStageBoxes);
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
      sampleThumb: sel.sampleThumb,
      landscape: sel.landscape,
    });
  } else if (!seekHighlight && lastStageBoxes.length === 0) {
    resetSelectedCard();
  }
});

toggleAllBoxes.addEventListener("change", () => {
  syncOutlineToggles(toggleAllBoxes.checked);
  if (lastStageFrameSize) drawStageBoxes(lastStageBoxes, lastStageFrameSize.width, lastStageFrameSize.height);
});

toggleAllBoxesAlt.addEventListener("change", () => {
  syncOutlineToggles(toggleAllBoxesAlt.checked);
  if (lastStageFrameSize) drawStageBoxes(lastStageBoxes, lastStageFrameSize.width, lastStageFrameSize.height);
});

// ---- Video Loop & Recorded Sample Sync ---------------------------------------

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

function syncRecordedFrameAtTime(tSec: number, preferCardId?: string): void {
  if (mediaMode !== "recorded-clip" || !activeRecordedReplay) return;
  const frame = findReplayFrameAtTime(activeRecordedReplay.frames, tSec);
  if (!frame) return;
  const frameIdx = activeRecordedReplay.frames.indexOf(frame);
  if (frameIdx === lastRecordedFrameIdx && !preferCardId) return;
  lastRecordedFrameIdx = frameIdx;

  const w = analyzeVideo.videoWidth || activeRecordedReplay.frameWidth || 1280;
  const h = analyzeVideo.videoHeight || activeRecordedReplay.frameHeight || 720;
  lastStageFrameSize = { width: w, height: h };
  const built = stageBoxesFromRecordedFrame(activeRecordedReplay, frameIdx, w, h);
  lastRawStageBoxes = [];
  lastStageBoxes = built.boxes;
  lastHandPolys = built.hands;
  for (const item of lastStageBoxes) {
    if (item.cardId && item.state !== "hand") {
      lastStateByCardId.set(item.cardId, { state: item.state, tiltDeg: item.tiltDeg });
    }
  }
  if (preferCardId) {
    selectedCardId = preferCardId;
  }
  selectedBoxIdx = reconcileSelectedBoxIndex(lastStageBoxes, selectedCardId);
  if (selectedBoxIdx !== null) {
    const sel = lastStageBoxes[selectedBoxIdx]!;
    showSelectedCardInfo({
      name: sel.name ?? sel.cardId!,
      cardId: sel.cardId,
      metaLine: sel.metaLine,
      state: sel.state,
    });
  } else if (!preferCardId && selectedCardId === null) {
    const first = lastStageBoxes.findIndex((b) => b.cardId !== null);
    if (first >= 0) {
      selectedBoxIdx = first;
      const sel = lastStageBoxes[first]!;
      showSelectedCardInfo({
        name: sel.name ?? sel.cardId!,
        cardId: sel.cardId,
        metaLine: sel.metaLine,
        state: sel.state,
      });
    }
  }
  syncHoverAtLastPointer({ skipDraw: true });
  drawStageBoxes(lastStageBoxes, w, h);
  renderDetectedStageList(lastStageBoxes);
}

analyzeVideo.addEventListener("timeupdate", () => {
  if (mediaMode === "recorded-clip") {
    syncRecordedFrameAtTime(analyzeVideo.currentTime || 0);
    syncTransportUi();
  } else if (mediaMode === "video") {
    syncTransportUi();
  }
});

analyzeVideo.addEventListener("loadedmetadata", () => {
  if (mediaMode === "recorded-clip") {
    syncRecordedFrameAtTime(analyzeVideo.currentTime || 0);
    renderScrubberTicks(lastAppearances);
    syncTransportUi();
  } else if (mediaMode === "video") {
    syncTransportUi();
  }
});

analyzeVideo.addEventListener("seeked", () => {
  if (mediaMode === "recorded-clip") {
    syncRecordedFrameAtTime(analyzeVideo.currentTime || 0);
    syncTransportUi();
    return;
  }
  if (mediaMode !== "video") return;
  syncTransportUi();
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
  syncPlayPauseButton();
  if (mediaMode !== "video" && mediaMode !== "webcam") return;
  if (seekHighlight) {
    seekHighlight = null;
    if (lastStageFrameSize) drawStageBoxes(lastStageBoxes, lastStageFrameSize.width, lastStageFrameSize.height);
  }
  startVideoLoop();
});

analyzeVideo.addEventListener("pause", () => {
  syncPlayPauseButton();
  if (mediaMode === "video" || mediaMode === "webcam") stopLoop();
});

analyzeVideo.addEventListener("ended", () => {
  syncPlayPauseButton();
  if (mediaMode === "video" || mediaMode === "webcam") stopLoop();
});

function stopMedia(): void {
  engineLoadToken += 1;
  webcamStartToken += 1;
  stopLoop();
  hideStageLoading();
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
  activeRecordedReplay = null;
  lastRecordedFrameIdx = -1;
  activeMediaFilename = "";
  webcamPaused = false;
  hoveredBoxIdx = null;
  selectedBoxIdx = null;
  selectedCardId = null;
  seekHighlight = null;
  lastRawStageBoxes = [];
  lastStageBoxes = [];
  lastHandPolys = [];
  lastStageFrameSize = null;
  analyzeStage.dataset.liveFrames = "0";
  analyzeStage.dataset.liveBoxes = "0";
  clearCanvas();
  renderDetectedStageList([]);
  resetSelectedCard();
  resetTimelineUi();
  btnWebcamPause.hidden = true;
  btnWebcamMirror.hidden = true;
  btnWebcamStop.hidden = true;
  stageTransport.hidden = true;
  stageMediaBar.hidden = true;
  stageCaption.hidden = true;
  stageChip.hidden = true;
  btnRunLive.hidden = true;
  btnAnalyzeClear.hidden = true;
}

// ---- Sample Loading (0 MB Recorded Replay First, Still Fallback, Live Re-run) -

async function fetchSampleReplay(key: RemoteGameKey, url: string): Promise<SampleReplayData | null> {
  const cached = sampleReplayCache.get(key);
  if (cached) return cached;
  try {
    const resp = await fetch(url, { credentials: "omit", referrerPolicy: "no-referrer" });
    if (!resp.ok) return null;
    const parsed = parseSampleReplay(await resp.json(), ALLOWED_ART_HOSTS);
    if (parsed) sampleReplayCache.set(key, parsed);
    return parsed;
  } catch {
    return null;
  }
}

async function openBestSampleForGame(key: RemoteGameKey): Promise<void> {
  const sample = activeSampleGames.get(key);
  if (!sample) {
    syncSourceControls();
    syncEmptyOverlays();
    return;
  }
  if (sample.sampleClip && sample.sampleReplay) {
    const status = await openRecordedSampleClip(key);
    if (status === "opened" || status === "stale") return;
    if (panelAnalyze.hidden || gameSelect.value !== key || sourceMode !== "sample") {
      return;
    }
  }
  if (sample.still) {
    openSamplePhoto(key);
    return;
  }
  syncSourceControls();
  syncEmptyOverlays();
}

async function openRecordedSampleClip(key: RemoteGameKey): Promise<"opened" | "stale" | "missing"> {
  const sample = activeSampleGames.get(key);
  const clipUrl = sample?.sampleClip ? safeMediaUrl(sample.sampleClip) : null;
  const replayUrl = sample?.sampleReplay ? safeMediaUrl(sample.sampleReplay) : null;
  if (!sample || !clipUrl || !replayUrl) return "missing";

  showError(analyzeError, null);
  stopMedia();
  const token = engineLoadToken;
  const replay = await fetchSampleReplay(key, replayUrl);
  if (
    token !== engineLoadToken ||
    panelAnalyze.hidden ||
    gameSelect.value !== key ||
    sourceMode !== "sample"
  ) {
    return "stale";
  }
  if (!replay) return "missing";

  mediaMode = "recorded-clip";
  activeSampleKey = key;
  activeRecordedReplay = replay;
  lastRecordedFrameIdx = -1;
  gameSelect.value = key;
  lastRealGameValue = key;

  syncSourceControls();
  syncEmptyOverlays();
  setResultTab("timeline");
  syncResultChromeForMedia();

  setStageChip("ready", "Recorded sample · plays instantly");
  stageTransport.hidden = false;
  stageMediaBar.hidden = true;
  stageCaption.hidden = false;
  const durLabel = formatShortTime(replay.durationSec);
  const captionDetail = document.createElement("span");
  captionDetail.className = "studio-lg-only";
  captionDetail.textContent = " · each mark on the bar is a card's first appearance";
  stageCaptionText.replaceChildren(`Sample match · ${durLabel}`, captionDetail);
  btnRunLive.hidden = false;
  btnAnalyzeClear.hidden = true;

  renderTimeline(replay.appearances);
  syncRecordedFrameAtTime(0);

  analyzeVideo.onerror = () => {
    if (token !== engineLoadToken || mediaMode !== "recorded-clip" || activeSampleKey !== key) return;
    showError(analyzeError, "Could not load the sample video clip.");
  };
  analyzeVideo.preload = "auto";
  analyzeVideo.src = clipUrl;
  analyzeVideo.controls = false;
  analyzeVideo.muted = true;
  analyzeVideo.playsInline = true;
  analyzeVideo.loop = false;
  analyzeVideo.dataset.mirror = "false";
  analyzeVideo.hidden = false;
  syncTransportUi();

  if (!reducedMotionMql.matches) {
    void analyzeVideo.play().catch(() => {
      syncPlayPauseButton();
    });
  }
  return "opened";
}

function openSamplePhoto(key: RemoteGameKey): void {
  const sample = activeSampleGames.get(key);
  if (!sample) return;
  showError(analyzeError, null);
  stopMedia();
  mediaMode = "sample-photo";
  activeSampleKey = key;
  gameSelect.value = key;
  lastRealGameValue = key;

  syncSourceControls();
  syncEmptyOverlays();
  setResultTab("onscreen");
  syncResultChromeForMedia();

  setStageChip("ready", "Recorded sample · no download");
  stageTransport.hidden = true;
  stageMediaBar.hidden = false;
  stageCaption.hidden = false;
  stageCaptionText.textContent = `Sample photo · ${sample.label} · hover or tap any card`;
  btnRunLive.hidden = false;
  btnAnalyzeClear.hidden = true;

  const renderSample = () => {
    if (mediaMode !== "sample-photo" || activeSampleKey !== key) return;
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
        sampleThumb: sel.sampleThumb,
        landscape: sel.landscape,
      });
    }
  };

  analyzeImg.onload = renderSample;
  analyzeImg.onerror = () => {
    if (mediaMode !== "sample-photo" || activeSampleKey !== key) return;
    showError(analyzeError, "Could not load the sample frame.");
    setStageChip("error", "Sample unavailable");
  };
  analyzeImg.src = sample.still;
  analyzeImg.hidden = false;
  if (analyzeImg.complete && analyzeImg.naturalWidth > 0) renderSample();
}

function updateLiveStageChip(ep: string): void {
  const isGpu = ep.toLowerCase() === "webgpu";
  if (mediaMode === "webcam") {
    setStageChip("ready", isGpu ? "Live webcam · WebGPU" : "Live webcam · CPU");
  } else if (mediaMode === "video") {
    setStageChip("ready", isGpu ? "Live · WebGPU" : "Live · CPU (slower on this device)");
  } else if (mediaMode === "image") {
    setStageChip("ready", isGpu ? "Live · WebGPU" : "Live · CPU");
  }
}

function openLiveSampleClip(key: RemoteGameKey): void {
  const sample = activeSampleGames.get(key);
  const clipUrl = sample?.sampleClip ? safeMediaUrl(sample.sampleClip) : null;
  if (!sample || !clipUrl) return;
  showError(analyzeError, null);
  stopMedia();
  const token = engineLoadToken;
  let clipFailed = false;
  mediaMode = "video";
  activeSampleKey = key;
  activeMediaFilename = `${sample.label} sample clip`;
  gameSelect.value = key;
  lastRealGameValue = key;

  syncSourceControls();
  syncEmptyOverlays();
  setResultTab("timeline");
  syncResultChromeForMedia();

  stageTransport.hidden = false;
  stageMediaBar.hidden = true;
  stageCaption.hidden = false;
  stageCaptionText.textContent = `Live run · ${sample.label} sample clip`;
  btnRunLive.hidden = true;
  btnAnalyzeClear.hidden = false;
  btnAnalyzeClear.textContent = "Back to recorded sample";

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
    hideStageLoading();
    setStageChip("error", "Sample clip unavailable");
    showError(analyzeError, "Could not load or decode the sample video clip.");
  };

  analyzeVideo.addEventListener(
    "loadedmetadata",
    () => {
      if (!isClipActive()) return;
      syncTransportUi();
      void ensureActiveEngine(
        `${sample.label} sample clip starts playing with live recognition as soon as this finishes.`,
        key,
      )
        .then((meta) => {
          if (!meta || !isClipActive()) return;
          updateLiveStageChip(meta.ep);
          void analyzeVideo.play().catch(() => {
            syncPlayPauseButton();
          });
        })
        .catch((err) => {
          if (!isClipActive()) return;
          setStageChip("error", "Could not load models");
          showError(analyzeError, err instanceof Error ? err.message : String(err));
        });
    },
    { once: true },
  );

  analyzeVideo.preload = "auto";
  analyzeVideo.src = clipUrl;
  analyzeVideo.controls = false;
  analyzeVideo.muted = true;
  analyzeVideo.playsInline = true;
  analyzeVideo.loop = false;
  analyzeVideo.dataset.mirror = "false";
  analyzeVideo.hidden = false;
}

btnRunLive.addEventListener("click", () => {
  const key = activeSampleKey;
  if (!key) return;
  if (mediaMode === "recorded-clip") {
    openLiveSampleClip(key);
    return;
  }
  if (mediaMode === "sample-photo" && analyzeImg.naturalWidth > 0) {
    mediaMode = "image";
    activeMediaFilename = `${REMOTE_GAMES[key].label} sample photo`;
    stageCaptionText.textContent = `Live check · ${activeMediaFilename}`;
    btnRunLive.hidden = true;
    btnAnalyzeClear.hidden = false;
    btnAnalyzeClear.textContent = "Back to recorded sample";
    syncResultChromeForMedia();
    void analyzeCurrentImage(key);
  }
});

// ---- Optional Decklist Boost (Inside Decklist Tab) ---------------------------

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

// ---- Worker Inference Calls --------------------------------------------------

async function analyzeCurrentImage(restoreSampleOnCancel: RemoteGameKey | null = null): Promise<void> {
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

    const needsLoad = !activeEngineMeta || activeEngineMeta.key !== choice;
    if (needsLoad) {
      loadingCancelRestoreSample = restoreSampleOnCancel;
      showStageLoading(
        modelsLoadedOnce ? `Loading ${currentGameLabel()}` : "Getting the card recognizer",
        `${activeMediaFilename || "Your photo"} will be analyzed as soon as this finishes.`,
        modelsLoadedOnce ? `Loading ${currentGameLabel()} card index...` : "Starting download (~31 MB one time)...",
        modelsLoadedOnce ? 35 : 8,
      );
      setStageChip("busy", "Loading recognizer...");
    } else {
      setStageChip("busy", "Recognizing cards...");
    }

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
      (message, loadedBytes, totalBytes) => {
        if (token === engineLoadToken && gameSelect.value === choice && mediaMode === "image") {
          updateStageLoadingProgress(message, loadedBytes, totalBytes);
        }
      },
    );
    if (token !== engineLoadToken || gameSelect.value !== choice || mediaMode !== "image") return;
    hideStageLoading();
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
      });
    } else {
      resetSelectedCard();
    }
    drawStageBoxes(lastStageBoxes, reply.frameWidth, reply.frameHeight);
    renderDetectedStageList(lastStageBoxes);
    updateLiveStageChip(reply.summary.ep);
    announce(`${reply.hits} card${reply.hits === 1 ? "" : "s"} recognized.`);
  } catch (err) {
    if (token !== engineLoadToken || gameSelect.value !== choice || mediaMode !== "image") return;
    hideStageLoading();
    setStageChip("error", "Analysis failed");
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
      (message, loadedBytes, totalBytes) => {
        if (token === engineLoadToken && gameSelect.value === choice && mediaMode === modeAtStart) {
          updateStageLoadingProgress(message, loadedBytes, totalBytes);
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
    updateLiveStageChip(reply.summary.ep);

    if (reply.analysisUpdated && reply.stageBoxes) {
      analyzeStage.dataset.liveFrames = String(Number(analyzeStage.dataset.liveFrames || "0") + 1);
      analyzeStage.dataset.liveBoxes = String(reply.stageBoxes.length);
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
      if (selectedBoxIdx === null && hoveredBoxIdx === null && selectedCardId === null) {
        const firstRecognized = lastStageBoxes.find((b) => b.cardId !== null);
        if (firstRecognized) {
          showSelectedCardInfo({
            name: firstRecognized.name ?? firstRecognized.cardId!,
            cardId: firstRecognized.cardId,
            metaLine: firstRecognized.metaLine,
            state: firstRecognized.state,
          });
        }
      }
    }
    renderTimeline(reply.appearances);
  } catch (err) {
    if (token !== engineLoadToken || gameSelect.value !== choice || mediaMode !== modeAtStart) return;
    setStageChip("error", "Frame analysis interrupted");
    showError(analyzeError, err instanceof Error ? err.message : String(err));
  } finally {
    analyzeInFlight = false;
  }
}

// ---- User Media Upload, Paste & Webcam ---------------------------------------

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
  if (gameSelect.value === OPEN_LOCAL_FOLDER_VALUE) {
    gameSelect.value = lastRealGameValue;
  }
  stopMedia();
  const resolved = safeMediaMime(file);
  if (!resolved) {
    showError(analyzeError, "Unsupported file format. Choose a PNG, JPEG, WebP, MP4, WebM, or MOV file.");
    syncSourceControls();
    syncEmptyOverlays();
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
  activeMediaFilename = file.name || "Pasted screenshot";
  sourceMode = "upload";

  if (resolved.kind === "video") {
    const token = engineLoadToken;
    mediaMode = "video";
    syncSourceControls();
    syncEmptyOverlays();
    setResultTab("timeline");
    syncResultChromeForMedia();

    stageTransport.hidden = false;
    stageMediaBar.hidden = true;
    stageCaption.hidden = false;
    stageCaptionText.textContent = `${activeMediaFilename} · click any timestamp to jump`;
    btnRunLive.hidden = true;
    btnAnalyzeClear.hidden = false;
    btnAnalyzeClear.textContent = "Remove file";

    analyzeVideo.src = mediaObjectUrl;
    analyzeVideo.controls = false;
    analyzeVideo.muted = true;
    analyzeVideo.playsInline = true;
    analyzeVideo.loop = false;
    analyzeVideo.hidden = false;
    analyzeVideo.dataset.mirror = "false";
    analyzeVideo.addEventListener(
      "loadedmetadata",
      () => {
        if (token !== engineLoadToken || mediaMode !== "video") return;
        syncTransportUi();
        void ensureActiveEngine(`${activeMediaFilename} starts playing with live recognition as soon as this finishes.`)
          .then((meta) => {
            if (!meta || token !== engineLoadToken || mediaMode !== "video") return;
            updateLiveStageChip(meta.ep);
            void analyzeVideo.play().catch(() => {
              syncPlayPauseButton();
            });
          })
          .catch((err) => {
            if (token !== engineLoadToken || mediaMode !== "video") return;
            setStageChip("error", "Could not load models");
            showError(analyzeError, err instanceof Error ? err.message : String(err));
          });
      },
      { once: true },
    );
  } else {
    mediaMode = "image";
    syncSourceControls();
    syncEmptyOverlays();
    setResultTab("onscreen");
    syncResultChromeForMedia();

    stageTransport.hidden = true;
    stageMediaBar.hidden = false;
    stageCaption.hidden = false;
    stageCaptionText.textContent = `${activeMediaFilename} · hover or tap any card`;
    btnRunLive.hidden = true;
    btnAnalyzeClear.hidden = false;
    btnAnalyzeClear.textContent = "Remove file";

    analyzeImg.onload = () => void analyzeCurrentImage();
    analyzeImg.onerror = () => {
      showError(analyzeError, "Could not decode that image file.");
      setStageChip("error", "Image unreadable");
    };
    analyzeImg.src = mediaObjectUrl;
    analyzeImg.hidden = false;
  }
}

async function startWebcam(): Promise<void> {
  showError(analyzeError, null);
  if (gameSelect.value === OPEN_LOCAL_FOLDER_VALUE) {
    gameSelect.value = lastRealGameValue;
  }
  if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
    showError(analyzeError, "Webcam access is unavailable in this browser or context. Drop a photo or clip instead.");
    return;
  }
  stopMedia();
  sourceMode = "webcam";
  syncSourceControls();
  const startToken = ++webcamStartToken;
  setStageChip("busy", "Requesting camera...");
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
    syncEmptyOverlays();
    setResultTab("timeline");
    syncResultChromeForMedia();

    stageTransport.hidden = true;
    stageMediaBar.hidden = false;
    btnWebcamPause.hidden = false;
    btnWebcamPause.textContent = "Pause";
    btnWebcamMirror.hidden = false;
    btnWebcamMirror.setAttribute("aria-pressed", "false");
    btnWebcamStop.hidden = false;
    stageCaption.hidden = false;
    stageCaptionText.textContent = "Live webcam · cards appear in Timeline and Decklist as you play";
    btnRunLive.hidden = true;
    btnAnalyzeClear.hidden = true;

    const meta = await ensureActiveEngine("Live webcam recognition starts as soon as this finishes.");
    if (!meta || startToken !== webcamStartToken || panelAnalyze.hidden) return;
    updateLiveStageChip(meta.ep);
    startVideoLoop();
  } catch (err) {
    if (startToken !== webcamStartToken) return;
    stopMedia();
    syncEmptyOverlays();
    const isDenied = err instanceof DOMException && (err.name === "NotAllowedError" || err.name === "PermissionDeniedError");
    showError(
      analyzeError,
      isDenied
        ? "Camera permission was denied. Allow camera access in your browser settings or drop an image or video clip instead."
        : "Could not start the webcam. Check that a camera is connected and not in use by another app.",
    );
  }
}

btnWebcamStart.addEventListener("click", () => void startWebcam());

btnWebcamPause.addEventListener("click", () => {
  webcamPaused = !webcamPaused;
  btnWebcamPause.textContent = webcamPaused ? "Resume" : "Pause";
  if (webcamPaused) {
    stopLoop();
    analyzeVideo.pause();
    setStageChip("ready", "Webcam paused");
  } else {
    void analyzeVideo.play().catch(() => {});
    updateLiveStageChip(activeEngineMeta?.ep ?? "webgpu");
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
  syncSourceControls();
  syncEmptyOverlays();
  announce("Webcam stopped.");
});

btnAnalyzeClear.addEventListener("click", () => {
  const sampleKey = activeSampleKey;
  webcamStartToken += 1;
  stopMedia();
  if (sampleKey && activeSampleGames.has(sampleKey) && sourceMode === "sample") {
    void openBestSampleForGame(sampleKey);
    return;
  }
  syncSourceControls();
  syncEmptyOverlays();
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
      openMediaFile(new File([new Uint8Array(buf)], "pasted-screenshot.png", { type: safeMime }));
    });
  }
});

// ---- Exports: YouTube Timestamps / Card List, CSV, Replay JSON ---------------

let exportNoteTimer: number | null = null;
function showExportNote(text: string): void {
  exportNote.textContent = text;
  exportNote.hidden = false;
  if (exportNoteTimer !== null) window.clearTimeout(exportNoteTimer);
  exportNoteTimer = window.setTimeout(() => {
    exportNote.hidden = true;
    exportNoteTimer = null;
  }, 2600);
}

btnCopyPrimary.addEventListener("click", async () => {
  if (isPhotoMode()) {
    const text = formatCardListText(lastStageBoxes);
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      const count = text.split("\n").length;
      showExportNote(`Copied ${count} card${count === 1 ? "" : "s"} to clipboard.`);
    } catch {
      showExportNote("Could not access clipboard.");
    }
    return;
  }

  const text = formatYoutubeTimestamps(lastAppearances);
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    const count = text.split("\n").length;
    showExportNote(`Copied ${count} YouTube timestamp line${count === 1 ? "" : "s"}.`);
  } catch {
    showExportNote("Could not access clipboard.");
  }
});

btnExportCsv.addEventListener("click", () => {
  if (isPhotoMode()) {
    const recognized = lastStageBoxes.filter((b) => b.cardId !== null);
    if (recognized.length === 0) return;
    const rows = [
      ["card_id", "card_name", "state"].join(","),
      ...recognized.map((b) => [csvCell(b.cardId!), csvCell(b.name ?? b.cardId!), canonicalStateLabel(b.state)].join(",")),
    ];
    downloadBlob(new Blob([`${rows.join("\n")}\n`], { type: "text/csv;charset=utf-8" }), "tabletopcv-cards.csv");
    showExportNote("Downloaded card list CSV.");
    return;
  }

  const entries = groupDecklistEntries(lastAppearances);
  if (entries.length === 0) return;
  const rows = [
    ["card_id", "card_name", "appearances", "first_seen", "best_score"].join(","),
    ...entries.map((entry) =>
      [
        csvCell(entry.cardId),
        csvCell(entry.name),
        String(entry.sightings),
        formatTimestamp(entry.firstSec),
        entry.bestScore.toFixed(4),
      ].join(","),
    ),
  ];
  downloadBlob(new Blob([`${rows.join("\n")}\n`], { type: "text/csv;charset=utf-8" }), "tabletopcv-decklist.csv");
  showExportNote("Downloaded decklist CSV.");
});

btnExportJson.addEventListener("click", () => {
  if (isPhotoMode()) {
    const recognized = lastStageBoxes.filter((b) => b.cardId !== null);
    if (recognized.length === 0) return;
    const payload = {
      game: currentGameLabel(),
      generatedAt: new Date().toISOString(),
      cards: recognized.map((b) => ({
        cardId: b.cardId,
        name: b.name,
        state: canonicalStateLabel(b.state),
        ...(typeof b.confidencePct === "number" ? { matchPct: b.confidencePct } : {}),
      })),
    };
    downloadBlob(new Blob([`${JSON.stringify(payload, null, 2)}\n`], { type: "application/json" }), "tabletopcv-frame.json");
    showExportNote("Downloaded frame JSON.");
    return;
  }

  if (lastAppearances.length === 0) return;
  const payload = {
    game: activeEngineMeta?.label ?? currentGameLabel(),
    generatedAt: new Date().toISOString(),
    appearances: lastAppearances.map((a) => ({
      cardId: a.cardId,
      name: a.name,
      tFirstSec: Number(a.tFirstSec.toFixed(2)),
      tLastSec: Number(a.tLastSec.toFixed(2)),
      sightings: a.sightings,
      bestScore: Number(a.bestScore.toFixed(4)),
    })),
  };
  downloadBlob(new Blob([`${JSON.stringify(payload, null, 2)}\n`], { type: "application/json" }), "tabletopcv-replay.json");
  showExportNote("Downloaded replay JSON.");
});

// ---- Build a Game Pack Mode (#build) -----------------------------------------

function syncBuildButtonLabel(): void {
  btnBuildPack.disabled = queuedCards.length === 0 || buildingPack;
  if (buildingPack) {
    btnBuildPack.textContent = "Building pack...";
  } else if (queuedCards.length === 0) {
    btnBuildPack.textContent = "Add card images to build";
  } else {
    btnBuildPack.textContent = `Build Pack (${queuedCards.length} card${queuedCards.length === 1 ? "" : "s"})`;
  }
}

function renderQueuedCards(): void {
  queuedCount.textContent = String(queuedCards.length);
  syncBuildButtonLabel();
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
  syncBuildButtonLabel();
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
  lastRealGameValue = "built";
  sourceMode = "upload";
  activeEngineMeta = null;
  resetDecklistBoost();
  setStudioView("analyze", true, { suppressAutoSample: true });
  try {
    const meta = await ensureActiveEngine("Preparing your custom pack for local recognition...");
    if (!meta || token !== engineLoadToken || gameSelect.value !== "built") return;
    if (mediaMode === "image") await analyzeCurrentImage();
  } catch (err) {
    if (token !== engineLoadToken || gameSelect.value !== "built") return;
    showError(analyzeError, err instanceof Error ? err.message : String(err));
  }
});

// ---- Sample Manifest Boot ----------------------------------------------------

async function loadSampleManifest(): Promise<void> {
  try {
    const resp = await fetch("/media/manifest.json", { credentials: "omit", referrerPolicy: "no-referrer" });
    if (!resp.ok) {
      syncSourceControls();
      syncEmptyOverlays();
      return;
    }
    const raw = (await resp.json()) as { games?: Array<Record<string, unknown>> };
    if (!Array.isArray(raw?.games)) {
      syncSourceControls();
      syncEmptyOverlays();
      return;
    }

    const parsed = new Map<RemoteGameKey, SampleGameEntry>();
    for (const g of raw.games) {
      const id = typeof g.id === "string" ? g.id : "";
      if (!isRemoteGame(id)) continue;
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
      parsed.set(id, {
        id,
        label: typeof g.label === "string" && g.label.trim() ? g.label.trim() : REMOTE_GAMES[id].label,
        still,
        sampleClip: safeMediaUrl(g.sampleClip),
        sampleReplay: safeMediaUrl(g.sampleReplay),
        width: typeof g.width === "number" && g.width > 0 ? g.width : 1600,
        height: typeof g.height === "number" && g.height > 0 ? g.height : 900,
        defaultCard: typeof g.defaultCard === "number" ? g.defaultCard : 0,
        hands,
        cards,
        thumbsById,
      });
    }
    activeSampleGames = parsed;
    syncSourceControls();
    if (!panelAnalyze.hidden && mediaMode === "none") {
      const requested = isRemoteGame(gameSelect.value) ? gameSelect.value : null;
      if (requested && activeSampleGames.has(requested)) {
        sourceMode = "sample";
        syncSourceControls();
        await openBestSampleForGame(requested);
      } else {
        // Preserve explicit ?game= (e.g., MTG / Lorcana from /packs/) cleanly without overriding to Riftbound.
        if (!resolvedGameParam && activeSampleGames.has("riftbound")) {
          gameSelect.value = "riftbound";
          lastRealGameValue = "riftbound";
          sourceMode = "sample";
          syncSourceControls();
          await openBestSampleForGame("riftbound");
        } else {
          sourceMode = "upload";
          syncSourceControls();
          syncEmptyOverlays();
        }
      }
    }
  } catch {
    syncSourceControls();
    syncEmptyOverlays();
  }
}

// Apply initial ?game= query parameter aliases and #build deep-link.
const initialGameParam = new URLSearchParams(window.location.search).get("game")?.trim().toLowerCase() ?? "";
const resolvedGameParam = Object.hasOwn(GAME_ALIASES, initialGameParam) ? GAME_ALIASES[initialGameParam] : undefined;
if (resolvedGameParam) {
  gameSelect.value = resolvedGameParam;
  lastRealGameValue = resolvedGameParam;
}
syncBuildButtonLabel();
if (location.hash === "#build") {
  setStudioView("build", false);
} else {
  syncSourceControls();
  syncEmptyOverlays();
}
void loadSampleManifest();
