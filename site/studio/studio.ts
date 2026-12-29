// SPDX-License-Identifier: Apache-2.0
// TabletopCV Studio (/studio/): 100% browser-local Analyze + No-Code Game Pack Builder.
// Reuses `@tabletopcv/core` modules and the shared chunked ONNX Runtime WebGPU/WASM assets at /lib/.
// Zero images, card art, or video frames ever leave the user's device.

import { type EmbeddingBank, parseBankBinary } from "../../browser/src/bank.js";
import {
  buildBrowserPack,
  type BrowserPackItem,
  type BuiltBrowserPack,
} from "../../browser/src/bank-writer.js";
import { BoardGraph, type BoardStepResult, type TrackSnapshot } from "../../browser/src/board-graph.js";
import { type Point, type Quad } from "../../browser/src/boxes.js";
import { analysisSize } from "../../browser/src/capture.js";
import { HAND_CLASS } from "../../browser/src/detector/decode.js";
import { Detector, type DetectorSettings, type Frame } from "../../browser/src/detector/detector.js";
import { pointInQuad, quadTiltDeg } from "../../browser/src/detector/quad.js";
import { Embedder, type EmbedderSettings } from "../../browser/src/embedder.js";
import { groupsByKey } from "../../browser/src/identity.js";
import { createModelSessionCache } from "../../browser/src/load.js";
import { configureOrt } from "../../browser/src/ort.js";
import {
  PACK_LIMITS,
  type PackArtTemplate,
  packArtOrigin,
  resolvePackCardArtUrl,
  UNIVERSAL_MODEL_PROFILE,
  validatePackBankBytes,
  validatePackCatalog,
  validatePackManifest,
} from "../../browser/src/pack.js";
import { type BoxResult, type FrameAnalysis, Pipeline } from "../../browser/src/pipeline.js";
import {
  type CatalogCard,
  externalIdsError,
  parseCatalog,
  sha256HexWebCrypto,
} from "../../browser/src/release.js";
import { type CardAppearance, CardAppearanceScanner } from "../../browser/src/scanner.js";
import { spatialShapeMismatch } from "../../browser/src/spatial/index.js";
import { LazyRangeSpatialIndex } from "../../browser/src/spatial/range-index.js";
import { DEFAULT_SPATIAL_CONFIG, SpatialStage } from "../../browser/src/spatial/stage.js";

// Pinned Hugging Face revisions for Pack v1 manifests and shared universal v0.24 weights.
const DEMO_V024_PACKS_BASE =
  "https://huggingface.co/ryangdev/tabletopcv-demo-v024/resolve/de6086b95bb3ae8a9694f13c9f06a671f8488b65";
const DEMO_V024_DATA_BASE =
  "https://huggingface.co/ryangdev/tabletopcv-demo-v024/resolve/40a58427f550b7c4d24fb1046281cca4423d9730";
const DEMO_V020_BASE =
  "https://huggingface.co/ryangdev/tabletopcv-demo-v020/resolve/12628bdd2afaabbb43f75ffc53c80ad9a2af3928";

const V024_MODEL_PROFILE = "universal-v0.24" as const;
const DECKLIST_BOOST_DELTA = 0.06;

const REMOTE_GAMES = {
  riftbound: {
    label: "Riftbound",
    packUrl: `${DEMO_V024_PACKS_BASE}/riftbound-pack.json`,
  },
  pokemon: {
    label: "Pokémon TCG",
    packUrl: `${DEMO_V024_PACKS_BASE}/pokemon-pack.json`,
  },
  mtg: {
    label: "Magic: The Gathering",
    packUrl: `${DEMO_V024_PACKS_BASE}/mtg-pack.json`,
  },
  lorcana: {
    label: "Disney Lorcana",
    packUrl: `${DEMO_V024_PACKS_BASE}/lorcana-pack.json`,
  },
  onepiece: {
    label: "One Piece",
    packUrl: `${DEMO_V024_PACKS_BASE}/onepiece-pack.json`,
  },
  yugioh: {
    label: "Yu-Gi-Oh!",
    packUrl: `${DEMO_V024_PACKS_BASE}/yugioh-pack.json`,
  },
} as const;

type RemoteGameKey = keyof typeof REMOTE_GAMES;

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

const PINNED_DETECTOR = {
  url: `${DEMO_V024_DATA_BASE}/detector.onnx`,
  sha256: "ff70a77cf4422baf2eff77f7d927f8315b116185003079d4ed58286451c32f03",
  bytes: 9_117_668,
  settings: {
    inputName: "images",
    outputName: "output",
    letterbox: { width: 960, height: 544, pad: 114 },
    anchors: 10710,
    classes: ["face", "back", "hand"],
    decode: { threshold: 0.3, nmsIou: 0.45, maxProposals: 80, handThreshold: 0.55 },
    faceClass: 0,
    minCropPx: 24,
    quadOutput: true,
    handClass: 2,
  } satisfies DetectorSettings,
};

interface RecognizerSpec {
  readonly profile: string;
  readonly url: string;
  readonly id: string;
  readonly sha256: string;
  readonly bytes: number;
  readonly settings: EmbedderSettings;
}

const PINNED_RECOGNIZER: RecognizerSpec = {
  profile: V024_MODEL_PROFILE,
  url: `${DEMO_V024_DATA_BASE}/recognizer.onnx`,
  id: "univ-occ-v4b-soup50-dinov2-s",
  sha256: "705cf597f61d9723bd7d7271cd9834b684119fbf9d1bd318743b1eb6fe4391f8",
  bytes: 22_331_558,
  settings: {
    inputName: "image",
    outputName: "embedding",
    inputSize: 224,
    dim: 256,
  },
};

const LEGACY_RECOGNIZER_V020: RecognizerSpec = {
  profile: UNIVERSAL_MODEL_PROFILE,
  url: `${DEMO_V020_BASE}/recognizer.onnx`,
  id: "univ-occ-v2-dinov2-s",
  sha256: "bd3415e78207d38d8144239aa5b9eb445e1c5d124a600b6f62618d4540ed2e06",
  bytes: 22_331_558,
  settings: {
    inputName: "image",
    outputName: "embedding",
    inputSize: 224,
    dim: 256,
  },
};

const RECOGNIZERS_BY_PROFILE: Readonly<Record<string, RecognizerSpec>> = {
  [V024_MODEL_PROFILE]: PINNED_RECOGNIZER,
  [UNIVERSAL_MODEL_PROFILE]: LEGACY_RECOGNIZER_V020,
};

const RESERVED_IDS = new Set([
  "tabletopcv",
  "cardvision",
  "default",
  "system",
  "builtin",
  "__proto__",
  "constructor",
  "prototype",
]);

const SAFE_MEDIA_PATH_RE = /^\/media\/[A-Za-z0-9._/-]+$/;
const SAFE_CARD_ID_RE = /^[A-Z0-9][A-Z0-9._-]{0,47}$/i;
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

interface StageBox {
  quad: Quad;
  state: "lock" | "rot" | "hold" | "hand";
  cardId: string | null;
  name: string | null;
  confidenceLabel: string;
  metaLine: string;
  tiltDeg: number;
  sampleThumb: string | null;
  landscape: boolean;
}

interface ActiveEngine {
  key: string;
  label: string;
  pipeline: Pipeline;
  names: Map<string, string>;
  externalIdsById: Map<string, Record<string, string>>;
  artTemplate: PackArtTemplate | null;
  analysisWidth: { min: number; max: number };
}

interface CustomPackBundle {
  label: string;
  packId: string;
  modelProfile: string;
  bankSha256: string;
  bank: EmbeddingBank;
  cards: CatalogCard[];
  artTemplate: PackArtTemplate | null;
  acceptTau: number;
  acceptDelta: number;
  rotationRetry: boolean;
  spatialUrl?: string | null;
  spatialSha256?: string | null;
  spatialBytes?: number | null;
}

interface QueuedCard {
  file: File;
  filename: string;
  id: string;
  name: string;
  externalIds?: Record<string, string>;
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

// Runtime state.
configureOrt({ wasmPaths: "/lib/", wasmThreads: 1 });
const modelCache = createModelSessionCache();
let cachedCustomDetector: Detector | null = null;
const cachedCustomEmbedders = new Map<string, Embedder>();
const detectorInFlight = new Map<string, Promise<Detector>>();
const embedderInFlight = new Map<string, Promise<Embedder>>();
const remoteBundleCache = new Map<RemoteGameKey, CustomPackBundle>();
const remoteBundleInFlight = new Map<RemoteGameKey, Promise<CustomPackBundle>>();
let engineLoadToken = 0;
let activeEngine: ActiveEngine | null = null;
let activeScanner: CardAppearanceScanner | null = null;
let customBuiltBundle: CustomPackBundle | null = null;
let customLocalBundle: CustomPackBundle | null = null;
let boostRawLines: string[] = [];
let boostedCardIds = new Set<string>();
let lastBuiltPack: BuiltBrowserPack | null = null;
let lastAnalysis: FrameAnalysis | null = null;
let lastBoardStep: BoardStepResult | null = null;
let lastStageBoxes: StageBox[] = [];
let lastStageFrameSize: { width: number; height: number } | null = null;
let hoveredBoxIdx: number | null = null;
let selectedBoxIdx: number | null = null;
let selectedCardId: string | null = null;
let activeSampleGames = new Map<RemoteGameKey, SampleGameEntry>();
let activeSampleKey: RemoteGameKey | null = null;
let seekHighlight: { box: { x: number; y: number; width: number; height: number }; cardId: string; name: string | null; tSec: number } | null = null;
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
let analyzeInFlight = false;
let lastWebcamStartMs = 0;

// Build state.
let queuedCards: QueuedCard[] = [];
let buildAbort: AbortController | null = null;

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

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatTimestamp(sec: number): string {
  const whole = Math.max(0, Math.floor(sec));
  const h = Math.floor(whole / 3600);
  const m = Math.floor((whole % 3600) / 60);
  const s = whole % 60;
  const pad = (n: number) => String(n).padStart(2, "0");
  return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
}

function csvCell(value: string): string {
  const neutralized = /^[ \t\r\n]*[=+\-@\t\r\n]/.test(value) ? `'${value}` : value;
  if (/[",\n\r]/.test(neutralized)) {
    return `"${neutralized.replace(/"/g, '""')}"`;
  }
  return neutralized;
}

function slugifyPackId(raw: string): string {
  const slug = raw
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 60)
    .replace(/-+$/g, "");
  if (!slug || slug.length < 2) return "custom-tcg-pack";
  if (RESERVED_IDS.has(slug)) return `${slug}-pack`;
  return slug;
}

function deriveCardFromFilename(filename: string, index: number): { id: string; name: string } {
  const base = filename.split(/[\\/]/).pop() ?? filename;
  const stem = base.replace(/\.[^.]+$/, "").trim();
  const cleanId = stem
    .toUpperCase()
    .replace(/[^A-Z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 48) || `CARD-${String(index + 1).padStart(3, "0")}`;

  // Strip trailing numeric collector suffixes like "_001" or "-12a" when building display name.
  const withoutTrailingNum = stem
    .replace(/[_.\-\s]+(?:v?\d+[a-z]?)$/i, "")
    .replace(/[_.\-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  const title = (withoutTrailingNum || stem || `Card ${index + 1}`)
    .split(" ")
    .map((w) => (w.length > 0 ? w[0]!.toUpperCase() + w.slice(1) : ""))
    .join(" ");
  return { id: cleanId, name: title };
}

function safeMediaUrl(rel: unknown): string | null {
  if (typeof rel !== "string") return null;
  const normalized = rel.startsWith("/media/") ? rel : `/media/${rel.replace(/^\/+/, "")}`;
  if (!SAFE_MEDIA_PATH_RE.test(normalized) || normalized.includes("..")) return null;
  return normalized;
}

function safeHttpsUrl(raw: unknown, maxLen = 512): string | null {
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > maxLen) return null;
  if (/[\x00-\x1f\x7f<>\\]/.test(trimmed)) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "https:" || parsed.username || parsed.password) return null;
    if (!parsed.hostname.includes(".") || parsed.hostname === "localhost") return null;
    return parsed.href;
  } catch {
    return null;
  }
}

function resolveCardArt(cardId: string | null, sampleHint?: { thumb: string | null; landscape: boolean }): ResolvedCardArt | null {
  if (!cardId) return null;
  // 1. Loaded Pack v1 template art takes precedence when configured (CSP-allowlisted hosts only).
  const choice = gameSelect.value;
  if (activeEngine?.artTemplate) {
    const ext = activeEngine.externalIdsById.get(cardId);
    const url = resolvePackCardArtUrl(activeEngine.artTemplate, {
      id: cardId,
      ...(ext ? { externalIds: ext } : {}),
    });
    if (url) {
      try {
        const parsed = new URL(url);
        if (parsed.protocol === "https:" && ALLOWED_ART_HOSTS.has(parsed.hostname.toLowerCase())) {
          return {
            url: parsed.href,
            attribution: activeEngine.artTemplate.attribution,
            attributionUrl: activeEngine.artTemplate.attributionUrl ?? null,
            landscape: Boolean(sampleHint?.landscape),
          };
        }
      } catch {
        // Ignore unparseable resolved URL.
      }
    }
  }
  // 2. Local preloaded sample thumbnail (zero external network fetches).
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
  // 3. Built-in Riftbound preset art via RiftSight CDN.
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

window.addEventListener("pagehide", () => {
  webcamStartToken += 1;
  stopMedia();
  buildAbort?.abort();
  const seenEmb = new Set<unknown>();
  for (const emb of cachedCustomEmbedders.values()) {
    if (!seenEmb.has(emb)) {
      seenEmb.add(emb);
      void emb.release();
    }
  }
  cachedCustomEmbedders.clear();
  for (const emb of modelCache.embedders.values()) {
    if (!seenEmb.has(emb)) {
      seenEmb.add(emb);
      void emb.release?.();
    }
  }
  modelCache.embedders.clear();
  const seenDet = new Set<unknown>();
  if (cachedCustomDetector) {
    seenDet.add(cachedCustomDetector);
    void cachedCustomDetector.release();
    cachedCustomDetector = null;
  }
  for (const det of modelCache.detectors.values()) {
    if (!seenDet.has(det)) {
      seenDet.add(det);
      void det.release?.();
    }
  }
  modelCache.detectors.clear();
});

// ---- Model fetching & caching ------------------------------------------------

async function fetchCappedBytes(
  url: string,
  maxBytes: number,
  expectedBytes: number | undefined,
  label: string,
): Promise<Uint8Array> {
  const resp = await fetch(url, { mode: "cors", credentials: "omit", referrerPolicy: "no-referrer" });
  if (!resp.ok) throw new Error(`${label}: HTTP ${resp.status}`);
  const hardLimit = expectedBytes !== undefined ? Math.min(maxBytes, expectedBytes) : maxBytes;
  const rawCl = resp.headers.get("content-length");
  if (rawCl !== null) {
    const parsedCl = Number.parseInt(rawCl.trim(), 10);
    if (Number.isFinite(parsedCl) && parsedCl > hardLimit) {
      try {
        await resp.body?.cancel();
      } catch {
        // Ignore cancel errors.
      }
      throw new Error(`${label}: declared ${parsedCl} bytes exceeds limit ${hardLimit}`);
    }
  }
  if (resp.body && typeof resp.body.getReader === "function") {
    const reader = resp.body.getReader();
    const chunks: Uint8Array[] = [];
    let total = 0;
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (!value) continue;
        total += value.byteLength;
        if (total > hardLimit) {
          await reader.cancel();
          throw new Error(`${label}: streamed size exceeded limit ${hardLimit} bytes`);
        }
        chunks.push(value);
      }
    } finally {
      reader.releaseLock();
    }
    const out = new Uint8Array(total);
    let offset = 0;
    for (const chunk of chunks) {
      out.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return out;
  }
  const buf = await resp.arrayBuffer();
  if (buf.byteLength > hardLimit) {
    throw new Error(`${label}: received ${buf.byteLength} bytes, exceeds limit ${hardLimit}`);
  }
  return new Uint8Array(buf);
}

async function fetchPinnedBytes(url: string, expectedBytes: number, expectedSha256: string, label: string): Promise<Uint8Array> {
  const bytes = await fetchCappedBytes(url, expectedBytes, expectedBytes, label);
  if (bytes.byteLength !== expectedBytes) {
    throw new Error(`${label}: received ${bytes.byteLength} bytes, expected ${expectedBytes}`);
  }
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const actualSha = await sha256HexWebCrypto(copy.buffer);
  if (actualSha !== expectedSha256) {
    throw new Error(`${label}: SHA-256 verification failed`);
  }
  return bytes;
}

async function ensureCustomEmbedder(
  modelProfile: string = V024_MODEL_PROFILE,
  onProgress?: (text: string) => void,
): Promise<Embedder> {
  const spec = Object.hasOwn(RECOGNIZERS_BY_PROFILE, modelProfile)
    ? RECOGNIZERS_BY_PROFILE[modelProfile]!
    : null;
  if (!spec) {
    throw new Error(`Unsupported pack modelProfile ${JSON.stringify(modelProfile)}.`);
  }
  const existing = cachedCustomEmbedders.get(spec.profile);
  if (existing) return existing;
  const cachedBySha = modelCache.embedders.get(spec.sha256);
  if (cachedBySha instanceof Embedder) {
    cachedCustomEmbedders.set(spec.profile, cachedBySha);
    return cachedBySha;
  }
  const inFlight = embedderInFlight.get(spec.sha256);
  if (inFlight) return inFlight;

  const task = (async () => {
    onProgress?.("Downloading universal recognizer (~22 MB, cached in session)...");
    const bytes = await fetchPinnedBytes(
      spec.url,
      spec.bytes,
      spec.sha256,
      `recognizer (${spec.profile})`,
    );
    onProgress?.("Starting local recognizer (WebGPU / WASM)...");
    const emb = await Embedder.create(bytes, spec.settings, ["webgpu", "wasm"]);
    if (!emb) throw new Error("Could not initialize the local recognizer on WebGPU or WASM.");
    cachedCustomEmbedders.set(spec.profile, emb);
    modelCache.embedders.set(spec.sha256, emb);
    return emb;
  })().finally(() => {
    embedderInFlight.delete(spec.sha256);
  });
  embedderInFlight.set(spec.sha256, task);
  return task;
}

async function ensureCustomDetector(onProgress?: (text: string) => void): Promise<Detector> {
  if (cachedCustomDetector) return cachedCustomDetector;
  for (const cached of modelCache.detectors.values()) {
    if (cached instanceof Detector) {
      cachedCustomDetector = cached;
      return cached;
    }
  }
  const inFlight = detectorInFlight.get(PINNED_DETECTOR.sha256);
  if (inFlight) return inFlight;

  const task = (async () => {
    onProgress?.("Downloading card detector (~9 MB, cached across games)...");
    const bytes = await fetchPinnedBytes(
      PINNED_DETECTOR.url,
      PINNED_DETECTOR.bytes,
      PINNED_DETECTOR.sha256,
      "detector",
    );
    const det = await Detector.create(bytes, PINNED_DETECTOR.settings, ["webgpu", "wasm"]);
    if (!det) throw new Error("Could not initialize the local detector on WebGPU or WASM.");
    cachedCustomDetector = det;
    modelCache.detectors.set(PINNED_DETECTOR.sha256, det);
    return det;
  })().finally(() => {
    detectorInFlight.delete(PINNED_DETECTOR.sha256);
  });
  detectorInFlight.set(PINNED_DETECTOR.sha256, task);
  return task;
}

function validatedArtTemplate(manifest: { art: PackArtTemplate | { mode: string } }): PackArtTemplate | null {
  if (manifest.art.mode !== "template") return null;
  const origin = packArtOrigin(manifest as Parameters<typeof packArtOrigin>[0]);
  if (!origin) return null;
  try {
    const host = new URL(origin).hostname.toLowerCase();
    return ALLOWED_ART_HOSTS.has(host) ? (manifest.art as PackArtTemplate) : null;
  } catch {
    return null;
  }
}

async function loadRemotePack(
  key: RemoteGameKey,
  onProgress?: (text: string) => void,
): Promise<CustomPackBundle> {
  const cached = remoteBundleCache.get(key);
  if (cached) return cached;
  const inFlight = remoteBundleInFlight.get(key);
  if (inFlight) return inFlight;

  const task = (async () => {
    const cfg = REMOTE_GAMES[key];
    onProgress?.(`Fetching ${cfg.label} pack manifest...`);
    const manifestBytes = await fetchCappedBytes(
      cfg.packUrl,
      PACK_LIMITS.manifestBytes,
      undefined,
      `${cfg.label} manifest`,
    );
    const manifestRaw = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(manifestBytes)) as unknown;
    const val = validatePackManifest(manifestRaw, {
      expectedMode: "remote",
      modelProfile: V024_MODEL_PROFILE,
    });
    if (!val.ok || !val.manifest) {
      throw new Error(val.issues.map((i) => i.message).join("; "));
    }
    const manifest = val.manifest;
    const bankRef = manifest.banks.find((b) => b.modelProfile === V024_MODEL_PROFILE);
    if (!bankRef || !manifest.catalog.url || !bankRef.url) {
      throw new Error(`${cfg.label} pack is missing a remote ${V024_MODEL_PROFILE} bank.`);
    }
    const artTemplate = validatedArtTemplate(manifest);
    const totalMb = ((manifest.catalog.bytes + bankRef.bytes) / (1024 * 1024)).toFixed(1);
    onProgress?.(`Downloading ${cfg.label} index (${totalMb} MB)...`);

    const [catBytes, bankBytes] = await Promise.all([
      fetchCappedBytes(manifest.catalog.url, PACK_LIMITS.catalogBytes, manifest.catalog.bytes, `${cfg.label} catalog`),
      fetchCappedBytes(bankRef.url, PACK_LIMITS.bankBytes, bankRef.bytes, `${cfg.label} bank`),
    ]);

    const catCheck = await validatePackCatalog(catBytes, manifest.catalog);
    const bankIssues = await validatePackBankBytes(bankBytes, bankRef, {
      ...(catCheck.cardIds ? { catalogCardIds: catCheck.cardIds } : {}),
    });
    const allIssues = [...catCheck.issues, ...bankIssues];
    if (allIssues.length > 0) {
      throw new Error(allIssues.map((i) => i.message).join("; "));
    }

    const parsedCat = parseCatalog(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(catBytes)));
    if (typeof parsedCat === "string") throw new Error(parsedCat);
    const parsedBank = parseBankBinary(bankBytes);
    if (!parsedBank) throw new Error(`Could not parse ${cfg.label} bank (expected binary CVBANK v1).`);

    const bundle: CustomPackBundle = {
      label: cfg.label,
      packId: manifest.packId,
      modelProfile: bankRef.modelProfile,
      bankSha256: bankRef.sha256,
      bank: parsedBank,
      cards: parsedCat.cards,
      artTemplate,
      acceptTau: bankRef.acceptTau,
      acceptDelta: bankRef.acceptDelta,
      rotationRetry: bankRef.rotationRetry ?? true,
      spatialUrl: bankRef.spatialUrl ?? null,
      spatialSha256: bankRef.spatialSha256 ?? null,
      spatialBytes: bankRef.spatialBytes ?? null,
    };
    remoteBundleCache.set(key, bundle);
    return bundle;
  })().finally(() => {
    remoteBundleInFlight.delete(key);
  });
  remoteBundleInFlight.set(key, task);
  return task;
}

async function attachRemoteSpatial(
  engine: ActiveEngine,
  bundle: CustomPackBundle,
  embedder: Embedder,
): Promise<void> {
  if (!bundle.spatialUrl || !bundle.spatialSha256 || !bundle.spatialBytes || !embedder.spatialShape) {
    return;
  }
  try {
    const lazy = await LazyRangeSpatialIndex.open(bundle.spatialUrl, {
      expectedSha256: bundle.spatialSha256,
      bankSha256: bundle.bankSha256,
      bankIds: [...new Set(bundle.bank.ids)],
    });
    if (lazy.totalBytes !== bundle.spatialBytes) {
      throw new Error(`spatial index byte size ${lazy.totalBytes} != manifest ${bundle.spatialBytes}`);
    }
    const shapeProblem = spatialShapeMismatch(lazy, embedder.spatialShape);
    if (shapeProblem) throw new Error(shapeProblem);
    engine.pipeline.setSpatial(new SpatialStage(lazy, DEFAULT_SPATIAL_CONFIG));
  } catch {
    // Spatial reranking is optional; continue with base vector matching.
  }
}

function buildPipelineFromBundle(bundle: CustomPackBundle, detector: Detector, embedder: Embedder): ActiveEngine {
  const names = new Map(bundle.cards.map((c) => [c.id, c.name]));
  const externalIdsById = new Map<string, Record<string, string>>();
  for (const c of bundle.cards) {
    if (c.externalIds && Object.keys(c.externalIds).length > 0) {
      externalIdsById.set(c.id, c.externalIds);
    }
  }
  const groupsList = groupsByKey(bundle.bank.ids, names);
  const representative = new Map<string, string>();
  for (const members of groupsList) {
    const rep = members[0]!;
    for (let i = 1; i < members.length; i += 1) {
      representative.set(members[i]!, rep);
    }
  }
  const pipeline = new Pipeline({
    detector,
    embedder,
    bank: bundle.bank,
    names,
    identityGroups: { version: 1, groups: groupsList, representative },
    identityDisplay: "best-printing",
    classNames: PINNED_DETECTOR.settings.classes,
    accept: {
      tau: bundle.acceptTau,
      delta: bundle.acceptDelta,
      rotationRetry: bundle.rotationRetry,
    },
    minCropPx: PINNED_DETECTOR.settings.minCropPx,
    hoverSelection: "accepted-nms",
  });
  return {
    key: bundle.packId,
    label: bundle.label,
    pipeline,
    names,
    externalIdsById,
    artTemplate: bundle.artTemplate,
    analysisWidth: { min: 720, max: 1920 },
  };
}

async function ensureActiveEngine(): Promise<ActiveEngine | null> {
  const token = engineLoadToken;
  const choice = gameSelect.value;
  const isCurrent = () => token === engineLoadToken && gameSelect.value === choice;
  if (activeEngine && activeEngine.key === choice) return activeEngine;

  showError(analyzeError, null);
  clearActiveScanner();
  resetTimelineUi();
  const statusProgress = (msg: string) => {
    if (isCurrent()) setStatus("busy", msg);
  };

  if (choice === "built" && customBuiltBundle) {
    const builtBundle = customBuiltBundle;
    setStatus("busy", `Preparing ${builtBundle.label}...`);
    const [detector, embedder] = await Promise.all([
      ensureCustomDetector(statusProgress),
      ensureCustomEmbedder(builtBundle.modelProfile, statusProgress),
    ]);
    if (!isCurrent()) return null;
    const engine = buildPipelineFromBundle(builtBundle, detector, embedder);
    engine.key = "built";
    activeEngine = engine;
    resolveDecklistBoost(activeEngine);
    setStatus("ready", `${builtBundle.label} ready (${builtBundle.bank.ids.length} cards, ${detector.ep}).`);
    return engine;
  }

  if (choice === "local-pack" && customLocalBundle) {
    const localBundle = customLocalBundle;
    setStatus("busy", `Preparing ${localBundle.label}...`);
    const [detector, embedder] = await Promise.all([
      ensureCustomDetector(statusProgress),
      ensureCustomEmbedder(localBundle.modelProfile, statusProgress),
    ]);
    if (!isCurrent()) return null;
    const engine = buildPipelineFromBundle(localBundle, detector, embedder);
    engine.key = "local-pack";
    activeEngine = engine;
    resolveDecklistBoost(activeEngine);
    setStatus("ready", `${localBundle.label} ready (${localBundle.bank.ids.length} cards, ${detector.ep}).`);
    return engine;
  }

  const key: RemoteGameKey = choice in REMOTE_GAMES ? (choice as RemoteGameKey) : "riftbound";
  const cfg = REMOTE_GAMES[key];
  setStatus("busy", `Loading ${cfg.label} pack & shared models (cached across games)...`);
  const [bundle, detector, embedder] = await Promise.all([
    loadRemotePack(key, statusProgress),
    ensureCustomDetector(statusProgress),
    ensureCustomEmbedder(V024_MODEL_PROFILE, statusProgress),
  ]);
  if (!isCurrent()) return null;
  const engine = buildPipelineFromBundle(bundle, detector, embedder);
  engine.key = key;
  await attachRemoteSpatial(engine, bundle, embedder);
  if (!isCurrent()) return null;

  activeEngine = engine;
  resolveDecklistBoost(activeEngine);
  setStatus("ready", `${cfg.label} ready (${bundle.cards.length.toLocaleString()} cards, ${detector.ep}).`);
  return engine;
}

gameSelect.addEventListener("change", () => {
  engineLoadToken += 1;
  const token = engineLoadToken;
  activeEngine = null;
  lastAnalysis = null;
  lastBoardStep = null;
  lastStageBoxes = [];
  lastHandPolys = [];
  lastStageFrameSize = null;
  hoveredBoxIdx = null;
  selectedBoxIdx = null;
  selectedCardId = null;
  seekHighlight = null;
  clearActiveScanner();
  resetDecklistBoost();
  resetTimelineUi();
  clearCanvas();
  renderDetectedList([]);
  resetSelectedCard();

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
    void ensureActiveEngine().then((engine) => {
      if (!engine || token !== engineLoadToken || gameSelect.value !== choice) return;
      if (mediaMode === "image") void analyzeCurrentImage();
    }).catch((err) => {
      if (token !== engineLoadToken || gameSelect.value !== choice) return;
      setStatus("error", "Could not load selected game.");
      showError(analyzeError, err instanceof Error ? err.message : String(err));
    });
  } else {
    setStatus("idle", "Choose a photo, clip, or webcam to start.");
  }
});

// Load a local Pack v1 folder into Analyze mode.
localPackInput.addEventListener("change", async () => {
  const files = Array.from(localPackInput.files ?? []);
  localPackInput.value = "";
  if (files.length === 0) return;
  showError(analyzeError, null);
  try {
    const byName = new Map<string, File>();
    for (const f of files) {
      const base = f.name;
      if (!byName.has(base)) byName.set(base, f);
    }
    const manifestFile = byName.get("tabletopcv-pack.json");
    if (!manifestFile) throw new Error("Selected folder is missing tabletopcv-pack.json.");
    if (manifestFile.size > PACK_LIMITS.manifestBytes) {
      throw new Error(`tabletopcv-pack.json exceeds ${formatBytes(PACK_LIMITS.manifestBytes)} cap.`);
    }
    const manifestRaw = JSON.parse(await manifestFile.text()) as Record<string, unknown>;
    const val = validatePackManifest(manifestRaw, { expectedMode: "local" });
    if (!val.ok || !val.manifest) {
      throw new Error(val.issues.map((i) => i.message).join("; "));
    }
    const artTemplate = validatedArtTemplate(val.manifest);
    const catPath = val.manifest.catalog.path!;
    const bankRef =
      val.manifest.banks.find((b) => b.modelProfile === V024_MODEL_PROFILE) ??
      val.manifest.banks.find((b) => b.modelProfile === UNIVERSAL_MODEL_PROFILE);
    if (!bankRef) {
      const avail = val.manifest.banks.map((b) => b.modelProfile).join(", ") || "none";
      throw new Error(`Unsupported pack modelProfile (available: ${avail}; supported: ${V024_MODEL_PROFILE}, ${UNIVERSAL_MODEL_PROFILE}).`);
    }
    const bankPath = bankRef.path!;
    const catFile = byName.get(catPath);
    const bankFile = byName.get(bankPath);
    if (!catFile || !bankFile) throw new Error(`Folder must contain ${catPath} and ${bankPath}.`);
    if (catFile.size > PACK_LIMITS.catalogBytes) {
      throw new Error(`${catPath} exceeds ${formatBytes(PACK_LIMITS.catalogBytes)} cap.`);
    }
    if (bankFile.size > PACK_LIMITS.bankBytes) {
      throw new Error(`${bankPath} exceeds ${formatBytes(PACK_LIMITS.bankBytes)} cap.`);
    }

    const catBytes = new Uint8Array(await catFile.arrayBuffer());
    const bankBytes = new Uint8Array(await bankFile.arrayBuffer());
    const catCheck = await validatePackCatalog(catBytes, val.manifest.catalog);
    const bankIssues = await validatePackBankBytes(bankBytes, bankRef, {
      ...(catCheck.cardIds ? { catalogCardIds: catCheck.cardIds } : {}),
    });
    const allIssues = [...catCheck.issues, ...bankIssues];
    if (allIssues.length > 0) throw new Error(allIssues.map((i) => i.message).join("; "));

    const parsedCat = parseCatalog(JSON.parse(new TextDecoder().decode(catBytes)));
    if (typeof parsedCat === "string") throw new Error(parsedCat);
    const parsedBank = parseBankBinary(bankBytes);
    if (!parsedBank) throw new Error("Could not parse bank.bin (expected binary CVBANK v1).");

    customLocalBundle = {
      label: val.manifest.displayName,
      packId: val.manifest.packId,
      modelProfile: bankRef.modelProfile,
      bankSha256: bankRef.sha256,
      bank: parsedBank,
      cards: parsedCat.cards,
      artTemplate,
      acceptTau: bankRef.acceptTau,
      acceptDelta: bankRef.acceptDelta,
      rotationRetry: bankRef.rotationRetry ?? true,
    };

    if (mediaMode === "sample" || (mediaMode === "video" && activeSampleKey !== null)) {
      stopMedia();
    }
    let opt = document.getElementById("opt-local-pack") as HTMLOptionElement | null;
    if (!opt) {
      opt = document.createElement("option");
      opt.id = "opt-local-pack";
      opt.value = "local-pack";
      gameSelect.append(opt);
    }
    opt.textContent = `${val.manifest.displayName} (local folder)`;
    engineLoadToken += 1;
    const token = engineLoadToken;
    gameSelect.value = "local-pack";
    activeEngine = null;
    resetDecklistBoost();
    const engine = await ensureActiveEngine();
    if (!engine || token !== engineLoadToken || gameSelect.value !== "local-pack") return;
    if (mediaMode === "image") await analyzeCurrentImage();
  } catch (err) {
    setStatus("error", "Local pack rejected.");
    showError(analyzeError, err instanceof Error ? err.message : String(err));
  }
});

// ---- Frame capture, drawing & hover ------------------------------------------

function captureSourceFrame(source: HTMLImageElement | HTMLVideoElement, target: { width: number; height: number }): Frame | null {
  if (!offscreenCtx) return null;
  offscreenCanvas.width = target.width;
  offscreenCanvas.height = target.height;
  offscreenCtx.drawImage(source, 0, 0, target.width, target.height);
  const img = offscreenCtx.getImageData(0, 0, target.width, target.height);
  return { data: img.data, width: img.width, height: img.height };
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

function displayQuad(box: BoxResult, frameW: number): Quad {
  const rawQuad: Quad = box.quad
    ? box.quad
    : [
        [box.box[0], box.box[1]],
        [box.box[0] + box.box[2], box.box[1]],
        [box.box[0] + box.box[2], box.box[1] + box.box[3]],
        [box.box[0], box.box[1] + box.box[3]],
      ];
  return mirrorQuadX(rawQuad, frameW);
}

function boxState(box: BoxResult): "lock" | "rot" | "hold" | "hand" {
  if (box.cls === HAND_CLASS) return "hand";
  if (box.face && box.face.accepted) {
    const tilt = box.quad ? Math.abs(quadTiltDeg(box.quad)) : 0;
    return tilt >= 12 ? "rot" : "lock";
  }
  return "hold";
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

function stageBoxesFromAnalysis(analysis: FrameAnalysis, boardStep?: BoardStepResult | null): StageBox[] {
  const w = analysis.frame.width;
  return analysis.boxes.map((box, detIndex) => {
    const quad = displayQuad(box, w);
    const tiltDeg = box.quad ? Math.abs(quadTiltDeg(box.quad)) : 0;
    const rawAccepted = Boolean(box.face && box.face.accepted && box.face.cardId);
    const snap: TrackSnapshot | undefined =
      box.cls !== HAND_CLASS ? boardStep?.byDetIndex.get(detIndex) : undefined;
    if (snap && snap.confirmed && snap.lockedCardId) {
      const state: "lock" | "rot" = tiltDeg >= 12 ? "rot" : "lock";
      const useRawSim = rawAccepted && box.face?.cardId === snap.lockedCardId;
      const pct = Math.round((useRawSim ? box.face!.similarity : snap.lockConfidence) * 100);
      return {
        quad,
        state,
        cardId: snap.lockedCardId,
        name: snap.lockedName ?? snap.lockedCardId,
        confidenceLabel: `${pct}%`,
        metaLine: tiltDeg >= 12 ? `${snap.lockedCardId} · ${pct}% · ${Math.round(tiltDeg)}°` : `${snap.lockedCardId} · ${pct}%`,
        tiltDeg,
        sampleThumb: null,
        landscape: false,
      };
    }
    const state = boxState(box);
    if (rawAccepted && box.face && box.face.cardId) {
      const pct = Math.round(box.face.similarity * 100);
      return {
        quad,
        state,
        cardId: box.face.cardId,
        name: box.face.name ?? box.face.cardId,
        confidenceLabel: `${pct}%`,
        metaLine: tiltDeg >= 12 ? `${box.face.cardId} · ${pct}% · ${Math.round(tiltDeg)}°` : `${box.face.cardId} · ${pct}%`,
        tiltDeg,
        sampleThumb: null,
        landscape: false,
      };
    }
    return {
      quad,
      state,
      cardId: null,
      name: state === "hand" ? "Hand" : "Unrecognized card",
      confidenceLabel: `${Math.round(box.score * 100)}%`,
      metaLine: `${Math.round(box.score * 100)}% detect`,
      tiltDeg,
      sampleThumb: null,
      landscape: false,
    };
  });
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

    // Dark casing under-stroke for high contrast over any playmat.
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

    // Heavy top edge (color-independent orientation marker).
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

function drawAnalysis(analysis: FrameAnalysis, boardStep?: BoardStepResult | null): void {
  lastHandPolys = [];
  lastStageBoxes = stageBoxesFromAnalysis(analysis, boardStep);
  lastStageFrameSize = { width: analysis.frame.width, height: analysis.frame.height };
  drawStageBoxes(lastStageBoxes, analysis.frame.width, analysis.frame.height);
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
  applyLandscapeAwareImage(selectedArtImg, selectedArtFrame, art, `${info.name}${info.cardId ? ` (${info.cardId})` : ""}`, (visible) => {
    selectedArtPlaceholder.hidden = visible;
  });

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
  const pillW = hoverPill.offsetWidth || 260;
  const pillH = hoverPill.offsetHeight || 110;
  const maxX = Math.max(8, rect.width - pillW - 8);
  const maxY = Math.max(8, rect.height - pillH - 8);
  const pillX = Math.max(8, Math.min(maxX, clientX - rect.left + 14));
  const pillY = Math.max(8, Math.min(maxY, clientY - rect.top + 14));
  hoverPill.style.left = `${pillX}px`;
  hoverPill.style.top = `${pillY}px`;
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

function renderDetectedList(boxes: readonly BoxResult[]): void {
  if (boxes.length === 0) {
    renderDetectedStageList([]);
    return;
  }
  renderDetectedStageList(lastStageBoxes);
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
    lastStageBoxes = [];
    lastHandPolys = [];
    hoveredBoxIdx = null;
    selectedBoxIdx = null;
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

// Hover and click hit-testing over rotated quads.
analyzeCanvas.addEventListener("pointermove", (event) => {
  if (!lastStageFrameSize || lastStageBoxes.length === 0) return;
  const rect = analyzeCanvas.getBoundingClientRect();
  if (!(rect.width > 0 && rect.height > 0)) return;
  const fx = ((event.clientX - rect.left) / rect.width) * lastStageFrameSize.width;
  const fy = ((event.clientY - rect.top) / rect.height) * lastStageFrameSize.height;

  let hitIdx: number | null = null;
  for (let i = lastStageBoxes.length - 1; i >= 0; i -= 1) {
    const b = lastStageBoxes[i]!;
    if (b.state === "hand") continue;
    if (pointInQuad(fx, fy, b.quad)) {
      hitIdx = i;
      break;
    }
  }

  if (hitIdx !== hoveredBoxIdx) {
    hoveredBoxIdx = hitIdx;
    drawStageBoxes(lastStageBoxes, lastStageFrameSize.width, lastStageFrameSize.height);
  }

  if (hitIdx === null) {
    hoverPill.hidden = true;
    return;
  }
  const hit = lastStageBoxes[hitIdx]!;
  updateHoverPillForBox(hit, event.clientX, event.clientY, rect);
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
});

analyzeCanvas.addEventListener("click", (event) => {
  if (!lastStageFrameSize || lastStageBoxes.length === 0) return;
  const rect = analyzeCanvas.getBoundingClientRect();
  if (!(rect.width > 0 && rect.height > 0)) return;
  const fx = ((event.clientX - rect.left) / rect.width) * lastStageFrameSize.width;
  const fy = ((event.clientY - rect.top) / rect.height) * lastStageFrameSize.height;

  let hitIdx: number | null = null;
  for (let i = lastStageBoxes.length - 1; i >= 0; i -= 1) {
    const b = lastStageBoxes[i]!;
    if (b.state === "hand") continue;
    if (pointInQuad(fx, fy, b.quad)) {
      hitIdx = i;
      break;
    }
  }
  if (hitIdx === null) return;
  selectedBoxIdx = hitIdx;
  seekHighlight = null;
  const hit = lastStageBoxes[hitIdx]!;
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

analyzeCanvas.addEventListener("pointerleave", () => {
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

analyzeVideo.addEventListener("seeked", () => {
  if (mediaMode !== "video" || !seekHighlight) return;
  const w = analyzeVideo.videoWidth || lastStageFrameSize?.width || 1280;
  const h = analyzeVideo.videoHeight || lastStageFrameSize?.height || 720;
  drawStageBoxes(lastStageBoxes, w, h);
});

analyzeVideo.addEventListener("play", () => {
  if (mediaMode !== "video" || !seekHighlight) return;
  seekHighlight = null;
  if (lastStageFrameSize) drawStageBoxes(lastStageBoxes, lastStageFrameSize.width, lastStageFrameSize.height);
});

// ---- Media lifecycle (image, video, webcam) ----------------------------------

function clearActiveScanner(): void {
  activeScanner?.reset();
  activeScanner = null;
}

function stopMedia(): void {
  engineLoadToken += 1;
  webcamStartToken += 1;
  if (loopTimer !== null) {
    window.clearInterval(loopTimer);
    loopTimer = null;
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
  lastAnalysis = null;
  lastBoardStep = null;
  lastStageBoxes = [];
  lastHandPolys = [];
  lastStageFrameSize = null;
  clearActiveScanner();
  clearCanvas();
  renderDetectedList([]);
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
    setStatus(
      "ready",
      `${sample.cards.length} sample cards · hover or click to inspect.`,
    );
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
    if (loopTimer !== null) {
      window.clearInterval(loopTimer);
      loopTimer = null;
    }
    setStatus("error", "Sample clip unavailable.");
    showError(analyzeError, "Could not load or decode the sample video clip.");
  };

  analyzeVideo.addEventListener(
    "loadedmetadata",
    () => {
      if (!isClipActive()) return;
      loopTimer = window.setInterval(() => void analyzeVideoStep(), 400);
      void ensureActiveEngine()
        .then((engine) => {
          if (!engine || !isClipActive()) return;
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

function isAllAsciiDigits(value: string): boolean {
  if (value.length === 0) return false;
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code < 48 || code > 57) return false;
  }
  return true;
}

function stripQtyPrefix(rawLine: string): string {
  const trimmed = rawLine.trim();
  if (!trimmed) return "";
  const parts = trimmed.split(/\s+/);
  if (parts.length >= 2) {
    const head = parts[0]!;
    const hasX = head.endsWith("x") || head.endsWith("X");
    const digits = hasX ? head.slice(0, -1) : head;
    if (digits.length >= 1 && digits.length <= 3 && isAllAsciiDigits(digits)) {
      if (!hasX && (parts[1] === "x" || parts[1] === "X")) {
        if (parts.length >= 3) {
          const tail = parts.slice(2).join(" ").trim();
          if (tail) return tail;
        }
        return trimmed;
      }
      const rest = parts.slice(1).join(" ").trim();
      if (rest) return rest;
    }
  }
  return trimmed;
}

function parseDecklistBoostLines(rawText: string): string[] {
  const lines: string[] = [];
  for (const raw of rawText.split(/\r?\n/)) {
    const trimmed = raw.trim();
    if (!trimmed || trimmed.startsWith("#") || trimmed.startsWith("//")) continue;
    const token = stripQtyPrefix(trimmed);
    if (token) lines.push(token);
  }
  return lines;
}

function currentAllowlistOpts() {
  if (boostedCardIds.size === 0) return {};
  return {
    allowlist: boostedCardIds,
    allowlistMode: "boost" as const,
    allowlistBoost: DECKLIST_BOOST_DELTA,
  };
}

function resolveDecklistBoost(engine: ActiveEngine | null): void {
  boostedCardIds = new Set();
  if (boostRawLines.length === 0) {
    decklistBoostBadge.hidden = true;
    decklistBoostStatus.hidden = true;
    decklistBoostStatus.textContent = "";
    activeScanner?.setAllowlist({});
    return;
  }
  if (!engine) {
    decklistBoostBadge.hidden = true;
    decklistBoostStatus.textContent = `${boostRawLines.length} line${boostRawLines.length === 1 ? "" : "s"} queued · applies once game loads.`;
    decklistBoostStatus.hidden = false;
    return;
  }

  const idLookup = new Map<string, string>();
  const nameLookup = new Map<string, string[]>();
  for (const [id, name] of engine.names) {
    idLookup.set(id.toLowerCase(), id);
    const key = name.trim().toLowerCase();
    if (key) {
      const list = nameLookup.get(key);
      if (list) list.push(id);
      else nameLookup.set(key, [id]);
    }
  }

  let matchedLines = 0;
  for (const line of boostRawLines) {
    const key = line.toLowerCase();
    const idHit = idLookup.get(key);
    if (idHit) {
      boostedCardIds.add(idHit);
      matchedLines += 1;
      continue;
    }
    const nameHits = nameLookup.get(key);
    if (nameHits && nameHits.length > 0) {
      for (const hitId of nameHits) boostedCardIds.add(hitId);
      matchedLines += 1;
    }
  }

  if (boostedCardIds.size > 0) {
    decklistBoostBadge.textContent = `${boostedCardIds.size} boosted`;
    decklistBoostBadge.hidden = false;
    decklistBoostStatus.textContent = `Matched ${matchedLines} of ${boostRawLines.length} lines · +${DECKLIST_BOOST_DELTA.toFixed(2)} soft boost active`;
  } else {
    decklistBoostBadge.hidden = true;
    decklistBoostStatus.textContent = `Matched 0 of ${boostRawLines.length} lines in ${engine.label}.`;
  }
  decklistBoostStatus.hidden = false;
  activeScanner?.setAllowlist(currentAllowlistOpts());
}

function resetDecklistBoost(): void {
  boostRawLines = [];
  boostedCardIds = new Set();
  decklistBoostInput.value = "";
  decklistBoostBadge.hidden = true;
  decklistBoostStatus.hidden = true;
  decklistBoostStatus.textContent = "";
  activeScanner?.setAllowlist({});
}

btnBoostApply.addEventListener("click", () => {
  boostRawLines = parseDecklistBoostLines(decklistBoostInput.value);
  resolveDecklistBoost(activeEngine);
  if (mediaMode === "image") void analyzeCurrentImage();
});

btnBoostClear.addEventListener("click", () => {
  resetDecklistBoost();
  if (mediaMode === "image") void analyzeCurrentImage();
});

async function analyzeCurrentImage(): Promise<void> {
  if (mediaMode !== "image" || !analyzeImg.naturalWidth) return;
  const token = engineLoadToken;
  const choice = gameSelect.value;
  hoveredBoxIdx = null;
  selectedBoxIdx = null;
  selectedCardId = null;
  seekHighlight = null;
  try {
    const engine = await ensureActiveEngine();
    if (!engine || token !== engineLoadToken || gameSelect.value !== choice || mediaMode !== "image") return;
    const target = analysisSize(analyzeImg.naturalWidth, analyzeImg.naturalHeight, engine.analysisWidth);
    const frame = captureSourceFrame(analyzeImg, target);
    if (!frame) return;
    setStatus("busy", `Analyzing frame with ${engine.label}...`);
    const result = await engine.pipeline.analyze(frame, 0, {
      tracks: false,
      reuseCropDiff: false,
      ...currentAllowlistOpts(),
    });
    if (token !== engineLoadToken || gameSelect.value !== choice || mediaMode !== "image") return;
    lastAnalysis = result;
    lastBoardStep = null;
    drawAnalysis(result);
    const firstAcceptedIdx = lastStageBoxes.findIndex((b) => b.cardId !== null);
    if (firstAcceptedIdx >= 0) {
      selectedBoxIdx = firstAcceptedIdx;
      const firstAccepted = lastStageBoxes[firstAcceptedIdx]!;
      drawStageBoxes(lastStageBoxes, result.frame.width, result.frame.height);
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
    renderDetectedStageList(lastStageBoxes);
    const hits = result.boxes.filter((b) => b.face?.accepted).length;
    setStatus("ready", `${hits} card${hits === 1 ? "" : "s"} recognized in ${Math.round(result.timings.analyzeMs)} ms.`);
  } catch (err) {
    if (token !== engineLoadToken || gameSelect.value !== choice || mediaMode !== "image") return;
    setStatus("error", "Analysis failed.");
    showError(analyzeError, err instanceof Error ? err.message : String(err));
  }
}

async function analyzeVideoStep(): Promise<void> {
  if (analyzeInFlight || (mediaMode !== "video" && mediaMode !== "webcam")) return;
  if (mediaMode === "webcam" && webcamPaused) return;
  if (mediaMode === "video" && (analyzeVideo.paused || analyzeVideo.ended)) return;
  if (!(analyzeVideo.videoWidth > 0 && analyzeVideo.videoHeight > 0)) return;

  const token = engineLoadToken;
  const choice = gameSelect.value;
  const modeAtStart = mediaMode;
  analyzeInFlight = true;
  try {
    const engine = await ensureActiveEngine();
    if (!engine || token !== engineLoadToken || gameSelect.value !== choice || mediaMode !== modeAtStart) return;
    if (!activeScanner) {
      activeScanner = new CardAppearanceScanner(engine.pipeline, {
        boardGraph: new BoardGraph(),
        confirmFrames: 1,
        confirmWindowSec: 3.0,
        disappearAfterSec: 4.0,
        ...currentAllowlistOpts(),
      });
    }
    const scanner = activeScanner;
    const target = analysisSize(analyzeVideo.videoWidth, analyzeVideo.videoHeight, engine.analysisWidth);
    const frame = captureSourceFrame(analyzeVideo, target);
    if (!frame) return;
    const tSec = mediaMode === "webcam"
      ? (performance.now() - lastWebcamStartMs) / 1000
      : analyzeVideo.currentTime;
    const step = await scanner.push(frame, tSec);
    if (token !== engineLoadToken || gameSelect.value !== choice || mediaMode !== modeAtStart || activeScanner !== scanner) return;
    if (step.analysis) {
      seekHighlight = null;
      lastAnalysis = step.analysis;
      lastBoardStep = step.boardStep ?? null;
      drawAnalysis(step.analysis, lastBoardStep);
      for (const item of lastStageBoxes) {
        if (item.cardId && item.state !== "hand") {
          lastStateByCardId.set(item.cardId, { state: item.state, tiltDeg: item.tiltDeg });
        }
      }
      renderDetectedList(step.analysis.boxes);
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
    renderTimeline(scanner.appearances());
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
    loopTimer = window.setInterval(() => void analyzeVideoStep(), 450);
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
    const engine = await ensureActiveEngine();
    if (!engine || startToken !== webcamStartToken || panelAnalyze.hidden) return;
    setStatus("ready", "Webcam active (local only).");
    loopTimer = window.setInterval(() => void analyzeVideoStep(), 500);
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
    analyzeVideo.pause();
    setStatus("idle", "Webcam paused.");
  } else {
    void analyzeVideo.play().catch(() => {});
    setStatus("ready", "Webcam active (local only).");
  }
});

btnWebcamMirror.addEventListener("click", () => {
  webcamMirrored = !webcamMirrored;
  analyzeVideo.dataset.mirror = String(webcamMirrored);
  btnWebcamMirror.setAttribute("aria-pressed", String(webcamMirrored));
  if (lastAnalysis) drawAnalysis(lastAnalysis, lastBoardStep);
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
  const apps = activeScanner?.appearances() ?? [];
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
  const apps = activeScanner?.appearances() ?? [];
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
  const apps = activeScanner?.appearances() ?? [];
  if (apps.length === 0) return;
  const payload = {
    game: activeEngine?.label ?? gameSelect.value,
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
  btnBuildPack.disabled = queuedCards.length === 0 || buildAbort !== null;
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

btnBuildPack.addEventListener("click", async () => {
  if (queuedCards.length === 0 || buildAbort) return;
  const displayName = packDisplayName.value.trim() || "Custom Game Pack";
  const shortName = (packShortName.value.trim() || displayName).slice(0, 24);
  const packId = slugifyPackId(displayName);
  const cardFormat = packFormat.value === "japanese" ? "japanese" : "standard";
  const twitchCat = packTwitchCat.value.trim();

  showError(buildError, null);
  buildReceipt.hidden = true;
  buildProgressWrap.hidden = false;
  buildProgressFill.style.width = "0%";
  buildProgressBar.setAttribute("aria-valuenow", "0");
  buildAbort = new AbortController();
  btnBuildPack.disabled = true;
  btnBuildCancel.hidden = false;

  try {
    const embedder = await ensureCustomEmbedder(V024_MODEL_PROFILE, (msg) => {
      buildProgressText.textContent = msg;
    });
    const total = queuedCards.length;
    const items: BrowserPackItem[] = queuedCards.map((q) => ({
      id: q.id,
      name: q.name.trim() || q.id,
      loadPixels: () => decodeFileToImageData(q.file),
      ...(q.externalIds ? { externalIds: q.externalIds } : {}),
    }));
    buildProgressText.textContent = `Embedding 0 / ${total} cards on ${embedder.ep}...`;

    const twitchCategories = twitchCat.length >= 4 && twitchCat.length <= 80 ? [twitchCat] : [];
    const built = await buildBrowserPack({
      embedder,
      items,
      packId,
      displayName,
      shortName,
      cardFormat,
      languages: ["en"],
      license: "Apache-2.0",
      modelProfile: V024_MODEL_PROFILE,
      recognizerId: PINNED_RECOGNIZER.id,
      dim: PINNED_RECOGNIZER.settings.dim,
      preprocessing: "dinov2_224",
      acceptTau: 0.56,
      acceptDelta: 0.05,
      rotationRetry: true,
      streamMatchers: { twitchCategories, youtubeTitlePatterns: [] },
      batchSize: 8,
      signal: buildAbort.signal,
      onProgress: (done, count, elapsedMs) => {
        const pct = Math.round((done / count) * 100);
        buildProgressFill.style.width = `${pct}%`;
        buildProgressBar.setAttribute("aria-valuenow", String(pct));
        buildProgressText.textContent = `Embedded ${done} / ${count} cards (${(elapsedMs / 1000).toFixed(1)}s on ${embedder.ep})...`;
      },
    });

    lastBuiltPack = built;
    const parsedBank = parseBankBinary(built.bankBytes)!;
    const parsedCat = parseCatalog(JSON.parse(new TextDecoder().decode(built.catalogBytes)));
    if (typeof parsedCat === "string") throw new Error(parsedCat);

    customBuiltBundle = {
      label: displayName,
      packId,
      modelProfile: V024_MODEL_PROFILE,
      bankSha256: built.manifest.banks[0]!.sha256,
      bank: parsedBank,
      cards: parsedCat.cards,
      artTemplate: null,
      acceptTau: built.manifest.banks[0]!.acceptTau,
      acceptDelta: built.manifest.banks[0]!.acceptDelta,
      rotationRetry: built.manifest.banks[0]!.rotationRetry ?? true,
    };

    optBuiltPack.hidden = false;
    optBuiltPack.textContent = `${displayName} (in memory)`;

    receiptPackId.textContent = built.manifest.packId;
    receiptCardCount.textContent = String(parsedCat.cards.length);
    receiptBankSize.textContent = formatBytes(built.bankBytes.byteLength);
    receiptSha.textContent = built.manifest.banks[0]!.sha256.slice(0, 12);
    buildReceipt.hidden = false;
    buildProgressText.textContent = `Done: ${parsedCat.cards.length} cards verified locally.`;
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      buildProgressText.textContent = "Build cancelled.";
    } else {
      showError(buildError, err instanceof Error ? err.message : String(err));
      buildProgressText.textContent = "Build failed.";
    }
  } finally {
    buildAbort = null;
    btnBuildCancel.hidden = true;
    btnBuildPack.disabled = queuedCards.length === 0;
  }
});

btnBuildCancel.addEventListener("click", () => {
  buildAbort?.abort();
});

btnDownloadZip.addEventListener("click", () => {
  if (!lastBuiltPack) return;
  const copy = new Uint8Array(lastBuiltPack.zipBytes);
  downloadBlob(
    new Blob([copy], { type: "application/zip" }),
    `${lastBuiltPack.manifest.packId}-pack.zip`,
  );
});

btnTestAnalyze.addEventListener("click", async () => {
  if (!customBuiltBundle) return;
  engineLoadToken += 1;
  const token = engineLoadToken;
  gameSelect.value = "built";
  activeEngine = null;
  resetDecklistBoost();
  setStudioMode("analyze", true, { suppressAutoSample: true });
  try {
    const engine = await ensureActiveEngine();
    if (!engine || token !== engineLoadToken || gameSelect.value !== "built") return;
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
