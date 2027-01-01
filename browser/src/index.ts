// SPDX-License-Identifier: Apache-2.0
// Card detection and recognition for trading-card game video, in a web browser.
//
// Three entry points, from the highest level down:
//
//   createSession(element, { releaseUrl })   recognition on a <video> or image element of the
//                                            page; `session.at(x, y)` says what would be shown
//                                            for a pointer position (name, card id, box), or
//                                            null for nothing.
//   loadRelease(url)                         fetch and check a release and start its models, in
//                                            the calling thread (a page, a worker, Node).
//   analyzeFrame(loaded, frame)              one frame of RGBA pixels in; boxes, classes, each
//                                            face's best match with its score and margin, the
//                                            accept decision and the hover layer out.
//                                            `hoverAt(analysis, x, y)` resolves a pointer.
//
// The modules behind them are exported too, for callers that want one step on its own.

export {
  analyzeFrame,
  createModelSessionCache,
  type LoadedRelease,
  type LoadOptions,
  type LoadProgress,
  type LoadTimings,
  loadRelease,
  loadSpatial,
  type ModelLoadTimings,
  type ModelSessionCache,
  recognizeImage,
  type RecognizeImageOptions,
  type RecognizeImageSource,
  ReleaseError,
  type SpatialLoadOptions,
} from "./load.js";
export { configureOrt, type SessionSetup } from "./ort.js";
export { type ClientBox, createSession, type Session, type SessionOptions, type SessionStatus, type Shown } from "./session.js";
export {
  type AmbientMode,
  type AnalyzeOptions,
  type BoxResult,
  type DroppedBoxReason,
  type DroppedBoxResult,
  type FaceResult,
  type FrameAnalysis,
  hoverAt,
  hoverCardsOf,
  Pipeline,
  type PipelineOptions,
} from "./pipeline.js";
export {
  type EvidenceCardV1,
  type EvidenceHandV1,
  type EvidenceTrackV1,
  FRAME_EVIDENCE_SCHEMA_VERSION,
  type FrameEvidenceMeta,
  type FrameEvidenceV1,
  toFrameEvidence,
} from "./frame-evidence.js";
export {
  clampPackAccept,
  fetchVerifiedPackBytes,
  type FetchVerifiedPackOptions,
  matchStreamTitle,
  PACK_ACCEPT_BOUNDS,
  PACK_LIMITS,
  PACK_SCHEMA_VERSION,
  type PackArt,
  type PackArtNamesOnly,
  type PackArtOptIn,
  type PackArtTemplate,
  packArtOrigin,
  type PackBankEntry,
  type PackCardArtRef,
  type PackCardFormat,
  type PackCatalogRef,
  type PackErrorCode,
  type PackIssue,
  type PackManifestV1,
  type PackMode,
  packOrigins,
  type PackStreamMatchers,
  type PackValidateOptions,
  type PackValidationResult,
  resolvePackCardArtUrl,
  selectPackBank,
  UNIVERSAL_MODEL_PROFILE,
  UNIVERSAL_MODEL_PROFILE_V020,
  validatePackArtTemplate,
  validatePackBankBytes,
  validatePackCatalog,
  validatePackHttpsUrl,
  validatePackLocalPath,
  validatePackManifest,
  validatePackSpatialBytes,
} from "./pack.js";
export {
  type AppearanceBox,
  type AppearanceEvent,
  type AppearanceEventKind,
  type CardAppearance,
  CardAppearanceScanner,
  type NormalizedRect,
  type ScannerOptions,
  type ScanStepResult,
  scanVideo,
} from "./scanner.js";
export {
  CROP_SIG_LEN,
  CROP_SIG_SIDE,
  CropDiffCache,
  cropSignature16,
  cropSignatureMad,
  DEFAULT_CROP_DIFF_THRESHOLD,
  DEFAULT_CROP_MATCH_IOU,
} from "./crop-diff.js";
export {
  DEFAULT_TILE_MAD_THRESHOLD,
  excludedTileMask,
  maxTileMadOf,
  type NormalizedTileRect,
  TILE_COLS,
  TILE_ROWS,
  TileMadGate,
  type TileMadResult,
  tileSignature,
} from "./tile-mad.js";
export {
  type AmbientCard,
  attachVideoFrameCounter,
  DEFAULT_PUSH_LIMITS,
  NoncePortBinder,
  type PrivatePort,
  type PushBox,
  type PushControllerDeps,
  type PushControllerState,
  type PushHoldMode,
  type PushHoverCard,
  PushHoverController,
  type PushLimits,
  type PushWorkerReq,
  type PushWorkerRes,
  type VideoFrameSource,
} from "./push-hover.js";

export {
  BoardGraph,
  boardTrackHintsFromStep,
  boxCoverFrac,
  boxIou,
  DEFAULT_BOARD_GRAPH_CONFIG,
  DETECTOR_HAND_CLASS,
  observationsFromAnalysis,
  solveAssignment,
  solveGatedAssignment,
  trackSnapshotToJson,
  type ArchetypeCatalogOptions,
  type BoardCandidate,
  type BoardGraphConfig,
  type BoardObservation,
  type BoardStepOptions,
  type BoardStepResult,
  type BoardTrackInspectorHint,
  type BoardTrackState,
  type PixelBox,
  type RemovedTrackReason,
  type RemovedTrackRecord,
  type TrackProvenance,
  type TrackSnapshot,
  type ZonePrior,
} from "./board-graph.js";
export {
  axisPoseFoldDeg,
  cardStateV2ToJson,
  circularDiffDeg,
  circularMeanDeg,
  classifyFoldedPose,
  DEFAULT_ANGLE_AGREE_DEG,
  DEFAULT_CENTER_BAND_FRAC,
  DEFAULT_DISCARD_CONFIRM_WINDOW_SEC,
  DEFAULT_DISCARD_MIN_REPLACEMENTS,
  DEFAULT_DISCARD_SPOT_RADIUS_SHORT_EDGES,
  DEFAULT_DISCARD_STALE_SEC,
  DEFAULT_HAND_PROXIMITY_MARGIN,
  DEFAULT_HAND_PROXIMITY_WINDOW_SEC,
  DEFAULT_HUD_BORDER_AREA_MULT,
  DEFAULT_HUD_BORDER_FRAC,
  DEFAULT_HUD_GLOBAL_AREA_MULT,
  DEFAULT_HUD_MIN_TRACKS,
  DEFAULT_MOVE_AGREE_SHORT_EDGES,
  DEFAULT_MOVE_DIST_SHORT_EDGES,
  DEFAULT_REID_MAX_AGE_SEC,
  DEFAULT_REID_MAX_RETIRED,
  DEFAULT_SETTLE_FRAMES,
  DEFAULT_TABLE_STATE_CONFIG,
  DEFAULT_TAP_FOLD_DEG,
  DEFAULT_UNTAP_FOLD_DEG,
  eventsToJsonl,
  foldRelativeDeg,
  layoutSuggestionToJson,
  pointInRect,
  SeatSpec,
  suggestLayout,
  TABLE_EVENT_SCHEMA_VERSION,
  tableEventV2ToJson,
  tableEventV2ToJsonl,
  TableLayout,
  TableStateV2,
  validateNormalizedRect,
  validateTableLayout,
  validateTableStateConfig,
  wrapDeg180,
  type CardStateV2,
  type LayoutKind,
  type LayoutSuggestion,
  type PoseKind,
  type SuggestLayoutOptions,
  type TableEventKind,
  type TableEventV2,
  type TableLayoutOptions,
  type TableLayoutPresetOptions,
  type TableNormalizedRect,
  type TableStateConfig,
  type TableStateSnapshot,
  type TableStepOptions,
  type TableStepResult,
} from "./table-state.js";
export { type AABB, type Candidate, iou, nonMaxSuppression, type Point, type Quad, type Rect } from "./boxes.js";
export { type EmbeddingBank, parseBank, parseBankBinary } from "./bank.js";
export {
  buildBrowserPack,
  type BrowserPackItem,
  type BrowserPackSpatialOptions,
  type BuildBrowserPackInput,
  type BuiltBrowserPack,
  buildZipBytes,
  crc32,
  encodeBankBinary,
  type EncodeBankBinaryInput,
  encodeFp16,
  encodeFp16Vector,
  l2NormalizeFloat32,
  type ZipEntryInput,
} from "./bank-writer.js";
export { languageName, viewerLanguage } from "./language.js";
export { type AnalysisMode, cadenceMs, type GeometricScope, type MeasuredPacingOption, type SessionMode } from "./cadence.js";
export { analysisSize, captureFrame, type FrameSource, MAX_ANALYSIS_WIDTH, MIN_ANALYSIS_WIDTH } from "./capture.js";
export { BACK_CLASS, type DecodeSettings, decodeDetections, decodeQuadDetections, DEFAULT_DECODE, FACE_CLASS, HAND_CLASS, validBox, validQuadDetections } from "./detector/decode.js";
export { Detector, type DetectorSettings, type Frame, type FrameDetector } from "./detector/detector.js";
export { DEFAULT_LETTERBOX, letterboxBgr, letterboxGeometry, type LetterboxSettings, toDetectorTensor } from "./detector/letterbox.js";
export {
  canonicalizeQuad,
  cardUpAngleDeg,
  foldAngleDeg,
  isConvexQuad,
  pointInQuad,
  polygonArea,
  QUAD_BOX_COLUMNS,
  QUAD_CORNER_COLUMNS,
  quadAabb,
  quadAxisAngleDeg,
  quadCoverFrac,
  quadIou,
  quadNms,
  quadRect,
  quadTiltDeg,
  solveHomography,
  warpQuadRgba,
} from "./detector/quad.js";
export {
  type BatchEmbedder,
  Embedder,
  type EmbedderSettings,
  PATCH_TOKENS_OUTPUT_NAME,
  SPATIAL_OUTPUT_NAME,
  type SpatialBatchResult,
} from "./embedder.js";
export {
  decodeSpatialCard,
  DEFAULT_DINOV2_Q2_THRESHOLD,
  DEFAULT_Q2_THRESHOLD,
  eagerSpatialStore,
  encodeSpatialV1,
  encodeSpatialV2,
  type EncodeSpatialV1Input,
  type EncodeSpatialV2Input,
  isSpatialIndex,
  normalizeSpatialChw,
  parseSpatialHeader,
  parseSpatialIndex,
  poolSpatialCells,
  type QuantizedSpatialCards,
  quantizeSpatialCards,
  type QuantizeSpatialCardsOptions,
  SPATIAL_FORMAT_VERSION,
  SPATIAL_FORMAT_VERSION_V2,
  SPATIAL_KIND,
  SPATIAL_MAGIC_PREFIX,
  SPATIAL_PRESETS,
  spatialBankMismatch,
  spatialBytesPerCard,
  spatialCardByteRange,
  spatialShapeMismatch,
  type SpatialBits,
  type SpatialCardStore,
  type SpatialHeader,
  type SpatialIndex,
  type SpatialPresetName,
  type SpatialScale,
  type SpatialScaleCells,
  type SpatialScaleSpec,
} from "./spatial/index.js";
export { LazyRangeSpatialIndex, type LazySpatialOptions } from "./spatial/range-index.js";
export {
  computeHandVisibilityMask,
  DEFAULT_MIN_VISIBLE_FRACTION,
  type OccluderRegion,
  type VisibilityMaskOptions,
} from "./spatial/mask.js";
export { DEFAULT_SPATIAL_CONFIG, parseSpatialConfig, type SpatialConfig, SpatialStage } from "./spatial/stage.js";
export type { SpatialStatus } from "./messages.js";
export { type AnalysisState, FrameScheduler, HOVER_MAX_AGE_MS, replyRejection } from "./frame-scheduler.js";
export { computeCardQuad, type LayerCard, type NormalizedBounds, pointInConvexQuad, resolveHoveredCard } from "./hover-geometry.js";
export { HOVER_SELECTIONS, type HoverOutcome, type HoverSelection, hoverOrder, resolveHover, selectHoverLayer } from "./hover-layer.js";
export {
  type Box,
  compatible,
  correspondences,
  type Correspondence,
  fitFrame,
  fitFrameDetail,
  type FitParams,
  type FrameFitOutcome,
  iou as layoutIoU,
  type Layout,
  type LayoutCard,
  LAYOUT_FIT_DEFAULTS,
  layoutExtent,
  type Observation,
  placementDistance,
  project,
  type Region,
  toRegion,
  type Transform,
} from "./layout-fit.js";
export { classifyAccept, classifyHitbox, coverage, exitLatency, fitError, type Hitbox, type TruthCard } from "./layout-metrics.js";
export {
  clockUsable,
  FIDUCIAL_POINTS,
  type LayoutCandidate,
  type LayoutRecording,
  latestOffered,
  offeredCandidates,
  type ProbeScheduler,
  readLayoutRecording,
  recordingSource,
  type Replay,
  replayRecording,
  sceneAt,
  timedFrames,
  truthCandidate,
  truthUsable,
} from "./layout-recording.js";
export {
  type Display,
  type FrameInput,
  type LayoutConfig,
  layoutConfigError,
  LayoutRegistration,
  type LayoutSource,
  RATIO_POOL_SIZE,
  type State as LayoutState,
  suppressedInstances,
  type Verdict,
} from "./layout-state.js";
export { MismatchMonitor, MONITOR_DEFAULTS } from "./mismatch-monitor.js";
export { groupsByKey, type IdentityDisplay, type IdentityGroups, IdentityMap, type IdentityRule, parseIdentityGroups } from "./identity.js";
export type { FrameEnvelope, FrameResult, ReleaseProgress, ReleaseStatus, TiltedStatus, WorkerReply, WorkerRequest } from "./messages.js";
export { boxAverageRgb, PREPROCESSING, type PreprocessingContract, rotateTensor90, toContractTensor } from "./preprocess.js";
export { EXECUTION_PROVIDERS, type ExecutionProvider } from "./providers.js";
export {
  chooseLook,
  cropRgba,
  focusGroup,
  lookAccepted,
  recognizeFrame,
  type RecognizeSubsetOptions,
  type ScoredFrame,
  type ScoredProposal,
  type TiltedEvidence,
  type TiltedRun,
  tiltedOrder,
} from "./recognition.js";
export {
  DEFAULT_TILTED_RETRY,
  estimateTilt,
  OUTLINE_MIN_TILT,
  outlineFromTilt,
  outlineRect,
  rectFromAabb,
  sampleRect,
  tiltedRects,
  type TiltedRetrySettings,
} from "./tilt.js";
export {
  type AcceptRule,
  type AllowlistMode,
  type AllowlistOptions,
  DEFAULT_ACCEPT,
  DEFAULT_ALLOWLIST_BOOST,
  EmbeddingRecognizer,
  NO_OTHER_IDENTITY,
  type PooledMatch,
  type ScoredMatch,
  type TopKCandidate,
} from "./recognizer.js";
export {
  type CatalogCard,
  externalIdsError,
  loadReleaseData,
  parseCatalog,
  parseRelease,
  type ReleaseData,
  sha256HexWebCrypto,
  type VisionRelease,
} from "./release.js";
export { resizeBilinearRgb } from "./resize.js";
export { TemporalGate } from "./temporal-gate.js";
export { poolEmbeddings, Tracker } from "./tracker.js";
