// SPDX-License-Identifier: Apache-2.0
// Single-state-machine push hover controller and nonce-bound private port handshake.
//
// Owns pointer authority (trusted events only, 10s grace, 5s reading linger, 60s max rest cap),
// video-frame-counter caching (zero wasted frame grabs on still video; instant lazy hover switch
// over `hover-cached`), slow-start single-picture grant, SHOWN_HOLD / READING_HOLD, optional
// Phase-2 ambient idle stepping (`ambientMode: "off" | "boxes" | "recognized-idle"` with pointer
// preemption), idle worker unload + auto-resume, and 1-restart crash fallback.
//
// Pure TypeScript with zero model runtime, WebAssembly, OpenCV, or extension globals so it can
// be bundled safely into any extension realm (checked by test/bundle-purity.test.ts).

import type { AmbientMode } from "./pipeline.js";

/** Axis-aligned normalized or pixel box on the video picture. */
export interface PushBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** Card shown in the hover tooltip. */
export interface PushHoverCard {
  cardId: string;
  name: string;
  /** The remote release the card was recognized with; absent for the bundled release. */
  releaseId?: string;
  box: PushBox;
  others: readonly PushBox[];
  /** Turned outline fields (same contract as `ShownCard`); absent for an upright card. */
  rotation?: number;
  localWidth?: number;
  localHeight?: number;
  held?: true;
}

/** Frame grabbed from the video element for `identify`. */
export interface GrabbedFrame {
  bitmap: unknown;
  frameId: number;
}

/** Recognized off-pointer card reported by Phase-2 `"recognized-idle"` ambient passes. */
export interface AmbientCard {
  cardId: string;
  name: string;
  box: PushBox;
}

export type PushHoldMode = "none" | "shown" | "reading";

export interface PushLimits {
  /** Active grace after the last trusted pointer event (S-B2). */
  graceMs: number;
  /** Reading linger after a card was shown while the mouse rests (S-B3). */
  lingerMs: number;
  /** Absolute cap on resting-pointer capture authority (S-B4). */
  maxRestMs: number;
  /** Minimum spacing between fresh video-frame captures while video is advancing. */
  cadenceMs: number;
  /** Maximum duration SHOWN_HOLD bridges transient misses (S-W6). */
  shownHoldMs: number;
  /** Number of consecutive misses that end SHOWN_HOLD (S-W6). */
  shownHoldMisses: number;
  /** Inactivity window after which an idle ready worker is unloaded (S-A4). */
  idleUnloadMs: number;
  /** Maximum off-pointer faces recognized per Phase-2 `"recognized-idle"` slice. */
  ambientStepFaces: number;
  /** Watchdog timeout for an in-flight worker request after the first analysis completes. */
  requestTimeoutMs: number;
  /** Watchdog timeout for the opening worker request (allows shader compilation / warm-up). */
  openingRequestTimeoutMs: number;
}

export const DEFAULT_PUSH_LIMITS: Readonly<PushLimits> = Object.freeze({
  graceMs: 10_000,
  lingerMs: 5_000,
  maxRestMs: 60_000,
  cadenceMs: 500,
  shownHoldMs: 5_000,
  shownHoldMisses: 2,
  idleUnloadMs: 600_000,
  ambientStepFaces: 4,
  requestTimeoutMs: 10_000,
  openingRequestTimeoutMs: 20_000,
});

/** Messages sent to the worker over a private MessagePort (invisible to the host page). */
export type PushWorkerReq =
  | { kind: "identify"; seq: number; frameId: number; point: { x: number; y: number }; ambientMode: AmbientMode; bitmap?: unknown }
  | { kind: "hover-cached"; seq: number; frameId: number; point: { x: number; y: number } }
  | { kind: "ambient-step"; seq: number; frameId: number; maxFaces: number };

/** Replies from the worker over the private MessagePort. */
export type PushWorkerRes =
  | { kind: "ready"; analysisWidth?: { min: number; max: number }; backend?: string }
  | {
      kind: "answer";
      seq: number;
      frameId: number;
      card: PushHoverCard | null;
      boxAtPoint: boolean;
      ambientBoxes?: readonly PushBox[];
      ambientCards?: readonly AmbientCard[];
      pendingAmbient?: number;
    }
  | {
      kind: "ambient-answer";
      seq: number;
      frameId: number;
      ambientCards: readonly AmbientCard[];
      pendingAmbient: number;
    }
  | { kind: "crashed"; reason: string };

/** Minimal private message port abstraction (maps directly to native MessagePort). */
export interface PrivatePort {
  post(msg: PushWorkerReq): void;
  close(): void;
}

/**
 * Out-of-band one-shot nonce handshake binding a private port between an isolated content script
 * and an extension compute realm. Host page scripts cannot learn `expectedNonce`, so any forged
 * message is dropped and replay attempts after bind are rejected.
 */
export class NoncePortBinder<T = PrivatePort> {
  private bound = false;

  constructor(private readonly expectedNonce: string) {}

  tryBind(nonce: unknown, port: T | null): T | null {
    if (this.bound || this.expectedNonce.length === 0 || typeof nonce !== "string" || nonce !== this.expectedNonce || port === null) {
      return null;
    }
    this.bound = true;
    return port;
  }

  get isBound(): boolean {
    return this.bound;
  }
}

export interface PushControllerDeps {
  now: () => number;
  limits?: Partial<PushLimits>;
  hold?: PushHoldMode;
  /** Ambient overlay strategy. Default `"off"` (Phase-1 focus-only tooltip only). */
  ambientMode?: AmbientMode;
  /** Grab the current video picture only when `frameId` changed since the worker's cached frame.
   *  May return synchronously or a Promise (e.g. `createImageBitmap`); stale bitmaps resolved after
   *  a leave, discontinuity, crash, or stop are closed automatically. */
  grabFrame: () => GrabbedFrame | null | Promise<GrabbedFrame | null>;
  /** Spawn (or resume) worker over a private port; `bundledFallback` is true on crash restart. */
  spawnWorker: (bundledFallback: boolean, onMessage: (res: PushWorkerRes) => void) => PrivatePort;
  /** Called whenever the shown tooltip card changes (Phase-1 priority). */
  onShown: (card: PushHoverCard | null) => void;
  /** Called when the worker reports `ready`, with the release's analysis width and backend if supplied. */
  onReady?: (analysisWidth?: { min: number; max: number }, backend?: string) => void;
  /** Called after `checkIdle()` unloads an idle worker so a host can tear down its frames. */
  onIdle?: () => void;
  /** Called when the worker crashes or an in-flight request times out. Returning `true` indicates
   *  the host took over recovery (skipping the controller's default bundled restart). */
  onCrash?: (reason: string, backend: string | null) => boolean | void;
  /** Called when the worker enters the terminal `"failed"` state after exhausting restarts. */
  onError?: (reason: string) => void;
  /** Optional timers override for watchdog timeouts in tests. */
  timers?: { set(fn: () => void, ms: number): unknown; clear(handle: unknown): void };
  /** Called with detector face boxes when `ambientMode` is `"boxes"` or `"recognized-idle"`. */
  onAmbientBoxes?: (boxes: readonly PushBox[]) => void;
  /** Called with incrementally recognized off-pointer cards when `ambientMode === "recognized-idle"`. */
  onAmbientCards?: (cards: readonly AmbientCard[]) => void;
  /** Optional idle scheduler (e.g., wrapping `requestIdleCallback` or a timer) returning a cancel
   *  function. Used in `"recognized-idle"` mode to drive Phase-2 slices after tooltip publication;
   *  cancelled immediately on any pointer move or discontinuity. */
  scheduleIdle?: (run: () => void) => () => void;
}

export interface PushControllerState {
  readonly worker: "idle" | "loading" | "ready" | "failed";
  readonly restarts: number;
  readonly inFlight: boolean;
  readonly ambientInFlight: boolean;
  readonly cachedFrameId: number | null;
  readonly pendingAmbient: number;
  readonly shown: PushHoverCard | null;
}

interface PointerState {
  x: number;
  y: number;
  touch: boolean;
  lastTrustedAt: number;
  inside: boolean;
}

interface HoldState {
  card: PushHoverCard;
  area: PushBox[];
  lastSeenAt: number;
  misses: number;
  held: boolean;
  /** True when the hold began from a stale-frame `hover-cached` reply on a playing video; the
   *  first fresh `identify` reply may supersede it with the card now under the pointer. */
  provisional: boolean;
}

function insideBox(p: { x: number; y: number }, b: PushBox): boolean {
  return p.x >= b.x && p.x <= b.x + b.width && p.y >= b.y && p.y <= b.y + b.height;
}

function isPromiseLike<T>(value: unknown): value is PromiseLike<T> {
  return (typeof value === "object" || typeof value === "function") && value !== null && typeof (value as { then?: unknown }).then === "function";
}

function closeBitmap(bitmap: unknown): void {
  if (typeof bitmap === "object" && bitmap !== null && typeof (bitmap as { close?: unknown }).close === "function") {
    (bitmap as { close(): void }).close();
  }
}

/** A look's box for a still card differs from the last by a few pixels; edges within 5 % of the
 *  card's size (and tilt within 2 degrees) are treated as steady so outlines do not jitter (S-W8). */
const STEADY_BOX = 0.05;
const STEADY_TURN_DEG = 2;

function steadyBox(a: PushBox, b: PushBox): boolean {
  const w = Math.max(a.width, b.width) * STEADY_BOX;
  const h = Math.max(a.height, b.height) * STEADY_BOX;
  return (
    Math.abs(a.x - b.x) <= w &&
    Math.abs(a.x + a.width - (b.x + b.width)) <= w &&
    Math.abs(a.y - b.y) <= h &&
    Math.abs(a.y + a.height - (b.y + b.height)) <= h
  );
}

function steadyCard(a: PushHoverCard, b: PushHoverCard): boolean {
  if (a.cardId !== b.cardId || (a.held === true) !== (b.held === true)) return false;
  if (!steadyBox(a.box, b.box)) return false;
  const rotA = a.rotation ?? 0;
  const rotB = b.rotation ?? 0;
  let turn = rotB - rotA;
  if (Math.abs(turn) > 45) turn -= Math.sign(turn) * 90;
  if (Math.abs(turn) > STEADY_TURN_DEG) return false;
  const wA = a.localWidth ?? a.box.width;
  const wB = b.localWidth ?? b.box.width;
  const hA = a.localHeight ?? a.box.height;
  const hB = b.localHeight ?? b.box.height;
  return Math.abs(wA - wB) <= Math.max(wA, wB) * STEADY_BOX && Math.abs(hA - hB) <= Math.max(hA, hB) * STEADY_BOX;
}

/**
 * Minimal `<video>` surface for `requestVideoFrameCallback`-driven frame counting.
 */
export interface VideoFrameSource {
  requestVideoFrameCallback?: (cb: (now: number, meta: { presentedFrames: number; mediaTime: number }) => void) => number;
  cancelVideoFrameCallback?: (handle: number) => void;
}

/**
 * Subscribe to a video's presented frame counter via `requestVideoFrameCallback`, returning a
 * cleanup function. No-ops safely when the browser/element lacks `requestVideoFrameCallback`.
 */
export function attachVideoFrameCounter(
  video: VideoFrameSource,
  onFrame: (presentedFrames: number, mediaTimeSec: number) => void,
): () => void {
  if (typeof video.requestVideoFrameCallback !== "function") return () => {};
  let active = true;
  let handle: number | null = null;
  const tick = (_now: number, meta: { presentedFrames: number; mediaTime: number }): void => {
    if (!active) return;
    handle = null;
    onFrame(meta.presentedFrames, meta.mediaTime);
    if (active && typeof video.requestVideoFrameCallback === "function") {
      handle = video.requestVideoFrameCallback(tick);
    }
  };
  handle = video.requestVideoFrameCallback(tick);
  return () => {
    active = false;
    if (handle !== null && typeof video.cancelVideoFrameCallback === "function") {
      video.cancelVideoFrameCallback(handle);
    }
    handle = null;
  };
}

const defaultPushTimers = {
  set: (fn: () => void, ms: number): unknown => setTimeout(fn, ms),
  clear: (handle: unknown): void => clearTimeout(handle as ReturnType<typeof setTimeout>),
};

/**
 * Single push-driven hover controller: owns pointer authority, cadence, hold, Phase-2 ambient
 * idle scheduling, idle unload, in-flight request watchdog, and 1-restart crash fallback.
 */
export class PushHoverController {
  private readonly limits: PushLimits;
  private readonly timers: { set(fn: () => void, ms: number): unknown; clear(handle: unknown): void };
  private holdMode: PushHoldMode;
  private readonly ambientMode: AmbientMode;
  private port: PrivatePort | null = null;
  private workerState: "idle" | "loading" | "ready" | "failed" = "idle";
  private restarts = 0;
  private hasAnalyzed = false;
  private activeBackend: string | null = null;
  private requestTimer: unknown = null;
  private seq = 0;
  private ambientSeq = 0;
  private grabSeq = 0;
  private grabbing = false;
  private inFlight = false;
  private ambientInFlight = false;
  private pointerNeedsPush = false;
  private cancelIdle: (() => void) | null = null;
  private lastSentAt = -Infinity;
  private lastActivityAt = -Infinity;
  private workerCachedFrameId: number | null = null;
  private lastAnsweredFrameId: number | null = null;
  private lastAnsweredPoint: { x: number; y: number } | null = null;
  private inFlightPoint: { x: number; y: number } | null = null;
  private inFlightStaleCache = false;
  private currentFrameId = 0;
  private pendingAmbient = 0;
  private pointer: PointerState | null = null;
  private slowStartSpent = false;
  private shown: PushHoverCard | null = null;
  private lastShownAt = -Infinity;
  private hold: HoldState | null = null;

  constructor(private readonly deps: PushControllerDeps) {
    this.limits = { ...DEFAULT_PUSH_LIMITS, ...deps.limits };
    this.timers = deps.timers ?? defaultPushTimers;
    this.holdMode = deps.hold ?? "shown";
    this.ambientMode = deps.ambientMode ?? "off";
  }

  get state(): PushControllerState {
    return {
      worker: this.workerState,
      restarts: this.restarts,
      inFlight: this.inFlight || this.grabbing,
      ambientInFlight: this.ambientInFlight,
      cachedFrameId: this.workerCachedFrameId,
      pendingAmbient: this.pendingAmbient,
      shown: this.shown,
    };
  }

  /** Switch hold mode (e.g. when `keepCard` changes in storage) without restarting the worker. */
  setHold(mode: PushHoldMode): void {
    if (this.holdMode === mode) return;
    this.holdMode = mode;
    this.hold = null;
    this.lastAnsweredFrameId = null;
    this.lastAnsweredPoint = null;
    this.publish(null);
    this.maybePush(this.deps.now(), false);
  }

  /** Preload the worker ahead of the first pointer move (e.g. when a video starts playing, S-A1/S-A7). */
  preload(): void {
    this.lastActivityAt = this.deps.now();
    this.ensureWorker();
  }

  /** Called from trusted pointermove / pointerdown inside the video picture. Untrusted events are ignored. */
  onPointer(ev: { isTrusted: boolean; x: number; y: number; touch: boolean }): void {
    if (!ev.isTrusted) return;
    const t = this.deps.now();
    this.pointer = { x: ev.x, y: ev.y, touch: ev.touch, lastTrustedAt: t, inside: true };
    this.slowStartSpent = false;
    this.lastActivityAt = t;
    // Phase-1 hover preempts any pending Phase-2 ambient work immediately.
    this.cancelScheduledAmbient();
    if (this.inFlight || this.grabbing || this.ambientInFlight) {
      this.pointerNeedsPush = true;
    }
    this.ensureWorker();
    this.recheckHoldOnMove();
    this.maybePush(t, false);
  }

  /** Pointer left picture, page hidden, or touch canceled. */
  onLeave(): void {
    this.grabSeq += 1;
    this.grabbing = false;
    this.pointer = null;
    this.hold = null;
    this.pointerNeedsPush = false;
    this.lastAnsweredPoint = null;
    this.lastAnsweredFrameId = null;
    this.inFlightPoint = null;
    this.cancelScheduledAmbient();
    this.publish(null);
  }

  /** Video advanced to a new presented frame (driven by `requestVideoFrameCallback`). */
  onVideoFrame(frameId: number): void {
    if (frameId === this.currentFrameId) return;
    this.currentFrameId = frameId;
    if (this.inFlight || this.grabbing || this.ambientInFlight) {
      this.pointerNeedsPush = true;
    }
    this.maybePush(this.deps.now(), false);
  }

  /** Seek or source switch: invalidate cached frame, hold, and ambient state immediately. */
  onDiscontinuity(): void {
    this.grabSeq += 1;
    this.grabbing = false;
    this.workerCachedFrameId = null;
    this.lastAnsweredFrameId = null;
    this.lastAnsweredPoint = null;
    this.inFlightPoint = null;
    this.pendingAmbient = 0;
    this.hold = null;
    this.cancelScheduledAmbient();
    this.publish(null);
    this.clearAmbient();
    this.maybePush(this.deps.now(), false);
  }

  /** Trigger one Phase-2 `"recognized-idle"` slice when idle and faces remain pending. */
  flushAmbientIdle(): boolean {
    this.cancelScheduledAmbient();
    if (
      this.ambientMode !== "recognized-idle" ||
      this.workerState !== "ready" ||
      this.inFlight ||
      this.grabbing ||
      this.ambientInFlight ||
      !this.port ||
      this.workerCachedFrameId === null ||
      this.pendingAmbient <= 0
    ) {
      return false;
    }
    this.ambientInFlight = true;
    this.ambientSeq = ++this.seq;
    this.lastActivityAt = this.deps.now();
    this.armRequestWatchdog();
    this.port.post({
      kind: "ambient-step",
      seq: this.ambientSeq,
      frameId: this.workerCachedFrameId,
      maxFaces: this.limits.ambientStepFaces,
    });
    return true;
  }

  /** Periodic idle check (only needed every few seconds when idle, never 250ms polling). */
  checkIdle(): void {
    if (this.workerState !== "ready" || this.inFlight || this.grabbing || this.ambientInFlight || this.shown !== null) return;
    if (this.deps.now() - this.lastActivityAt >= this.limits.idleUnloadMs) {
      this.clearRequestWatchdog();
      this.grabSeq += 1;
      this.cancelScheduledAmbient();
      this.port?.close();
      this.port = null;
      this.workerState = "idle";
      this.hasAnalyzed = false;
      this.workerCachedFrameId = null;
      this.lastAnsweredFrameId = null;
      this.lastAnsweredPoint = null;
      this.pendingAmbient = 0;
      this.deps.onIdle?.();
    }
  }

  /** Cleanly shut down the controller and release its worker port. */
  stop(): void {
    this.clearRequestWatchdog();
    this.grabSeq += 1;
    this.grabbing = false;
    this.cancelScheduledAmbient();
    this.port?.close();
    this.port = null;
    this.workerState = "idle";
    this.hasAnalyzed = false;
    this.inFlight = false;
    this.ambientInFlight = false;
    this.pointerNeedsPush = false;
    this.workerCachedFrameId = null;
    this.lastAnsweredFrameId = null;
    this.lastAnsweredPoint = null;
    this.inFlightPoint = null;
    this.pendingAmbient = 0;
    this.pointer = null;
    this.hold = null;
    this.publish(null);
    this.clearAmbient();
  }

  private clearRequestWatchdog(): void {
    if (this.requestTimer !== null) {
      this.timers.clear(this.requestTimer);
      this.requestTimer = null;
    }
  }

  private armRequestWatchdog(): void {
    this.clearRequestWatchdog();
    const timeoutMs = this.hasAnalyzed ? this.limits.requestTimeoutMs : this.limits.openingRequestTimeoutMs;
    if (!(timeoutMs > 0 && Number.isFinite(timeoutMs))) return;
    this.requestTimer = this.timers.set(() => {
      this.requestTimer = null;
      if (this.workerState !== "ready" || (!this.inFlight && !this.ambientInFlight)) return;
      this.handleCrash(`request timed out after ${timeoutMs} ms`);
    }, timeoutMs);
  }

  private handleCrash(reason: string): void {
    const backend = this.activeBackend;
    this.clearRequestWatchdog();
    this.grabSeq += 1;
    this.grabbing = false;
    this.cancelScheduledAmbient();
    this.port?.close();
    this.port = null;
    this.inFlight = false;
    this.inFlightPoint = null;
    this.ambientInFlight = false;
    this.pointerNeedsPush = false;
    this.pendingAmbient = 0;
    this.hold = null;
    this.publish(null);
    this.clearAmbient();
    if (this.deps.onCrash?.(reason, backend) === true) {
      this.workerState = "idle";
      return;
    }
    if (this.workerState === "ready" && this.restarts < 1) {
      this.restarts += 1;
      this.startWorker(true);
    } else {
      this.workerState = "failed";
      this.deps.onError?.(reason);
    }
  }

  private ensureWorker(): void {
    if (this.workerState === "idle") {
      this.startWorker(false);
    }
  }

  private startWorker(bundledFallback: boolean): void {
    this.clearRequestWatchdog();
    this.grabSeq += 1;
    this.grabbing = false;
    this.cancelScheduledAmbient();
    this.workerState = "loading";
    this.hasAnalyzed = false;
    this.activeBackend = null;
    this.inFlight = false;
    this.ambientInFlight = false;
    this.pointerNeedsPush = false;
    this.workerCachedFrameId = null;
    this.lastAnsweredFrameId = null;
    this.lastAnsweredPoint = null;
    this.inFlightPoint = null;
    this.pendingAmbient = 0;
    this.port = this.deps.spawnWorker(bundledFallback, (res) => this.onWorkerMessage(res));
  }

  private authorityAllowed(t: number, forSlowStart: boolean): boolean {
    const p = this.pointer;
    if (!p || !p.inside) return false;
    const rest = t - p.lastTrustedAt;
    if (rest > this.limits.maxRestMs) return false;
    if (rest <= this.limits.graceMs) return true;
    if (p.touch) return false;
    if (this.shown !== null || t - this.lastShownAt <= this.limits.lingerMs) return true;
    return forSlowStart && !this.slowStartSpent;
  }

  private maybePush(t: number, slowStart: boolean): void {
    if (this.workerState !== "ready" || this.inFlight || this.grabbing || this.ambientInFlight || !this.port || !this.pointer) return;
    if (!this.authorityAllowed(t, slowStart)) return;
    // Reading hold on a resting pointer past grace stops captures.
    if (this.holdMode === "reading" && this.shown !== null && t - this.pointer.lastTrustedAt > this.limits.graceMs) return;

    const frameChanged = this.workerCachedFrameId !== this.currentFrameId;
    const withinCadence = !slowStart && t - this.lastSentAt < this.limits.cadenceMs;
    if (this.workerCachedFrameId !== null && (!frameChanged || withinCadence)) {
      if (
        this.lastAnsweredFrameId === this.workerCachedFrameId &&
        this.lastAnsweredPoint !== null &&
        this.lastAnsweredPoint.x === this.pointer.x &&
        this.lastAnsweredPoint.y === this.pointer.y
      ) {
        this.pointerNeedsPush = false;
        return;
      }
      // Zero-capture lazy hover query against worker's cached frame + detector boxes.
      // Works both on paused/still video (!frameChanged) and on playing video between
      // cadence captures (withinCadence), avoiding a full cadenceMs stall on card switches.
      this.cancelScheduledAmbient();
      this.pointerNeedsPush = false;
      this.inFlight = true;
      this.lastActivityAt = t;
      const point = { x: this.pointer.x, y: this.pointer.y };
      this.inFlightPoint = point;
      this.inFlightStaleCache = frameChanged;
      this.armRequestWatchdog();
      this.port.post({
        kind: "hover-cached",
        seq: ++this.seq,
        frameId: this.workerCachedFrameId,
        point,
      });
      return;
    }
    const grabbed = this.deps.grabFrame();
    if (!grabbed) return;
    if (isPromiseLike<GrabbedFrame | null>(grabbed)) {
      if (slowStart && t - this.pointer.lastTrustedAt > this.limits.graceMs) this.slowStartSpent = true;
      this.cancelScheduledAmbient();
      this.pointerNeedsPush = false;
      this.grabbing = true;
      this.lastSentAt = t;
      this.lastActivityAt = t;
      const token = ++this.grabSeq;
      const targetPort = this.port;
      const startFrameId = this.currentFrameId;
      void Promise.resolve(grabbed).then(
        (frame) => {
          if (token !== this.grabSeq || this.workerState !== "ready" || this.port !== targetPort || !this.pointer) {
            if (frame) closeBitmap(frame.bitmap);
            return;
          }
          this.grabbing = false;
          if (!frame) {
            if (this.pointerNeedsPush) {
              this.pointerNeedsPush = false;
              this.maybePush(this.deps.now(), false);
            }
            return;
          }
          if (this.currentFrameId === startFrameId) {
            this.pointerNeedsPush = false;
          }
          this.inFlight = true;
          this.lastActivityAt = this.deps.now();
          this.currentFrameId = frame.frameId;
          const point = { x: this.pointer.x, y: this.pointer.y };
          this.inFlightPoint = point;
          this.inFlightStaleCache = false;
          this.armRequestWatchdog();
          targetPort.post({
            kind: "identify",
            seq: ++this.seq,
            frameId: frame.frameId,
            point,
            ambientMode: this.ambientMode,
            bitmap: frame.bitmap,
          });
        },
        () => {
          if (token !== this.grabSeq) return;
          this.grabbing = false;
        },
      );
      return;
    }
    if (slowStart && t - this.pointer.lastTrustedAt > this.limits.graceMs) this.slowStartSpent = true;
    this.cancelScheduledAmbient();
    this.pointerNeedsPush = false;
    this.inFlight = true;
    this.lastSentAt = t;
    this.lastActivityAt = t;
    this.currentFrameId = grabbed.frameId;
    const point = { x: this.pointer.x, y: this.pointer.y };
    this.inFlightPoint = point;
    this.inFlightStaleCache = false;
    this.armRequestWatchdog();
    this.port.post({
      kind: "identify",
      seq: ++this.seq,
      frameId: grabbed.frameId,
      point,
      ambientMode: this.ambientMode,
      bitmap: grabbed.bitmap,
    });
  }

  private onWorkerMessage(res: PushWorkerRes): void {
    const t = this.deps.now();
    if (res.kind === "ready") {
      this.workerState = "ready";
      this.activeBackend = res.backend ?? null;
      this.lastActivityAt = t;
      this.deps.onReady?.(res.analysisWidth, res.backend);
      this.maybePush(t, true);
      return;
    }
    if (res.kind === "crashed") {
      this.handleCrash(res.reason);
      return;
    }
    if (res.kind === "ambient-answer") {
      this.clearRequestWatchdog();
      this.ambientInFlight = false;
      this.hasAnalyzed = true;
      if (res.seq === this.ambientSeq && res.frameId === this.workerCachedFrameId) {
        this.pendingAmbient = Math.max(0, res.pendingAmbient);
        if (this.ambientMode === "recognized-idle") {
          this.deps.onAmbientCards?.(res.ambientCards);
        }
      }
      if (this.pointerNeedsPush) {
        this.pointerNeedsPush = false;
        this.maybePush(t, false);
      }
      if (!this.inFlight && !this.grabbing && this.ambientMode === "recognized-idle" && this.pendingAmbient > 0) {
        this.scheduleNextAmbient();
      }
      return;
    }
    if (res.seq !== this.seq) return; // stale response after discontinuity/restart
    this.clearRequestWatchdog();
    this.inFlight = false;
    this.hasAnalyzed = true;
    const answeredPoint = this.inFlightPoint;
    const staleCache = this.inFlightStaleCache;
    this.inFlightPoint = null;
    this.inFlightStaleCache = false;
    this.workerCachedFrameId = res.frameId;
    this.lastAnsweredFrameId = res.frameId;
    this.lastAnsweredPoint = answeredPoint;
    this.pendingAmbient = Math.max(0, res.pendingAmbient ?? 0);

    // Phase-1 tooltip publication always completes before any Phase-2 ambient work.
    this.applyAnswer(res.card, res.boxAtPoint, t, staleCache);
    if (this.ambientMode !== "off" && res.ambientBoxes !== undefined) {
      this.deps.onAmbientBoxes?.(res.ambientBoxes);
    }
    if (this.ambientMode === "recognized-idle" && res.ambientCards !== undefined) {
      this.deps.onAmbientCards?.(res.ambientCards);
    }

    // If pointer moved or video advanced while in flight, serve Phase-1 immediately.
    if (this.pointerNeedsPush) {
      this.pointerNeedsPush = false;
      this.maybePush(t, false);
    }
    if (!this.inFlight && !this.grabbing && this.ambientMode === "recognized-idle" && this.pendingAmbient > 0) {
      this.scheduleNextAmbient();
    }
  }

  private scheduleNextAmbient(): void {
    if (!this.deps.scheduleIdle || this.cancelIdle !== null) return;
    if (this.ambientMode !== "recognized-idle" || this.pendingAmbient <= 0 || this.inFlight || this.grabbing || this.ambientInFlight) return;
    this.cancelIdle = this.deps.scheduleIdle(() => {
      this.cancelIdle = null;
      this.flushAmbientIdle();
    });
  }

  private cancelScheduledAmbient(): void {
    if (this.cancelIdle !== null) {
      const cancel = this.cancelIdle;
      this.cancelIdle = null;
      cancel();
    }
  }

  private clearAmbient(): void {
    if (this.ambientMode !== "off") {
      this.deps.onAmbientBoxes?.([]);
    }
    if (this.ambientMode === "recognized-idle") {
      this.deps.onAmbientCards?.([]);
    }
  }

  private applyAnswer(fresh: PushHoverCard | null, boxAtPoint: boolean, t: number, staleCache: boolean): void {
    if (!this.pointer) {
      this.hold = null;
      this.publish(null);
      return;
    }
    if (this.holdMode === "none") {
      this.publish(fresh);
      return;
    }
    if (this.holdMode === "shown") {
      if (fresh) {
        this.hold = { card: fresh, area: [fresh.box], lastSeenAt: t, misses: 0, held: false, provisional: false };
        this.publish(fresh);
        return;
      }
      if (this.hold && insideBox(this.pointer, this.hold.card.box) && !boxAtPoint) {
        this.hold.misses += 1;
        if (this.hold.misses < this.limits.shownHoldMisses && t - this.hold.lastSeenAt < this.limits.shownHoldMs) {
          this.publish(this.hold.card);
          return;
        }
      }
      this.hold = null;
      this.publish(null);
      return;
    }
    // READING_HOLD: keep card while pointer stays in union of seen boxes; mark `held` after 2 misses.
    // A hold begun from a stale-frame `hover-cached` reply on a playing video is provisional until
    // the first fresh `identify` arrives, so rapid A -> B -> C re-entry replaces stale B on the
    // first hover instead of locking onto it (S-W4).
    if (this.hold && this.hold.area.some((b) => insideBox(this.pointer!, b))) {
      if (!staleCache && this.hold.provisional) {
        if (fresh && fresh.cardId !== this.hold.card.cardId) {
          this.hold = { card: fresh, area: [fresh.box], lastSeenAt: t, misses: 0, held: false, provisional: false };
          this.publish(fresh);
          return;
        }
        this.hold.provisional = false;
      }
      if (fresh && fresh.cardId === this.hold.card.cardId) {
        this.hold.card = fresh;
        this.hold.area.push(fresh.box);
        this.hold.lastSeenAt = t;
        this.hold.misses = 0;
        this.hold.held = false;
        this.publish(fresh);
        return;
      }
      this.hold.misses += 1;
      if (this.hold.misses >= 2) this.hold.held = true;
      this.publish(this.hold.held ? { ...this.hold.card, held: true } : this.hold.card);
      return;
    }
    if (fresh) {
      this.hold = { card: fresh, area: [fresh.box], lastSeenAt: t, misses: 0, held: false, provisional: staleCache };
      this.publish(fresh);
    } else {
      this.hold = null;
      this.publish(null);
    }
  }

  private recheckHoldOnMove(): void {
    if (!this.hold || !this.pointer) return;
    const inArea = this.hold.area.some((b) => insideBox(this.pointer!, b));
    if (!inArea) {
      this.hold = null;
      this.publish(null);
    }
  }

  private publish(card: PushHoverCard | null): void {
    const t = this.deps.now();
    if (card !== null) this.lastShownAt = t;
    const prev = this.shown;
    if (prev === null ? card === null : card !== null && steadyCard(prev, card)) {
      return;
    }
    this.shown = card;
    this.deps.onShown(card);
  }
}
