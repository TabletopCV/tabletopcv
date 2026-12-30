// SPDX-License-Identifier: Apache-2.0
// Collapsible right-edge Shadow-DOM in-player drawer for YouTube and Twitch viewers.
//
// Strictly constructs all DOM nodes via `document.createElement` / `createElementNS` + `textContent`
// (zero `innerHTML`, H5 compliant). Anchors inside the video player container so normal, theatre,
// and fullscreen modes all keep it attached to the video without covering hovered card tooltips
// (tooltip iframe sits at z-index 2147483646; drawer sits at 2147483644).

import {
  CARD_SIZE_DEFAULT,
  CARD_SIZE_MAX,
  CARD_SIZE_MIN,
  CARD_SIZE_STEP,
  clampCardSizePct,
} from "./constants.js";
import type { MatchablePack, WatchSite } from "./stream-match.js";

export const PLAYER_DRAWER_ID = "tabletopcv-player-drawer";
const SVG_NS = "http://www.w3.org/2000/svg";
const RECENT_CARDS_CAP = 12;
const IDLE_HIDE_MS = 3500;

export interface RecentCardEntry {
  readonly cardId: string;
  readonly name: string;
}

export interface PlayerDrawerState {
  readonly site: WatchSite;
  readonly packs: readonly MatchablePack[];
  readonly activePackKey: string | null;
  readonly globalActivePackKey: string | null;
  readonly reason: string;
  readonly twitchCategory: string | null;
  readonly twitchAutoMatch: boolean;
  readonly cardSizePct: number;
  readonly recentCards: readonly RecentCardEntry[];
}

export interface PlayerDrawerCallbacks {
  readonly onSelectGlobalPack: (packKey: string) => void;
  readonly onSetCardSizePct: (pct: number) => void;
  readonly onSetTwitchAutoMatch: (enabled: boolean) => void;
  readonly onOpenManager: () => void;
  readonly onOpenChange?: (open: boolean) => void;
}

export interface PlayerDrawerController {
  setContainer(container: HTMLElement | null): void;
  updateState(state: PlayerDrawerState): void;
  setInvalidated(): void;
  isOpen(): boolean;
  setOpen(open: boolean): void;
  host(): HTMLElement | null;
  destroy(): void;
}

/** Deduplicate and prepend a newly hovered card to the ephemeral per-video recent list. */
export function recordRecentCard(
  list: readonly RecentCardEntry[],
  card: RecentCardEntry,
  cap = RECENT_CARDS_CAP,
): RecentCardEntry[] {
  const filtered = list.filter((item) => item.cardId !== card.cardId);
  return [card, ...filtered].slice(0, cap);
}

/** Locate the active YouTube or Twitch player container so normal, theatre, and fullscreen keep the drawer attached. */
export function findPlayerContainer(doc: Document, site: WatchSite): HTMLElement | null {
  if (site === "youtube") {
    const byId = doc.getElementById("movie_player");
    if (byId && byId.classList.contains("html5-video-player") && byId.querySelector("video")) {
      return byId;
    }
    const video = doc.querySelector<HTMLVideoElement>(".html5-video-player video");
    if (video) {
      return video.closest<HTMLElement>(".html5-video-player") ?? video.parentElement;
    }
    return null;
  }
  const twitchVideo = doc.querySelector<HTMLVideoElement>(
    '[data-a-target="video-player"] video, .video-player video',
  );
  if (twitchVideo) {
    return twitchVideo.closest<HTMLElement>('[data-a-target="video-player"], .video-player') ?? twitchVideo.parentElement;
  }
  return null;
}

function isEditableTarget(ev: KeyboardEvent): boolean {
  const path = typeof ev.composedPath === "function" ? ev.composedPath() : [];
  const raw = path[0] ?? ev.target;
  if (!(raw instanceof HTMLElement)) return false;
  const tag = raw.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || raw.isContentEditable;
}

function makeEl<K extends keyof HTMLElementTagNameMap>(
  doc: Document,
  tag: K,
  opts: { className?: string; text?: string } = {},
): HTMLElementTagNameMap[K] {
  const el = doc.createElement(tag);
  if (opts.className) el.className = opts.className;
  if (opts.text !== undefined) el.textContent = opts.text;
  return el;
}

function createBrandMarkSvg(doc: Document): SVGSVGElement {
  const svg = doc.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 128 128");
  svg.setAttribute("aria-hidden", "true");

  const backGroup = doc.createElementNS(SVG_NS, "g");
  backGroup.setAttribute("transform", "translate(50 64) rotate(-14)");
  const backCard = doc.createElementNS(SVG_NS, "rect");
  backCard.setAttribute("x", "-28");
  backCard.setAttribute("y", "-42");
  backCard.setAttribute("width", "56");
  backCard.setAttribute("height", "84");
  backCard.setAttribute("rx", "10");
  backCard.setAttribute("fill", "#8b5cf6");
  backGroup.appendChild(backCard);
  svg.appendChild(backGroup);

  const frontGroup = doc.createElementNS(SVG_NS, "g");
  frontGroup.setAttribute("transform", "translate(72 67) rotate(11)");
  const cutout = doc.createElementNS(SVG_NS, "rect");
  cutout.setAttribute("x", "-32");
  cutout.setAttribute("y", "-46");
  cutout.setAttribute("width", "64");
  cutout.setAttribute("height", "92");
  cutout.setAttribute("rx", "13");
  cutout.setAttribute("fill", "#0e0d14");
  frontGroup.appendChild(cutout);

  const frontCard = doc.createElementNS(SVG_NS, "rect");
  frontCard.setAttribute("x", "-28");
  frontCard.setAttribute("y", "-42");
  frontCard.setAttribute("width", "56");
  frontCard.setAttribute("height", "84");
  frontCard.setAttribute("rx", "10");
  frontCard.setAttribute("fill", "#f7f4fa");
  frontGroup.appendChild(frontCard);

  const brackets = doc.createElementNS(SVG_NS, "path");
  brackets.setAttribute("d", "M-17 -13 V-24 H-6 M6 -24 H17 V-13 M-17 13 V24 H-6 M6 24 H17 V13");
  brackets.setAttribute("fill", "none");
  brackets.setAttribute("stroke", "#14121b");
  brackets.setAttribute("stroke-width", "6.5");
  brackets.setAttribute("stroke-linecap", "square");
  brackets.setAttribute("stroke-linejoin", "miter");
  frontGroup.appendChild(brackets);

  const center = doc.createElementNS(SVG_NS, "rect");
  center.setAttribute("x", "-8");
  center.setAttribute("y", "-8");
  center.setAttribute("width", "16");
  center.setAttribute("height", "16");
  center.setAttribute("rx", "1.5");
  center.setAttribute("fill", "#7c3aed");
  frontGroup.appendChild(center);

  svg.appendChild(frontGroup);
  return svg;
}

const DRAWER_CSS = `
:host {
  position: absolute;
  inset: 0;
  z-index: 2147483644;
  pointer-events: none;
  overflow: hidden;
  font-family: "Inter", system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  font-size: 13px;
  font-style: normal;
  font-weight: 400;
  line-height: 1.4;
  letter-spacing: normal;
  text-align: left;
  text-transform: none;
  user-select: none;
  color: #f7f4fa;
  color-scheme: dark;
  -webkit-font-smoothing: antialiased;
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }

.tcv-handle {
  position: absolute;
  top: 50%;
  right: 0;
  transform: translate(6px, -50%);
  width: 36px;
  height: 50px;
  padding: 0 0 0 3px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 4px;
  border: 1px solid rgba(196, 181, 253, 0.4);
  border-right: none;
  border-radius: 12px 0 0 12px;
  background: rgba(14, 13, 20, 0.9);
  backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px);
  box-shadow: -4px 6px 20px rgba(8, 7, 12, 0.55);
  color: #f7f4fa;
  cursor: pointer;
  opacity: 0;
  pointer-events: none;
  transition:
    opacity 160ms cubic-bezier(0.22, 1, 0.36, 1),
    transform 160ms cubic-bezier(0.22, 1, 0.36, 1),
    border-color 140ms ease,
    background-color 140ms ease;
}
:host([data-pointer-over="true"]) .tcv-handle,
.tcv-handle:focus-visible {
  opacity: 0.94;
  transform: translate(0, -50%);
  pointer-events: auto;
}
.tcv-handle:hover {
  opacity: 1;
  border-color: #c4b5fd;
  background: rgba(26, 22, 42, 0.96);
  transform: translate(-2px, -50%);
}
.tcv-handle:focus-visible {
  outline: 2px solid #c4b5fd;
  outline-offset: -2px;
}
:host([data-open="true"]) .tcv-handle {
  opacity: 0;
  pointer-events: none;
  transform: translate(12px, -50%);
}
.tcv-handle svg {
  width: 18px;
  height: 18px;
  display: block;
}
.tcv-handle-dot {
  width: 6px;
  height: 6px;
  border-radius: 999px;
  background: #a4a0b3;
}
.tcv-handle-dot[data-active="true"] {
  background: #5ce1e6;
  box-shadow: 0 0 8px rgba(92, 225, 230, 0.85);
}

.tcv-drawer {
  position: absolute;
  top: 50%;
  right: 10px;
  width: 292px;
  max-height: min(500px, calc(100% - 76px));
  transform: translate(calc(100% + 20px), -50%);
  display: flex;
  flex-direction: column;
  border-radius: 14px;
  border: 1px solid rgba(196, 181, 253, 0.34);
  background: rgba(14, 13, 20, 0.95);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  box-shadow: 0 18px 44px rgba(8, 7, 12, 0.72);
  overflow: hidden;
  opacity: 0;
  pointer-events: none;
  visibility: hidden;
  transition:
    transform 180ms cubic-bezier(0.22, 1, 0.36, 1),
    opacity 160ms ease,
    visibility 0s linear 180ms;
}
:host([data-open="true"]) .tcv-drawer {
  transform: translate(0, -50%);
  opacity: 1;
  pointer-events: auto;
  visibility: visible;
  transition:
    transform 180ms cubic-bezier(0.22, 1, 0.36, 1),
    opacity 160ms ease,
    visibility 0s linear 0s;
}

.tcv-head {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 10px 10px 10px 14px;
  border-bottom: 1px solid rgba(247, 244, 250, 0.12);
  background: linear-gradient(135deg, rgba(91, 33, 182, 0.34), rgba(23, 21, 33, 0.85));
  flex: none;
}
.tcv-head svg {
  width: 17px;
  height: 17px;
  flex: none;
}
.tcv-head-title {
  flex: 1;
  font-size: 13px;
  font-weight: 700;
  letter-spacing: -0.01em;
  color: #f7f4fa;
  margin: 0;
}
.tcv-status-pill {
  font-size: 10.5px;
  font-weight: 600;
  padding: 2px 7px;
  border-radius: 999px;
  background: rgba(164, 160, 179, 0.16);
  color: #c9c4d6;
  border: 1px solid rgba(247, 244, 250, 0.14);
}
.tcv-status-pill[data-state="active"] {
  background: rgba(92, 225, 230, 0.16);
  color: #5ce1e6;
  border-color: rgba(92, 225, 230, 0.42);
}
.tcv-close {
  width: 26px;
  height: 26px;
  padding: 0;
  border: 1px solid transparent;
  border-radius: 7px;
  background: transparent;
  color: #c4b5fd;
  font-size: 16px;
  line-height: 1;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.tcv-close:hover {
  background: rgba(196, 181, 253, 0.14);
  border-color: rgba(196, 181, 253, 0.35);
}
.tcv-close:focus-visible {
  outline: 2px solid #c4b5fd;
  outline-offset: 1px;
}

.tcv-body {
  padding: 12px 14px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 14px;
  overscroll-behavior: contain;
}

.tcv-section {
  display: flex;
  flex-direction: column;
  gap: 7px;
}
.tcv-section-label {
  font-size: 11px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #a4a0b3;
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.tcv-hint {
  font-size: 11.5px;
  color: #a4a0b3;
  margin: 0;
}

.tcv-pack-list {
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.tcv-pack-opt {
  width: 100%;
  text-align: left;
  padding: 8px 10px;
  border-radius: 9px;
  border: 1px solid rgba(247, 244, 250, 0.11);
  background: #171521;
  color: #f7f4fa;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-family: inherit;
  font-size: 12.5px;
  transition: border-color 120ms ease, background-color 120ms ease;
}
.tcv-pack-opt:hover {
  border-color: rgba(196, 181, 253, 0.45);
  background: #1e1a2c;
}
.tcv-pack-opt:focus-visible {
  outline: 2px solid #c4b5fd;
  outline-offset: 1px;
}
.tcv-pack-opt[aria-pressed="true"] {
  border-color: #c4b5fd;
  background: rgba(91, 33, 182, 0.28);
}
.tcv-pack-opt-main {
  display: flex;
  flex-direction: column;
  min-width: 0;
}
.tcv-pack-opt-name {
  font-weight: 600;
  color: #f7f4fa;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.tcv-pack-opt-sub {
  font-size: 11px;
  color: #a4a0b3;
}
.tcv-pack-dot {
  width: 8px;
  height: 8px;
  border-radius: 999px;
  border: 1.5px solid rgba(247, 244, 250, 0.35);
  flex: none;
}
.tcv-pack-opt[aria-pressed="true"] .tcv-pack-dot {
  background: #5ce1e6;
  border-color: #5ce1e6;
}

.tcv-control-row {
  display: flex;
  flex-direction: column;
  gap: 5px;
  padding: 9px 10px;
  border-radius: 9px;
  background: #171521;
  border: 1px solid rgba(247, 244, 250, 0.1);
}
.tcv-toggle-label {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  cursor: pointer;
  font-size: 12.5px;
  color: #f7f4fa;
}
.tcv-toggle-label input[type="checkbox"] {
  accent-color: #c4b5fd;
  width: 15px;
  height: 15px;
  cursor: pointer;
  flex: none;
}
.tcv-slider-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 12.5px;
}
.tcv-slider-val {
  font-size: 12px;
  font-weight: 600;
  color: #c4b5fd;
  font-variant-numeric: tabular-nums;
}

/* Modern Web Guidance native range slider with custom fill and separate vendor blocks. */
.tcv-range {
  --slider-track-size: 6px;
  --slider-thumb-size: 16px;
  --slider-track-color: rgba(247, 244, 250, 0.18);
  --slider-fill-color: #c4b5fd;
  --slider-thumb-color: #f7f4fa;
  --attr-min: 70;
  --attr-max: 150;
  --control-value: 100;
  --slider-progress: calc((var(--control-value) - var(--attr-min)) / (var(--attr-max) - var(--attr-min)) * 100%);
  appearance: none;
  inline-size: 100%;
  block-size: 26px;
  margin: 0;
  padding: 0;
  border: 0;
  background: transparent;
  cursor: pointer;
}
.tcv-range::-webkit-slider-runnable-track {
  block-size: var(--slider-track-size);
  border: 0;
  border-radius: 999px;
  background: linear-gradient(
    to right,
    var(--slider-fill-color) var(--slider-progress),
    var(--slider-track-color) var(--slider-progress)
  );
}
.tcv-range::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  inline-size: var(--slider-thumb-size);
  block-size: var(--slider-thumb-size);
  margin-block-start: calc((var(--slider-track-size) - var(--slider-thumb-size)) / 2);
  border: 2px solid #5b21b6;
  border-radius: 50%;
  background: var(--slider-thumb-color);
}
.tcv-range::-moz-range-track {
  block-size: var(--slider-track-size);
  border: 0;
  border-radius: 999px;
  background: var(--slider-track-color);
}
.tcv-range::-moz-range-progress {
  block-size: var(--slider-track-size);
  border-radius: 999px;
  background: var(--slider-fill-color);
}
.tcv-range::-moz-range-thumb {
  inline-size: var(--slider-thumb-size);
  block-size: var(--slider-thumb-size);
  border: 2px solid #5b21b6;
  border-radius: 50%;
  background: var(--slider-thumb-color);
}
.tcv-range:focus-visible {
  outline: 2px solid #c4b5fd;
  outline-offset: 2px;
  border-radius: 6px;
}

.tcv-recent-list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 4px;
  max-height: 112px;
  overflow-y: auto;
}
.tcv-recent-item {
  font-size: 12px;
  padding: 5px 8px;
  border-radius: 7px;
  background: #171521;
  border: 1px solid rgba(247, 244, 250, 0.08);
  color: #e9e4ff;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.tcv-foot {
  padding: 10px 14px;
  border-top: 1px solid rgba(247, 244, 250, 0.12);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex: none;
  background: rgba(14, 13, 20, 0.92);
}
.tcv-btn {
  padding: 7px 11px;
  border-radius: 8px;
  border: 1px solid rgba(196, 181, 253, 0.4);
  background: #5b21b6;
  color: #f7f4fa;
  font-family: inherit;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}
.tcv-btn:hover {
  background: #6d28d9;
}
.tcv-btn:focus-visible {
  outline: 2px solid #c4b5fd;
  outline-offset: 2px;
}
.tcv-kbd {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 10.5px;
  color: #a4a0b3;
}
.tcv-stale-banner {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 10px 11px;
  border-radius: 9px;
  border: 1px solid rgba(255, 107, 157, 0.45);
  background: rgba(255, 107, 157, 0.12);
  color: #f7f4fa;
  font-size: 12px;
  line-height: 1.4;
}
.tcv-stale-banner .tcv-btn {
  align-self: flex-start;
}
`;

export function createPlayerDrawer(doc: Document, callbacks: PlayerDrawerCallbacks): PlayerDrawerController {
  let container: HTMLElement | null = null;
  let hostEl: HTMLElement | null = null;
  let shadow: ShadowRoot | null = null;
  let open = false;
  let pointerOver = false;
  let destroyed = false;
  let invalidated = false;
  let sliderDragging = false;
  let idleTimer: ReturnType<typeof setTimeout> | null = null;
  let lastPackListSig = "";
  let lastRecentSig = "";

  let handleBtn: HTMLButtonElement | null = null;
  let handleDot: HTMLElement | null = null;
  let statusPill: HTMLElement | null = null;
  let bodyEl: HTMLElement | null = null;
  let staleBannerEl: HTMLElement | null = null;
  let packSectionEl: HTMLElement | null = null;
  let displaySectionEl: HTMLElement | null = null;
  let footEl: HTMLElement | null = null;
  let packHintEl: HTMLElement | null = null;
  let packListEl: HTMLElement | null = null;
  let sizeInputEl: HTMLInputElement | null = null;
  let sizeValEl: HTMLElement | null = null;
  let twitchRowEl: HTMLElement | null = null;
  let twitchCheckEl: HTMLInputElement | null = null;
  let recentSectionEl: HTMLElement | null = null;
  let recentListEl: HTMLUListElement | null = null;

  let state: PlayerDrawerState = {
    site: "youtube",
    packs: [],
    activePackKey: null,
    globalActivePackKey: null,
    reason: "idle",
    twitchCategory: null,
    twitchAutoMatch: true,
    cardSizePct: CARD_SIZE_DEFAULT,
    recentCards: [],
  };

  const clearIdleTimer = (): void => {
    if (idleTimer !== null) {
      clearTimeout(idleTimer);
      idleTimer = null;
    }
  };

  const syncHostAttrs = (): void => {
    if (!hostEl) return;
    hostEl.dataset.open = open ? "true" : "false";
    hostEl.dataset.pointerOver = pointerOver ? "true" : "false";
  };

  const scheduleIdleHide = (): void => {
    clearIdleTimer();
    if (open) return;
    idleTimer = setTimeout(() => {
      idleTimer = null;
      if (!open) {
        pointerOver = false;
        syncHostAttrs();
      }
    }, IDLE_HIDE_MS);
  };

  const onContainerPointerMove = (): void => {
    if (!pointerOver) {
      pointerOver = true;
      syncHostAttrs();
    }
    scheduleIdleHide();
  };

  const onContainerPointerLeave = (): void => {
    clearIdleTimer();
    if (!open && pointerOver) {
      pointerOver = false;
      syncHostAttrs();
    }
  };

  const attachContainerListeners = (el: HTMLElement): void => {
    el.addEventListener("pointermove", onContainerPointerMove, { passive: true });
    el.addEventListener("pointerenter", onContainerPointerMove, { passive: true });
    el.addEventListener("pointerleave", onContainerPointerLeave, { passive: true });
  };

  const detachContainerListeners = (el: HTMLElement): void => {
    el.removeEventListener("pointermove", onContainerPointerMove);
    el.removeEventListener("pointerenter", onContainerPointerMove);
    el.removeEventListener("pointerleave", onContainerPointerLeave);
  };

  const setOpen = (next: boolean): void => {
    if (open === next) return;
    open = next;
    if (open) {
      clearIdleTimer();
      pointerOver = true;
    } else {
      scheduleIdleHide();
    }
    syncHostAttrs();
    if (handleBtn) {
      handleBtn.setAttribute("aria-expanded", open ? "true" : "false");
    }
    callbacks.onOpenChange?.(open);
  };

  const clearChildren = (el: HTMLElement): void => {
    while (el.firstChild) el.removeChild(el.firstChild);
  };

  const syncSliderCss = (pct: number, forceValue = false): void => {
    if (!sizeInputEl || !sizeValEl) return;
    if (sliderDragging && !forceValue) return;
    const clamped = clampCardSizePct(pct);
    const strVal = String(clamped);
    if (sizeInputEl.value !== strVal) {
      sizeInputEl.value = strVal;
    }
    sizeInputEl.setAttribute("aria-valuetext", `${clamped}%`);
    sizeInputEl.style.setProperty("--attr-min", String(CARD_SIZE_MIN));
    sizeInputEl.style.setProperty("--attr-max", String(CARD_SIZE_MAX));
    sizeInputEl.style.setProperty("--control-value", strVal);
    sizeValEl.textContent = `${clamped}%`;
  };

  const renderState = (): void => {
    if (!shadow || !handleDot || !statusPill || !packHintEl || !packListEl || !twitchRowEl || !twitchCheckEl || !recentSectionEl || !recentListEl) {
      return;
    }

    if (invalidated) {
      handleDot.dataset.active = "false";
      statusPill.dataset.state = "idle";
      statusPill.textContent = "Reload";
      if (staleBannerEl) staleBannerEl.hidden = false;
      if (packSectionEl) packSectionEl.hidden = true;
      if (displaySectionEl) displaySectionEl.hidden = true;
      recentSectionEl.hidden = true;
      if (footEl) footEl.hidden = true;
      return;
    }
    if (staleBannerEl) staleBannerEl.hidden = true;
    if (packSectionEl) packSectionEl.hidden = false;
    if (displaySectionEl) displaySectionEl.hidden = false;
    if (footEl) footEl.hidden = false;

    const isActive = state.activePackKey !== null;
    handleDot.dataset.active = isActive ? "true" : "false";
    statusPill.dataset.state = isActive ? "active" : "idle";
    statusPill.textContent = isActive ? "Active" : state.globalActivePackKey === "off" ? "Paused" : "Off";

    if (state.site === "twitch" && state.reason === "twitch-category" && state.twitchCategory) {
      packHintEl.textContent = `Auto-matched Twitch category: ${state.twitchCategory}`;
      packHintEl.hidden = false;
    } else if (state.packs.filter((p) => p.enabled).length === 0) {
      packHintEl.textContent = "Install a game pack in Pack Manager to hover cards.";
      packHintEl.hidden = false;
    } else {
      packHintEl.hidden = true;
    }

    // Active game pack buttons (memoized so 350ms MutationObserver ticks never drop focus or clicks).
    const enabledPacks = state.packs.filter((p) => p.enabled);
    const packListSig = JSON.stringify({
      activePackKey: state.activePackKey,
      globalActivePackKey: state.globalActivePackKey,
      packs: enabledPacks.map((p) => [p.packKey, p.displayName, p.cardCount ?? null]),
    });

    if (packListSig !== lastPackListSig) {
      lastPackListSig = packListSig;
      clearChildren(packListEl);

      const addPackButton = (key: string, name: string, sub: string, pressed: boolean): void => {
        const btn = makeEl(doc, "button", { className: "tcv-pack-opt" });
        btn.type = "button";
        btn.setAttribute("aria-pressed", pressed ? "true" : "false");
        const main = makeEl(doc, "span", { className: "tcv-pack-opt-main" });
        main.appendChild(makeEl(doc, "span", { className: "tcv-pack-opt-name", text: name }));
        main.appendChild(makeEl(doc, "span", { className: "tcv-pack-opt-sub", text: sub }));
        btn.appendChild(main);
        btn.appendChild(makeEl(doc, "span", { className: "tcv-pack-dot" }));
        btn.addEventListener("click", () => {
          callbacks.onSelectGlobalPack(key);
        });
        packListEl!.appendChild(btn);
      };

      const isPaused = state.globalActivePackKey === "off" || state.activePackKey === null;
      addPackButton("off", "Off (Paused)", "No card scanning while paused", isPaused);

      for (const pack of enabledPacks) {
        const countText = typeof pack.cardCount === "number" ? `${pack.cardCount.toLocaleString()} cards` : "Installed pack";
        addPackButton(
          pack.packKey,
          pack.displayName,
          countText,
          state.activePackKey === pack.packKey,
        );
      }
    }

    // Card size slider
    syncSliderCss(state.cardSizePct);

    // Twitch auto-match toggle
    twitchRowEl.hidden = state.site !== "twitch";
    twitchCheckEl.checked = state.twitchAutoMatch;

    // Recent cards (ephemeral; memoized so unchanged frames do not churn DOM).
    const recentSig = state.recentCards.map((c) => `${c.cardId}:${c.name}`).join("\n");
    if (recentSig !== lastRecentSig) {
      lastRecentSig = recentSig;
      if (state.recentCards.length > 0) {
        recentSectionEl.hidden = false;
        clearChildren(recentListEl);
        for (const item of state.recentCards) {
          recentListEl.appendChild(makeEl(doc, "li", { className: "tcv-recent-item", text: item.name }));
        }
      } else {
        recentSectionEl.hidden = true;
        clearChildren(recentListEl);
      }
    }
  };

  const buildShadowDom = (): void => {
    hostEl = doc.createElement("div");
    hostEl.id = PLAYER_DRAWER_ID;
    shadow = hostEl.attachShadow({ mode: "open" });

    const styleEl = doc.createElement("style");
    styleEl.textContent = DRAWER_CSS;
    shadow.appendChild(styleEl);

    const stopBubble = (ev: Event): void => {
      ev.stopPropagation();
    };

    const stopEvents = [
      "pointerdown",
      "pointerup",
      "pointermove",
      "mousedown",
      "mouseup",
      "mousemove",
      "mouseover",
      "dblclick",
      "keydown",
      "keyup",
      "keypress",
    ] as const;

    // Collapsed right-edge pill handle
    handleBtn = makeEl(doc, "button", { className: "tcv-handle" });
    handleBtn.type = "button";
    handleBtn.setAttribute("aria-label", "Open TabletopCV controls (Alt+Shift+T)");
    handleBtn.setAttribute("aria-expanded", "false");
    handleBtn.appendChild(createBrandMarkSvg(doc));
    handleDot = makeEl(doc, "span", { className: "tcv-handle-dot" });
    handleBtn.appendChild(handleDot);
    for (const evName of stopEvents) {
      handleBtn.addEventListener(evName, (ev) => {
        ev.stopPropagation();
        if (evName === "pointermove") {
          onContainerPointerMove();
        }
      });
    }
    handleBtn.addEventListener("pointerenter", () => {
      onContainerPointerMove();
    });
    handleBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      setOpen(true);
    });
    shadow.appendChild(handleBtn);

    // Expanded drawer panel
    const drawer = makeEl(doc, "aside", { className: "tcv-drawer" });
    drawer.setAttribute("aria-label", "TabletopCV player controls");
    drawer.addEventListener("click", stopBubble);
    drawer.addEventListener("wheel", stopBubble, { passive: true });
    for (const evName of stopEvents) {
      drawer.addEventListener(evName, stopBubble);
    }

    // Header
    const head = makeEl(doc, "div", { className: "tcv-head" });
    head.appendChild(createBrandMarkSvg(doc));
    head.appendChild(makeEl(doc, "h2", { className: "tcv-head-title", text: "TabletopCV" }));
    statusPill = makeEl(doc, "span", { className: "tcv-status-pill", text: "Off" });
    head.appendChild(statusPill);
    const closeBtn = makeEl(doc, "button", { className: "tcv-close", text: "×" });
    closeBtn.type = "button";
    closeBtn.setAttribute("aria-label", "Close TabletopCV panel");
    closeBtn.addEventListener("click", () => setOpen(false));
    head.appendChild(closeBtn);
    drawer.appendChild(head);

    // Scrollable body
    bodyEl = makeEl(doc, "div", { className: "tcv-body" });

    // Shown only if Chrome reloads/updates the extension while this tab stayed open.
    staleBannerEl = makeEl(doc, "div", { className: "tcv-stale-banner" });
    staleBannerEl.hidden = true;
    staleBannerEl.appendChild(
      makeEl(doc, "span", { text: "TabletopCV was updated or reloaded. Refresh this tab to reconnect." }),
    );
    const refreshBtn = makeEl(doc, "button", { className: "tcv-btn", text: "Refresh tab" });
    refreshBtn.type = "button";
    refreshBtn.addEventListener("click", () => {
      doc.defaultView?.location.reload();
    });
    staleBannerEl.appendChild(refreshBtn);
    bodyEl.appendChild(staleBannerEl);

    // Section 1: Active Game Pack
    packSectionEl = makeEl(doc, "section", { className: "tcv-section" });
    packSectionEl.appendChild(makeEl(doc, "div", { className: "tcv-section-label", text: "Active Game Pack" }));
    packHintEl = makeEl(doc, "p", { className: "tcv-hint" });
    packSectionEl.appendChild(packHintEl);
    packListEl = makeEl(doc, "div", { className: "tcv-pack-list" });
    packSectionEl.appendChild(packListEl);
    bodyEl.appendChild(packSectionEl);

    // Section 2: Hover Display
    displaySectionEl = makeEl(doc, "section", { className: "tcv-section" });
    displaySectionEl.appendChild(makeEl(doc, "div", { className: "tcv-section-label", text: "Hover Display" }));

    const sizeRow = makeEl(doc, "div", { className: "tcv-control-row" });
    const sizeHead = makeEl(doc, "div", { className: "tcv-slider-head" });
    const sizeLabel = makeEl(doc, "label", { text: "Card hover size" });
    sizeLabel.htmlFor = "tcv-card-size";
    sizeHead.appendChild(sizeLabel);
    sizeValEl = makeEl(doc, "span", { className: "tcv-slider-val", text: `${CARD_SIZE_DEFAULT}%` });
    sizeHead.appendChild(sizeValEl);
    sizeRow.appendChild(sizeHead);

    sizeInputEl = doc.createElement("input");
    sizeInputEl.type = "range";
    sizeInputEl.id = "tcv-card-size";
    sizeInputEl.className = "tcv-range";
    sizeInputEl.min = String(CARD_SIZE_MIN);
    sizeInputEl.max = String(CARD_SIZE_MAX);
    sizeInputEl.step = String(CARD_SIZE_STEP);
    sizeInputEl.value = String(CARD_SIZE_DEFAULT);
    sizeInputEl.addEventListener("pointerdown", () => {
      sliderDragging = true;
    });
    sizeInputEl.addEventListener("blur", () => {
      sliderDragging = false;
    });
    sizeInputEl.addEventListener("change", () => {
      sliderDragging = false;
      const next = clampCardSizePct(Number(sizeInputEl!.value));
      syncSliderCss(next, true);
      callbacks.onSetCardSizePct(next);
    });
    sizeInputEl.addEventListener("input", () => {
      const next = clampCardSizePct(Number(sizeInputEl!.value));
      syncSliderCss(next, true);
      callbacks.onSetCardSizePct(next);
    });
    sizeRow.appendChild(sizeInputEl);
    displaySectionEl.appendChild(sizeRow);

    twitchRowEl = makeEl(doc, "div", { className: "tcv-control-row" });
    const twitchLabel = makeEl(doc, "label", { className: "tcv-toggle-label" });
    twitchLabel.appendChild(makeEl(doc, "span", { text: "Auto-match Twitch game" }));
    twitchCheckEl = doc.createElement("input");
    twitchCheckEl.type = "checkbox";
    twitchCheckEl.checked = true;
    twitchCheckEl.addEventListener("change", () => {
      callbacks.onSetTwitchAutoMatch(twitchCheckEl!.checked);
    });
    twitchLabel.appendChild(twitchCheckEl);
    twitchRowEl.appendChild(twitchLabel);
    displaySectionEl.appendChild(twitchRowEl);

    bodyEl.appendChild(displaySectionEl);

    // Section 3: Recent hovered cards
    recentSectionEl = makeEl(doc, "section", { className: "tcv-section" });
    recentSectionEl.hidden = true;
    recentSectionEl.appendChild(makeEl(doc, "div", { className: "tcv-section-label", text: "Recent Cards (This Video)" }));
    recentListEl = doc.createElement("ul");
    recentListEl.className = "tcv-recent-list";
    recentSectionEl.appendChild(recentListEl);
    bodyEl.appendChild(recentSectionEl);

    drawer.appendChild(bodyEl);

    // Footer
    footEl = makeEl(doc, "div", { className: "tcv-foot" });
    const manageBtn = makeEl(doc, "button", { className: "tcv-btn", text: "Manage / Add Packs" });
    manageBtn.type = "button";
    manageBtn.addEventListener("click", () => {
      callbacks.onOpenManager();
    });
    footEl.appendChild(manageBtn);
    footEl.appendChild(makeEl(doc, "span", { className: "tcv-kbd", text: "Alt+Shift+T" }));
    drawer.appendChild(footEl);

    shadow.appendChild(drawer);
    syncHostAttrs();
    renderState();
  };

  const unmountHost = (): void => {
    clearIdleTimer();
    if (container) detachContainerListeners(container);
    if (hostEl?.parentNode) hostEl.parentNode.removeChild(hostEl);
  };

  const onDocKeydown = (ev: KeyboardEvent): void => {
    if (destroyed) return;
    if (ev.key === "Escape" && open) {
      ev.preventDefault();
      ev.stopPropagation();
      const focusWasInside = hostEl !== null && (ev.composedPath?.().includes(hostEl) ?? false);
      setOpen(false);
      if (focusWasInside && handleBtn) {
        pointerOver = true;
        syncHostAttrs();
        handleBtn.focus();
      }
      return;
    }
    if (
      ev.altKey &&
      ev.shiftKey &&
      !ev.ctrlKey &&
      !ev.metaKey &&
      (ev.key === "T" || ev.key === "t" || ev.code === "KeyT")
    ) {
      if (isEditableTarget(ev)) return;
      if (!hostEl?.isConnected) return;
      ev.preventDefault();
      ev.stopPropagation();
      setOpen(!open);
    }
  };

  const onDocPointerDown = (ev: PointerEvent): void => {
    if (!open || !hostEl) return;
    const path = typeof ev.composedPath === "function" ? ev.composedPath() : [];
    if (path.includes(hostEl)) return;
    setOpen(false);
  };

  const onDocPointerEnd = (): void => {
    sliderDragging = false;
  };

  doc.addEventListener("keydown", onDocKeydown, true);
  doc.addEventListener("pointerdown", onDocPointerDown, true);
  doc.addEventListener("pointerup", onDocPointerEnd, true);
  doc.addEventListener("pointercancel", onDocPointerEnd, true);

  return {
    setContainer(next) {
      if (destroyed) return;
      if (container === next && hostEl?.parentNode === next) return;
      unmountHost();
      container = next;
      if (!container) return;
      if (!hostEl) buildShadowDom();
      const computedPos = doc.defaultView?.getComputedStyle?.(container).position;
      if (computedPos === "static") {
        container.style.position = "relative";
      }
      container.appendChild(hostEl!);
      attachContainerListeners(container);
      syncHostAttrs();
      renderState();
    },

    updateState(next) {
      if (destroyed) return;
      state = next;
      renderState();
    },

    setInvalidated() {
      if (destroyed || invalidated) return;
      invalidated = true;
      renderState();
    },

    isOpen: () => open,
    setOpen: (next) => setOpen(next),
    host: () => hostEl,

    destroy() {
      destroyed = true;
      unmountHost();
      container = null;
      hostEl = null;
      shadow = null;
      doc.removeEventListener("keydown", onDocKeydown, true);
      doc.removeEventListener("pointerdown", onDocPointerDown, true);
      doc.removeEventListener("pointerup", onDocPointerEnd, true);
      doc.removeEventListener("pointercancel", onDocPointerEnd, true);
    },
  };
}
