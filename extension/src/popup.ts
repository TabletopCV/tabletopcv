// SPDX-License-Identifier: Apache-2.0
// Toolbar popup (`popup.html`) controlling the sticky global active game pack, hover card size,
// and Twitch auto-match from ANY browser tab (zero file inputs; folder picking stays in manager.html).

import {
  CARD_SIZE_MAX,
  CARD_SIZE_MIN,
  clampCardSizePct,
  COMMUNITY_PACKS_URL,
  STORAGE_KEYS,
} from "./constants.js";
import type { TabWatchStatus } from "./messages.js";
import { type ChannelPackPrefs, type MatchablePack, planManualPackSelection } from "./stream-match.js";

function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`missing required element #${id}`);
  return el as T;
}

const statusPill = byId<HTMLElement>("status-pill");
const statusBox = byId<HTMLElement>("status-box");
const statusLine = byId<HTMLElement>("status-line");
const detailLine = byId<HTMLElement>("detail-line");
const pickerSection = byId<HTMLElement>("picker-section");
const packSelect = byId<HTMLSelectElement>("pack-select");
const sizeRange = byId<HTMLInputElement>("size-range");
const sizeVal = byId<HTMLElement>("size-val");
const twitchAutoWrap = byId<HTMLElement>("twitch-auto-wrap");
const twitchAutoCheck = byId<HTMLInputElement>("twitch-auto-check");
const actionsWrap = byId<HTMLElement>("actions");
const browseBtn = byId<HTMLButtonElement>("browse-btn");
const managerBtn = byId<HTMLButtonElement>("manager-btn");

let currentTabId: number | null = null;
let currentTabStatus: TabWatchStatus | null = null;
let loadedChannelPrefs: ChannelPackPrefs = {};
let loadSeq = 0;

function clearSelect(sel: HTMLSelectElement): void {
  while (sel.firstChild) sel.removeChild(sel.firstChild);
}

function addOption(sel: HTMLSelectElement, value: string, label: string): void {
  const opt = document.createElement("option");
  opt.value = value;
  opt.textContent = label;
  sel.appendChild(opt);
}

function syncSliderUi(pct: number): void {
  const clamped = clampCardSizePct(pct);
  sizeRange.value = String(clamped);
  sizeRange.setAttribute("aria-valuetext", `${clamped}%`);
  sizeRange.style.setProperty("--attr-min", String(CARD_SIZE_MIN));
  sizeRange.style.setProperty("--attr-max", String(CARD_SIZE_MAX));
  sizeRange.style.setProperty("--control-value", String(clamped));
  sizeVal.textContent = `${clamped}%`;
}

async function fetchPacks(): Promise<MatchablePack[]> {
  try {
    const res = (await chrome.runtime.sendMessage({ type: "list-matchable-packs" })) as { packs?: MatchablePack[] } | undefined;
    return Array.isArray(res?.packs) ? res.packs : [];
  } catch {
    return [];
  }
}

function renderActionHierarchy(hasEnabledPacks: boolean, hasDisabledOnly: boolean): void {
  if (!hasEnabledPacks) {
    actionsWrap.className = "actions actions-empty";
    managerBtn.className = "btn btn-primary btn-manager";
    managerBtn.textContent = hasDisabledOnly ? "Open Pack Manager" : "Install Game Packs";
    browseBtn.className = "btn btn-secondary btn-browse";
    browseBtn.textContent = "Browse Game Packs";
    return;
  }
  actionsWrap.className = "actions actions-ready";
  managerBtn.className = "btn btn-secondary btn-manager";
  managerBtn.textContent = "Manage / Add Packs";
  browseBtn.className = "btn btn-secondary btn-browse";
  browseBtn.textContent = "Web Pack Hub";
}

function isSelectable(key: string | null, enabledPacks: readonly MatchablePack[]): key is string {
  if (!key || key === "off") return false;
  return enabledPacks.some((p) => p.packKey === key);
}

async function loadState(): Promise<void> {
  const seq = ++loadSeq;
  const [tabs, packs, stored] = await Promise.all([
    chrome.tabs.query({ active: true, currentWindow: true }),
    fetchPacks(),
    chrome.storage.local.get([
      STORAGE_KEYS.activePackKey,
      STORAGE_KEYS.cardSizePct,
      STORAGE_KEYS.twitchAutoMatch,
      STORAGE_KEYS.channelPrefs,
    ]),
  ]);
  if (seq !== loadSeq) return;

  const tab = tabs[0];
  const tabId = tab?.id ?? null;

  let tabStatus: TabWatchStatus | null = null;
  if (tabId !== null) {
    try {
      const res = (await chrome.tabs.sendMessage(tabId, { type: "get-tab-status" })) as { ok?: boolean; status?: TabWatchStatus } | undefined;
      if (res?.ok && res.status) tabStatus = res.status;
    } catch {
      tabStatus = null;
    }
  }
  if (seq !== loadSeq) return;

  currentTabId = tabId;
  currentTabStatus = tabStatus;
  const rawPrefs = stored[STORAGE_KEYS.channelPrefs];
  loadedChannelPrefs =
    typeof rawPrefs === "object" && rawPrefs !== null && !Array.isArray(rawPrefs) ? (rawPrefs as ChannelPackPrefs) : {};

  const enabledPacks = packs.filter((p) => p.enabled);
  const hasEnabledPacks = enabledPacks.length > 0;
  const hasDisabledOnly = packs.length > 0 && !hasEnabledPacks;
  renderActionHierarchy(hasEnabledPacks, hasDisabledOnly);

  const rawGlobal = stored[STORAGE_KEYS.activePackKey];
  const globalActivePackKey = typeof rawGlobal === "string" && rawGlobal.length > 0 ? rawGlobal : null;
  const twitchAutoMatch = stored[STORAGE_KEYS.twitchAutoMatch] !== false;
  const cardSizePct = clampCardSizePct(stored[STORAGE_KEYS.cardSizePct]);
  syncSliderUi(cardSizePct);

  if (!hasEnabledPacks) {
    pickerSection.hidden = true;
    statusBox.hidden = false;
    statusPill.className = hasDisabledOnly ? "pill pill-idle" : "pill pill-info";
    statusPill.textContent = hasDisabledOnly ? "Packs Off" : "Get Started";
    statusLine.textContent = hasDisabledOnly
      ? "All installed packs are currently disabled."
      : "Install a game pack to hover cards on YouTube and Twitch.";
    detailLine.textContent = hasDisabledOnly
      ? "Re-enable a pack in Pack Manager to resume card hovers."
      : "All 6 reference packs include full card art with 1-click install.";
    return;
  }

  pickerSection.hidden = false;
  clearSelect(packSelect);
  addOption(packSelect, "off", "Off (Paused)");
  for (const p of enabledPacks) {
    const tag = tabStatus?.matchingPackKeys.includes(p.packKey) ? " *" : "";
    addOption(packSelect, p.packKey, `${p.displayName}${tag}`);
  }

  const rawEffective = tabStatus ? tabStatus.activePackKey : globalActivePackKey;
  const effectiveKey = isSelectable(rawEffective, enabledPacks) ? rawEffective : null;
  packSelect.value = effectiveKey ?? "off";

  twitchAutoWrap.hidden = false;
  twitchAutoCheck.checked = twitchAutoMatch;

  // Avoid duplicating the dropdown selection: only surface statusBox when context adds new info
  // (Twitch auto-match active or Twitch category collision).
  if (tabStatus?.state === "ambiguous") {
    statusPill.className = "pill pill-warn";
    statusPill.textContent = "Pick pack";
    statusBox.hidden = false;
    statusLine.textContent = `${tabStatus.matchingPackKeys.length} packs match this Twitch game.`;
    detailLine.textContent = tabStatus.twitchCategory
      ? `Category: ${tabStatus.twitchCategory}. Choose one below.`
      : "Choose the active pack below.";
    return;
  }

  if (tabStatus?.state === "active" && tabStatus.reason === "twitch-category" && tabStatus.twitchCategory) {
    statusPill.className = "pill pill-active";
    statusPill.textContent = "Auto";
    statusBox.hidden = false;
    statusLine.textContent = `Auto-matched: ${tabStatus.twitchCategory}`;
    detailLine.textContent = "Switch below to override for this stream.";
    return;
  }

  statusBox.hidden = true;
  if (effectiveKey) {
    statusPill.className = "pill pill-active";
    statusPill.textContent = "Active";
  } else {
    statusPill.className = "pill pill-idle";
    statusPill.textContent = globalActivePackKey === "off" ? "Paused" : "Off";
  }
}

packSelect.addEventListener("change", () => {
  void (async () => {
    const nextVal = packSelect.value || "off";
    const plan = planManualPackSelection({
      site: currentTabStatus?.site ?? null,
      selectedPackKey: nextVal,
      currentState: currentTabStatus?.state ?? null,
      currentReason: currentTabStatus?.reason ?? null,
      channelKey: currentTabStatus?.channelKey ?? null,
      channelPrefs: loadedChannelPrefs,
    });
    const updates: Record<string, unknown> = { [STORAGE_KEYS.activePackKey]: plan.globalActivePackKey };
    if (plan.nextChannelPrefs !== null) {
      updates[STORAGE_KEYS.channelPrefs] = plan.nextChannelPrefs;
    }
    await chrome.storage.local.set(updates);
    if (currentTabId !== null) {
      try {
        await chrome.tabs.sendMessage(currentTabId, {
          type: "set-tab-pack",
          packKey: plan.tabOverride,
          globalActivePackKey: plan.globalActivePackKey,
        });
      } catch {
        // non-watch tab
      }
    }
    await loadState();
  })();
});

let sliderDragging = false;
const endSliderDrag = (): void => {
  sliderDragging = false;
};
sizeRange.addEventListener("pointerdown", () => {
  sliderDragging = true;
});
document.addEventListener("pointerup", endSliderDrag, true);
document.addEventListener("pointercancel", endSliderDrag, true);
sizeRange.addEventListener("blur", endSliderDrag);
sizeRange.addEventListener("change", () => {
  sliderDragging = false;
  const next = clampCardSizePct(Number(sizeRange.value));
  syncSliderUi(next);
  void chrome.storage.local.set({ [STORAGE_KEYS.cardSizePct]: next });
});
sizeRange.addEventListener("input", () => {
  const next = clampCardSizePct(Number(sizeRange.value));
  syncSliderUi(next);
  void chrome.storage.local.set({ [STORAGE_KEYS.cardSizePct]: next });
});

chrome.storage.onChanged.addListener((changes, areaName) => {
  if (areaName !== "local") return;
  if (
    changes[STORAGE_KEYS.activePackKey] ||
    changes[STORAGE_KEYS.packRevision] ||
    changes[STORAGE_KEYS.twitchAutoMatch]
  ) {
    void loadState();
    return;
  }
  const sizeChange = changes[STORAGE_KEYS.cardSizePct];
  if (sizeChange && !sliderDragging) {
    syncSliderUi(clampCardSizePct(sizeChange.newValue));
  }
});

twitchAutoCheck.addEventListener("change", () => {
  void chrome.storage.local.set({ [STORAGE_KEYS.twitchAutoMatch]: twitchAutoCheck.checked }).then(() => loadState());
});

managerBtn.addEventListener("click", () => {
  void chrome.runtime.sendMessage({ type: "open-manager" });
  window.close();
});

browseBtn.addEventListener("click", () => {
  void chrome.tabs.create({ url: COMMUNITY_PACKS_URL, active: true });
  window.close();
});

void loadState();
