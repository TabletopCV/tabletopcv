// SPDX-License-Identifier: Apache-2.0
// Toolbar popup (`popup.html`) controlling the sticky global active game pack, hover card size,
// and active pack card-art toggle from ANY browser tab (zero file inputs; folder picking stays in manager.html).

import {
  BUILTIN_TOY_PACK_KEY,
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
const statusLine = byId<HTMLElement>("status-line");
const detailLine = byId<HTMLElement>("detail-line");
const pickerSection = byId<HTMLElement>("picker-section");
const packSelect = byId<HTMLSelectElement>("pack-select");
const sizeRange = byId<HTMLInputElement>("size-range");
const sizeVal = byId<HTMLElement>("size-val");
const artWrap = byId<HTMLElement>("art-wrap");
const artCheck = byId<HTMLInputElement>("art-check");
const artLabel = byId<HTMLElement>("art-label");
const twitchAutoWrap = byId<HTMLElement>("twitch-auto-wrap");
const twitchAutoCheck = byId<HTMLInputElement>("twitch-auto-check");
const actionsWrap = byId<HTMLElement>("actions");
const browseBtn = byId<HTMLButtonElement>("browse-btn");
const toyBtn = byId<HTMLButtonElement>("toy-btn");
const managerBtn = byId<HTMLButtonElement>("manager-btn");

let currentTabId: number | null = null;
let currentTabStatus: TabWatchStatus | null = null;
let loadedPacks: MatchablePack[] = [];
let loadedChannelPrefs: ChannelPackPrefs = {};
let selectedPackKey: string | null = null;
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

function renderActionHierarchy(hasUserPacks: boolean): void {
  if (!hasUserPacks) {
    actionsWrap.className = "actions actions-empty";
    managerBtn.className = "btn btn-primary btn-manager";
    managerBtn.textContent = "Install Game Packs";
    browseBtn.className = "btn btn-secondary btn-browse";
    browseBtn.textContent = "Browse Game Packs";
    toyBtn.className = "btn btn-secondary btn-toy";
    toyBtn.textContent = "Test on Toy Table";
    return;
  }
  actionsWrap.className = "actions actions-ready";
  managerBtn.className = "btn btn-secondary btn-manager";
  managerBtn.textContent = "Manage / Add Packs";
  browseBtn.className = "btn btn-secondary btn-browse";
  browseBtn.textContent = "Web Pack Hub";
  toyBtn.className = "btn btn-quiet btn-toy";
  toyBtn.textContent = "Test on Toy Table";
}

function isSelectable(key: string | null, enabledPacks: readonly MatchablePack[]): key is string {
  if (!key || key === "off") return false;
  return key === BUILTIN_TOY_PACK_KEY || enabledPacks.some((p) => p.packKey === key);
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

  loadedPacks = packs;
  currentTabId = tabId;
  currentTabStatus = tabStatus;
  const rawPrefs = stored[STORAGE_KEYS.channelPrefs];
  loadedChannelPrefs =
    typeof rawPrefs === "object" && rawPrefs !== null && !Array.isArray(rawPrefs) ? (rawPrefs as ChannelPackPrefs) : {};

  const enabledPacks = packs.filter((p) => p.enabled);
  const hasUserPacks = packs.length > 0;
  renderActionHierarchy(hasUserPacks);

  const rawGlobal = stored[STORAGE_KEYS.activePackKey];
  const globalActivePackKey = typeof rawGlobal === "string" && rawGlobal.length > 0 ? rawGlobal : null;
  const twitchAutoMatch = stored[STORAGE_KEYS.twitchAutoMatch] !== false;
  const cardSizePct = clampCardSizePct(stored[STORAGE_KEYS.cardSizePct]);
  syncSliderUi(cardSizePct);

  // Always show the game pack picker whenever at least one pack is installed OR on a YouTube/Twitch tab.
  if (!hasUserPacks && !tabStatus) {
    pickerSection.hidden = true;
    statusPill.className = "pill pill-info";
    statusPill.textContent = "Get Started";
    statusLine.textContent = "Install a game pack to hover cards on YouTube and Twitch.";
    detailLine.textContent = "One-click install inside Pack Manager, or test offline on the Toy Table.";
    return;
  }

  pickerSection.hidden = false;
  clearSelect(packSelect);
  addOption(packSelect, "off", "Off (Paused)");
  for (const p of enabledPacks) {
    const tag = tabStatus?.matchingPackKeys.includes(p.packKey) ? " *" : "";
    addOption(packSelect, p.packKey, `${p.displayName}${tag}`);
  }
  addOption(packSelect, BUILTIN_TOY_PACK_KEY, "Toy Card Game (Built-in Demo)");

  const rawEffective = tabStatus ? tabStatus.activePackKey : globalActivePackKey;
  const effectiveKey = isSelectable(rawEffective, enabledPacks) ? rawEffective : null;
  selectedPackKey = effectiveKey;
  packSelect.value = effectiveKey ?? "off";

  // Active pack card art toggle
  const activePackRecord = effectiveKey ? loadedPacks.find((p) => p.packKey === effectiveKey) ?? null : null;
  if (activePackRecord && activePackRecord.artOrigin) {
    artWrap.hidden = false;
    artCheck.disabled = false;
    artCheck.checked = activePackRecord.artEnabled === true;
    artLabel.textContent = `Show card art (${activePackRecord.artOrigin})`;
  } else if (activePackRecord) {
    artWrap.hidden = false;
    artCheck.disabled = true;
    artCheck.checked = false;
    artLabel.textContent = "Names only (this pack has no art host)";
  } else {
    artWrap.hidden = true;
  }

  // Twitch auto-match toggle
  twitchAutoWrap.hidden = !hasUserPacks;
  twitchAutoCheck.checked = twitchAutoMatch;

  // Header status summary
  if (tabStatus) {
    if (tabStatus.state === "active") {
      statusPill.className = "pill pill-active";
      statusPill.textContent = "Active";
      statusLine.textContent = tabStatus.activePackName ?? "Active game pack";
      detailLine.textContent =
        tabStatus.reason === "twitch-category" && tabStatus.twitchCategory
          ? `Twitch auto-match · ${tabStatus.twitchCategory}`
          : tabStatus.site === "youtube"
            ? "Active on YouTube · persists across videos"
            : "Active on Twitch · hover any card";
    } else if (tabStatus.state === "ambiguous") {
      statusPill.className = "pill pill-warn";
      statusPill.textContent = "Pick pack";
      statusLine.textContent = `${tabStatus.matchingPackKeys.length} packs match this Twitch game.`;
      detailLine.textContent = "Choose the active pack below.";
    } else {
      const isPaused = globalActivePackKey === "off" || tabStatus.reason === "forced-off";
      statusPill.className = "pill pill-idle";
      statusPill.textContent = isPaused ? "Paused" : "Idle";
      if (!hasUserPacks) {
        statusLine.textContent = "No game packs installed yet.";
        detailLine.textContent = "Click Install Game Packs below for 1-click setup.";
      } else if (isPaused) {
        statusLine.textContent = "Card hovering is paused.";
        detailLine.textContent = "Pick a game pack below (or press Alt+Shift+T on a video).";
      } else {
        statusLine.textContent =
          tabStatus.site === "twitch" ? "No matching pack for this stream." : "Pick a game pack to hover cards.";
        detailLine.textContent =
          tabStatus.site === "twitch" && tabStatus.twitchCategory
            ? `Twitch category: ${tabStatus.twitchCategory}`
            : "Choose a pack below or press Alt+Shift+T on the video.";
      }
    }
  } else {
    if (effectiveKey) {
      const name =
        effectiveKey === BUILTIN_TOY_PACK_KEY
          ? "Toy Card Game (Built-in Demo)"
          : loadedPacks.find((p) => p.packKey === effectiveKey)?.displayName ?? "Selected pack";
      statusPill.className = "pill pill-active";
      statusPill.textContent = "Ready";
      statusLine.textContent = `${name} is active`;
      detailLine.textContent = "Open any YouTube or Twitch video and hover a card.";
    } else {
      const isPaused = globalActivePackKey === "off";
      statusPill.className = "pill pill-idle";
      statusPill.textContent = isPaused ? "Paused" : "Standby";
      statusLine.textContent = isPaused ? "Card hovering is paused" : "Pick your active game pack";
      detailLine.textContent = `${enabledPacks.length} pack(s) ready · works across YouTube & Twitch tabs.`;
    }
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
        await chrome.tabs.sendMessage(currentTabId, { type: "set-tab-pack", packKey: plan.tabOverride });
      } catch {
        // non-watch tab
      }
    }
    await loadState();
  })();
});

sizeRange.addEventListener("input", () => {
  const next = clampCardSizePct(Number(sizeRange.value));
  syncSliderUi(next);
  void chrome.storage.local.set({ [STORAGE_KEYS.cardSizePct]: next });
});

artCheck.addEventListener("change", () => {
  if (!selectedPackKey) return;
  void chrome.runtime
    .sendMessage({ type: "set-pack-art-enabled", packKey: selectedPackKey, artEnabled: artCheck.checked })
    .then(() => loadState())
    .catch(() => loadState());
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

toyBtn.addEventListener("click", () => {
  void chrome.runtime.sendMessage({ type: "open-toy-table" });
  window.close();
});

void loadState();
