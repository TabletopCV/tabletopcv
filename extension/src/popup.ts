// SPDX-License-Identifier: Apache-2.0
// Minimal toolbar popup (`popup.html`).
//
// Strictly uses `textContent` (zero `innerHTML`) and contains NO file inputs (folder picking
// lives exclusively in the persistent full-tab Pack Manager `manager.html`).

import { BUILTIN_TOY_PACK_KEY, COMMUNITY_PACKS_URL, STORAGE_KEYS } from "./constants.js";
import type { TabWatchStatus } from "./messages.js";
import type { ChannelPackPrefs, MatchablePack } from "./stream-match.js";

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
const rememberWrap = byId<HTMLElement>("remember-wrap");
const rememberCheck = byId<HTMLInputElement>("remember-check");
const rememberLabel = byId<HTMLElement>("remember-label");
const actionsWrap = byId<HTMLElement>("actions");
const browseBtn = byId<HTMLButtonElement>("browse-btn");
const toyBtn = byId<HTMLButtonElement>("toy-btn");
const managerBtn = byId<HTMLButtonElement>("manager-btn");

let currentTabId: number | null = null;
let currentStatus: TabWatchStatus | null = null;

function clearSelect(sel: HTMLSelectElement): void {
  while (sel.firstChild) sel.removeChild(sel.firstChild);
}

function addOption(sel: HTMLSelectElement, value: string, label: string): void {
  const opt = document.createElement("option");
  opt.value = value;
  opt.textContent = label;
  sel.appendChild(opt);
}

async function fetchPacks(): Promise<MatchablePack[]> {
  try {
    const res = (await chrome.runtime.sendMessage({ type: "list-matchable-packs" })) as { packs?: MatchablePack[] } | undefined;
    return Array.isArray(res?.packs) ? res.packs : [];
  } catch {
    return [];
  }
}

async function saveChannelPref(channelKey: string, packKey: string | null): Promise<void> {
  const stored = await chrome.storage.local.get([STORAGE_KEYS.channelPrefs]);
  const raw = stored[STORAGE_KEYS.channelPrefs];
  const prefs: ChannelPackPrefs =
    typeof raw === "object" && raw !== null && !Array.isArray(raw) ? { ...(raw as ChannelPackPrefs) } : {};
  if (packKey === null) {
    delete prefs[channelKey];
  } else {
    prefs[channelKey] = packKey;
  }
  await chrome.storage.local.set({ [STORAGE_KEYS.channelPrefs]: prefs });
}

async function applySelection(): Promise<void> {
  if (currentTabId === null || !currentStatus) return;
  const val = packSelect.value;
  const tabPackKey = val === "" ? null : val;
  try {
    await chrome.tabs.sendMessage(currentTabId, { type: "set-tab-pack", packKey: tabPackKey });
  } catch {
    // tab may have navigated
  }
  if (currentStatus.channelKey) {
    if (rememberCheck.checked && tabPackKey !== null) {
      await saveChannelPref(currentStatus.channelKey, tabPackKey);
    } else if (!rememberCheck.checked && currentStatus.rememberedPackKey !== null) {
      await saveChannelPref(currentStatus.channelKey, null);
    }
  }
  await loadState();
}

function renderActionHierarchy(hasUserPacks: boolean): void {
  if (!hasUserPacks) {
    actionsWrap.className = "actions actions-empty";
    browseBtn.className = "btn btn-primary btn-browse";
    browseBtn.textContent = "Browse Game Packs";
    managerBtn.className = "btn btn-secondary";
    managerBtn.textContent = "Manage Packs";
    toyBtn.className = "btn btn-secondary btn-toy";
    toyBtn.textContent = "Test on Toy Table";
    return;
  }
  actionsWrap.className = "actions actions-ready";
  browseBtn.className = "btn btn-secondary btn-browse";
  browseBtn.textContent = "Browse Packs";
  managerBtn.className = "btn btn-secondary";
  managerBtn.textContent = "Manage Packs";
  toyBtn.className = "btn btn-quiet btn-toy";
  toyBtn.textContent = "Test on Toy Table";
}

async function loadState(): Promise<void> {
  const [tabs, packs] = await Promise.all([chrome.tabs.query({ active: true, currentWindow: true }), fetchPacks()]);
  const tab = tabs[0];
  currentTabId = tab?.id ?? null;

  const hasUserPacks = packs.length > 0;
  const enabledUserPacks = packs.filter((p) => p.enabled).length;
  renderActionHierarchy(hasUserPacks);

  let tabStatus: TabWatchStatus | null = null;
  if (currentTabId !== null) {
    try {
      const res = (await chrome.tabs.sendMessage(currentTabId, { type: "get-tab-status" })) as { ok?: boolean; status?: TabWatchStatus } | undefined;
      if (res?.ok && res.status) tabStatus = res.status;
    } catch {
      tabStatus = null;
    }
  }
  currentStatus = tabStatus;

  if (!tabStatus) {
    if (!hasUserPacks) {
      statusPill.className = "pill pill-info";
      statusPill.textContent = "Get Started";
      statusLine.textContent = "Install a game pack to hover cards on YouTube and Twitch.";
      detailLine.textContent = "Browse community packs (names-only indexes, zero card artwork) or try the offline Toy Table.";
    } else {
      statusPill.className = "pill pill-idle";
      statusPill.textContent = "Standby";
      statusLine.textContent = "Open a YouTube or Twitch video to hover cards.";
      detailLine.textContent = `${enabledUserPacks} of ${packs.length} pack(s) enabled · card names only · zero remote image requests.`;
    }
    pickerSection.hidden = true;
    return;
  }

  pickerSection.hidden = false;
  clearSelect(packSelect);
  addOption(packSelect, "", tabStatus.site === "twitch" ? "Auto (Twitch category)" : "Off (no pack active)");
  addOption(packSelect, "off", "Off on this tab");
  for (const p of packs) {
    if (!p.enabled) continue;
    const tag = tabStatus.matchingPackKeys.includes(p.packKey) ? " *" : "";
    addOption(packSelect, p.packKey, `${p.displayName}${tag}`);
  }
  addOption(packSelect, BUILTIN_TOY_PACK_KEY, "Toy Card Game (Built-in Demo)");

  const selectedValue = tabStatus.tabOverride ?? tabStatus.activePackKey ?? "";
  packSelect.value = selectedValue;

  if (tabStatus.state === "active") {
    statusPill.className = "pill pill-active";
    statusPill.textContent = "Active";
    statusLine.textContent = tabStatus.activePackName ?? "Active pack";
    detailLine.textContent =
      tabStatus.site === "twitch" && tabStatus.twitchCategory
        ? `Twitch · ${tabStatus.twitchCategory}`
        : tabStatus.site === "youtube"
          ? "YouTube · manual activation"
          : "Hover cards on the video";
  } else if (tabStatus.state === "ambiguous") {
    statusPill.className = "pill pill-warn";
    statusPill.textContent = "Pick pack";
    statusLine.textContent = `${tabStatus.matchingPackKeys.length} packs match. Pick one below.`;
    detailLine.textContent = tabStatus.twitchCategory ? `Twitch category: ${tabStatus.twitchCategory}` : "Choose which pack to run.";
  } else {
    statusPill.className = "pill pill-idle";
    statusPill.textContent = "Idle";
    if (!hasUserPacks) {
      statusLine.textContent = "No game packs installed yet.";
      detailLine.textContent = "Browse Game Packs below, or select Toy Card Game (Built-in Demo) for this tab.";
    } else {
      statusLine.textContent = tabStatus.site === "youtube" ? "Pick a pack to hover cards on this video" : "No matching pack for this stream";
      detailLine.textContent =
        tabStatus.site === "twitch" && tabStatus.twitchCategory
          ? `Twitch category: ${tabStatus.twitchCategory}`
          : "YouTube never auto-activates from titles in v0.1.";
    }
  }

  if (tabStatus.channelKey) {
    rememberWrap.hidden = false;
    rememberLabel.textContent = `Remember for ${tabStatus.channelLabel ?? tabStatus.channelKey}`;
    rememberCheck.checked = tabStatus.rememberedPackKey !== null;
  } else {
    rememberWrap.hidden = true;
    rememberCheck.checked = false;
  }
}

packSelect.addEventListener("change", () => {
  void applySelection();
});

rememberCheck.addEventListener("change", () => {
  void applySelection();
});

browseBtn.addEventListener("click", () => {
  void chrome.tabs.create({ url: COMMUNITY_PACKS_URL, active: true });
  window.close();
});

toyBtn.addEventListener("click", () => {
  void chrome.runtime.sendMessage({ type: "open-toy-table" });
  window.close();
});

managerBtn.addEventListener("click", () => {
  void chrome.runtime.sendMessage({ type: "open-manager" });
  window.close();
});

void loadState();
