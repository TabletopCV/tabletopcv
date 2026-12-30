// SPDX-License-Identifier: Apache-2.0
// Full-tab Pack Manager (`manager.html`).
//
// Strictly uses `document.createElement` + `textContent` (zero `innerHTML`).
// Zero-scroll UX:
//   - Installed Packs at top with Active badge & 1-click Set Active
//   - Built-in Reference Packs grid with 1-click Install straight inside the extension
//   - Centered native `<dialog closedby="any">` Consent Card modal with inline progress bar
//   - Auto-clearing custom HTTPS URL input + Local Folder picker
//   - Atomic IndexedDB staging-then-swap updates (corrupt updates keep prior generation intact)

import { PACK_LIMITS, packArtOrigin, type PackBankEntry, type PackIssue, type PackManifestV1, selectPackBank, validatePackManifest } from "@tabletopcv/pack";

import {
  BUILTIN_TOY_PACK_KEY,
  COMMUNITY_PACKS_URL,
  FEATURED_REFERENCE_PACKS,
  MODE_A_PARSE_CEILINGS,
  PACK_STUDIO_URL,
  STORAGE_KEYS,
  SUPPORTED_MODEL_PROFILE,
} from "./constants.js";
import { type InstalledPackRecord, openPackDb, type PackDatabase, type StagedBlobEntry } from "./db.js";
import {
  buildConsentSummary,
  type ConsentDiff,
  type ConsentSummary,
  diffPreflightConsent,
  downloadRemotePackAssets,
  evaluateRemoteRedirectConsent,
  formatConsentOrigins,
  getLocalAssetBlob,
  matchFeaturedInstalledPack,
  preflightRemotePack,
  resolveInitialArtConsent,
  resolveInstallApprovedOrigins,
  resolveLocalPackFiles,
  safeHomepageHref,
  sha256Hex,
  shouldActivateAfterInstall,
} from "./pack-verify.js";
import { parsePackInIsolatedWorker } from "./parse-client.js";

function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`missing required element #${id}`);
  return el as T;
}

function clearEl(el: HTMLElement): void {
  while (el.firstChild) el.removeChild(el.firstChild);
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

function formatIssues(issues: readonly PackIssue[]): string {
  return issues.map((i) => `[${i.code}] ${i.path}: ${i.message}`).join(" | ");
}

function makeEl<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  opts: { className?: string; text?: string } = {},
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (opts.className) node.className = opts.className;
  if (opts.text !== undefined) node.textContent = opts.text;
  return node;
}

function openExternalTab(url: string): void {
  if (typeof chrome !== "undefined" && chrome.tabs?.create) {
    void chrome.tabs.create({ url, active: true });
    return;
  }
  window.open(url, "_blank", "noopener,noreferrer");
}

interface PendingConsent {
  readonly summary: ConsentSummary;
  readonly diff: ConsentDiff | null;
  readonly isUpdate: boolean;
  readonly initialArtEnabled: boolean;
  readonly initialActivate: boolean;
  readonly onConfirm: (artEnabled: boolean, activateAfter: boolean) => Promise<void>;
}

const urlInput = byId<HTMLInputElement>("pack-url-input");
const clearUrlBtn = byId<HTMLButtonElement>("clear-url-btn");
const inspectUrlBtn = byId<HTMLButtonElement>("inspect-url-btn");
const folderInput = byId<HTMLInputElement>("local-folder-input");
const toyBtn = byId<HTMLButtonElement>("open-toy-btn");
const browsePacksBtn = byId<HTMLButtonElement>("browse-packs-btn");
const openStudioBtn = byId<HTMLButtonElement>("open-studio-btn");
const statusBanner = byId<HTMLElement>("status-banner");
const storageSummaryEl = byId<HTMLElement>("storage-summary");
const featuredGridEl = byId<HTMLElement>("featured-grid");
const consentDialog = byId<HTMLDialogElement>("consent-dialog");
const consentTitle = byId<HTMLElement>("consent-title");
const consentBody = byId<HTMLElement>("consent-body");
const consentProgress = byId<HTMLElement>("consent-progress");
const consentProgressText = byId<HTMLElement>("consent-progress-text");
const consentConfirmBtn = byId<HTMLButtonElement>("consent-confirm-btn");
const consentCancelBtn = byId<HTMLButtonElement>("consent-cancel-btn");
const consentCloseBtn = byId<HTMLButtonElement>("consent-close-btn");
const packListEl = byId<HTMLElement>("pack-list");

let pendingConsent: PendingConsent | null = null;
let busy = false;
let currentActivePackKey: string | null = null;
let renderSeq = 0;
let activeWriteSeq = 0;

function syncUrlClearVisibility(): void {
  clearUrlBtn.hidden = urlInput.value.length === 0;
}

function setStatus(kind: "info" | "ok" | "error", text: string): void {
  statusBanner.hidden = false;
  statusBanner.className = `banner banner-${kind}`;
  statusBanner.textContent = text;
}

function clearStatus(): void {
  statusBanner.hidden = true;
  statusBanner.textContent = "";
}

function setModalProgress(text: string | null): void {
  if (!text) {
    consentProgress.hidden = true;
    consentProgressText.textContent = "";
    return;
  }
  consentProgress.hidden = false;
  consentProgressText.textContent = text;
}

function setBusy(next: boolean): void {
  busy = next;
  consentDialog.setAttribute("closedby", next ? "none" : "any");
  inspectUrlBtn.disabled = next;
  folderInput.disabled = next;
  consentConfirmBtn.disabled = next;
  consentCancelBtn.disabled = next;
  consentCloseBtn.disabled = next;
  for (const btn of featuredGridEl.querySelectorAll<HTMLButtonElement>("button[data-featured-install]")) {
    btn.disabled = next;
  }
}

function hideConsent(): void {
  pendingConsent = null;
  setModalProgress(null);
  if (consentDialog.open) {
    consentDialog.close();
  }
  clearEl(consentBody);
}

function showConsent(pending: PendingConsent): void {
  pendingConsent = pending;
  clearEl(consentBody);
  setModalProgress(null);

  const s = pending.summary;
  consentTitle.textContent = pending.isUpdate ? `Approve Pack Update: ${s.displayName}` : `Install Pack: ${s.displayName}`;

  const metaList = makeEl("dl", { className: "meta-grid" });
  const addRow = (label: string, value: string): void => {
    metaList.appendChild(makeEl("dt", { text: label }));
    metaList.appendChild(makeEl("dd", { text: value }));
  };
  addRow("Pack ID", s.packId);
  addRow("Version", s.version);
  addRow("Source", s.source === "local" ? "Local folder (offline)" : s.canonicalUrl ?? "Remote HTTPS");
  addRow("Card Count", s.cardCount !== null ? s.cardCount.toLocaleString() : "Verified on load");
  addRow("Download Size", `${formatBytes(s.declaredTotalBytes)}${s.hasSpatial ? " (includes spatial index)" : ""}`);
  addRow("License", s.license);
  addRow(
    "Card Art Host",
    s.artMode === "template" && s.artOrigin
      ? `${s.artOrigin}${s.artAttribution ? ` (${s.artAttribution})` : ""}`
      : "None (names only)",
  );
  addRow("Download Origins", formatConsentOrigins(s.origins));
  addRow(
    "Twitch Matchers",
    s.twitchCategories.length > 0 ? s.twitchCategories.join(", ") : "None (uses active game pack)",
  );
  consentBody.appendChild(metaList);

  if (s.artMode === "template" && s.artOrigin) {
    const label = makeEl("label", { className: "consent-art-optin" });
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.id = "consent-art-checkbox";
    checkbox.checked = pending.initialArtEnabled;
    label.appendChild(checkbox);
    const textSpan = makeEl("span", {
      text: `Show card artwork from ${s.artOrigin} when hovering cards (fetched directly with no referrer or video URL sent; toggle off anytime).`,
    });
    label.appendChild(textSpan);
    consentBody.appendChild(label);
  }

  const activateLabel = makeEl("label", { className: "consent-activate-opt" });
  const activateBox = document.createElement("input");
  activateBox.type = "checkbox";
  activateBox.id = "consent-activate-checkbox";
  activateBox.checked = pending.initialActivate;
  activateLabel.appendChild(activateBox);
  activateLabel.appendChild(
    makeEl("span", { text: "Set as active game pack right away (stays active across YouTube & Twitch videos)" }),
  );
  consentBody.appendChild(activateLabel);

  if (pending.diff?.changed) {
    const warn = makeEl("div", { className: "consent-diff" });
    warn.appendChild(makeEl("strong", { text: "Origins, card art host, or stream matchers changed since your last approval:" }));
    if (pending.diff.addedOrigins.length > 0) {
      warn.appendChild(makeEl("p", { text: `Added origins: ${pending.diff.addedOrigins.join(", ")}` }));
    }
    if (pending.diff.removedOrigins.length > 0) {
      warn.appendChild(makeEl("p", { text: `Removed origins: ${pending.diff.removedOrigins.join(", ")}` }));
    }
    if (pending.diff.artOriginChanged) {
      const prevArt = pending.diff.artOriginChanged.prev ?? "none (names only)";
      const nextArt = pending.diff.artOriginChanged.next ?? "none (names only)";
      warn.appendChild(makeEl("p", { text: `Card art host changed: ${prevArt} -> ${nextArt}` }));
    }
    if (pending.diff.addedMatchers.length > 0) {
      warn.appendChild(makeEl("p", { text: `Added Twitch matchers: ${pending.diff.addedMatchers.join(", ")}` }));
    }
    if (pending.diff.removedMatchers.length > 0) {
      warn.appendChild(makeEl("p", { text: `Removed Twitch matchers: ${pending.diff.removedMatchers.join(", ")}` }));
    }
    consentBody.appendChild(warn);
  }

  consentConfirmBtn.textContent = pending.isUpdate ? "Approve & Update Pack" : "Approve & Install Pack";
  if (!consentDialog.open) {
    consentDialog.showModal();
  }
  consentConfirmBtn.focus();
}

async function readGlobalActivePackKey(): Promise<string | null> {
  if (typeof chrome === "undefined" || !chrome.storage?.local) return currentActivePackKey;
  const stored = await chrome.storage.local.get([STORAGE_KEYS.activePackKey]);
  const raw = stored[STORAGE_KEYS.activePackKey];
  return typeof raw === "string" && raw.length > 0 ? raw : null;
}

async function setGlobalActivePackKey(packKey: string | null): Promise<void> {
  activeWriteSeq += 1;
  currentActivePackKey = packKey;
  if (typeof chrome !== "undefined" && chrome.storage?.local) {
    await chrome.storage.local.set({ [STORAGE_KEYS.activePackKey]: packKey });
  }
}

async function notifyPacksChanged(removedPackKey?: string): Promise<void> {
  try {
    await chrome.runtime.sendMessage({
      type: "packs-changed",
      ...(removedPackKey !== undefined ? { removedPackKey } : {}),
    });
  } catch {
    // ignore if background is waking
  }
}

async function stageAndCommitValidatedPack(
  db: PackDatabase,
  opts: {
    packKey: string;
    source: "remote" | "local";
    canonicalUrl: string | null;
    manifest: PackManifestV1;
    bank: PackBankEntry;
    cardCount: number;
    consentedOrigins: readonly string[];
    consentedMatchers: readonly string[];
    artEnabled: boolean;
    approvedArtOrigin: string | null;
    manifestBytes: Uint8Array;
    catalogBytes: Uint8Array;
    bankBytes: Uint8Array;
    spatialBytes: Uint8Array | null;
  },
): Promise<InstalledPackRecord> {
  const existing = await db.getPack(opts.packKey);
  const nextGen = (existing?.activeGen ?? 0) + 1;
  const manifestSha = await sha256Hex(opts.manifestBytes);

  const toStage: Omit<StagedBlobEntry, "packKey" | "gen">[] = [
    {
      fileName: "tabletopcv-pack.json",
      bytes: opts.manifestBytes.byteLength,
      sha256: manifestSha,
      blob: new Blob([opts.manifestBytes.slice().buffer], { type: "application/json" }),
    },
    {
      fileName: "catalog.json",
      bytes: opts.catalogBytes.byteLength,
      sha256: opts.manifest.catalog.sha256,
      blob: new Blob([opts.catalogBytes.slice().buffer], { type: "application/json" }),
    },
    {
      fileName: "bank.bin",
      bytes: opts.bankBytes.byteLength,
      sha256: opts.bank.sha256,
      blob: new Blob([opts.bankBytes.slice().buffer], { type: "application/octet-stream" }),
    },
  ];
  if (opts.spatialBytes && opts.bank.spatialSha256) {
    toStage.push({
      fileName: "spatial.bin",
      bytes: opts.spatialBytes.byteLength,
      sha256: opts.bank.spatialSha256,
      blob: new Blob([opts.spatialBytes.slice().buffer], { type: "application/octet-stream" }),
    });
  }

  await db.stagePackFiles(opts.packKey, nextGen, toStage);

  const now = Date.now();
  const totalBytes = toStage.reduce((sum, f) => sum + f.bytes, 0);
  const record: InstalledPackRecord = {
    packKey: opts.packKey,
    source: opts.source,
    canonicalUrl: opts.canonicalUrl,
    packId: opts.manifest.packId,
    displayName: opts.manifest.displayName,
    shortName: opts.manifest.shortName,
    version: opts.manifest.version,
    homepage: safeHomepageHref(opts.manifest.homepage),
    license: opts.manifest.license,
    cardCount: opts.cardCount,
    twitchCategories: [...opts.consentedMatchers],
    consentedOrigins: [...opts.consentedOrigins],
    consentedMatchers: [...opts.consentedMatchers],
    manifest: opts.manifest,
    bank: opts.bank,
    hasSpatial: opts.spatialBytes !== null,
    activeGen: nextGen,
    totalBytes,
    installedAt: existing?.installedAt ?? now,
    updatedAt: now,
    enabled: existing?.enabled ?? true,
    artEnabled: opts.artEnabled,
    approvedArtOrigin: opts.artEnabled ? opts.approvedArtOrigin : null,
  };

  await db.commitPack(record);
  await notifyPacksChanged();
  return record;
}

async function startRemoteInspect(
  rawUrl: string,
  existingForUpdate?: InstalledPackRecord,
  opts: { readonly clearUrlInput?: boolean } = {},
): Promise<void> {
  if (busy) return;
  hideConsent();
  setBusy(true);
  setStatus("info", "Inspecting pack manifest over HTTPS (CORS)...");
  try {
    const pre = await preflightRemotePack(rawUrl);
    if (!pre.ok) {
      setStatus("error", `Pack rejected: ${formatIssues(pre.issues)}`);
      return;
    }

    const db = await openPackDb();
    let existing: InstalledPackRecord | null = existingForUpdate ?? null;
    try {
      if (!existing) existing = await db.getPack(pre.packKey);
    } finally {
      db.close();
    }

    const prevDeclaredArtOrigin = existing ? packArtOrigin(existing.manifest) : null;
    const diff = existing
      ? diffPreflightConsent(
          {
            origins: existing.consentedOrigins,
            twitchCategories: existing.consentedMatchers,
            artOrigin: prevDeclaredArtOrigin,
          },
          {
            origins: pre.consent.origins,
            twitchCategories: pre.consent.twitchCategories,
            artOrigin: pre.consent.artOrigin,
          },
        )
      : null;

    const finalizeRemoteAssets = async (
      finalApprovedOrigins: readonly string[],
      artEnabled: boolean,
      activateAfter: boolean,
      assets: { catalogBytes: Uint8Array; bankBytes: Uint8Array; spatialBytes: Uint8Array | null },
    ): Promise<void> => {
      setBusy(true);
      try {
        setModalProgress("Validating binary bank & spatial headers in isolated worker...");
        const parsed = await parsePackInIsolatedWorker({
          expectedMode: "remote",
          manifestBytes: pre.manifestBytes,
          catalogBytes: assets.catalogBytes,
          bankBytes: assets.bankBytes,
          spatialBytes: assets.spatialBytes,
        });
        if (!parsed.ok) {
          hideConsent();
          setStatus("error", `Pack failed isolated validation (existing pack unchanged): ${formatIssues(parsed.issues)}`);
          return;
        }

        const parsedArtOrigin = packArtOrigin(parsed.manifest);
        const allowArt = artEnabled && parsedArtOrigin !== null;
        const dbCommit = await openPackDb();
        let rec: InstalledPackRecord;
        try {
          rec = await stageAndCommitValidatedPack(dbCommit, {
            packKey: pre.packKey,
            source: "remote",
            canonicalUrl: pre.canonicalUrl,
            manifest: parsed.manifest,
            bank: parsed.bank,
            cardCount: parsed.cardCount,
            consentedOrigins: finalApprovedOrigins,
            consentedMatchers: pre.consent.twitchCategories,
            artEnabled: allowArt,
            approvedArtOrigin: allowArt ? parsedArtOrigin : null,
            manifestBytes: pre.manifestBytes,
            catalogBytes: assets.catalogBytes,
            bankBytes: assets.bankBytes,
            spatialBytes: assets.spatialBytes,
          });
        } finally {
          dbCommit.close();
        }

        const activated = shouldActivateAfterInstall({ activateAfter, enabled: rec.enabled });
        if (activated) {
          await setGlobalActivePackKey(rec.packKey);
        }
        hideConsent();
        if (opts.clearUrlInput) {
          urlInput.value = "";
          syncUrlClearVisibility();
        }
        const isActiveNow = rec.enabled && (activated || currentActivePackKey === rec.packKey);
        const activeNote = isActiveNow ? " Active now on YouTube & Twitch." : "";
        setStatus(
          "ok",
          `${existing ? "Updated" : "Installed"} "${rec.displayName}" (${rec.cardCount.toLocaleString()} cards, ${formatBytes(rec.totalBytes)}).${activeNote}`,
        );
        await renderAll();
      } catch (err) {
        hideConsent();
        setStatus("error", `Install failed (existing pack unchanged): ${String(err)}`);
      } finally {
        setBusy(false);
      }
    };

    const executeRemoteInstall = async (
      approvedOrigins: readonly string[],
      artEnabled: boolean,
      activateAfter: boolean,
    ): Promise<void> => {
      setBusy(true);
      const reportProgress = (msg: string): void => {
        if (consentDialog.open) {
          setModalProgress(msg);
        } else {
          setStatus("info", msg);
        }
      };
      reportProgress("Downloading & SHA-256 verifying pack assets...");
      try {
        const dl = await downloadRemotePackAssets(pre.manifest, pre.bank, {
          onProgress: (stage) => reportProgress(stage),
        });
        if (!dl.ok) {
          hideConsent();
          setStatus("error", `Download failed (existing pack unchanged): ${formatIssues(dl.issues)}`);
          return;
        }

        const redirectCheck = evaluateRemoteRedirectConsent(approvedOrigins, dl.assets.assetRedirects);
        if (redirectCheck.needsReconsent) {
          const updatedSummary: ConsentSummary = { ...pre.consent, origins: redirectCheck.mergedOrigins };
          setStatus("info", "Redirect resolved to an additional HTTPS origin. Approve in the dialog before saving.");
          setBusy(false);
          showConsent({
            summary: updatedSummary,
            diff: redirectCheck.diff,
            isUpdate: existing !== null,
            initialArtEnabled: artEnabled,
            initialActivate: activateAfter,
            onConfirm: async (confirmedArtEnabled, confirmedActivate) => {
              await finalizeRemoteAssets(redirectCheck.mergedOrigins, confirmedArtEnabled, confirmedActivate, dl.assets);
            },
          });
          return;
        }

        await finalizeRemoteAssets(redirectCheck.mergedOrigins, artEnabled, activateAfter, dl.assets);
      } catch (err) {
        hideConsent();
        setStatus("error", `Download failed (existing pack unchanged): ${String(err)}`);
      } finally {
        setBusy(false);
      }
    };

    if (existingForUpdate && diff && !diff.changed) {
      const carriedOrigins = resolveInstallApprovedOrigins({
        existingOrigins: existingForUpdate.consentedOrigins,
        preflightOrigins: pre.consent.origins,
        bypassConsent: true,
      });
      const carriedArtEnabled = resolveInitialArtConsent({
        artMode: pre.consent.artMode,
        artOrigin: pre.consent.artOrigin,
        existing: existingForUpdate,
        prevDeclaredArtOrigin,
        artOriginChanged: false,
      });
      await executeRemoteInstall(carriedOrigins, carriedArtEnabled, currentActivePackKey === existingForUpdate.packKey);
      return;
    }

    const approvedOrigins = resolveInstallApprovedOrigins({
      existingOrigins: existing?.consentedOrigins ?? null,
      preflightOrigins: pre.consent.origins,
      bypassConsent: false,
    });
    const initialArtEnabled = resolveInitialArtConsent({
      artMode: pre.consent.artMode,
      artOrigin: pre.consent.artOrigin,
      existing,
      prevDeclaredArtOrigin,
      artOriginChanged: diff?.artOriginChanged !== null && diff?.artOriginChanged !== undefined,
    });

    clearStatus();
    setBusy(false);
    showConsent({
      summary: pre.consent,
      diff,
      isUpdate: existing !== null,
      initialArtEnabled,
      initialActivate: existing === null || currentActivePackKey === null || currentActivePackKey === existing.packKey,
      onConfirm: async (confirmedArtEnabled, confirmedActivate) => {
        await executeRemoteInstall(approvedOrigins, confirmedArtEnabled, confirmedActivate);
      },
    });
  } finally {
    setBusy(false);
  }
}

async function handleLocalFolderSelected(files: FileList): Promise<void> {
  if (busy || files.length === 0) return;
  hideConsent();
  setBusy(true);
  setStatus("info", "Reading selected local pack folder...");
  try {
    const fileMap = new Map<string, Blob>();
    let totalPickedBytes = 0;
    for (let i = 0; i < files.length; i += 1) {
      const f = files.item(i);
      if (!f) continue;
      const rel = (f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name;
      const parts = rel.split("/").filter(Boolean);
      const key = parts.length >= 2 ? parts.slice(1).join("/") : parts[0] ?? f.name;
      fileMap.set(key, f);
      totalPickedBytes += f.size;
    }
    if (totalPickedBytes > MODE_A_PARSE_CEILINGS.maxLocalFolderTotalBytes) {
      setStatus(
        "error",
        `Selected folder (${formatBytes(totalPickedBytes)}) exceeds maximum pack size (${formatBytes(MODE_A_PARSE_CEILINGS.maxLocalFolderTotalBytes)}).`,
      );
      return;
    }

    const foundManifest = resolveLocalPackFiles(fileMap);
    if (!foundManifest.ok) {
      setStatus("error", formatIssues([foundManifest.issue]));
      return;
    }

    const manifestBytes = new Uint8Array(await foundManifest.manifestBlob.arrayBuffer());
    let rawDoc: unknown;
    try {
      rawDoc = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(manifestBytes));
    } catch (err) {
      setStatus("error", `tabletopcv-pack.json is not valid UTF-8 JSON: ${String(err)}`);
      return;
    }

    const validated = validatePackManifest(rawDoc, {
      expectedMode: "local",
      modelProfile: SUPPORTED_MODEL_PROFILE,
      allowOptInArt: false,
    });
    if (!validated.ok || !validated.manifest) {
      setStatus("error", `Local pack manifest rejected: ${formatIssues(validated.issues)}`);
      return;
    }
    const bankRes = selectPackBank(validated.manifest, SUPPORTED_MODEL_PROFILE);
    if (!bankRes.ok) {
      setStatus("error", formatIssues([bankRes.issue]));
      return;
    }

    const catBlobRes = getLocalAssetBlob(fileMap, validated.manifest.catalog.path, "catalog.path", PACK_LIMITS.catalogBytes);
    if (!catBlobRes.ok) {
      setStatus("error", formatIssues([catBlobRes.issue]));
      return;
    }
    const bankBlobRes = getLocalAssetBlob(fileMap, bankRes.bank.path, "bank.path", PACK_LIMITS.bankBytes);
    if (!bankBlobRes.ok) {
      setStatus("error", formatIssues([bankBlobRes.issue]));
      return;
    }
    let spatialBytes: Uint8Array | null = null;
    if (bankRes.bank.spatialPath) {
      const spBlobRes = getLocalAssetBlob(fileMap, bankRes.bank.spatialPath, "bank.spatialPath", PACK_LIMITS.spatialBytes);
      if (!spBlobRes.ok) {
        setStatus("error", formatIssues([spBlobRes.issue]));
        return;
      }
      spatialBytes = new Uint8Array(await spBlobRes.blob.arrayBuffer());
    }

    const catalogBytes = new Uint8Array(await catBlobRes.blob.arrayBuffer());
    const bankBytes = new Uint8Array(await bankBlobRes.blob.arrayBuffer());

    setStatus("info", "Validating local pack binaries in isolated worker...");
    const parsed = await parsePackInIsolatedWorker({
      expectedMode: "local",
      manifestBytes,
      catalogBytes,
      bankBytes,
      spatialBytes,
    });
    if (!parsed.ok) {
      setStatus("error", `Local pack failed validation: ${formatIssues(parsed.issues)}`);
      return;
    }

    const packKey = `local:${crypto.randomUUID()}`;
    const summary = buildConsentSummary(parsed.manifest, parsed.bank, {
      packKey,
      source: "local",
      canonicalUrl: null,
    });

    clearStatus();
    setBusy(false);
    showConsent({
      summary,
      diff: null,
      isUpdate: false,
      initialArtEnabled: summary.artMode === "template" && summary.artOrigin !== null,
      initialActivate: true,
      onConfirm: async (confirmedArtEnabled, confirmedActivate) => {
        setBusy(true);
        setModalProgress("Saving verified pack to local IndexedDB...");
        try {
          const parsedArtOrigin = packArtOrigin(parsed.manifest);
          const allowArt = confirmedArtEnabled && parsedArtOrigin !== null;
          const db = await openPackDb();
          let rec: InstalledPackRecord;
          try {
            rec = await stageAndCommitValidatedPack(db, {
              packKey,
              source: "local",
              canonicalUrl: null,
              manifest: parsed.manifest,
              bank: parsed.bank,
              cardCount: parsed.cardCount,
              consentedOrigins: [],
              consentedMatchers: summary.twitchCategories,
              artEnabled: allowArt,
              approvedArtOrigin: allowArt ? parsedArtOrigin : null,
              manifestBytes,
              catalogBytes,
              bankBytes,
              spatialBytes,
            });
          } finally {
            db.close();
          }
          const activated = shouldActivateAfterInstall({ activateAfter: confirmedActivate, enabled: rec.enabled });
          if (activated) {
            await setGlobalActivePackKey(rec.packKey);
          }
          hideConsent();
          const isActiveNow = rec.enabled && (activated || currentActivePackKey === rec.packKey);
          const activeNote = isActiveNow ? " Active now on YouTube & Twitch." : "";
          setStatus("ok", `Installed local pack "${rec.displayName}" (${rec.cardCount.toLocaleString()} cards, ${formatBytes(rec.totalBytes)}).${activeNote}`);
          await renderAll();
        } catch (err) {
          hideConsent();
          setStatus("error", `Local install failed: ${String(err)}`);
        } finally {
          setBusy(false);
        }
      },
    });
  } finally {
    folderInput.value = "";
    setBusy(false);
  }
}

function renderFeaturedPacks(installedPacks: readonly InstalledPackRecord[]): void {
  clearEl(featuredGridEl);
  for (const ref of FEATURED_REFERENCE_PACKS) {
    const installed = matchFeaturedInstalledPack(installedPacks, ref.manifestUrl);
    const isActive = installed !== null && installed.enabled && currentActivePackKey === installed.packKey;

    const card = makeEl("article", {
      className: isActive ? "featured-card featured-card-active" : "featured-card",
    });

    const top = makeEl("div", { className: "featured-card-top" });
    top.appendChild(makeEl("h3", { text: ref.displayName }));
    top.appendChild(
      makeEl("span", {
        className: ref.hasArt ? "pill pill-cyan" : "pill pill-off",
        text: ref.artLabel,
      }),
    );
    card.appendChild(top);

    card.appendChild(makeEl("p", { className: "featured-meta", text: `${ref.cardCountLabel} · ${ref.indexLabel}` }));

    const foot = makeEl("div", { className: "featured-card-foot" });
    if (isActive) {
      const activeBadge = makeEl("span", { className: "pill pill-cyan", text: "Active Game" });
      foot.appendChild(activeBadge);
    } else if (installed) {
      const setActiveBtn = makeEl("button", { className: "btn btn-sm btn-secondary", text: "Set Active" });
      setActiveBtn.type = "button";
      setActiveBtn.addEventListener("click", () => {
        void (async () => {
          if (!installed.enabled) {
            const db = await openPackDb();
            try {
              await db.setPackEnabled(installed.packKey, true);
            } finally {
              db.close();
            }
            await notifyPacksChanged();
          }
          await setGlobalActivePackKey(installed.packKey);
          setStatus("ok", `"${installed.displayName}" is now your active game pack on YouTube & Twitch.`);
          await renderAll();
        })();
      });
      foot.appendChild(setActiveBtn);
      foot.appendChild(makeEl("span", { className: "pill pill-on", text: "Installed" }));
    } else {
      const installBtn = makeEl("button", { className: "btn btn-sm btn-primary", text: "Install Pack" });
      installBtn.type = "button";
      installBtn.dataset.featuredInstall = ref.packId;
      installBtn.disabled = busy;
      installBtn.addEventListener("click", () => {
        void startRemoteInspect(ref.manifestUrl);
      });
      foot.appendChild(installBtn);
    }
    card.appendChild(foot);
    featuredGridEl.appendChild(card);
  }
}

function renderPackCard(pack: InstalledPackRecord): HTMLElement {
  const isActive = pack.enabled && currentActivePackKey === pack.packKey;
  const card = makeEl("article", { className: isActive ? "pack-card pack-card-active" : "pack-card" });

  const top = makeEl("div", { className: "pack-card-top" });
  const titleWrap = makeEl("div");
  titleWrap.appendChild(makeEl("h3", { className: "pack-name", text: pack.displayName }));
  titleWrap.appendChild(
    makeEl("p", {
      className: "pack-sub",
      text: `${pack.packId} · v${pack.version} · ${pack.cardCount.toLocaleString()} cards · ${formatBytes(pack.totalBytes)} · ${pack.source === "local" ? "Local folder" : "HTTPS"}`,
    }),
  );
  top.appendChild(titleWrap);

  const pills = makeEl("div", { className: "pack-pills" });
  if (isActive) {
    pills.appendChild(makeEl("span", { className: "pill pill-cyan", text: "Active Game" }));
  }
  pills.appendChild(
    makeEl("span", {
      className: pack.enabled ? "pill pill-on" : "pill pill-off",
      text: pack.enabled ? "Enabled" : "Disabled",
    }),
  );
  top.appendChild(pills);
  card.appendChild(top);

  const details = makeEl("div", { className: "pack-details" });
  const declaredArtOrigin = packArtOrigin(pack.manifest);
  if (declaredArtOrigin) {
    details.appendChild(
      makeEl("p", {
        text:
          pack.artEnabled === true && pack.approvedArtOrigin === declaredArtOrigin
            ? `Card art: On (${declaredArtOrigin})`
            : `Card art: Off (names only · host ${declaredArtOrigin})`,
      }),
    );
  } else {
    details.appendChild(makeEl("p", { text: "Card art: Names only (no art host in pack)" }));
  }
  const safeHome = safeHomepageHref(pack.homepage);
  if (safeHome) {
    const p = makeEl("p");
    p.appendChild(document.createTextNode("Homepage: "));
    const a = document.createElement("a");
    a.href = safeHome;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    a.textContent = safeHome;
    p.appendChild(a);
    details.appendChild(p);
  }
  card.appendChild(details);

  const actions = makeEl("div", { className: "pack-actions" });

  if (isActive) {
    const pauseBtn = makeEl("button", { className: "btn btn-sm btn-active-pill", text: "Active · Pause" });
    pauseBtn.type = "button";
    pauseBtn.addEventListener("click", () => {
      void (async () => {
        await setGlobalActivePackKey("off");
        setStatus("info", "Card hovering paused. Click Set Active on any pack to resume.");
        await renderAll();
      })();
    });
    actions.appendChild(pauseBtn);
  } else {
    const activateBtn = makeEl("button", { className: "btn btn-sm btn-primary", text: "Set Active" });
    activateBtn.type = "button";
    activateBtn.addEventListener("click", () => {
      void (async () => {
        if (!pack.enabled) {
          const db = await openPackDb();
          try {
            await db.setPackEnabled(pack.packKey, true);
          } finally {
            db.close();
          }
          await notifyPacksChanged();
        }
        await setGlobalActivePackKey(pack.packKey);
        setStatus("ok", `"${pack.displayName}" is now your active game pack on YouTube & Twitch.`);
        await renderAll();
      })();
    });
    actions.appendChild(activateBtn);
  }

  if (declaredArtOrigin) {
    const artOn = pack.artEnabled === true && pack.approvedArtOrigin === declaredArtOrigin;
    const artBtn = makeEl("button", {
      className: "btn btn-sm btn-secondary",
      text: artOn ? "Hide Card Art" : "Show Card Art",
    });
    artBtn.type = "button";
    artBtn.addEventListener("click", () => {
      void (async () => {
        const nextOn = !artOn;
        const db = await openPackDb();
        try {
          await db.setPackArtEnabled(pack.packKey, nextOn, nextOn ? declaredArtOrigin : null);
        } finally {
          db.close();
        }
        await notifyPacksChanged();
        await renderAll();
      })();
    });
    actions.appendChild(artBtn);
  }

  const toggleBtn = makeEl("button", {
    className: "btn btn-sm btn-secondary",
    text: pack.enabled ? "Disable" : "Enable",
  });
  toggleBtn.type = "button";
  toggleBtn.addEventListener("click", () => {
    void (async () => {
      const db = await openPackDb();
      try {
        await db.setPackEnabled(pack.packKey, !pack.enabled);
      } finally {
        db.close();
      }
      if (pack.enabled && currentActivePackKey === pack.packKey) {
        await setGlobalActivePackKey(null);
      }
      await notifyPacksChanged();
      await renderAll();
    })();
  });
  actions.appendChild(toggleBtn);

  if (pack.source === "remote" && pack.canonicalUrl) {
    const updateBtn = makeEl("button", { className: "btn btn-sm btn-secondary", text: "Check Update" });
    updateBtn.type = "button";
    updateBtn.addEventListener("click", () => {
      void startRemoteInspect(pack.canonicalUrl!, pack);
    });
    actions.appendChild(updateBtn);
  }

  const removeBtn = makeEl("button", { className: "btn btn-sm btn-danger", text: "Remove" });
  removeBtn.type = "button";
  removeBtn.addEventListener("click", () => {
    void (async () => {
      const db = await openPackDb();
      try {
        await db.removePack(pack.packKey);
      } finally {
        db.close();
      }
      if (currentActivePackKey === pack.packKey) {
        await setGlobalActivePackKey(null);
      }
      await notifyPacksChanged(pack.packKey);
      setStatus("ok", `Removed "${pack.displayName}".`);
      await renderAll();
    })();
  });
  actions.appendChild(removeBtn);

  card.appendChild(actions);
  return card;
}

async function renderAll(): Promise<void> {
  const seq = ++renderSeq;
  const writeSeqAtStart = activeWriteSeq;
  const nextActiveKey = await readGlobalActivePackKey();
  const db = await openPackDb();
  let packs: InstalledPackRecord[] = [];
  let usage: { packCount: number; totalPackBytes: number; quotaBytes: number | null; browserUsageBytes: number | null };
  try {
    packs = await db.listPacks();
    usage = await db.getStorageUsage();
  } finally {
    db.close();
  }
  if (seq !== renderSeq) return;
  if (writeSeqAtStart === activeWriteSeq) {
    currentActivePackKey = nextActiveKey;
  }

  const quotaText = usage.quotaBytes !== null ? ` / ${formatBytes(usage.quotaBytes)} quota` : "";
  storageSummaryEl.textContent = `${usage.packCount} pack(s) · ${formatBytes(usage.totalPackBytes)} stored${quotaText}`;

  renderFeaturedPacks(packs);

  clearEl(packListEl);

  if (packs.length === 0) {
    packListEl.appendChild(
      makeEl("p", {
        className: "empty-note",
        text: "No game packs installed yet. Pick any Reference Pack below to install in 1 click, or load a local folder.",
      }),
    );
  } else {
    // Active pack floats to the top for instant glanceability.
    const sorted = [...packs].sort((a, b) => {
      const aAct = a.enabled && currentActivePackKey === a.packKey ? 0 : 1;
      const bAct = b.enabled && currentActivePackKey === b.packKey ? 0 : 1;
      if (aAct !== bAct) return aAct - bAct;
      return a.displayName.localeCompare(b.displayName);
    });
    for (const pack of sorted) {
      packListEl.appendChild(renderPackCard(pack));
    }
  }

  // Compact built-in offline demo card at the bottom of Installed Packs.
  const toyActive = currentActivePackKey === BUILTIN_TOY_PACK_KEY;
  const toyCard = makeEl("article", {
    className: toyActive ? "pack-card pack-card-builtin pack-card-active" : "pack-card pack-card-builtin",
  });
  const toyTop = makeEl("div", { className: "pack-card-top" });
  const toyTitleWrap = makeEl("div");
  toyTitleWrap.appendChild(makeEl("h3", { className: "pack-name", text: "Toy Card Game (Built-in Demo)" }));
  toyTitleWrap.appendChild(makeEl("p", { className: "pack-sub", text: "20 synthetic cards · Apache-2.0 · 100% offline" }));
  toyTop.appendChild(toyTitleWrap);
  const toyPills = makeEl("div", { className: "pack-pills" });
  if (toyActive) toyPills.appendChild(makeEl("span", { className: "pill pill-cyan", text: "Active Game" }));
  toyPills.appendChild(makeEl("span", { className: "pill pill-builtin", text: "Built-in" }));
  toyTop.appendChild(toyPills);
  toyCard.appendChild(toyTop);
  const toyActions = makeEl("div", { className: "pack-actions" });
  const openToy = makeEl("button", { className: "btn btn-sm btn-secondary", text: "Test on Toy Table" });
  openToy.type = "button";
  openToy.addEventListener("click", () => {
    void chrome.runtime.sendMessage({ type: "open-toy-table" });
  });
  toyActions.appendChild(openToy);
  toyCard.appendChild(toyActions);
  packListEl.appendChild(toyCard);
}

// URL input usability: clear button + select existing text on focus so pasting replaces cleanly.
urlInput.addEventListener("input", syncUrlClearVisibility);
urlInput.addEventListener("focus", () => {
  if (urlInput.value.length > 0) urlInput.select();
});
clearUrlBtn.addEventListener("click", () => {
  urlInput.value = "";
  syncUrlClearVisibility();
  urlInput.focus();
});

inspectUrlBtn.addEventListener("click", () => {
  void startRemoteInspect(urlInput.value, undefined, { clearUrlInput: true });
});

urlInput.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter") {
    ev.preventDefault();
    void startRemoteInspect(urlInput.value, undefined, { clearUrlInput: true });
  }
});

folderInput.addEventListener("change", () => {
  if (folderInput.files) {
    void handleLocalFolderSelected(folderInput.files);
  }
});

browsePacksBtn.addEventListener("click", () => {
  openExternalTab(COMMUNITY_PACKS_URL);
});

openStudioBtn.addEventListener("click", () => {
  openExternalTab(PACK_STUDIO_URL);
});

toyBtn.addEventListener("click", () => {
  void chrome.runtime.sendMessage({ type: "open-toy-table" });
});

consentConfirmBtn.addEventListener("click", () => {
  const current = pendingConsent;
  if (!current || busy) return;
  const artBox = document.getElementById("consent-art-checkbox") as HTMLInputElement | null;
  const artEnabled = artBox ? artBox.checked : false;
  const actBox = document.getElementById("consent-activate-checkbox") as HTMLInputElement | null;
  const activateAfter = actBox ? actBox.checked : true;
  void current.onConfirm(artEnabled, activateAfter);
});

const cancelConsentDialog = (): void => {
  if (busy) return;
  hideConsent();
  setStatus("info", "Installation cancelled.");
};

consentCancelBtn.addEventListener("click", cancelConsentDialog);
consentCloseBtn.addEventListener("click", cancelConsentDialog);

// Prevent dismissing the modal while a download/verification is actively running.
consentDialog.addEventListener("cancel", (ev) => {
  if (busy) {
    ev.preventDefault();
    return;
  }
  pendingConsent = null;
  setModalProgress(null);
  clearEl(consentBody);
});

consentDialog.addEventListener("close", () => {
  consentDialog.returnValue = "";
  if (!busy && pendingConsent !== null) {
    pendingConsent = null;
    setModalProgress(null);
    clearEl(consentBody);
  }
});

// Light-dismiss fallback for browsers without native `closedBy` support (Modern Web Guidance).
if (!("closedBy" in HTMLDialogElement.prototype)) {
  const isOutside = (ev: PointerEvent): boolean => {
    const r = consentDialog.getBoundingClientRect();
    return ev.clientX < r.left || ev.clientX > r.right || ev.clientY < r.top || ev.clientY > r.bottom;
  };
  let pressedOutside = false;
  consentDialog.addEventListener("pointerdown", (ev) => {
    pressedOutside = isOutside(ev);
  });
  consentDialog.addEventListener("pointerup", (ev) => {
    const wasOutside = pressedOutside;
    pressedOutside = false;
    if (!busy && wasOutside && isOutside(ev)) {
      consentDialog.close();
    }
  });
}

if (typeof chrome !== "undefined" && chrome.storage?.onChanged) {
  chrome.storage.onChanged.addListener((changes, areaName) => {
    if (areaName !== "local") return;
    if (changes[STORAGE_KEYS.activePackKey] || changes[STORAGE_KEYS.packRevision]) {
      void renderAll();
    }
  });
}

// Boot: sweep any interrupted staging blobs, render list, and inspect ?install= handoff if present.
void (async () => {
  syncUrlClearVisibility();
  const db = await openPackDb();
  try {
    await db.sweepOrphanBlobs();
  } finally {
    db.close();
  }
  await renderAll();

  const installParam = new URLSearchParams(window.location.search).get("install");
  if (installParam) {
    urlInput.value = installParam;
    syncUrlClearVisibility();
    await startRemoteInspect(installParam, undefined, { clearUrlInput: true });
  }
})();
