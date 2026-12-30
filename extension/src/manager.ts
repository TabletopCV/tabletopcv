// SPDX-License-Identifier: Apache-2.0
// Full-tab Pack Manager (`manager.html`).
//
// Strictly uses `document.createElement` + `textContent` (zero `innerHTML`).
// Handles:
//   - Zero-CLI pack discovery (tabletop.cv/packs directory + tabletop.cv/studio browser builder)
//   - Load local folder (`<input type="file" webkitdirectory>`, safely in a full persistent tab)
//   - Add pack by HTTPS URL (manual paste OR `manager.html?install=<url>` from https://tabletop.cv/*)
//   - Consent Card before downloading remote binaries or committing local/updated packs
//   - Graceful Hugging Face 302 -> *.hf.co file CDN redirect handling & re-prompting on unexpected origins
//   - Atomic IndexedDB staging-then-swap updates (corrupt updates keep prior generation intact)
//   - Storage usage display, enable/disable toggle, and Remove button

import { PACK_LIMITS, packArtOrigin, type PackBankEntry, type PackIssue, type PackManifestV1, selectPackBank, validatePackManifest } from "@tabletopcv/pack";

import { COMMUNITY_PACKS_URL, MODE_A_PARSE_CEILINGS, PACK_STUDIO_URL, SUPPORTED_MODEL_PROFILE } from "./constants.js";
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
  preflightRemotePack,
  resolveInitialArtConsent,
  resolveInstallApprovedOrigins,
  resolveLocalPackFiles,
  safeHomepageHref,
  sha256Hex,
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
  readonly onConfirm: (artEnabled: boolean) => Promise<void>;
}

const urlInput = byId<HTMLInputElement>("pack-url-input");
const inspectUrlBtn = byId<HTMLButtonElement>("inspect-url-btn");
const folderInput = byId<HTMLInputElement>("local-folder-input");
const toyBtn = byId<HTMLButtonElement>("open-toy-btn");
const browsePacksBtn = byId<HTMLButtonElement>("browse-packs-btn");
const openStudioBtn = byId<HTMLButtonElement>("open-studio-btn");
const statusBanner = byId<HTMLElement>("status-banner");
const storageSummaryEl = byId<HTMLElement>("storage-summary");
const consentCard = byId<HTMLElement>("consent-card");
const consentBody = byId<HTMLElement>("consent-body");
const consentConfirmBtn = byId<HTMLButtonElement>("consent-confirm-btn");
const consentCancelBtn = byId<HTMLButtonElement>("consent-cancel-btn");
const packListEl = byId<HTMLElement>("pack-list");

let pendingConsent: PendingConsent | null = null;
let busy = false;

function setStatus(kind: "info" | "ok" | "error", text: string): void {
  statusBanner.hidden = false;
  statusBanner.className = `banner banner-${kind}`;
  statusBanner.textContent = text;
}

function clearStatus(): void {
  statusBanner.hidden = true;
  statusBanner.textContent = "";
}

function setBusy(next: boolean): void {
  busy = next;
  inspectUrlBtn.disabled = next;
  folderInput.disabled = next;
  consentConfirmBtn.disabled = next;
  consentCancelBtn.disabled = next;
}

function hideConsent(): void {
  pendingConsent = null;
  consentCard.hidden = true;
  clearEl(consentBody);
}

function showConsent(pending: PendingConsent): void {
  pendingConsent = pending;
  clearEl(consentBody);

  const s = pending.summary;
  const heading = makeEl("h3", {
    className: "consent-title",
    text: pending.isUpdate ? `Approve Pack Update: ${s.displayName}` : `Install Pack: ${s.displayName}`,
  });
  consentBody.appendChild(heading);

  const metaList = makeEl("dl", { className: "meta-grid" });
  const addRow = (label: string, value: string): void => {
    metaList.appendChild(makeEl("dt", { text: label }));
    metaList.appendChild(makeEl("dd", { text: value }));
  };
  addRow("Pack ID", s.packId);
  addRow("Version", s.version);
  addRow("Source", s.source === "local" ? "Local folder (offline)" : s.canonicalUrl ?? "Remote HTTPS");
  addRow("Storage Key", s.packKey);
  addRow("Card Count", s.cardCount !== null ? String(s.cardCount) : "Verified on load");
  addRow("Declared Size", `${formatBytes(s.declaredTotalBytes)}${s.hasSpatial ? " (includes spatial index)" : ""}`);
  addRow("License", s.license);
  addRow(
    "Card Art Host",
    s.artMode === "template" && s.artOrigin
      ? `${s.artOrigin}${s.artAttribution ? ` (${s.artAttribution})` : ""}`
      : "None (names only)",
  );
  addRow("Pack Download Origins", formatConsentOrigins(s.origins));
  addRow(
    "Twitch Matchers",
    s.twitchCategories.length > 0 ? s.twitchCategories.join(", ") : "None (manual activation only)",
  );
  addRow("YouTube Activation", "Manual per-tab / per-channel picker only (never auto-activates from titles)");
  consentBody.appendChild(metaList);

  if (s.artMode === "template" && s.artOrigin) {
    const label = makeEl("label", { className: "consent-art-optin" });
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.id = "consent-art-checkbox";
    checkbox.checked = pending.initialArtEnabled;
    label.appendChild(checkbox);
    const textSpan = makeEl("span", {
      text: `Show card artwork from ${s.artOrigin} when hovering cards (your browser fetches hovered card images directly with no referrer or video URL sent; uncheck for names only).`,
    });
    label.appendChild(textSpan);
    consentBody.appendChild(label);
  }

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
  consentCard.hidden = false;
  consentCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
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

async function startRemoteInspect(rawUrl: string, existingForUpdate?: InstalledPackRecord): Promise<void> {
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
      assets: { catalogBytes: Uint8Array; bankBytes: Uint8Array; spatialBytes: Uint8Array | null },
    ): Promise<void> => {
      setBusy(true);
      try {
        setStatus("info", "Validating binary bank & spatial headers in isolated worker...");
        const parsed = await parsePackInIsolatedWorker({
          expectedMode: "remote",
          manifestBytes: pre.manifestBytes,
          catalogBytes: assets.catalogBytes,
          bankBytes: assets.bankBytes,
          spatialBytes: assets.spatialBytes,
        });
        if (!parsed.ok) {
          setStatus("error", `Pack failed isolated validation (existing pack unchanged): ${formatIssues(parsed.issues)}`);
          return;
        }

        const parsedArtOrigin = packArtOrigin(parsed.manifest);
        const allowArt = artEnabled && parsedArtOrigin !== null;
        const dbCommit = await openPackDb();
        try {
          const rec = await stageAndCommitValidatedPack(dbCommit, {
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
          hideConsent();
          setStatus("ok", `${existing ? "Updated" : "Installed"} "${rec.displayName}" (${rec.cardCount} cards, ${formatBytes(rec.totalBytes)}).`);
        } finally {
          dbCommit.close();
        }
        await renderAll();
      } catch (err) {
        setStatus("error", `Install failed (existing pack unchanged): ${String(err)}`);
      } finally {
        setBusy(false);
      }
    };

    const executeRemoteInstall = async (approvedOrigins: readonly string[], artEnabled: boolean): Promise<void> => {
      setBusy(true);
      setStatus("info", "Downloading & SHA-256 verifying pack assets...");
      try {
        const dl = await downloadRemotePackAssets(pre.manifest, pre.bank, {
          onProgress: (stage) => setStatus("info", stage),
        });
        if (!dl.ok) {
          setStatus("error", `Download failed (existing pack unchanged): ${formatIssues(dl.issues)}`);
          return;
        }

        // Disclosed Hugging Face *.hf.co file CDN redirects from huggingface.co assets proceed
        // seamlessly once huggingface.co is approved; redirects from other assets or to unrelated
        // origins pause for explicit Consent Card approval.
        const redirectCheck = evaluateRemoteRedirectConsent(approvedOrigins, dl.assets.assetRedirects);
        if (redirectCheck.needsReconsent) {
          const updatedSummary: ConsentSummary = { ...pre.consent, origins: redirectCheck.mergedOrigins };
          setStatus("info", "Redirect resolved to an additional HTTPS origin. Approve below before saving.");
          showConsent({
            summary: updatedSummary,
            diff: redirectCheck.diff,
            isUpdate: existing !== null,
            initialArtEnabled: artEnabled,
            onConfirm: async (confirmedArtEnabled) => {
              await finalizeRemoteAssets(redirectCheck.mergedOrigins, confirmedArtEnabled, dl.assets);
            },
          });
          return;
        }

        await finalizeRemoteAssets(redirectCheck.mergedOrigins, artEnabled, dl.assets);
      } catch (err) {
        setStatus("error", `Download failed (existing pack unchanged): ${String(err)}`);
      } finally {
        setBusy(false);
      }
    };

    // On an existing remote pack update with zero origin/matcher/art-host changes, preserve valid
    // previously consented companion CDN origins and verified card-art preference without a redundant prompt.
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
      await executeRemoteInstall(carriedOrigins, carriedArtEnabled);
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
    showConsent({
      summary: pre.consent,
      diff,
      isUpdate: existing !== null,
      initialArtEnabled,
      onConfirm: async (confirmedArtEnabled) => {
        await executeRemoteInstall(approvedOrigins, confirmedArtEnabled);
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
    showConsent({
      summary,
      diff: null,
      isUpdate: false,
      initialArtEnabled: summary.artMode === "template" && summary.artOrigin !== null,
      onConfirm: async (confirmedArtEnabled) => {
        setBusy(true);
        try {
          const parsedArtOrigin = packArtOrigin(parsed.manifest);
          const allowArt = confirmedArtEnabled && parsedArtOrigin !== null;
          const db = await openPackDb();
          try {
            const rec = await stageAndCommitValidatedPack(db, {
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
            hideConsent();
            setStatus("ok", `Installed local pack "${rec.displayName}" (${rec.cardCount} cards, ${formatBytes(rec.totalBytes)}).`);
          } finally {
            db.close();
          }
          await renderAll();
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

function renderPackCard(pack: InstalledPackRecord): HTMLElement {
  const card = makeEl("article", { className: "pack-card" });

  const top = makeEl("div", { className: "pack-card-top" });
  const titleWrap = makeEl("div");
  titleWrap.appendChild(makeEl("h3", { className: "pack-name", text: pack.displayName }));
  titleWrap.appendChild(
    makeEl("p", {
      className: "pack-sub",
      text: `${pack.packId} · v${pack.version} · ${pack.cardCount} cards · ${formatBytes(pack.totalBytes)} · ${pack.source === "local" ? "Local folder" : "HTTPS"}`,
    }),
  );
  top.appendChild(titleWrap);

  const badge = makeEl("span", {
    className: pack.enabled ? "pill pill-on" : "pill pill-off",
    text: pack.enabled ? "Enabled" : "Disabled",
  });
  top.appendChild(badge);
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
  if (pack.consentedOrigins.length > 0) {
    details.appendChild(makeEl("p", { text: `Origins: ${pack.consentedOrigins.join(", ")}` }));
  }
  details.appendChild(
    makeEl("p", {
      text:
        pack.twitchCategories.length > 0
          ? `Twitch matchers: ${pack.twitchCategories.join(", ")}`
          : "Twitch matchers: none (manual pick only)",
    }),
  );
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

  const toggleBtn = makeEl("button", {
    className: "btn btn-secondary",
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
      await notifyPacksChanged();
      await renderAll();
    })();
  });
  actions.appendChild(toggleBtn);

  if (declaredArtOrigin) {
    const artOn = pack.artEnabled === true && pack.approvedArtOrigin === declaredArtOrigin;
    const artBtn = makeEl("button", {
      className: "btn btn-secondary",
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

  if (pack.source === "remote" && pack.canonicalUrl) {
    const updateBtn = makeEl("button", { className: "btn btn-secondary", text: "Check Update" });
    updateBtn.type = "button";
    updateBtn.addEventListener("click", () => {
      void startRemoteInspect(pack.canonicalUrl!, pack);
    });
    actions.appendChild(updateBtn);
  }

  const removeBtn = makeEl("button", { className: "btn btn-danger", text: "Remove" });
  removeBtn.type = "button";
  removeBtn.addEventListener("click", () => {
    void (async () => {
      const db = await openPackDb();
      try {
        await db.removePack(pack.packKey);
      } finally {
        db.close();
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
  const db = await openPackDb();
  let packs: InstalledPackRecord[] = [];
  let usage: { packCount: number; totalPackBytes: number; quotaBytes: number | null; browserUsageBytes: number | null };
  try {
    packs = await db.listPacks();
    usage = await db.getStorageUsage();
  } finally {
    db.close();
  }

  const quotaText = usage.quotaBytes !== null ? ` / ${formatBytes(usage.quotaBytes)} browser quota` : "";
  storageSummaryEl.textContent = `${usage.packCount} user pack(s) · ${formatBytes(usage.totalPackBytes)} stored in IndexedDB${quotaText}`;

  clearEl(packListEl);

  const toyCard = makeEl("article", { className: "pack-card pack-card-builtin" });
  const toyTop = makeEl("div", { className: "pack-card-top" });
  const toyTitleWrap = makeEl("div");
  toyTitleWrap.appendChild(makeEl("h3", { className: "pack-name", text: "Toy Card Game (Built-in Demo)" }));
  toyTitleWrap.appendChild(makeEl("p", { className: "pack-sub", text: "builtin:toy-game · 20 synthetic cards · Apache-2.0 · 100% offline" }));
  toyTop.appendChild(toyTitleWrap);
  toyTop.appendChild(makeEl("span", { className: "pill pill-builtin", text: "Built-in" }));
  toyCard.appendChild(toyTop);
  const toyActions = makeEl("div", { className: "pack-actions" });
  const openToy = makeEl("button", { className: "btn btn-secondary", text: "Test on Toy Table" });
  openToy.type = "button";
  openToy.addEventListener("click", () => {
    void chrome.runtime.sendMessage({ type: "open-toy-table" });
  });
  toyActions.appendChild(openToy);
  toyCard.appendChild(toyActions);
  packListEl.appendChild(toyCard);

  if (packs.length === 0) {
    packListEl.appendChild(
      makeEl("p", {
        className: "empty-note",
        text: "No external packs installed yet. Browse community packs above, build one in the browser, or load a local folder.",
      }),
    );
    return;
  }

  for (const pack of packs) {
    packListEl.appendChild(renderPackCard(pack));
  }
}

inspectUrlBtn.addEventListener("click", () => {
  void startRemoteInspect(urlInput.value);
});

urlInput.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter") {
    ev.preventDefault();
    void startRemoteInspect(urlInput.value);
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
  void current.onConfirm(artEnabled);
});

consentCancelBtn.addEventListener("click", () => {
  if (busy) return;
  hideConsent();
  setStatus("info", "Installation cancelled.");
});

// Boot: sweep any interrupted staging blobs, render list, and inspect ?install= handoff if present.
void (async () => {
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
    await startRemoteInspect(installParam);
  }
})();
