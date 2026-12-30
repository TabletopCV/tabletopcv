// SPDX-License-Identifier: Apache-2.0
// Thin Mode A pack verification & remote fetch adapter over `@tabletopcv/core`'s Pack v1
// primitives. Supports namesOnly and opt-in `art.mode: "template"` manifests with explicit
// Consent Card art-origin disclosure, universal-v0.24 profile, canonical-URL pack keys,
// HTTPS-only redirects with CORS `*`, and Consent Card origin/matcher diffs.

import {
  fetchVerifiedPackBytes,
  PACK_LIMITS,
  packArtOrigin,
  type PackBankEntry,
  type PackIssue,
  type PackManifestV1,
  selectPackBank,
  validatePackHttpsUrl,
  validatePackLocalPath,
  validatePackManifest,
} from "@tabletopcv/pack";

import { SUPPORTED_MODEL_PROFILE } from "./constants.js";

export interface ConsentSummary {
  readonly packKey: string;
  readonly source: "remote" | "local";
  readonly canonicalUrl: string | null;
  readonly displayName: string;
  readonly shortName: string;
  readonly packId: string;
  readonly version: string;
  readonly homepage: string | null;
  readonly license: string;
  readonly origins: readonly string[];
  readonly twitchCategories: readonly string[];
  readonly declaredTotalBytes: number;
  readonly cardCount: number | null;
  readonly hasSpatial: boolean;
  readonly artMode: "namesOnly" | "template";
  readonly artOrigin: string | null;
  readonly artAttribution: string | null;
}

export interface ConsentDiff {
  readonly changed: boolean;
  readonly addedOrigins: readonly string[];
  readonly removedOrigins: readonly string[];
  readonly addedMatchers: readonly string[];
  readonly removedMatchers: readonly string[];
  readonly artOriginChanged: { readonly prev: string | null; readonly next: string | null } | null;
}

export async function sha256Hex(bytes: ArrayBuffer | Uint8Array): Promise<string> {
  let buf: ArrayBuffer;
  if (bytes instanceof Uint8Array) {
    if (bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength && bytes.buffer instanceof ArrayBuffer) {
      buf = bytes.buffer;
    } else {
      const copy = new Uint8Array(bytes.byteLength);
      copy.set(bytes);
      buf = copy.buffer;
    }
  } else {
    buf = bytes;
  }
  const digest = await crypto.subtle.digest("SHA-256", buf);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

/** Validate and canonicalize a remote pack manifest URL (HTTPS public host, fragment dropped). */
export function canonicalizePackUrl(rawUrl: string): { ok: true; url: string; origin: string } | { ok: false; issue: PackIssue } {
  const trimmed = rawUrl.trim();
  const err = validatePackHttpsUrl(trimmed, "packUrl", { forbidOnnx: true });
  if (err) return { ok: false, issue: err };
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return { ok: false, issue: { code: "UNSAFE_URL", path: "packUrl", message: "malformed URL" } };
  }
  parsed.hash = "";
  return { ok: true, url: parsed.href, origin: parsed.origin.toLowerCase() };
}

/** Storage key for a remote pack: `url:<sha256(canonicalPackUrl)>` — NEVER raw `packId`. */
export async function remotePackKey(canonicalUrl: string): Promise<string> {
  const bytes = new TextEncoder().encode(canonicalUrl);
  return `url:${await sha256Hex(bytes)}`;
}

/** Strict `https:` homepage check before rendering a clickable link in `manager.html`. */
export function safeHomepageHref(homepage: string | null | undefined): string | null {
  if (!homepage) return null;
  const err = validatePackHttpsUrl(homepage, "homepage", { forbidOnnx: false });
  if (err) return null;
  try {
    const parsed = new URL(homepage);
    return parsed.protocol === "https:" ? parsed.href : null;
  } catch {
    return null;
  }
}

/** All distinct HTTPS origins Mode A fetches for pack files (manifest, catalog, selected bank/spatial, redirects).
 *  Card art hosts (`art.urlTemplate`) are disclosed and consented separately on the Consent Card so
 *  downloading pack binaries never contacts the art host and users can toggle card art per pack. */
export function collectConsentOrigins(
  manifest: PackManifestV1,
  manifestUrl: string | null,
  extraUrls: readonly string[] = [],
  selectedBank?: PackBankEntry,
): string[] {
  const set = new Set<string>();
  const add = (url: string | null | undefined): void => {
    if (!url) return;
    try {
      const parsed = new URL(url);
      if (parsed.protocol === "https:") set.add(parsed.origin.toLowerCase());
    } catch {
      // ignore
    }
  };
  add(manifestUrl);
  add(manifest.catalog.url);
  const banks = selectedBank ? [selectedBank] : manifest.banks;
  for (const bank of banks) {
    add(bank.url);
    add(bank.spatialUrl);
  }
  for (const u of extraUrls) add(u);
  return [...set].sort();
}

export function normalizeTwitchMatchers(raw: readonly string[]): string[] {
  const set = new Set<string>();
  for (const item of raw) {
    const norm = item.normalize("NFKC").trim();
    if (norm.length > 0) set.add(norm);
  }
  return [...set].sort((a, b) => a.localeCompare(b));
}

export function buildConsentSummary(
  manifest: PackManifestV1,
  bank: PackBankEntry,
  opts: { packKey: string; source: "remote" | "local"; canonicalUrl: string | null; extraUrls?: readonly string[] },
): ConsentSummary {
  const origins = opts.source === "remote" ? collectConsentOrigins(manifest, opts.canonicalUrl, opts.extraUrls, bank) : [];
  const twitchCategories = normalizeTwitchMatchers(manifest.streamMatchers.twitchCategories);
  const declaredTotalBytes = manifest.catalog.bytes + bank.bytes + (bank.spatialBytes ?? 0);
  return {
    packKey: opts.packKey,
    source: opts.source,
    canonicalUrl: opts.canonicalUrl,
    displayName: manifest.displayName,
    shortName: manifest.shortName,
    packId: manifest.packId,
    version: manifest.version,
    homepage: safeHomepageHref(manifest.homepage),
    license: manifest.license,
    origins,
    twitchCategories,
    declaredTotalBytes,
    cardCount: manifest.catalog.cardCount ?? null,
    hasSpatial: Boolean(bank.spatialUrl || bank.spatialPath),
    artMode: manifest.art.mode === "template" ? "template" : "namesOnly",
    artOrigin: packArtOrigin(manifest),
    artAttribution: manifest.art.mode === "template" ? manifest.art.attribution : null,
  };
}

/**
 * Companion HTTPS file-CDN redirect rule: when the user explicitly approves `https://huggingface.co`,
 * Hugging Face LFS/Xet `resolve/` URLs 302-redirect binary files (`bank.bin`, `spatial.bin`) to
 * `https://*.hf.co` (e.g. `https://us.aws.cdn.hf.co`, `https://cdn-lfs.hf.co`).
 * All redirected URLs still pass HTTPS/non-IP validation, CORS enforcement, byte caps, and SHA-256.
 */
const HUGGING_FACE_ORIGIN = "https://huggingface.co";
const DNS_LABEL_RE = /^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$/;

export interface AssetRedirectRecord {
  readonly sourceOrigin: string;
  readonly finalOrigin: string;
}

export function isHuggingFaceCdnOrigin(origin: string): boolean {
  try {
    const parsed = new URL(origin);
    if (parsed.protocol !== "https:" || parsed.port !== "") return false;
    const host = parsed.hostname.toLowerCase();
    if (!host.endsWith(".hf.co") || host.length <= ".hf.co".length) return false;
    const prefix = host.slice(0, -".hf.co".length);
    const labels = prefix.split(".");
    return labels.length > 0 && labels.every((label) => DNS_LABEL_RE.test(label));
  } catch {
    return false;
  }
}

/** True if `finalOrigin` is directly approved, or is a disclosed companion CDN redirect from `sourceOrigin`. */
export function isCoveredRedirectOrigin(
  finalOrigin: string,
  approvedOrigins: readonly string[],
  sourceOrigin?: string,
): boolean {
  const normFinal = finalOrigin.toLowerCase();
  const approved = new Set(approvedOrigins.map((o) => o.toLowerCase()));
  if (approved.has(normFinal)) return true;
  if (
    approved.has(HUGGING_FACE_ORIGIN) &&
    (sourceOrigin === undefined || sourceOrigin.toLowerCase() === HUGGING_FACE_ORIGIN) &&
    isHuggingFaceCdnOrigin(normFinal)
  ) {
    return true;
  }
  return false;
}

/** Format origins for the Consent Card, always disclosing companion `*.hf.co` CDN redirects when huggingface.co is present. */
export function formatConsentOrigins(origins: readonly string[]): string {
  if (origins.length === 0) return "None (local folder, zero network requests)";
  const hasHfCdn = origins.some((o) => isHuggingFaceCdnOrigin(o));
  const formatted = origins.map((o) => {
    if (o.toLowerCase() !== HUGGING_FACE_ORIGIN) return o;
    return hasHfCdn ? `${o} (and other *.hf.co file CDN redirects)` : `${o} (and *.hf.co file CDN redirects)`;
  });
  return formatted.join(", ");
}

/**
 * Evaluate whether final redirect origins seen while downloading assets require a second Consent
 * Card prompt. Per-asset redirects from `https://huggingface.co` to `https://*.hf.co` are covered
 * when `https://huggingface.co` was approved (and recorded in `mergedOrigins`); redirects from any
 * non-HF asset or to any unrelated third-party origin still force explicit re-consent before saving.
 */
export function evaluateRemoteRedirectConsent(
  approvedOrigins: readonly string[],
  assetRedirects: readonly AssetRedirectRecord[],
): { readonly needsReconsent: boolean; readonly mergedOrigins: readonly string[]; readonly diff: ConsentDiff } {
  const normApproved = approvedOrigins.map((o) => o.toLowerCase());
  const mergedSet = new Set<string>(normApproved);
  const uncoveredSet = new Set<string>();
  for (const { sourceOrigin, finalOrigin } of assetRedirects) {
    const normFinal = finalOrigin.toLowerCase();
    mergedSet.add(normFinal);
    if (!isCoveredRedirectOrigin(normFinal, normApproved, sourceOrigin)) {
      uncoveredSet.add(normFinal);
    }
  }
  const mergedOrigins = [...mergedSet].sort();
  const uncovered = [...uncoveredSet].sort();
  const diff: ConsentDiff = {
    changed: uncovered.length > 0,
    addedOrigins: uncovered,
    removedOrigins: [],
    addedMatchers: [],
    removedMatchers: [],
    artOriginChanged: null,
  };
  return { needsReconsent: uncovered.length > 0, mergedOrigins, diff };
}

/**
 * Preflight consent diff for checking updates on an already-installed remote pack: ignores
 * previously recorded `*.hf.co` download redirect origins while `https://huggingface.co` remains
 * in the manifest, preventing spurious "Removed origins" warnings before assets are fetched.
 */
export function diffPreflightConsent(
  prev: { origins: readonly string[]; twitchCategories: readonly string[]; artOrigin?: string | null },
  next: { origins: readonly string[]; twitchCategories: readonly string[]; artOrigin?: string | null },
): ConsentDiff {
  const nextHasHf = next.origins.some((o) => o.toLowerCase() === HUGGING_FACE_ORIGIN);
  const prevComparableOrigins = nextHasHf
    ? prev.origins.filter((o) => !isHuggingFaceCdnOrigin(o))
    : prev.origins;
  return diffConsent(
    {
      origins: prevComparableOrigins,
      twitchCategories: prev.twitchCategories,
      ...(prev.artOrigin !== undefined ? { artOrigin: prev.artOrigin } : {}),
    },
    next,
  );
}

/**
 * Resolve the origin set approved for a remote pack install or update.
 * When `bypassConsent` is true (direct "Check Update" with zero preflight changes), previously
 * approved companion CDN origins still valid for `preflightOrigins` may be carried forward; when
 * `bypassConsent` is false (user confirmed the Consent Card), only `preflightOrigins` are approved
 * so removed origins are never silently retained.
 */
export function resolveInstallApprovedOrigins(opts: {
  readonly existingOrigins: readonly string[] | null;
  readonly preflightOrigins: readonly string[];
  readonly bypassConsent: boolean;
}): readonly string[] {
  const normPreflight = [...new Set(opts.preflightOrigins.map((o) => o.toLowerCase()))].sort();
  if (!opts.bypassConsent || !opts.existingOrigins) {
    return normPreflight;
  }
  const carried = opts.existingOrigins
    .map((o) => o.toLowerCase())
    .filter((o) => isCoveredRedirectOrigin(o, normPreflight));
  return [...new Set([...normPreflight, ...carried])].sort();
}

/**
 * Return true only when an update can skip re-showing the Consent Card:
 * - No origin, Twitch matcher, or declared card-art host diff (`diffChanged === false`), AND
 * - Either the updated pack declares no card art host (`nextArtOrigin === null`), OR the user
 *   already approved card art for that exact host (`existingArtEnabled === true` and matching
 *   `existingApprovedArtOrigin`). This ensures upgrades from an older opted-out state re-show the
 *   Consent Card disclosure once before fetching images from the pack's art host.
 */
export function canBypassUpdateConsent(opts: {
  readonly diffChanged: boolean;
  readonly nextArtOrigin: string | null;
  readonly existingArtEnabled?: boolean;
  readonly existingApprovedArtOrigin?: string | null;
}): boolean {
  if (opts.diffChanged) return false;
  if (opts.nextArtOrigin === null) return true;
  const normNext = opts.nextArtOrigin.toLowerCase();
  const normApproved = opts.existingApprovedArtOrigin ? opts.existingApprovedArtOrigin.toLowerCase() : null;
  return opts.existingArtEnabled === true && normApproved === normNext;
}

/** Detect whether an update adds/removes any origin, Twitch matcher, or declared card art host (triggers Consent Card re-prompt). */
export function diffConsent(
  prev: { origins: readonly string[]; twitchCategories: readonly string[]; artOrigin?: string | null },
  next: { origins: readonly string[]; twitchCategories: readonly string[]; artOrigin?: string | null },
): ConsentDiff {
  const prevO = new Set(prev.origins.map((s) => s.toLowerCase()));
  const nextO = new Set(next.origins.map((s) => s.toLowerCase()));
  const addedOrigins = [...nextO].filter((o) => !prevO.has(o)).sort();
  const removedOrigins = [...prevO].filter((o) => !nextO.has(o)).sort();

  const prevM = new Set(prev.twitchCategories.map((s) => s.normalize("NFKC").trim().toLowerCase()));
  const nextM = new Set(next.twitchCategories.map((s) => s.normalize("NFKC").trim().toLowerCase()));
  const addedMatchers = next.twitchCategories.filter((m) => !prevM.has(m.normalize("NFKC").trim().toLowerCase())).sort();
  const removedMatchers = prev.twitchCategories.filter((m) => !nextM.has(m.normalize("NFKC").trim().toLowerCase())).sort();

  const normPrevArt = prev.artOrigin ? prev.artOrigin.toLowerCase() : null;
  const normNextArt = next.artOrigin ? next.artOrigin.toLowerCase() : null;
  const artOriginChanged = normPrevArt !== normNextArt ? { prev: normPrevArt, next: normNextArt } : null;

  return {
    changed:
      addedOrigins.length > 0 ||
      removedOrigins.length > 0 ||
      addedMatchers.length > 0 ||
      removedMatchers.length > 0 ||
      artOriginChanged !== null,
    addedOrigins,
    removedOrigins,
    addedMatchers,
    removedMatchers,
    artOriginChanged,
  };
}

export interface PreflightResult {
  readonly ok: true;
  readonly manifest: PackManifestV1;
  readonly bank: PackBankEntry;
  readonly manifestBytes: Uint8Array;
  readonly canonicalUrl: string;
  readonly finalManifestUrl: string;
  readonly packKey: string;
  readonly consent: ConsentSummary;
}

/**
 * Step 1 of remote pack install: fetch ONLY `tabletopcv-pack.json` (<= 256 KiB, CORS `*`,
 * HTTPS-only redirects), validate for Mode A v0.1 (`namesOnly` or `template` manifest, `universal-v0.24`),
 * and build the Consent Card summary before downloading any heavy binary assets.
 */
export async function preflightRemotePack(
  rawUrl: string,
  opts: { fetchFn?: typeof fetch; signal?: AbortSignal; idleTimeoutMs?: number } = {},
): Promise<PreflightResult | { readonly ok: false; readonly issues: readonly PackIssue[] }> {
  const canon = canonicalizePackUrl(rawUrl);
  if (!canon.ok) return { ok: false, issues: [canon.issue] };

  const fetched = await fetchVerifiedPackBytes(canon.url, "manifest", {
    maxBytes: PACK_LIMITS.manifestBytes,
    requireCorsWildcard: true,
    forbidOnnx: true,
    ...(opts.fetchFn ? { fetchFn: opts.fetchFn } : {}),
    ...(opts.signal ? { signal: opts.signal } : {}),
    ...(opts.idleTimeoutMs !== undefined ? { idleTimeoutMs: opts.idleTimeoutMs } : {}),
  });
  if (!fetched.ok) return { ok: false, issues: [fetched.issue] };

  let rawDoc: unknown;
  try {
    rawDoc = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(fetched.bytes));
  } catch (err) {
    return { ok: false, issues: [{ code: "INVALID_SCHEMA", path: "manifest", message: `manifest is not valid UTF-8 JSON: ${String(err)}` }] };
  }

  const validated = validatePackManifest(rawDoc, {
    expectedMode: "remote",
    modelProfile: SUPPORTED_MODEL_PROFILE,
    allowOptInArt: false,
  });
  if (!validated.ok || !validated.manifest) {
    return { ok: false, issues: validated.issues };
  }

  const bankRes = selectPackBank(validated.manifest, SUPPORTED_MODEL_PROFILE);
  if (!bankRes.ok) return { ok: false, issues: [bankRes.issue] };

  const packKey = await remotePackKey(canon.url);
  const consent = buildConsentSummary(validated.manifest, bankRes.bank, {
    packKey,
    source: "remote",
    canonicalUrl: canon.url,
    extraUrls: [fetched.finalUrl],
  });

  return {
    ok: true,
    manifest: validated.manifest,
    bank: bankRes.bank,
    manifestBytes: fetched.bytes,
    canonicalUrl: canon.url,
    finalManifestUrl: fetched.finalUrl,
    packKey,
    consent,
  };
}

export interface DownloadedRemoteAssets {
  readonly catalogBytes: Uint8Array;
  readonly bankBytes: Uint8Array;
  readonly spatialBytes: Uint8Array | null;
  readonly finalOrigins: readonly string[];
  readonly assetRedirects: readonly AssetRedirectRecord[];
}

function originOf(url: string): string {
  return new URL(url).origin.toLowerCase();
}

/**
 * Step 2 of remote pack install (ONLY after user approves Consent Card): stream-download catalog,
 * bank, and optional spatial index with strict decoded byte caps, HTTPS-only redirects, CORS `*`,
 * and SHA-256 verification. Returns per-asset redirect origin pairs and final origins so callers
 * can re-check consent accurately.
 */
export async function downloadRemotePackAssets(
  manifest: PackManifestV1,
  bank: PackBankEntry,
  opts: {
    fetchFn?: typeof fetch;
    onProgress?: (stage: string) => void;
    signal?: AbortSignal;
    idleTimeoutMs?: number;
  } = {},
): Promise<{ readonly ok: true; readonly assets: DownloadedRemoteAssets } | { readonly ok: false; readonly issues: readonly PackIssue[] }> {
  const fetchOpts = {
    ...(opts.fetchFn ? { fetchFn: opts.fetchFn } : {}),
    ...(opts.signal ? { signal: opts.signal } : {}),
    ...(opts.idleTimeoutMs !== undefined ? { idleTimeoutMs: opts.idleTimeoutMs } : {}),
  };
  if (!manifest.catalog.url || !bank.url) {
    return { ok: false, issues: [{ code: "MIXED_URL_PATH", path: "manifest", message: "remote pack is missing asset URLs" }] };
  }

  opts.onProgress?.("Downloading catalog...");
  const catRes = await fetchVerifiedPackBytes(manifest.catalog.url, "catalog", {
    maxBytes: PACK_LIMITS.catalogBytes,
    expectedBytes: manifest.catalog.bytes,
    expectedSha256: manifest.catalog.sha256,
    requireCorsWildcard: true,
    forbidOnnx: true,
    ...fetchOpts,
  });
  if (!catRes.ok) return { ok: false, issues: [catRes.issue] };

  opts.onProgress?.("Downloading embedding bank...");
  const bankRes = await fetchVerifiedPackBytes(bank.url, "bank", {
    maxBytes: PACK_LIMITS.bankBytes,
    expectedBytes: bank.bytes,
    expectedSha256: bank.sha256,
    requireCorsWildcard: true,
    forbidOnnx: true,
    ...fetchOpts,
  });
  if (!bankRes.ok) return { ok: false, issues: [bankRes.issue] };

  const finalUrls = [catRes.finalUrl, bankRes.finalUrl];
  const assetRedirects: AssetRedirectRecord[] = [
    { sourceOrigin: originOf(manifest.catalog.url), finalOrigin: originOf(catRes.finalUrl) },
    { sourceOrigin: originOf(bank.url), finalOrigin: originOf(bankRes.finalUrl) },
  ];
  let spatialBytes: Uint8Array | null = null;
  if (bank.spatialUrl && bank.spatialBytes !== undefined && bank.spatialSha256 !== undefined) {
    opts.onProgress?.("Downloading spatial index...");
    const spRes = await fetchVerifiedPackBytes(bank.spatialUrl, "spatial", {
      maxBytes: PACK_LIMITS.spatialBytes,
      expectedBytes: bank.spatialBytes,
      expectedSha256: bank.spatialSha256,
      requireCorsWildcard: true,
      forbidOnnx: true,
      ...fetchOpts,
    });
    if (!spRes.ok) return { ok: false, issues: [spRes.issue] };
    spatialBytes = spRes.bytes;
    finalUrls.push(spRes.finalUrl);
    assetRedirects.push({ sourceOrigin: originOf(bank.spatialUrl), finalOrigin: originOf(spRes.finalUrl) });
  }

  const finalOrigins = collectConsentOrigins(manifest, null, finalUrls, bank);
  return {
    ok: true,
    assets: {
      catalogBytes: catRes.bytes,
      bankBytes: bankRes.bytes,
      spatialBytes,
      finalOrigins,
      assetRedirects,
    },
  };
}

/** Validate local folder filenames safely before reading into memory. */
export function resolveLocalPackFiles(
  fileMap: ReadonlyMap<string, Blob>,
): { ok: true; manifestBlob: Blob; manifestName: string } | { ok: false; issue: PackIssue } {
  const manifestBlob = fileMap.get("tabletopcv-pack.json");
  if (!manifestBlob) {
    return {
      ok: false,
      issue: { code: "INVALID_SCHEMA", path: "manifest", message: 'folder does not contain "tabletopcv-pack.json" at its root' },
    };
  }
  if (manifestBlob.size > PACK_LIMITS.manifestBytes) {
    return {
      ok: false,
      issue: { code: "BYTE_CAP_EXCEEDED", path: "manifest", message: `manifest size ${manifestBlob.size} exceeds ${PACK_LIMITS.manifestBytes} bytes` },
    };
  }
  return { ok: true, manifestBlob, manifestName: "tabletopcv-pack.json" };
}

/** Safe single-segment path lookup inside a user-picked local pack folder. */
export function getLocalAssetBlob(
  fileMap: ReadonlyMap<string, Blob>,
  relPath: string | undefined,
  field: string,
  maxBytes: number,
): { ok: true; blob: Blob } | { ok: false; issue: PackIssue } {
  if (!relPath) {
    return { ok: false, issue: { code: "INVALID_SCHEMA", path: field, message: `missing local path for ${field}` } };
  }
  const pathErr = validatePackLocalPath(relPath, field);
  if (pathErr) return { ok: false, issue: pathErr };
  const blob = fileMap.get(relPath);
  if (!blob) {
    return { ok: false, issue: { code: "ASSET_MISMATCH", path: field, message: `local folder is missing "${relPath}"` } };
  }
  if (blob.size > maxBytes) {
    return { ok: false, issue: { code: "BYTE_CAP_EXCEEDED", path: field, message: `"${relPath}" (${blob.size} bytes) exceeds cap ${maxBytes}` } };
  }
  return { ok: true, blob };
}

/** Honor explicit user consent checkbox and never mark a disabled pack active. */
export function shouldActivateAfterInstall(opts: { readonly activateAfter: boolean; readonly enabled: boolean }): boolean {
  return opts.activateAfter === true && opts.enabled === true;
}

/** Match a Featured Reference Pack strictly by canonical HTTPS manifest URL (never self-asserted packId). */
export function matchFeaturedInstalledPack<T extends { readonly canonicalUrl: string | null }>(
  installedPacks: readonly T[],
  manifestUrl: string,
): T | null {
  return installedPacks.find((p) => p.canonicalUrl === manifestUrl) ?? null;
}
