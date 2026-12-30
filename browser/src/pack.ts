// SPDX-License-Identifier: Apache-2.0
// TabletopCV Game Pack v1 (`tabletopcv-pack.json`) validator, security rules, and streaming
// HTTPS verification helper. Mirrors `cardvision/pack/schema.py` with identical bounds and
// machine-readable error codes so Python CLI and browser/extension runtimes agree 100%.

import {
  BANK_BINARY_VERSION,
  BANK_KIND,
  binaryBankVersion,
  isBinaryBank,
  MAX_BANK_DIM,
  MAX_BANK_ENTRIES,
  MAX_BANK_HEADER_BYTES,
  parseBank,
  parseBankBinary,
} from "./bank.js";
import { parseCatalog, sha256HexWebCrypto } from "./release.js";
import { parseSpatialIndex } from "./spatial/index.js";

export const PACK_SCHEMA_VERSION = 1 as const;
export const UNIVERSAL_MODEL_PROFILE = "universal-v0.24" as const;
export const UNIVERSAL_MODEL_PROFILE_V020 = "universal-v0.20" as const;

export const PACK_LIMITS = Object.freeze({
  manifestBytes: 256 * 1024,
  catalogBytes: 15 * 1024 * 1024,
  bankBytes: 50 * 1024 * 1024,
  spatialBytes: 40 * 1024 * 1024,
});

export const PACK_ACCEPT_BOUNDS = Object.freeze({
  tauMin: 0.4,
  tauMax: 0.95,
  deltaMin: 0.01,
  deltaMax: 0.3,
});

const PACK_MAX_BANKS = 8;
const PACK_MAX_LANGUAGES = 16;
const PACK_MAX_STREAM_MATCHERS = 10;
const PACK_MIN_MATCHER_LENGTH = 4;
const PACK_MAX_MATCHER_LENGTH = 80;
const PACK_MAX_URL_LENGTH = 2048;
const PACK_MAX_HOMEPAGE_LENGTH = 512;
const PACK_MIN_ART_TEMPLATE_LENGTH = 10;
const PACK_MAX_ART_TEMPLATE_LENGTH = 512;
const PACK_MAX_ART_ATTRIBUTION_LENGTH = 80;
const PACK_MAX_ART_ATTRIBUTION_URL_LENGTH = 512;
const PACK_MAX_ART_SLICE_END = 8;

export type PackErrorCode =
  | "UNKNOWN_SCHEMA_VERSION"
  | "INVALID_SCHEMA"
  | "FORBIDDEN_FIELD"
  | "PACK_ID_SPOOF"
  | "XSS_MARKUP"
  | "UNSAFE_URL"
  | "PATH_TRAVERSAL"
  | "MIXED_URL_PATH"
  | "FORBIDDEN_ONNX_ASSET"
  | "UNSUPPORTED_ART_MODE"
  | "STREAM_MATCHER_LIMIT"
  | "ACCEPT_BOUNDS"
  | "DUPLICATE_MODEL_PROFILE"
  | "UNKNOWN_MODEL_PROFILE"
  | "BYTE_CAP_EXCEEDED"
  | "BYTE_MISMATCH"
  | "BAD_SHA256"
  | "ALLOCATION_BOMB"
  | "ASSET_MISMATCH"
  | "CORS_MISSING"
  | "FETCH_ERROR";

export interface PackIssue {
  readonly code: PackErrorCode;
  readonly path: string;
  readonly message: string;
}

export type PackCardFormat = "standard" | "japanese";
export type PackMode = "remote" | "local";

export interface PackCatalogRef {
  readonly url?: string;
  readonly path?: string;
  readonly sha256: string;
  readonly bytes: number;
  readonly cardCount?: number;
}

export interface PackBankEntry {
  readonly modelProfile: string;
  readonly recognizerId: string;
  readonly dim: number;
  readonly url?: string;
  readonly path?: string;
  readonly sha256: string;
  readonly bytes: number;
  readonly spatialUrl?: string;
  readonly spatialPath?: string;
  readonly spatialSha256?: string;
  readonly spatialBytes?: number;
  readonly acceptTau: number;
  readonly acceptDelta: number;
  readonly rotationRetry?: boolean;
}

export interface PackStreamMatchers {
  readonly twitchCategories: readonly string[];
  readonly youtubeTitlePatterns: readonly string[];
}

export interface PackArtNamesOnly {
  readonly mode: "namesOnly";
}

export interface PackArtOptIn {
  readonly mode: "optIn";
}

export interface PackArtTemplate {
  readonly mode: "template";
  readonly urlTemplate: string;
  readonly attribution: string;
  readonly attributionUrl?: string | null;
}

export type PackArt = PackArtNamesOnly | PackArtOptIn | PackArtTemplate;

export interface PackCardArtRef {
  readonly id: string;
  readonly externalIds?: Readonly<Record<string, string>>;
}

export interface PackManifestV1 {
  readonly schemaVersion: typeof PACK_SCHEMA_VERSION;
  readonly packId: string;
  readonly displayName: string;
  readonly shortName: string;
  readonly version: string;
  readonly cardFormat: PackCardFormat;
  readonly languages: readonly string[];
  readonly catalog: PackCatalogRef;
  readonly banks: readonly PackBankEntry[];
  readonly art: PackArt;
  readonly streamMatchers: PackStreamMatchers;
  readonly homepage: string | null;
  readonly license: string;
}

export interface PackValidateOptions {
  readonly expectedPackId?: string;
  readonly reservedPackIds?: Iterable<string>;
  readonly expectedMode?: PackMode;
  readonly modelProfile?: string;
  readonly allowOptInArt?: boolean;
  readonly allowArtTemplate?: boolean;
}

export interface PackValidationResult {
  readonly ok: boolean;
  readonly mode: PackMode | null;
  readonly issues: readonly PackIssue[];
  readonly manifest: PackManifestV1 | null;
}

const PACK_ID_RE = /^[a-z0-9][a-z0-9-]{0,62}[a-z0-9]$/;
const VERSION_RE = /^[A-Za-z0-9][A-Za-z0-9._+-]{0,39}$/;
const LANG_RE = /^[a-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$/;
const MODEL_PROFILE_RE = /^[a-z0-9][a-z0-9._-]{1,63}$/;
const LOCAL_BASENAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const HEX64_RE = /^[0-9a-f]{64}$/;
const SCHEME_PREFIX_RE = /^[A-Za-z][A-Za-z0-9+.-]*:/;
const DANGEROUS_SCHEME_RE = /^\s*(?:javascript|vbscript|data)\s*:/i;
const TEXT_DANGEROUS_URI_RE = /\b(?:javascript|vbscript|data)\s*:/i;
const REGEX_WRAPPER_RE = /^\/.+\/[gimsuyd]*$/;
const CONTROL_OR_BIDI_RE = /[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]/;
const HTML_ANGLE_RE = /[<>]/;
const INT_LABEL_RE = /^(?:0[xX][0-9a-fA-F]+|0[0-7]*|[0-9]+)$/;
const WHITESPACE_RE = /\s/;
const ART_RESERVED_EXT_KEYS = new Set(["__proto__", "constructor", "prototype"]);
const ART_EXT_PLAIN_RE = /^ext\.([a-zA-Z][a-zA-Z0-9_]{0,39})$/;
const ART_EXT_SLICE_RE = /^ext\.([a-zA-Z][a-zA-Z0-9_]{0,39}):(0|[1-9][0-9]*):(0|[1-9][0-9]*)$/;
const ART_SEGMENT_RE = /^[A-Za-z0-9._-]+$/;
const ART_PATH_RE = /^[A-Za-z0-9._-]+(?:\/[A-Za-z0-9._-]+){0,5}$/;

const RESERVED_PACK_IDS = new Set([
  "tabletopcv",
  "cardvision",
  "default",
  "system",
  "builtin",
  "__proto__",
  "constructor",
  "prototype",
]);

const BLOCKED_HOST_SUFFIXES = [
  ".localhost",
  ".local",
  ".localdomain",
  ".internal",
  ".home.arpa",
  ".lan",
] as const;

const TOP_KEYS = new Set([
  "schemaVersion",
  "packId",
  "displayName",
  "shortName",
  "version",
  "cardFormat",
  "languages",
  "catalog",
  "banks",
  "art",
  "streamMatchers",
  "homepage",
  "license",
]);
const CATALOG_KEYS = new Set(["url", "path", "sha256", "bytes", "cardCount"]);
const BANK_KEYS = new Set([
  "modelProfile",
  "recognizerId",
  "dim",
  "url",
  "path",
  "sha256",
  "bytes",
  "spatialUrl",
  "spatialPath",
  "spatialSha256",
  "spatialBytes",
  "acceptTau",
  "acceptDelta",
  "rotationRetry",
]);
const ART_KEYS_MINIMAL = new Set(["mode"]);
const ART_KEYS_TEMPLATE = new Set(["mode", "urlTemplate", "attribution", "attributionUrl"]);
const MATCHER_KEYS = new Set(["twitchCategories", "youtubeTitlePatterns"]);

type Obj = Record<string, unknown>;
const isObj = (v: unknown): v is Obj => typeof v === "object" && v !== null && !Array.isArray(v);
const isInt = (v: unknown): v is number => typeof v === "number" && Number.isInteger(v);
const isFiniteNum = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

/** Clamp accept thresholds to safe client bounds. */
export function clampPackAccept(tau: number, delta: number): { acceptTau: number; acceptDelta: number } {
  return {
    acceptTau: Math.min(PACK_ACCEPT_BOUNDS.tauMax, Math.max(PACK_ACCEPT_BOUNDS.tauMin, tau)),
    acceptDelta: Math.min(PACK_ACCEPT_BOUNDS.deltaMax, Math.max(PACK_ACCEPT_BOUNDS.deltaMin, delta)),
  };
}

function textXssProblem(text: string): string | null {
  if (CONTROL_OR_BIDI_RE.test(text)) return "contains control or bidi override characters";
  if (HTML_ANGLE_RE.test(text)) return "contains HTML markup characters (< or >)";
  if (TEXT_DANGEROUS_URI_RE.test(text)) return "contains a forbidden script/data URI scheme";
  return null;
}

function isNumericIpv4Host(host: string): boolean {
  const parts = host.split(".");
  if (parts.length < 1 || parts.length > 4) return false;
  return parts.every((part) => INT_LABEL_RE.test(part));
}

function rawUrlHasPathTraversal(url: string): boolean {
  const schemeEnd = url.indexOf("://");
  if (schemeEnd < 0) return false;
  const afterScheme = url.slice(schemeEnd + 3);
  const slash = afterScheme.indexOf("/");
  if (slash < 0) return false;
  let rawPath = afterScheme.slice(slash);
  for (const sep of ["?", "#"]) {
    const cut = rawPath.indexOf(sep);
    if (cut >= 0) rawPath = rawPath.slice(0, cut);
  }
  if (rawPath.includes("\\") || rawPath.toLowerCase().includes("%5c")) return true;
  for (const seg of rawPath.split("/")) {
    if (!seg) continue;
    const decodedDots = seg.replace(/%2e/gi, ".");
    if (decodedDots === "." || decodedDots === ".." || seg.toLowerCase().includes("%2f")) return true;
  }
  return false;
}

/** Validate an HTTPS URL against SSRF, raw IPs, local hosts, XSS schemes, traversal, and .onnx. */
export function validatePackHttpsUrl(
  url: unknown,
  path: string,
  opts: { maxLength?: number; forbidOnnx?: boolean } = {},
): PackIssue | null {
  const maxLength = opts.maxLength ?? PACK_MAX_URL_LENGTH;
  const forbidOnnx = opts.forbidOnnx ?? true;
  if (typeof url !== "string" || url.length === 0) {
    return { code: "INVALID_SCHEMA", path, message: "must be a non-empty string" };
  }
  if (url.length > maxLength) {
    return { code: "INVALID_SCHEMA", path, message: `URL exceeds maximum length ${maxLength}` };
  }
  if (CONTROL_OR_BIDI_RE.test(url) || HTML_ANGLE_RE.test(url)) {
    return { code: "XSS_MARKUP", path, message: "URL contains forbidden control or HTML characters" };
  }
  if (DANGEROUS_SCHEME_RE.test(url)) {
    return { code: "XSS_MARKUP", path, message: "forbidden script/data URI scheme" };
  }
  if (url !== url.trim() || url.includes("\\")) {
    return { code: "UNSAFE_URL", path, message: "URL contains leading/trailing whitespace or backslashes" };
  }

  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    return { code: "UNSAFE_URL", path, message: "malformed URL" };
  }
  if (parsed.protocol !== "https:") {
    return { code: "UNSAFE_URL", path, message: `URL must use https: (got ${parsed.protocol})` };
  }
  if (parsed.username !== "" || parsed.password !== "") {
    return { code: "UNSAFE_URL", path, message: "URL must not embed credentials" };
  }
  const schemeEnd = url.indexOf("://");
  if (schemeEnd >= 0) {
    const afterScheme = url.slice(schemeEnd + 3);
    const rawAuthority = afterScheme.split(/[/?#]/, 1)[0] ?? "";
    if (rawAuthority.includes("@")) {
      return { code: "UNSAFE_URL", path, message: "URL must not embed credentials" };
    }
  }
  const host = parsed.hostname.toLowerCase().replace(/\.$/, "");
  if (!host) {
    return { code: "UNSAFE_URL", path, message: "URL must include a hostname" };
  }
  if (host.includes("%")) {
    return { code: "UNSAFE_URL", path, message: "percent-encoded characters are forbidden in URL hostname" };
  }
  if (host.startsWith("[") || host.includes(":")) {
    return { code: "UNSAFE_URL", path, message: "raw IPv6 hosts are forbidden" };
  }
  if (isNumericIpv4Host(host)) {
    return { code: "UNSAFE_URL", path, message: "raw IPv4 hosts are forbidden" };
  }
  if (host === "localhost" || !host.includes(".") || BLOCKED_HOST_SUFFIXES.some((s) => host.endsWith(s))) {
    return { code: "UNSAFE_URL", path, message: `local or single-label host ${JSON.stringify(host)} is forbidden` };
  }
  if (rawUrlHasPathTraversal(url)) {
    return { code: "PATH_TRAVERSAL", path, message: "URL path contains traversal segments" };
  }
  if (forbidOnnx && parsed.pathname.toLowerCase().endsWith(".onnx")) {
    return { code: "FORBIDDEN_ONNX_ASSET", path, message: "Mode A packs may not reference .onnx model URLs" };
  }
  return null;
}

/** Validate a local pack file reference: flat relative basename only, zero traversal or schemes. */
export function validatePackLocalPath(
  value: unknown,
  path: string,
  opts: { forbidOnnx?: boolean } = {},
): PackIssue | null {
  const forbidOnnx = opts.forbidOnnx ?? true;
  if (typeof value !== "string" || value.length === 0) {
    return { code: "INVALID_SCHEMA", path, message: "must be a non-empty relative filename" };
  }
  if (CONTROL_OR_BIDI_RE.test(value) || HTML_ANGLE_RE.test(value)) {
    return { code: "XSS_MARKUP", path, message: "path contains forbidden control or HTML characters" };
  }
  if (value !== value.trim()) {
    return { code: "PATH_TRAVERSAL", path, message: "path must not have leading or trailing whitespace" };
  }
  if (SCHEME_PREFIX_RE.test(value)) {
    return { code: "PATH_TRAVERSAL", path, message: "local path must not carry a URI scheme or drive prefix" };
  }
  const lower = value.toLowerCase();
  if (
    value.includes("/") ||
    value.includes("\\") ||
    value === "." ||
    value === ".." ||
    value.startsWith(".") ||
    value.includes("..") ||
    lower.includes("%2e") ||
    lower.includes("%2f") ||
    lower.includes("%5c")
  ) {
    return {
      code: "PATH_TRAVERSAL",
      path,
      message: "local pack path must be a plain relative basename without directories or traversal",
    };
  }
  if (!LOCAL_BASENAME_RE.test(value)) {
    return { code: "PATH_TRAVERSAL", path, message: "local pack filename contains unsupported characters" };
  }
  if (forbidOnnx && lower.endsWith(".onnx")) {
    return { code: "FORBIDDEN_ONNX_ASSET", path, message: "Mode A packs may not reference .onnx model files" };
  }
  return null;
}

function normalizedHttpsOrigin(url: string): string | null {
  try {
    const parsed = new URL(url);
    if (parsed.protocol !== "https:") return null;
    const host = parsed.hostname.toLowerCase();
    if (!host || host.startsWith("[") || host.includes(":")) return null;
    return parsed.origin.toLowerCase();
  } catch {
    return null;
  }
}

type ArtTemplatePart =
  | { readonly kind: "lit"; readonly text: string }
  | { readonly kind: "cardId" }
  | { readonly kind: "ext"; readonly key: string; readonly start: number | null; readonly end: number | null };

function parseArtTemplateParts(
  urlTemplate: string,
  path: string,
): { parts: ArtTemplatePart[]; issue: null } | { parts: null; issue: PackIssue } {
  const parts: ArtTemplatePart[] = [];
  let pos = 0;
  let placeholderCount = 0;
  while (pos < urlTemplate.length) {
    const nxtOpen = urlTemplate.indexOf("{", pos);
    const nxtClose = urlTemplate.indexOf("}", pos);
    if (nxtClose >= 0 && (nxtOpen < 0 || nxtClose < nxtOpen)) {
      return { parts: null, issue: { code: "INVALID_SCHEMA", path, message: "urlTemplate contains unmatched '}'" } };
    }
    if (nxtOpen < 0) {
      parts.push({ kind: "lit", text: urlTemplate.slice(pos) });
      break;
    }
    if (nxtOpen > pos) {
      parts.push({ kind: "lit", text: urlTemplate.slice(pos, nxtOpen) });
    }
    const endBrace = urlTemplate.indexOf("}", nxtOpen + 1);
    if (endBrace < 0) {
      return { parts: null, issue: { code: "INVALID_SCHEMA", path, message: "urlTemplate contains unmatched '{'" } };
    }
    const token = urlTemplate.slice(nxtOpen + 1, endBrace);
    if (token.includes("{")) {
      return { parts: null, issue: { code: "INVALID_SCHEMA", path, message: "urlTemplate contains nested '{'" } };
    }
    if (token === "cardId") {
      parts.push({ kind: "cardId" });
      placeholderCount += 1;
    } else {
      const mPlain = ART_EXT_PLAIN_RE.exec(token);
      const mSlice = mPlain ? null : ART_EXT_SLICE_RE.exec(token);
      if (mPlain) {
        const key = mPlain[1]!;
        if (ART_RESERVED_EXT_KEYS.has(key)) {
          return {
            parts: null,
            issue: { code: "INVALID_SCHEMA", path, message: `urlTemplate placeholder key ${JSON.stringify(key)} is forbidden` },
          };
        }
        parts.push({ kind: "ext", key, start: null, end: null });
        placeholderCount += 1;
      } else if (mSlice) {
        const key = mSlice[1]!;
        if (ART_RESERVED_EXT_KEYS.has(key)) {
          return {
            parts: null,
            issue: { code: "INVALID_SCHEMA", path, message: `urlTemplate placeholder key ${JSON.stringify(key)} is forbidden` },
          };
        }
        const start = Number.parseInt(mSlice[2]!, 10);
        const end = Number.parseInt(mSlice[3]!, 10);
        if (!(start >= 0 && start < end && end <= PACK_MAX_ART_SLICE_END)) {
          return {
            parts: null,
            issue: {
              code: "INVALID_SCHEMA",
              path,
              message: `urlTemplate slice ${start}:${end} must satisfy 0 <= start < end <= ${PACK_MAX_ART_SLICE_END}`,
            },
          };
        }
        parts.push({ kind: "ext", key, start, end });
        placeholderCount += 1;
      } else {
        return {
          parts: null,
          issue: { code: "INVALID_SCHEMA", path, message: `urlTemplate contains unsupported placeholder {${token}}` },
        };
      }
    }
    pos = endBrace + 1;
  }
  if (placeholderCount === 0) {
    return { parts: null, issue: { code: "INVALID_SCHEMA", path, message: "urlTemplate must contain at least one placeholder" } };
  }
  return { parts, issue: null };
}

function validateArtTemplateWithParts(
  urlTemplate: unknown,
  path = "art.urlTemplate",
): { parts: ArtTemplatePart[]; origin: string; issue: null } | { parts: null; origin: null; issue: PackIssue } {
  if (typeof urlTemplate !== "string" || urlTemplate.length === 0) {
    return { parts: null, origin: null, issue: { code: "INVALID_SCHEMA", path, message: "must be a non-empty string" } };
  }
  if (CONTROL_OR_BIDI_RE.test(urlTemplate) || HTML_ANGLE_RE.test(urlTemplate)) {
    return {
      parts: null,
      origin: null,
      issue: { code: "XSS_MARKUP", path, message: "urlTemplate contains forbidden control or HTML characters" },
    };
  }
  if (DANGEROUS_SCHEME_RE.test(urlTemplate)) {
    return { parts: null, origin: null, issue: { code: "XSS_MARKUP", path, message: "forbidden script/data URI scheme" } };
  }
  if (urlTemplate.includes("\\") || WHITESPACE_RE.test(urlTemplate)) {
    return {
      parts: null,
      origin: null,
      issue: { code: "UNSAFE_URL", path, message: "urlTemplate contains whitespace or backslashes" },
    };
  }
  if (urlTemplate.length < PACK_MIN_ART_TEMPLATE_LENGTH || urlTemplate.length > PACK_MAX_ART_TEMPLATE_LENGTH) {
    return {
      parts: null,
      origin: null,
      issue: {
        code: "INVALID_SCHEMA",
        path,
        message: `urlTemplate length must be between ${PACK_MIN_ART_TEMPLATE_LENGTH} and ${PACK_MAX_ART_TEMPLATE_LENGTH}`,
      },
    };
  }
  if (urlTemplate.includes("?") || urlTemplate.includes("#")) {
    return {
      parts: null,
      origin: null,
      issue: { code: "UNSAFE_URL", path, message: "urlTemplate must not contain query or fragment components" },
    };
  }
  const schemeEnd = urlTemplate.indexOf("://");
  if (schemeEnd < 0) {
    return { parts: null, origin: null, issue: { code: "UNSAFE_URL", path, message: "urlTemplate must use https://" } };
  }
  const rawScheme = urlTemplate.slice(0, schemeEnd);
  if (rawScheme.includes("{") || rawScheme.includes("}")) {
    return {
      parts: null,
      origin: null,
      issue: { code: "UNSAFE_URL", path, message: "placeholders are only allowed in the URL path" },
    };
  }
  if (rawScheme.toLowerCase() !== "https") {
    return {
      parts: null,
      origin: null,
      issue: { code: "UNSAFE_URL", path, message: `urlTemplate must use https: (got ${JSON.stringify(rawScheme)})` },
    };
  }
  const afterScheme = urlTemplate.slice(schemeEnd + 3);
  const slash = afterScheme.indexOf("/");
  if (slash < 0) {
    return {
      parts: null,
      origin: null,
      issue: { code: "UNSAFE_URL", path, message: "urlTemplate must include a URL path with placeholders" },
    };
  }
  const rawAuthority = afterScheme.slice(0, slash);
  if (rawAuthority.includes("{") || rawAuthority.includes("}")) {
    return {
      parts: null,
      origin: null,
      issue: { code: "UNSAFE_URL", path, message: "placeholders are only allowed in the URL path" },
    };
  }
  const parsedParts = parseArtTemplateParts(urlTemplate, path);
  if (parsedParts.issue !== null) {
    return { parts: null, origin: null, issue: parsedParts.issue };
  }
  const substituted = parsedParts.parts.map((p) => (p.kind === "lit" ? p.text : "a")).join("");
  const urlErr = validatePackHttpsUrl(substituted, path, {
    maxLength: PACK_MAX_ART_TEMPLATE_LENGTH,
    forbidOnnx: true,
  });
  if (urlErr !== null) {
    return { parts: null, origin: null, issue: urlErr };
  }
  let parsed: URL;
  try {
    parsed = new URL(substituted);
  } catch {
    return { parts: null, origin: null, issue: { code: "UNSAFE_URL", path, message: "malformed urlTemplate" } };
  }
  if (
    parsed.search !== "" ||
    parsed.hash !== "" ||
    parsed.host.includes("{") ||
    parsed.host.includes("}") ||
    parsed.protocol.includes("{") ||
    parsed.protocol.includes("}")
  ) {
    return {
      parts: null,
      origin: null,
      issue: { code: "UNSAFE_URL", path, message: "placeholders are only allowed in the URL path" },
    };
  }
  const origin = normalizedHttpsOrigin(substituted);
  if (origin === null) {
    return { parts: null, origin: null, issue: { code: "UNSAFE_URL", path, message: "malformed urlTemplate origin" } };
  }
  return { parts: parsedParts.parts, origin, issue: null };
}

/** Validate an `art.urlTemplate` string for path-only placeholders, public HTTPS, and safety rules. */
export function validatePackArtTemplate(urlTemplate: unknown, path = "art.urlTemplate"): PackIssue | null {
  return validateArtTemplateWithParts(urlTemplate, path).issue;
}

function isSafeArtSegment(value: unknown): value is string {
  return typeof value === "string" && ART_SEGMENT_RE.test(value) && value !== "." && value !== "..";
}

function isSafeArtPath(value: unknown): value is string {
  if (typeof value !== "string" || !ART_PATH_RE.test(value)) return false;
  return value.split("/").every((seg) => seg !== "." && seg !== "..");
}

/** Resolve a card's external art HTTPS URL from `art.mode === "template"`, or return `null`. */
export function resolvePackCardArtUrl(
  art: PackArt | null | undefined,
  card: PackCardArtRef,
): string | null {
  if (!art || typeof art !== "object" || art.mode !== "template") return null;
  const parsedTemplate = validateArtTemplateWithParts(art.urlTemplate);
  if (parsedTemplate.issue !== null) return null;
  const { parts, origin: templateOrigin } = parsedTemplate;
  const ext = card.externalIds;
  const chunks: string[] = [];
  for (const part of parts) {
    if (part.kind === "lit") {
      chunks.push(part.text);
    } else if (part.kind === "cardId") {
      if (!isSafeArtSegment(card.id)) return null;
      chunks.push(card.id);
    } else {
      const { key, start, end } = part;
      if (ART_RESERVED_EXT_KEYS.has(key) || !ext || typeof ext !== "object" || !Object.hasOwn(ext, key)) {
        return null;
      }
      const rawVal = ext[key];
      if (typeof rawVal !== "string" || rawVal.length === 0) return null;
      if (start !== null && end !== null) {
        if (rawVal.length < end) return null;
        if (key.endsWith("Path")) {
          if (!isSafeArtPath(rawVal)) return null;
        } else if (!isSafeArtSegment(rawVal)) {
          return null;
        }
        const sliced = rawVal.slice(start, end);
        if (!isSafeArtSegment(sliced)) return null;
        chunks.push(sliced);
      } else if (key.endsWith("Path")) {
        if (!isSafeArtPath(rawVal)) return null;
        chunks.push(rawVal);
      } else {
        if (!isSafeArtSegment(rawVal)) return null;
        chunks.push(rawVal);
      }
    }
  }
  const resolved = chunks.join("");
  if (validatePackHttpsUrl(resolved, "art.urlTemplate", { maxLength: PACK_MAX_URL_LENGTH, forbidOnnx: true }) !== null) {
    return null;
  }
  let parsed: URL;
  try {
    parsed = new URL(resolved);
  } catch {
    return null;
  }
  if (parsed.search !== "" || parsed.hash !== "") return null;
  if (normalizedHttpsOrigin(resolved) !== templateOrigin) return null;
  if (rawUrlHasPathTraversal(resolved)) return null;
  return resolved;
}

function checkSafeText(value: unknown, path: string, minLen: number, maxLen: number): PackIssue | null {
  if (typeof value !== "string") return { code: "INVALID_SCHEMA", path, message: "must be a string" };
  const xss = textXssProblem(value);
  if (xss !== null) return { code: "XSS_MARKUP", path, message: xss };
  if (value.trim().length < minLen) {
    return { code: "INVALID_SCHEMA", path, message: `must have at least ${minLen} non-whitespace character(s)` };
  }
  if (value.length > maxLen) {
    return { code: "INVALID_SCHEMA", path, message: `must have at most ${maxLen} characters` };
  }
  return null;
}

function checkUnknownKeys(obj: Obj, allowed: ReadonlySet<string>, path: string, issues: PackIssue[]): void {
  const unknown = Object.keys(obj)
    .filter((k) => !allowed.has(k))
    .sort();
  for (const key of unknown) {
    issues.push({
      code: "FORBIDDEN_FIELD",
      path: path ? `${path}.${key}` : key,
      message: `unknown or forbidden field ${JSON.stringify(key)}`,
    });
  }
}

function validateRefPair(
  obj: Obj,
  urlKey: string,
  pathKey: string,
  prefix: string,
  issues: PackIssue[],
): PackMode | null {
  const hasUrl = Object.hasOwn(obj, urlKey);
  const hasPath = Object.hasOwn(obj, pathKey);
  if (hasUrl && hasPath) {
    issues.push({ code: "MIXED_URL_PATH", path: prefix, message: `cannot specify both ${JSON.stringify(urlKey)} and ${JSON.stringify(pathKey)}` });
    return null;
  }
  if (!hasUrl && !hasPath) {
    issues.push({ code: "INVALID_SCHEMA", path: prefix, message: `must specify either ${JSON.stringify(urlKey)} or ${JSON.stringify(pathKey)}` });
    return null;
  }
  if (hasUrl) {
    const err = validatePackHttpsUrl(obj[urlKey], `${prefix}.${urlKey}`);
    if (err) issues.push(err);
    return "remote";
  }
  const err = validatePackLocalPath(obj[pathKey], `${prefix}.${pathKey}`);
  if (err) issues.push(err);
  return "local";
}

function validateShaAndBytes(
  obj: Obj,
  shaKey: string,
  bytesKey: string,
  maxBytes: number,
  prefix: string,
  issues: PackIssue[],
): void {
  const sha = obj[shaKey];
  if (typeof sha !== "string" || !HEX64_RE.test(sha)) {
    issues.push({ code: "INVALID_SCHEMA", path: `${prefix}.${shaKey}`, message: "must be 64 lowercase hex characters" });
  }
  const size = obj[bytesKey];
  if (!isInt(size) || size <= 0) {
    issues.push({ code: "INVALID_SCHEMA", path: `${prefix}.${bytesKey}`, message: "must be a positive integer" });
  } else if (size > maxBytes) {
    issues.push({
      code: "BYTE_CAP_EXCEEDED",
      path: `${prefix}.${bytesKey}`,
      message: `declared ${size} bytes exceeds hard cap ${maxBytes}`,
    });
  }
}

/** Validate a parsed `tabletopcv-pack.json` object against Pack v1 schema and security rules. */
export function validatePackManifest(raw: unknown, opts: PackValidateOptions = {}): PackValidationResult {
  const issues: PackIssue[] = [];
  if (!isObj(raw)) {
    return {
      ok: false,
      mode: null,
      issues: [{ code: "INVALID_SCHEMA", path: "manifest", message: "manifest must be a JSON object" }],
      manifest: null,
    };
  }

  if (!Object.hasOwn(raw, "schemaVersion")) {
    issues.push({ code: "INVALID_SCHEMA", path: "schemaVersion", message: 'missing required field "schemaVersion"' });
  } else if (!isInt(raw.schemaVersion) || raw.schemaVersion !== PACK_SCHEMA_VERSION) {
    issues.push({
      code: "UNKNOWN_SCHEMA_VERSION",
      path: "schemaVersion",
      message: `unsupported schemaVersion ${String(raw.schemaVersion)} (expected ${PACK_SCHEMA_VERSION})`,
    });
  }

  checkUnknownKeys(raw, TOP_KEYS, "", issues);

  const extraReserved = opts.reservedPackIds ? new Set(opts.reservedPackIds) : new Set<string>();
  const packId = raw.packId;
  if (typeof packId !== "string") {
    issues.push({ code: "INVALID_SCHEMA", path: "packId", message: "must be a string" });
  } else if (RESERVED_PACK_IDS.has(packId) || RESERVED_PACK_IDS.has(packId.toLowerCase())) {
    issues.push({ code: "PACK_ID_SPOOF", path: "packId", message: `packId ${JSON.stringify(packId)} is reserved` });
  } else if (!PACK_ID_RE.test(packId)) {
    issues.push({ code: "PACK_ID_SPOOF", path: "packId", message: `packId ${JSON.stringify(packId)} must be a lowercase ASCII slug (2..64 chars)` });
  } else {
    if (opts.expectedPackId !== undefined && packId !== opts.expectedPackId) {
      issues.push({
        code: "PACK_ID_SPOOF",
        path: "packId",
        message: `packId ${JSON.stringify(packId)} does not match expected ${JSON.stringify(opts.expectedPackId)}`,
      });
    }
    if (extraReserved.has(packId)) {
      issues.push({ code: "PACK_ID_SPOOF", path: "packId", message: `packId ${JSON.stringify(packId)} collides with a reserved/installed pack` });
    }
  }

  for (const [key, maxLen] of [
    ["displayName", 80],
    ["shortName", 24],
    ["license", 80],
  ] as const) {
    if (!Object.hasOwn(raw, key)) {
      issues.push({ code: "INVALID_SCHEMA", path: key, message: `missing required field ${JSON.stringify(key)}` });
    } else {
      const err = checkSafeText(raw[key], key, 1, maxLen);
      if (err) issues.push(err);
    }
  }

  if (typeof raw.version !== "string" || !VERSION_RE.test(raw.version)) {
    issues.push({ code: "INVALID_SCHEMA", path: "version", message: "must be a non-empty version token (max 40 chars)" });
  }

  if (raw.cardFormat !== "standard" && raw.cardFormat !== "japanese") {
    issues.push({ code: "INVALID_SCHEMA", path: "cardFormat", message: 'must be "standard" or "japanese"' });
  }

  if (!Array.isArray(raw.languages) || raw.languages.length < 1 || raw.languages.length > PACK_MAX_LANGUAGES) {
    issues.push({ code: "INVALID_SCHEMA", path: "languages", message: `must be a list of 1..${PACK_MAX_LANGUAGES} language tags` });
  } else {
    const seenLangs = new Set<string>();
    for (let i = 0; i < raw.languages.length; i += 1) {
      const lang = raw.languages[i];
      if (typeof lang !== "string" || !LANG_RE.test(lang)) {
        issues.push({ code: "INVALID_SCHEMA", path: `languages[${i}]`, message: `invalid language tag ${JSON.stringify(lang)}` });
      } else if (seenLangs.has(lang)) {
        issues.push({ code: "INVALID_SCHEMA", path: `languages[${i}]`, message: `duplicate language tag ${JSON.stringify(lang)}` });
      } else {
        seenLangs.add(lang);
      }
    }
  }

  if (!Object.hasOwn(raw, "homepage")) {
    issues.push({ code: "INVALID_SCHEMA", path: "homepage", message: 'missing required field "homepage" (https URL or null)' });
  } else if (raw.homepage !== null) {
    const err = validatePackHttpsUrl(raw.homepage, "homepage", {
      maxLength: PACK_MAX_HOMEPAGE_LENGTH,
      forbidOnnx: false,
    });
    if (err) issues.push(err);
  }

  const modesSeen = new Set<PackMode>();
  if (!isObj(raw.catalog)) {
    issues.push({ code: "INVALID_SCHEMA", path: "catalog", message: "must be an object" });
  } else {
    checkUnknownKeys(raw.catalog, CATALOG_KEYS, "catalog", issues);
    const catMode = validateRefPair(raw.catalog, "url", "path", "catalog", issues);
    if (catMode) modesSeen.add(catMode);
    validateShaAndBytes(raw.catalog, "sha256", "bytes", PACK_LIMITS.catalogBytes, "catalog", issues);
    if (Object.hasOwn(raw.catalog, "cardCount")) {
      const cc = raw.catalog.cardCount;
      if (!isInt(cc) || cc < 1 || cc > MAX_BANK_ENTRIES) {
        issues.push({ code: "INVALID_SCHEMA", path: "catalog.cardCount", message: `must be an integer in 1..${MAX_BANK_ENTRIES}` });
      }
    }
  }

  const seenProfiles = new Set<string>();
  if (!Array.isArray(raw.banks) || raw.banks.length < 1 || raw.banks.length > PACK_MAX_BANKS) {
    issues.push({ code: "INVALID_SCHEMA", path: "banks", message: `must be a list of 1..${PACK_MAX_BANKS} bank entries` });
  } else {
    for (let i = 0; i < raw.banks.length; i += 1) {
      const prefix = `banks[${i}]`;
      const bank = raw.banks[i];
      if (!isObj(bank)) {
        issues.push({ code: "INVALID_SCHEMA", path: prefix, message: "must be an object" });
        continue;
      }
      checkUnknownKeys(bank, BANK_KEYS, prefix, issues);
      const profile = bank.modelProfile;
      if (typeof profile !== "string" || !MODEL_PROFILE_RE.test(profile)) {
        issues.push({ code: "INVALID_SCHEMA", path: `${prefix}.modelProfile`, message: "invalid modelProfile identifier" });
      } else if (seenProfiles.has(profile)) {
        issues.push({ code: "DUPLICATE_MODEL_PROFILE", path: `${prefix}.modelProfile`, message: `duplicate modelProfile ${JSON.stringify(profile)}` });
      } else {
        seenProfiles.add(profile);
      }

      const recErr = checkSafeText(bank.recognizerId, `${prefix}.recognizerId`, 1, 128);
      if (recErr) {
        issues.push(recErr);
      } else if (typeof bank.recognizerId === "string" && bank.recognizerId.toLowerCase().endsWith(".onnx")) {
        issues.push({ code: "FORBIDDEN_ONNX_ASSET", path: `${prefix}.recognizerId`, message: "recognizerId must be a model id, not an .onnx path" });
      }

      if (!isInt(bank.dim) || bank.dim < 1 || bank.dim > MAX_BANK_DIM) {
        issues.push({ code: "INVALID_SCHEMA", path: `${prefix}.dim`, message: `must be an integer in 1..${MAX_BANK_DIM}` });
      }

      const bankMode = validateRefPair(bank, "url", "path", prefix, issues);
      if (bankMode) modesSeen.add(bankMode);
      validateShaAndBytes(bank, "sha256", "bytes", PACK_LIMITS.bankBytes, prefix, issues);

      const hasAnySpatial = ["spatialUrl", "spatialPath", "spatialSha256", "spatialBytes"].some((k) => Object.hasOwn(bank, k));
      if (hasAnySpatial) {
        const spMode = validateRefPair(bank, "spatialUrl", "spatialPath", prefix, issues);
        if (spMode) modesSeen.add(spMode);
        validateShaAndBytes(bank, "spatialSha256", "spatialBytes", PACK_LIMITS.spatialBytes, prefix, issues);
      }

      if (!isFiniteNum(bank.acceptTau)) {
        issues.push({ code: "INVALID_SCHEMA", path: `${prefix}.acceptTau`, message: "must be a finite number" });
      } else if (bank.acceptTau < PACK_ACCEPT_BOUNDS.tauMin || bank.acceptTau > PACK_ACCEPT_BOUNDS.tauMax) {
        issues.push({
          code: "ACCEPT_BOUNDS",
          path: `${prefix}.acceptTau`,
          message: `acceptTau ${bank.acceptTau} is outside safe bounds [${PACK_ACCEPT_BOUNDS.tauMin}, ${PACK_ACCEPT_BOUNDS.tauMax}]`,
        });
      }

      if (!isFiniteNum(bank.acceptDelta)) {
        issues.push({ code: "INVALID_SCHEMA", path: `${prefix}.acceptDelta`, message: "must be a finite number" });
      } else if (bank.acceptDelta < PACK_ACCEPT_BOUNDS.deltaMin || bank.acceptDelta > PACK_ACCEPT_BOUNDS.deltaMax) {
        issues.push({
          code: "ACCEPT_BOUNDS",
          path: `${prefix}.acceptDelta`,
          message: `acceptDelta ${bank.acceptDelta} is outside safe bounds [${PACK_ACCEPT_BOUNDS.deltaMin}, ${PACK_ACCEPT_BOUNDS.deltaMax}]`,
        });
      }

      if (Object.hasOwn(bank, "rotationRetry") && typeof bank.rotationRetry !== "boolean") {
        issues.push({ code: "INVALID_SCHEMA", path: `${prefix}.rotationRetry`, message: "must be a boolean" });
      }
    }
  }

  if (modesSeen.size > 1) {
    issues.push({ code: "MIXED_URL_PATH", path: "manifest", message: "pack cannot mix remote HTTPS urls and local relative paths" });
  }
  const packMode: PackMode | null = modesSeen.size === 1 ? [...modesSeen][0]! : null;
  if (opts.expectedMode !== undefined && packMode !== null && packMode !== opts.expectedMode) {
    issues.push({ code: "MIXED_URL_PATH", path: "manifest", message: `expected ${opts.expectedMode} pack references, got ${packMode}` });
  }

  if (!isObj(raw.art)) {
    issues.push({ code: "INVALID_SCHEMA", path: "art", message: "must be an object" });
  } else {
    const artMode = raw.art.mode;
    if (typeof artMode !== "string") {
      checkUnknownKeys(raw.art, ART_KEYS_MINIMAL, "art", issues);
      issues.push({ code: "INVALID_SCHEMA", path: "art.mode", message: "must be a string" });
    } else if (artMode === "namesOnly") {
      checkUnknownKeys(raw.art, ART_KEYS_MINIMAL, "art", issues);
    } else if (artMode === "optIn") {
      checkUnknownKeys(raw.art, ART_KEYS_MINIMAL, "art", issues);
      if (!opts.allowOptInArt) {
        issues.push({
          code: "UNSUPPORTED_ART_MODE",
          path: "art.mode",
          message: `art.mode ${JSON.stringify(artMode)} is not allowed in v1 (expected "namesOnly" or "template")`,
        });
      }
    } else if (artMode === "template") {
      if (opts.allowArtTemplate === false) {
        issues.push({
          code: "UNSUPPORTED_ART_MODE",
          path: "art.mode",
          message: 'art.mode "template" is not allowed by this client (expected "namesOnly")',
        });
      } else {
        checkUnknownKeys(raw.art, ART_KEYS_TEMPLATE, "art", issues);
        const tplErr = validatePackArtTemplate(raw.art.urlTemplate, "art.urlTemplate");
        if (tplErr !== null) issues.push(tplErr);
        if (!Object.hasOwn(raw.art, "attribution")) {
          issues.push({ code: "INVALID_SCHEMA", path: "art.attribution", message: 'missing required field "attribution"' });
        } else {
          const attrErr = checkSafeText(raw.art.attribution, "art.attribution", 1, PACK_MAX_ART_ATTRIBUTION_LENGTH);
          if (attrErr !== null) issues.push(attrErr);
        }
        if (Object.hasOwn(raw.art, "attributionUrl") && raw.art.attributionUrl !== null) {
          const attrUrlErr = validatePackHttpsUrl(raw.art.attributionUrl, "art.attributionUrl", {
            maxLength: PACK_MAX_ART_ATTRIBUTION_URL_LENGTH,
            forbidOnnx: false,
          });
          if (attrUrlErr !== null) issues.push(attrUrlErr);
        }
      }
    } else {
      checkUnknownKeys(raw.art, ART_KEYS_MINIMAL, "art", issues);
      issues.push({
        code: "UNSUPPORTED_ART_MODE",
        path: "art.mode",
        message: `art.mode ${JSON.stringify(artMode)} is not allowed in v1 (expected "namesOnly" or "template")`,
      });
    }
  }

  if (!isObj(raw.streamMatchers)) {
    issues.push({ code: "INVALID_SCHEMA", path: "streamMatchers", message: "must be an object" });
  } else {
    checkUnknownKeys(raw.streamMatchers, MATCHER_KEYS, "streamMatchers", issues);
    let totalPatterns = 0;
    for (const field of ["twitchCategories", "youtubeTitlePatterns"] as const) {
      const arr = raw.streamMatchers[field];
      if (!Array.isArray(arr)) {
        issues.push({ code: "INVALID_SCHEMA", path: `streamMatchers.${field}`, message: "must be a list of strings" });
        continue;
      }
      totalPatterns += arr.length;
      if (arr.length > PACK_MAX_STREAM_MATCHERS) {
        issues.push({
          code: "STREAM_MATCHER_LIMIT",
          path: `streamMatchers.${field}`,
          message: `at most ${PACK_MAX_STREAM_MATCHERS} patterns allowed (got ${arr.length})`,
        });
      }
      const seenFolded = new Set<string>();
      for (let i = 0; i < arr.length; i += 1) {
        const where = `streamMatchers.${field}[${i}]`;
        const item = arr[i];
        if (typeof item !== "string") {
          issues.push({ code: "INVALID_SCHEMA", path: where, message: "pattern must be a string" });
          continue;
        }
        const xss = textXssProblem(item);
        if (xss !== null) {
          issues.push({ code: "XSS_MARKUP", path: where, message: xss });
          continue;
        }
        const norm = item.normalize("NFKC").trim();
        if (norm.length < PACK_MIN_MATCHER_LENGTH) {
          issues.push({
            code: "STREAM_MATCHER_LIMIT",
            path: where,
            message: `pattern must have at least ${PACK_MIN_MATCHER_LENGTH} characters after NFKC normalization`,
          });
          continue;
        }
        if (norm.length > PACK_MAX_MATCHER_LENGTH) {
          issues.push({
            code: "STREAM_MATCHER_LIMIT",
            path: where,
            message: `pattern exceeds maximum length ${PACK_MAX_MATCHER_LENGTH}`,
          });
          continue;
        }
        if (REGEX_WRAPPER_RE.test(norm)) {
          issues.push({ code: "STREAM_MATCHER_LIMIT", path: where, message: "RegEx syntax is not allowed; use plain substring text" });
          continue;
        }
        const folded = norm.toLowerCase();
        if (seenFolded.has(folded)) {
          issues.push({ code: "STREAM_MATCHER_LIMIT", path: where, message: `duplicate pattern ${JSON.stringify(item)}` });
        } else {
          seenFolded.add(folded);
        }
      }
    }
    if (totalPatterns > PACK_MAX_STREAM_MATCHERS) {
      issues.push({
        code: "STREAM_MATCHER_LIMIT",
        path: "streamMatchers",
        message: `combined stream matchers (${totalPatterns}) exceed limit ${PACK_MAX_STREAM_MATCHERS}`,
      });
    }
  }

  if (opts.modelProfile !== undefined && Array.isArray(raw.banks) && !seenProfiles.has(opts.modelProfile)) {
    const avail = [...seenProfiles].sort().join(", ") || "none";
    issues.push({
      code: "UNKNOWN_MODEL_PROFILE",
      path: "banks",
      message: `pack has no bank for modelProfile ${JSON.stringify(opts.modelProfile)} (available: ${avail})`,
    });
  }

  return {
    ok: issues.length === 0,
    mode: packMode,
    issues,
    manifest: issues.length === 0 ? (raw as unknown as PackManifestV1) : null,
  };
}

/** Pick the bank entry matching `modelProfile`, or return a structured `UNKNOWN_MODEL_PROFILE` issue. */
export function selectPackBank(
  manifest: PackManifestV1,
  modelProfile: string,
): { ok: true; bank: PackBankEntry } | { ok: false; issue: PackIssue } {
  const found = manifest.banks.find((b) => b.modelProfile === modelProfile);
  if (found) return { ok: true, bank: found };
  const avail = manifest.banks.map((b) => b.modelProfile).sort().join(", ") || "none";
  return {
    ok: false,
    issue: {
      code: "UNKNOWN_MODEL_PROFILE",
      path: "banks",
      message: `pack has no bank for modelProfile ${JSON.stringify(modelProfile)} (available: ${avail})`,
    },
  };
}

/** Return the normalized HTTPS origin for `art.urlTemplate` when `art.mode === "template"`, else `null`. */
export function packArtOrigin(manifest: PackManifestV1): string | null {
  const art = manifest.art as unknown;
  if (!isObj(art) || art.mode !== "template") return null;
  const res = validateArtTemplateWithParts(art.urlTemplate);
  return res.issue === null ? res.origin : null;
}

/** Return every distinct sorted `https://host[:port]` origin referenced by a Pack v1 manifest
 *  before any binary is fetched. Includes `art.urlTemplate` when `art.mode === "template"`.
 *  Excludes informational `homepage` and `art.attributionUrl`. */
export function packOrigins(manifest: PackManifestV1): string[] {
  const seen = new Set<string>();
  const add = (url: string | undefined): void => {
    if (!url) return;
    const origin = normalizedHttpsOrigin(url);
    if (origin !== null) seen.add(origin);
  };
  add(manifest.catalog.url);
  for (const bank of manifest.banks) {
    add(bank.url);
    add(bank.spatialUrl);
  }
  const artOrigin = packArtOrigin(manifest);
  if (artOrigin !== null) seen.add(artOrigin);
  return [...seen].sort();
}

/** Deterministic NFKC + case-fold plain substring match (zero RegEx). */
export function matchStreamTitle(
  matchers: PackStreamMatchers,
  input: { twitchCategory?: string | null; youtubeTitle?: string | null },
): boolean {
  if (input.twitchCategory) {
    const hay = input.twitchCategory.normalize("NFKC").toLowerCase();
    for (const pat of matchers.twitchCategories) {
      const needle = pat.normalize("NFKC").trim().toLowerCase();
      if (needle.length >= PACK_MIN_MATCHER_LENGTH && hay.includes(needle)) return true;
    }
  }
  if (input.youtubeTitle) {
    const hay = input.youtubeTitle.normalize("NFKC").toLowerCase();
    for (const pat of matchers.youtubeTitlePatterns) {
      const needle = pat.normalize("NFKC").trim().toLowerCase();
      if (needle.length >= PACK_MIN_MATCHER_LENGTH && hay.includes(needle)) return true;
    }
  }
  return false;
}

function toArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  if (bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength && bytes.buffer instanceof ArrayBuffer) {
    return bytes.buffer;
  }
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return copy.buffer;
}

async function verifySizeAndHash(
  bytes: Uint8Array,
  expectedBytes: number,
  expectedSha256: string,
  maxBytes: number,
  path: string,
  digestSha256Hex: (buf: ArrayBuffer) => Promise<string> = sha256HexWebCrypto,
): Promise<PackIssue[]> {
  if (bytes.byteLength > maxBytes) {
    return [{ code: "BYTE_CAP_EXCEEDED", path, message: `${bytes.byteLength} bytes exceeds hard cap ${maxBytes}` }];
  }
  if (bytes.byteLength !== expectedBytes) {
    return [{ code: "BYTE_MISMATCH", path, message: `got ${bytes.byteLength} bytes, manifest declares ${expectedBytes}` }];
  }
  const actualSha = await digestSha256Hex(toArrayBuffer(bytes));
  if (actualSha !== expectedSha256) {
    return [{ code: "BAD_SHA256", path, message: `sha256 ${actualSha} does not match manifest ${expectedSha256}` }];
  }
  return [];
}

/** Verify catalog bytes (cap, size, SHA-256, catalog schema, card text XSS checks). */
export async function validatePackCatalog(
  bytes: Uint8Array,
  catalogRef: PackCatalogRef,
  digestSha256Hex: (buf: ArrayBuffer) => Promise<string> = sha256HexWebCrypto,
): Promise<{ issues: PackIssue[]; cardIds: string[] | null }> {
  const issues = await verifySizeAndHash(bytes, catalogRef.bytes, catalogRef.sha256, PACK_LIMITS.catalogBytes, "catalog", digestSha256Hex);
  if (issues.length > 0) return { issues, cardIds: null };

  let raw: unknown;
  try {
    raw = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
  } catch (err) {
    return { issues: [{ code: "ASSET_MISMATCH", path: "catalog", message: `catalog is not valid UTF-8 JSON: ${String(err)}` }], cardIds: null };
  }
  const parsed = parseCatalog(raw);
  if (typeof parsed === "string") {
    return { issues: [{ code: "ASSET_MISMATCH", path: "catalog", message: `invalid catalog: ${parsed}` }], cardIds: null };
  }
  if (catalogRef.cardCount !== undefined && parsed.cards.length !== catalogRef.cardCount) {
    issues.push({
      code: "ASSET_MISMATCH",
      path: "catalog.cardCount",
      message: `catalog has ${parsed.cards.length} cards, manifest declares ${catalogRef.cardCount}`,
    });
  }
  const cardIds: string[] = [];
  for (let i = 0; i < parsed.cards.length; i += 1) {
    const card = parsed.cards[i]!;
    const idXss = textXssProblem(card.id);
    if (idXss !== null) issues.push({ code: "XSS_MARKUP", path: `catalog.cards[${i}].id`, message: idXss });
    const nameXss = textXssProblem(card.name);
    if (nameXss !== null) issues.push({ code: "XSS_MARKUP", path: `catalog.cards[${i}].name`, message: nameXss });
    if (card.externalIds !== undefined) {
      for (const [extKey, extVal] of Object.entries(card.externalIds)) {
        const keyXss = textXssProblem(extKey);
        if (keyXss !== null) {
          issues.push({ code: "XSS_MARKUP", path: `catalog.cards[${i}].externalIds.${extKey}`, message: keyXss });
        }
        const valXss = textXssProblem(extVal);
        if (valXss !== null) {
          issues.push({ code: "XSS_MARKUP", path: `catalog.cards[${i}].externalIds.${extKey}`, message: valXss });
        }
      }
    }
    cardIds.push(card.id);
  }
  return { issues, cardIds: issues.length === 0 ? cardIds : null };
}

/** Verify bank bytes (cap, size, SHA-256, pre-allocation binary header checks, dim/model/version/tau parity). */
export async function validatePackBankBytes(
  bytes: Uint8Array,
  bankRef: PackBankEntry,
  opts: {
    catalogCardIds?: Iterable<string>;
    digestSha256Hex?: (buf: ArrayBuffer) => Promise<string>;
    expectedPreprocessing?: string;
  } = {},
): Promise<PackIssue[]> {
  const digest = opts.digestSha256Hex ?? sha256HexWebCrypto;
  const issues = await verifySizeAndHash(bytes, bankRef.bytes, bankRef.sha256, PACK_LIMITS.bankBytes, "bank", digest);
  if (issues.length > 0) return issues;

  let bank = null;
  if (isBinaryBank(bytes)) {
    if (binaryBankVersion(bytes) !== BANK_BINARY_VERSION || bytes.byteLength < 12) {
      return [{ code: "ALLOCATION_BOMB", path: "bank", message: "binary bank magic, version, or header length invalid" }];
    }
    const headerLen = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(8, true);
    if (headerLen > MAX_BANK_HEADER_BYTES || headerLen > bytes.byteLength - 12) {
      return [{ code: "ALLOCATION_BOMB", path: "bank", message: `binary bank header length ${headerLen} out of bounds` }];
    }
    bank = parseBankBinary(bytes);
    if (!bank) {
      return [{ code: "ALLOCATION_BOMB", path: "bank", message: "binary bank failed header or payload bounds validation" }];
    }
  } else {
    let raw: unknown;
    try {
      raw = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
    } catch (err) {
      return [{ code: "ASSET_MISMATCH", path: "bank", message: `bank is neither binary CVBANK nor valid JSON: ${String(err)}` }];
    }
    if (!isObj(raw) || raw.kind !== BANK_KIND) {
      return [{ code: "ASSET_MISMATCH", path: "bank", message: "JSON bank has wrong kind" }];
    }
    if (
      !isInt(raw.dim) ||
      raw.dim <= 0 ||
      raw.dim > MAX_BANK_DIM ||
      !Array.isArray(raw.entries) ||
      raw.entries.length === 0 ||
      raw.entries.length > MAX_BANK_ENTRIES
    ) {
      return [{ code: "ALLOCATION_BOMB", path: "bank", message: "JSON bank exceeds pre-allocation bounds" }];
    }
    bank = parseBank(raw);
    if (!bank) return [{ code: "ASSET_MISMATCH", path: "bank", message: "JSON bank failed vector validation" }];
  }

  if (!isInt(bank.version) || bank.version < 1) {
    issues.push({
      code: "ASSET_MISMATCH",
      path: "bank.version",
      message: `bank version ${JSON.stringify(bank.version)} must be a positive integer`,
    });
  }
  if (bank.dim !== bankRef.dim) {
    issues.push({ code: "ASSET_MISMATCH", path: "bank.dim", message: `bank dim ${bank.dim} != manifest ${bankRef.dim}` });
  }
  if (bank.model !== bankRef.recognizerId) {
    issues.push({
      code: "ASSET_MISMATCH",
      path: "bank.recognizerId",
      message: `bank model ${JSON.stringify(bank.model)} != manifest ${JSON.stringify(bankRef.recognizerId)}`,
    });
  }
  if (opts.expectedPreprocessing !== undefined && bank.preprocessing !== opts.expectedPreprocessing) {
    issues.push({
      code: "ASSET_MISMATCH",
      path: "bank.preprocessing",
      message: `bank preprocessing ${JSON.stringify(bank.preprocessing)} != expected ${JSON.stringify(opts.expectedPreprocessing)}`,
    });
  }
  const effectiveTau = clampPackAccept(bankRef.acceptTau, bankRef.acceptDelta).acceptTau;
  if (bank.tau !== null && bank.tau !== effectiveTau) {
    issues.push({
      code: "ASSET_MISMATCH",
      path: "bank.tau",
      message: `bank records tau ${bank.tau}, accept.tau is ${effectiveTau}`,
    });
  }
  if (opts.catalogCardIds !== undefined) {
    const catSet = new Set(opts.catalogCardIds);
    const missing = bank.ids.filter((id) => !catSet.has(id));
    if (missing.length > 0) {
      issues.push({
        code: "ASSET_MISMATCH",
        path: "bank",
        message: `${new Set(missing).size} bank card id(s) missing from catalog (e.g. ${JSON.stringify(missing[0])})`,
      });
    }
  }
  return issues;
}

/** Verify spatial.bin bytes (cap, size, SHA-256, pre-allocation header bounds, bankSha256 binding). */
export async function validatePackSpatialBytes(
  bytes: Uint8Array,
  bankRef: PackBankEntry,
  digestSha256Hex: (buf: ArrayBuffer) => Promise<string> = sha256HexWebCrypto,
): Promise<PackIssue[]> {
  if (bankRef.spatialBytes === undefined || bankRef.spatialSha256 === undefined) {
    return [{ code: "INVALID_SCHEMA", path: "spatial", message: "bank entry declares no spatial index" }];
  }
  const issues = await verifySizeAndHash(bytes, bankRef.spatialBytes, bankRef.spatialSha256, PACK_LIMITS.spatialBytes, "spatial", digestSha256Hex);
  if (issues.length > 0) return issues;

  let parsed;
  try {
    parsed = parseSpatialIndex(bytes);
  } catch (err) {
    return [{ code: "ALLOCATION_BOMB", path: "spatial", message: `spatial index rejected: ${err instanceof Error ? err.message : String(err)}` }];
  }
  if (parsed.bankSha256 !== null && parsed.bankSha256 !== bankRef.sha256) {
    issues.push({
      code: "ASSET_MISMATCH",
      path: "spatial.bankSha256",
      message: `spatial bankSha256 ${parsed.bankSha256.slice(0, 12)} does not match bank ${bankRef.sha256.slice(0, 12)}`,
    });
  }
  return issues;
}

export interface FetchVerifiedPackOptions {
  readonly maxBytes: number;
  readonly expectedBytes?: number;
  readonly expectedSha256?: string;
  readonly requireCorsWildcard?: boolean;
  readonly forbidOnnx?: boolean;
  readonly fetchFn?: typeof fetch;
  readonly digestSha256Hex?: (buf: ArrayBuffer) => Promise<string>;
  /** Optional caller abort signal (e.g. Cancel button). */
  readonly signal?: AbortSignal;
  /** Maximum idle wait (ms) for initial headers or between streamed body chunks. Default 30_000. */
  readonly idleTimeoutMs?: number;
}

const DEFAULT_FETCH_IDLE_TIMEOUT_MS = 30_000;

function abortMessage(reason: unknown): string {
  if (reason instanceof Error && reason.message) return reason.message;
  if (typeof reason === "string" && reason.length > 0) return reason;
  return "fetch aborted";
}

function raceWithAbort<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted) {
    return Promise.reject(signal.reason ?? new Error("fetch aborted"));
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = (): void => {
      reject(signal.reason ?? new Error("fetch aborted"));
    };
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then(
      (value) => {
        signal.removeEventListener("abort", onAbort);
        resolve(value);
      },
      (err: unknown) => {
        signal.removeEventListener("abort", onAbort);
        reject(err);
      },
    );
  });
}

/** Stream-fetch a remote pack asset, enforcing HTTPS-only redirects, decoded byte caps,
 *  CORS validation (`mode: "cors"`), idle timeout / abort signal, exact byte length, and SHA-256
 *  before returning. */
export async function fetchVerifiedPackBytes(
  url: string,
  path: string,
  opts: FetchVerifiedPackOptions,
): Promise<{ ok: true; bytes: Uint8Array; finalUrl: string } | { ok: false; issue: PackIssue }> {
  const urlErr = validatePackHttpsUrl(url, path, { forbidOnnx: opts.forbidOnnx ?? true });
  if (urlErr) return { ok: false, issue: urlErr };

  if (opts.signal?.aborted) {
    return {
      ok: false,
      issue: { code: "FETCH_ERROR", path, message: `fetch cancelled: ${abortMessage(opts.signal.reason)}` },
    };
  }

  const idleTimeoutMs =
    typeof opts.idleTimeoutMs === "number" && Number.isFinite(opts.idleTimeoutMs) && opts.idleTimeoutMs > 0
      ? opts.idleTimeoutMs
      : DEFAULT_FETCH_IDLE_TIMEOUT_MS;

  const controller = new AbortController();
  let idleTimer: ReturnType<typeof setTimeout> | null = null;
  let timedOut = false;

  const clearIdleTimer = (): void => {
    if (idleTimer !== null) {
      clearTimeout(idleTimer);
      idleTimer = null;
    }
  };
  const armIdleTimer = (): void => {
    clearIdleTimer();
    idleTimer = setTimeout(() => {
      timedOut = true;
      controller.abort(new Error(`fetch timed out after ${idleTimeoutMs} ms`));
    }, idleTimeoutMs);
  };
  const onCallerAbort = (): void => {
    controller.abort(opts.signal?.reason ?? new Error("fetch cancelled"));
  };
  opts.signal?.addEventListener("abort", onCallerAbort, { once: true });

  const formatFetchAbort = (err: unknown): PackIssue => {
    if (timedOut) {
      return { code: "FETCH_ERROR", path, message: `fetch timed out after ${idleTimeoutMs} ms` };
    }
    if (controller.signal.aborted) {
      return { code: "FETCH_ERROR", path, message: `fetch cancelled: ${abortMessage(controller.signal.reason)}` };
    }
    return { code: "FETCH_ERROR", path, message: `fetch failed (network error or blocked by CORS): ${String(err)}` };
  };

  try {
    const fetchImpl = opts.fetchFn ?? fetch;
    let resp: Response;
    armIdleTimer();
    try {
      resp = await raceWithAbort(
        fetchImpl(url, {
          mode: "cors",
          redirect: "follow",
          credentials: "omit",
          referrerPolicy: "no-referrer",
          signal: controller.signal,
        }),
        controller.signal,
      );
    } catch (err) {
      return { ok: false, issue: formatFetchAbort(err) };
    } finally {
      clearIdleTimer();
    }

    if (opts.requireCorsWildcard && (resp.type === "opaque" || resp.type === "opaqueredirect")) {
      try {
        await resp.body?.cancel();
      } catch {
        // ignore cancel errors
      }
      return {
        ok: false,
        issue: {
          code: "CORS_MISSING",
          path,
          message: `received ${resp.type} response; remote pack host must send Access-Control-Allow-Origin: *`,
        },
      };
    }

    if (!resp.ok) {
      return { ok: false, issue: { code: "FETCH_ERROR", path, message: `HTTP ${resp.status}` } };
    }

    // Verify final redirect URL stays HTTPS on a public non-IP host (e.g., HF resolve -> us.aws.cdn.hf.co).
    const finalUrl = resp.url || url;
    const finalErr = validatePackHttpsUrl(finalUrl, path, { forbidOnnx: opts.forbidOnnx ?? true });
    if (finalErr) {
      try {
        await resp.body?.cancel();
      } catch {
        // ignore cancel errors
      }
      return { ok: false, issue: finalErr };
    }

    if (opts.requireCorsWildcard) {
      const acao = resp.headers?.get("access-control-allow-origin")?.trim() || null;
      const rawOrigin = typeof globalThis.location?.origin === "string" ? globalThis.location.origin.trim() : "";
      const pageOrigin = rawOrigin !== "" && rawOrigin !== "null" ? rawOrigin : null;
      const allowedEcho = resp.type === "cors" && pageOrigin !== null && acao === pageOrigin;
      if (acao !== null) {
        if (acao !== "*" && !allowedEcho) {
          try {
            await resp.body?.cancel();
          } catch {
            // ignore cancel errors
          }
          return {
            ok: false,
            issue: {
              code: "CORS_MISSING",
              path,
              message: `expected Access-Control-Allow-Origin: *${pageOrigin ? ` or ${pageOrigin}` : ""} (got ${JSON.stringify(acao)})`,
            },
          };
        }
      } else if (resp.type !== "cors") {
        // Per the Fetch Living Standard, Access-Control-Allow-Origin is not a CORS-safelisted
        // response header, so browsers strip it from JS resp.headers after enforcing CORS natively
        // on cross-origin mode:"cors" fetches (resp.type === "cors"). Non-browser / same-origin
        // responses ("default" / "basic") must expose Access-Control-Allow-Origin: * explicitly.
        try {
          await resp.body?.cancel();
        } catch {
          // ignore cancel errors
        }
        return {
          ok: false,
          issue: {
            code: "CORS_MISSING",
            path,
            message: `expected Access-Control-Allow-Origin: * (got null; response type ${JSON.stringify(resp.type ?? null)})`,
          },
        };
      }
    }

    const hardLimit = opts.expectedBytes !== undefined ? Math.min(opts.maxBytes, opts.expectedBytes) : opts.maxBytes;
    let bytes: Uint8Array;
    if (resp.body && typeof resp.body.getReader === "function") {
      const reader = resp.body.getReader();
      const chunks: Uint8Array[] = [];
      let total = 0;
      try {
        while (true) {
          armIdleTimer();
          let step: ReadableStreamReadResult<Uint8Array>;
          try {
            step = await raceWithAbort(reader.read(), controller.signal);
          } catch (err) {
            await reader.cancel().catch(() => undefined);
            return { ok: false, issue: formatFetchAbort(err) };
          } finally {
            clearIdleTimer();
          }
          if (step.done) break;
          if (!step.value) continue;
          total += step.value.byteLength;
          if (total > hardLimit) {
            await reader.cancel();
            const code: PackErrorCode = total > opts.maxBytes ? "BYTE_CAP_EXCEEDED" : "BYTE_MISMATCH";
            return {
              ok: false,
              issue: { code, path, message: `streamed decoded size exceeded limit ${hardLimit} bytes` },
            };
          }
          chunks.push(step.value);
        }
      } finally {
        clearIdleTimer();
        reader.releaseLock();
      }
      bytes = new Uint8Array(total);
      let off = 0;
      for (const c of chunks) {
        bytes.set(c, off);
        off += c.byteLength;
      }
    } else {
      armIdleTimer();
      let buf: ArrayBuffer;
      try {
        buf = await raceWithAbort(resp.arrayBuffer(), controller.signal);
      } catch (err) {
        return { ok: false, issue: formatFetchAbort(err) };
      } finally {
        clearIdleTimer();
      }
      if (buf.byteLength > opts.maxBytes) {
        return { ok: false, issue: { code: "BYTE_CAP_EXCEEDED", path, message: `${buf.byteLength} bytes exceeds hard cap ${opts.maxBytes}` } };
      }
      bytes = new Uint8Array(buf);
    }

    if (opts.expectedBytes !== undefined && bytes.byteLength !== opts.expectedBytes) {
      return {
        ok: false,
        issue: { code: "BYTE_MISMATCH", path, message: `got ${bytes.byteLength} bytes, manifest declares ${opts.expectedBytes}` },
      };
    }
    if (opts.expectedSha256 !== undefined) {
      const digest = opts.digestSha256Hex ?? sha256HexWebCrypto;
      const actualSha = await digest(toArrayBuffer(bytes));
      if (actualSha !== opts.expectedSha256) {
        return {
          ok: false,
          issue: { code: "BAD_SHA256", path, message: `sha256 ${actualSha} does not match manifest ${opts.expectedSha256}` },
        };
      }
    }
    return { ok: true, bytes, finalUrl };
  } finally {
    clearIdleTimer();
    opts.signal?.removeEventListener("abort", onCallerAbort);
  }
}
