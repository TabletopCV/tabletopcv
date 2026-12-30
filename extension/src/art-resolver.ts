// SPDX-License-Identifier: Apache-2.0
// Pure, origin-locked card art URL resolution for the isolated `view.html` tooltip iframe.
// Runs strictly inside extension origin using the user's IndexedDB pack record and approved art
// origin so untrusted video pages can never inject arbitrary image URLs.

import { packArtOrigin, type PackManifestV1, resolvePackCardArtUrl } from "@tabletopcv/pack";

export interface LatestAsyncGuard {
  next(): number;
  isCurrent(gen: number): boolean;
}

/** Monotonic generation guard preventing stale async context reloads from overwriting newer ones. */
export function createLatestAsyncGuard(): LatestAsyncGuard {
  let latest = 0;
  return {
    next() {
      latest += 1;
      return latest;
    },
    isCurrent(gen: number) {
      return gen === latest;
    },
  };
}

export interface ResolvedCardArt {
  readonly url: string;
  readonly attribution: string;
}

const RESERVED_KEYS = new Set(["__proto__", "constructor", "prototype"]);

/** Extract a safe `cardId -> externalIds` map from a validated `catalog.json` document. */
export function parseCatalogExternalIds(rawCatalog: unknown): ReadonlyMap<string, Readonly<Record<string, string>>> {
  const out = new Map<string, Readonly<Record<string, string>>>();
  if (typeof rawCatalog !== "object" || rawCatalog === null || Array.isArray(rawCatalog)) {
    return out;
  }
  const cards = (rawCatalog as { cards?: unknown }).cards;
  if (!Array.isArray(cards)) return out;

  for (const row of cards) {
    if (typeof row !== "object" || row === null || Array.isArray(row)) continue;
    const id = (row as { id?: unknown }).id;
    const extRaw = (row as { externalIds?: unknown }).externalIds;
    if (typeof id !== "string" || id.length === 0) continue;
    if (typeof extRaw !== "object" || extRaw === null || Array.isArray(extRaw)) continue;

    const clean = Object.create(null) as Record<string, string>;
    let count = 0;
    for (const [k, v] of Object.entries(extRaw as Record<string, unknown>)) {
      if (RESERVED_KEYS.has(k)) continue;
      if (typeof v === "string" && v.length > 0) {
        clean[k] = v;
        count += 1;
      }
    }
    if (count > 0) {
      out.set(id, clean);
    }
  }
  return out;
}

/**
 * Resolve an approved HTTPS card artwork URL for `cardId`, or return `null` (names-only fallback)
 * unless ALL conditions hold:
 *   1. User explicitly enabled card art for this pack (`artEnabled === true`).
 *   2. User explicitly approved a non-empty HTTPS origin (`approvedArtOrigin`).
 *   3. Manifest declares `art.mode === "template"` whose normalized origin matches `approvedArtOrigin`.
 *   4. `@tabletopcv/pack`'s `resolvePackCardArtUrl()` resolves a safe HTTPS URL on that exact origin.
 */
export function resolveApprovedCardArt(opts: {
  readonly manifest: PackManifestV1;
  readonly artEnabled: boolean;
  readonly approvedArtOrigin: string | null;
  readonly cardId: string;
  readonly externalIdsByCardId: ReadonlyMap<string, Readonly<Record<string, string>>>;
}): ResolvedCardArt | null {
  if (!opts.artEnabled || !opts.approvedArtOrigin) return null;
  if (opts.manifest.art.mode !== "template") return null;

  const expectedOrigin = opts.approvedArtOrigin.toLowerCase();
  const manifestOrigin = packArtOrigin(opts.manifest);
  if (!manifestOrigin || manifestOrigin !== expectedOrigin) return null;

  const externalIds = opts.externalIdsByCardId.get(opts.cardId);
  const resolved = resolvePackCardArtUrl(opts.manifest.art, {
    id: opts.cardId,
    ...(externalIds ? { externalIds } : {}),
  });
  if (!resolved) return null;

  let parsed: URL;
  try {
    parsed = new URL(resolved);
  } catch {
    return null;
  }
  if (
    parsed.protocol !== "https:" ||
    parsed.origin.toLowerCase() !== expectedOrigin ||
    parsed.username !== "" ||
    parsed.password !== "" ||
    parsed.search !== "" ||
    parsed.hash !== ""
  ) {
    return null;
  }

  return {
    url: parsed.href,
    attribution: opts.manifest.art.attribution,
  };
}
