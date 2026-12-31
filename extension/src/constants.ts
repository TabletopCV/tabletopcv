// SPDX-License-Identifier: Apache-2.0
// Shared constants, featured reference pack catalog, and pinned model metadata for TabletopCV Chrome Mode A v0.1.

import { PACK_LIMITS, UNIVERSAL_MODEL_PROFILE } from "@tabletopcv/pack";

export const EXT_TAG = "tabletopcv";
export const EXT_NAME = "TabletopCV";

/** Built-in read-only Toy Game pack storage id (never collides with `url:<sha256>` or `local:<uuid>`). */
export const BUILTIN_TOY_PACK_KEY: string = "builtin:" + "toy-game";

/** Strictly pinned externally_connectable origin for 1-click pack install handoff. */
export const EXTERNAL_CONNECTABLE_ORIGIN = "https://tabletop.cv";

/** Public community pack directory on tabletop.cv (1-click Consent Card handoff). */
export const COMMUNITY_PACKS_URL = `${EXTERNAL_CONNECTABLE_ORIGIN}/packs/`;

/** Browser-based Pack v1 builder (no CLI required). */
export const PACK_STUDIO_URL = `${EXTERNAL_CONNECTABLE_ORIGIN}/studio/#build`;

/** Model profile supported by bundled universal v0.25.0 weights (recognizer unchanged from v0.24.0). */
export const SUPPORTED_MODEL_PROFILE = UNIVERSAL_MODEL_PROFILE;

/** Hard watchdog timeout (ms) before terminating an isolated untrusted-pack parse worker. */
export const PARSE_WORKER_TIMEOUT_MS = 15_000;

/** Hover card scale range (percentage of default 320x448 / 448 landscape card art dimensions). */
export const CARD_SIZE_MIN = 70;
export const CARD_SIZE_MAX = 150;
export const CARD_SIZE_STEP = 10;
export const CARD_SIZE_DEFAULT = 100;

export function clampCardSizePct(raw: unknown): number {
  if (typeof raw !== "number" || !Number.isFinite(raw)) return CARD_SIZE_DEFAULT;
  const snapped = Math.round(raw / CARD_SIZE_STEP) * CARD_SIZE_STEP;
  return Math.max(CARD_SIZE_MIN, Math.min(CARD_SIZE_MAX, snapped));
}

/** Defensive Mode A pre-allocation ceilings applied inside the isolated parse worker. */
export const MODE_A_PARSE_CEILINGS = Object.freeze({
  manifestBytes: PACK_LIMITS.manifestBytes,
  catalogBytes: PACK_LIMITS.catalogBytes,
  bankBytes: PACK_LIMITS.bankBytes,
  spatialBytes: PACK_LIMITS.spatialBytes,
  maxBankHeaderBytes: 8 * 1024 * 1024,
  maxBankDim: 2048,
  maxBankEntries: 100_000,
  maxSpatialHeaderBytes: 8 * 1024 * 1024,
  maxSpatialCards: 100_000,
  maxSpatialStride: 512 * 1024,
  maxLocalFolderTotalBytes: PACK_LIMITS.manifestBytes + PACK_LIMITS.catalogBytes + PACK_LIMITS.bankBytes + PACK_LIMITS.spatialBytes,
});

/** Storage keys in extension local storage (settings & preferences only; pack blobs live in IndexedDB). */
export const STORAGE_KEYS = Object.freeze({
  enabled: "enabled",
  keepCard: "keepCard",
  activePackKey: "tabletopcv.activePackKey.v1",
  cardSizePct: "tabletopcv.cardSizePct.v1",
  twitchAutoMatch: "tabletopcv.twitchAutoMatch.v1",
  channelPrefs: "tabletopcv.channelPrefs.v1",
  packRevision: "tabletopcv.packRevision.v1",
});

export interface FeaturedReferencePack {
  readonly packId: string;
  readonly displayName: string;
  readonly cardCountLabel: string;
  readonly indexLabel: string;
  readonly artLabel: string;
  readonly hasArt: boolean;
  readonly manifestUrl: string;
}

const HF_DEMO_PACKS_BASE =
  "https://huggingface.co/ryangdev/tabletopcv-demo-v024/resolve/6559a54e1a5aae57440b60dd542c310d7ff75661";

/** Built-in directory of official reference packs (all include full card art; each opens the HTTPS Consent Card). */
export const FEATURED_REFERENCE_PACKS: readonly FeaturedReferencePack[] = Object.freeze([
  Object.freeze({
    packId: "riftbound",
    displayName: "Riftbound",
    cardCountLabel: "1,534 cards",
    indexLabel: "Vector + spatial",
    artLabel: "RiftSight art",
    hasArt: true,
    manifestUrl: `${HF_DEMO_PACKS_BASE}/riftbound-pack.json`,
  }),
  Object.freeze({
    packId: "mtg",
    displayName: "Magic: The Gathering",
    cardCountLabel: "54,091 cards",
    indexLabel: "Vector index",
    artLabel: "Scryfall art",
    hasArt: true,
    manifestUrl: `${HF_DEMO_PACKS_BASE}/mtg-pack.json`,
  }),
  Object.freeze({
    packId: "pokemon",
    displayName: "Pokémon TCG",
    cardCountLabel: "19,800 cards",
    indexLabel: "Vector index",
    artLabel: "TCGdex art",
    hasArt: true,
    manifestUrl: `${HF_DEMO_PACKS_BASE}/pokemon-pack.json`,
  }),
  Object.freeze({
    packId: "lorcana",
    displayName: "Disney Lorcana",
    cardCountLabel: "3,515 cards",
    indexLabel: "Vector index",
    artLabel: "Lorcast art",
    hasArt: true,
    manifestUrl: `${HF_DEMO_PACKS_BASE}/lorcana-pack.json`,
  }),
  Object.freeze({
    packId: "onepiece",
    displayName: "One Piece Card Game",
    cardCountLabel: "5,880 cards",
    indexLabel: "Vector + spatial",
    artLabel: "Kenbunshoku art",
    hasArt: true,
    manifestUrl: `${HF_DEMO_PACKS_BASE}/onepiece-pack.json`,
  }),
  Object.freeze({
    packId: "yugioh",
    displayName: "Yu-Gi-Oh!",
    cardCountLabel: "14,639 cards",
    indexLabel: "Vector index",
    artLabel: "DuelSight art",
    hasArt: true,
    manifestUrl: `${HF_DEMO_PACKS_BASE}/yugioh-pack.json`,
  }),
]);

/** Pinned universal v0.25.0 ONNX weights (mirrors cardvision/release_assets.py). */
export const PINNED_WEIGHTS = Object.freeze({
  recognizer: Object.freeze({
    name: "universal_dinov2_s_spatial.onnx",
    bytes: 22331558,
    sha256: "705cf597f61d9723bd7d7271cd9834b684119fbf9d1bd318743b1eb6fe4391f8",
  }),
  detectorS: Object.freeze({
    name: "yolox_s_quad_v33_960x544-int8w.onnx",
    bytes: 9117668,
    sha256: "6900232caf0525293bbd6560b6d41ac6beb04a42c2a7a60eea12f778fdc2219b",
  }),
  detectorNano: Object.freeze({
    name: "yolox_nano_quad_v3_640x384-fp16w.onnx",
    bytes: 1927509,
    sha256: "6964140bbabac250b97b87d1cd62c488749675505de6a0f70bc63bac09b797ae",
  }),
});
