// SPDX-License-Identifier: Apache-2.0
// Runtime message types & shape guards for internal extension IPC and externally_connectable
// handoff from https://tabletop.cv/*.

import type { WatchSite } from "./stream-match.js";

export const VIEW_TAG = "tabletopcv-view";

/** Messages sent from content script -> view.html tooltip iframe (card identity only; art resolves inside extension origin). */
export type ToViewMessage =
  | { readonly tag: typeof VIEW_TAG; readonly kind: "card"; readonly cardId: string; readonly name: string; readonly held?: true; readonly seq: number }
  | { readonly tag: typeof VIEW_TAG; readonly kind: "hide" };

export type TooltipShape = "card" | "pill";

/** Messages sent from view.html tooltip iframe -> content script. */
export type FromViewMessage =
  | { readonly tag: typeof VIEW_TAG; readonly kind: "ready" }
  | {
      readonly tag: typeof VIEW_TAG;
      readonly kind: "size";
      readonly cardId: string;
      readonly seq: number;
      readonly width: number;
      readonly height: number;
      readonly shape: TooltipShape;
    };

export function parseToView(data: unknown): ToViewMessage | null {
  if (typeof data !== "object" || data === null) return null;
  const m = data as Record<string, unknown>;
  if (m.tag !== VIEW_TAG) return null;
  if (m.kind === "hide") return { tag: VIEW_TAG, kind: "hide" };
  if (
    m.kind === "card" &&
    typeof m.cardId === "string" &&
    typeof m.name === "string" &&
    typeof m.seq === "number" &&
    Number.isInteger(m.seq) &&
    m.seq > 0
  ) {
    return {
      tag: VIEW_TAG,
      kind: "card",
      cardId: m.cardId,
      name: m.name,
      ...(m.held === true ? { held: true as const } : {}),
      seq: m.seq,
    };
  }
  return null;
}

export function parseFromView(data: unknown): FromViewMessage | null {
  if (typeof data !== "object" || data === null) return null;
  const m = data as Record<string, unknown>;
  if (m.tag !== VIEW_TAG) return null;
  if (m.kind === "ready") return { tag: VIEW_TAG, kind: "ready" };
  if (
    m.kind === "size" &&
    typeof m.cardId === "string" &&
    typeof m.seq === "number" &&
    Number.isInteger(m.seq) &&
    typeof m.width === "number" &&
    Number.isFinite(m.width) &&
    m.width > 0 &&
    typeof m.height === "number" &&
    Number.isFinite(m.height) &&
    m.height > 0
  ) {
    const shape: TooltipShape = m.shape === "pill" ? "pill" : "card";
    return { tag: VIEW_TAG, kind: "size", cardId: m.cardId, seq: m.seq, width: m.width, height: m.height, shape };
  }
  return null;
}

/** Tab status snapshot returned by content script to popup. */
export interface TabWatchStatus {
  readonly site: WatchSite;
  readonly activePackKey: string | null;
  readonly activePackName: string | null;
  readonly state: "active" | "ambiguous" | "idle";
  readonly reason: string;
  readonly matchingPackKeys: readonly string[];
  readonly twitchCategory: string | null;
  readonly channelKey: string | null;
  readonly channelLabel: string | null;
  readonly tabOverride: string | null;
  readonly rememberedPackKey: string | null;
  readonly globalActivePackKey: string | null;
  readonly twitchAutoMatch: boolean;
}

/** Internal messages handled by background service worker or content script. */
export type InternalMessage =
  | { readonly type: "open-manager"; readonly installUrl?: string }
  | { readonly type: "open-install-url"; readonly url: string }
  | { readonly type: "open-toy-table" }
  | { readonly type: "packs-changed"; readonly removedPackKey?: string }
  | { readonly type: "get-tab-status" }
  | { readonly type: "set-tab-pack"; readonly packKey: string | null; readonly globalActivePackKey?: string | null }
  | { readonly type: "list-matchable-packs" };

/** External messages allowed strictly from https://tabletop.cv/* via externally_connectable. */
export type ExternalSiteMessage =
  | { readonly type: "ping" }
  | { readonly type: "install-pack"; readonly url: string };

export function parseExternalSiteMessage(data: unknown): ExternalSiteMessage | null {
  if (typeof data !== "object" || data === null) return null;
  const m = data as Record<string, unknown>;
  if (m.type === "ping") return { type: "ping" };
  if (m.type === "install-pack" && typeof m.url === "string" && m.url.trim().length > 0 && m.url.length <= 2048) {
    return { type: "install-pack", url: m.url.trim() };
  }
  return null;
}
