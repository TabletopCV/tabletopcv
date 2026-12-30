// SPDX-License-Identifier: Apache-2.0
// TabletopCV Mode A v0.1 ProductConfig passed into the shared Push Host v2 realms.

import type { ProductConfig } from "@cardvision/host-settings";

import { EXT_NAME, EXT_TAG } from "./constants.js";

export function makeProductConfig(computePath = "compute.html", viewPath = "view.html"): ProductConfig {
  return {
    tag: EXT_TAG,
    name: EXT_NAME,
    sites: { youtube: true, twitch: true },
    dev: false,
    frames: {
      compute: computePath,
      view: viewPath,
    },
    outline: {
      edgeColor: "#c4b5fd",
      glowColor: "rgba(196, 181, 253, 0.55)",
    },
    capabilities: {
      geometricStage: false,
      spatialStage: true,
      focusOnly: true,
    },
  };
}
