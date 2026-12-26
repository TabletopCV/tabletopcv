// SPDX-License-Identifier: Apache-2.0

import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { defineConfig } from "vitest/config";

const root = fileURLToPath(new URL(".", import.meta.url));
const browserRoot = resolve(root, "../browser");

export default defineConfig({
  resolve: {
    alias: {
      "@tabletopcv/pack": resolve(browserRoot, "src/pack.ts"),
      "@tabletopcv/preprocess": resolve(browserRoot, "src/preprocess.ts"),
      "@tabletopcv/providers": resolve(browserRoot, "src/providers.ts"),
      "@tabletopcv/release": resolve(browserRoot, "src/release.ts"),
      "@cardvision/host-content": resolve(browserRoot, "dist/host-content.js"),
      "@cardvision/host-compute": resolve(browserRoot, "dist/host-compute.js"),
      "@cardvision/host-settings": resolve(browserRoot, "dist/host-settings.js"),
    },
  },
  test: {
    include: ["tests/**/*.test.ts"],
    environment: "node",
  },
});
