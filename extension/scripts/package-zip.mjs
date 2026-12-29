// SPDX-License-Identifier: Apache-2.0
// Package a verified store build of TabletopCV Chrome Mode A v0.1 into a Chrome Web Store ZIP
// using browser/dist/node/package-zip.mjs. Refuses stand-in builds or missing/unverified weights.

import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, statSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

import { verifyModeAManifest } from "./build.mjs";
import { verifyPinnedWeightsDir } from "./fetch-weights.mjs";

const extRoot = fileURLToPath(new URL("..", import.meta.url));
const browserPackZip = resolve(extRoot, "../browser/dist/node/package-zip.mjs");

const { values } = parseArgs({
  options: {
    dist: { type: "string", default: join(extRoot, "dist") },
    out: { type: "string", default: join(extRoot, "dist-cache") },
    "allow-standin": { type: "boolean", default: false },
  },
});

const distDir = resolve(values.dist);
const outDir = resolve(values.out);

if (!existsSync(join(distDir, "manifest.json"))) {
  console.error(`package-zip: ${distDir}/manifest.json missing — run build first`);
  process.exit(1);
}
if (!existsSync(browserPackZip)) {
  console.error(`package-zip: ${browserPackZip} missing — run 'npm run build' in browser/ first`);
  process.exit(1);
}

const manifest = JSON.parse(readFileSync(join(distDir, "manifest.json"), "utf-8"));
const manifestErrors = verifyModeAManifest(manifest);
if (manifestErrors.length > 0) {
  console.error(`package-zip: manifest check failed:\n  - ${manifestErrors.join("\n  - ")}`);
  process.exit(1);
}

const modelsMeta = JSON.parse(readFileSync(join(distDir, "weights", "models.json"), "utf-8"));
if (modelsMeta.standin && !values["allow-standin"]) {
  console.error("package-zip: refusing to package a stand-in build for store upload (run 'npm run build:store' with pinned v0.24.0 weights)");
  process.exit(1);
}
if (!modelsMeta.standin) {
  const weightErrors = verifyPinnedWeightsDir(join(distDir, "weights"));
  if (weightErrors.length > 0) {
    console.error(`package-zip: weight verification failed:\n  - ${weightErrors.join("\n  - ")}`);
    process.exit(1);
  }
}

mkdirSync(outDir, { recursive: true });
const zipPath = execFileSync(
  process.execPath,
  [browserPackZip, "--dist", distDir, "--package-name", "tabletopcv-mode-a", "--out", outDir],
  { encoding: "utf-8" },
).trim();
const bytes = statSync(zipPath).size;
console.log(`packaged ${zipPath} (${(bytes / 1048576).toFixed(2)} MiB)`);
