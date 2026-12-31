// SPDX-License-Identifier: Apache-2.0
// Fetch and SHA-256-verify the pinned universal v0.25.0 ONNX weights into a gitignored folder
// (default: extension/dist-cache/weights). Mirrors cardvision/release_assets.py pins exactly.

import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, renameSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

export const RELEASE_TAG = "v0.25.0";
export const BASE_URL = "https://github.com/TabletopCV/tabletopcv/releases/download/v0.25.0/";

export const WEIGHT_PINS = Object.freeze([
  Object.freeze({
    role: "recognizer",
    name: "universal_dinov2_s_spatial.onnx",
    bytes: 22331558,
    sha256: "705cf597f61d9723bd7d7271cd9834b684119fbf9d1bd318743b1eb6fe4391f8",
  }),
  Object.freeze({
    role: "detector-s",
    name: "yolox_s_quad_v33_960x544-int8w.onnx",
    bytes: 9117668,
    sha256: "6900232caf0525293bbd6560b6d41ac6beb04a42c2a7a60eea12f778fdc2219b",
  }),
  Object.freeze({
    role: "detector-nano",
    name: "yolox_nano_quad_v3_640x384-fp16w.onnx",
    bytes: 1927509,
    sha256: "6964140bbabac250b97b87d1cd62c488749675505de6a0f70bc63bac09b797ae",
  }),
]);

export function sha256File(path) {
  return createHash("sha256").update(readFileSync(path)).digest("hex");
}

/** Verify every pinned v0.25.0 ONNX file inside `dir`. Returns an array of mismatch errors. */
export function verifyPinnedWeightsDir(dir) {
  const errors = [];
  for (const pin of WEIGHT_PINS) {
    const file = join(dir, pin.name);
    if (!existsSync(file)) {
      errors.push(`missing ${pin.name} in ${dir}`);
      continue;
    }
    const size = statSync(file).size;
    if (size !== pin.bytes) {
      errors.push(`${pin.name}: size ${size} != expected ${pin.bytes}`);
      continue;
    }
    const actual = sha256File(file);
    if (actual !== pin.sha256) {
      errors.push(`${pin.name}: sha256 ${actual} != expected ${pin.sha256}`);
    }
  }
  return errors;
}

async function downloadOne(pin, outDir, fetchImpl) {
  const dst = join(outDir, pin.name);
  if (existsSync(dst)) {
    const size = statSync(dst).size;
    if (size === pin.bytes && sha256File(dst) === pin.sha256) {
      console.log(`  ${pin.name}: cached ok (${pin.bytes} bytes)`);
      return;
    }
  }
  const url = `${BASE_URL}${pin.name}`;
  console.log(`  downloading ${url} (${pin.bytes} bytes)...`);
  const resp = await fetchImpl(url, { redirect: "follow" });
  if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
  const finalUrl = resp.url || url;
  if (!finalUrl.startsWith("https://")) throw new Error(`refused non-HTTPS redirect ${finalUrl}`);

  const buf = Buffer.from(await resp.arrayBuffer());
  if (buf.byteLength !== pin.bytes) {
    throw new Error(`${pin.name}: downloaded ${buf.byteLength} bytes, expected ${pin.bytes}`);
  }
  const actual = createHash("sha256").update(buf).digest("hex");
  if (actual !== pin.sha256) {
    throw new Error(`${pin.name}: sha256 ${actual} != expected ${pin.sha256}`);
  }
  const tmp = `${dst}.tmp-${process.pid}`;
  writeFileSync(tmp, buf);
  try {
    renameSync(tmp, dst);
  } catch (err) {
    try {
      unlinkSync(tmp);
    } catch {
      // ignore
    }
    throw err;
  }
  console.log(`  ${pin.name}: ok (${pin.bytes} bytes, sha256 verified)`);
}

export async function fetchPinnedWeights(outDir, { fetchImpl = fetch } = {}) {
  mkdirSync(outDir, { recursive: true });
  const totalBytes = WEIGHT_PINS.reduce((sum, p) => sum + p.bytes, 0);
  console.log(`Fetching TabletopCV ${RELEASE_TAG} universal weights (${(totalBytes / 1048576).toFixed(2)} MiB) from ${BASE_URL} -> ${outDir}`);
  for (const pin of WEIGHT_PINS) {
    await downloadOne(pin, outDir, fetchImpl);
  }
  const errors = verifyPinnedWeightsDir(outDir);
  if (errors.length > 0) throw new Error(errors.join("; "));
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const extRoot = fileURLToPath(new URL("..", import.meta.url));
  const { values } = parseArgs({
    options: {
      out: { type: "string", default: join(extRoot, "dist-cache", "weights") },
      list: { type: "boolean", default: false },
      "check-only": { type: "boolean", default: false },
    },
  });
  const outDir = resolve(values.out);
  if (values.list) {
    for (const pin of WEIGHT_PINS) {
      console.log(`${pin.role}\t${pin.name}\t${pin.bytes}\t${pin.sha256}\t${BASE_URL}${pin.name}`);
    }
    process.exit(0);
  }
  if (values["check-only"]) {
    const errs = verifyPinnedWeightsDir(outDir);
    if (errs.length > 0) {
      for (const e of errs) console.error(`ERROR: ${e}`);
      process.exit(1);
    }
    console.log(`All ${WEIGHT_PINS.length} pinned ${RELEASE_TAG} weights verified in ${outDir}`);
    process.exit(0);
  }
  await fetchPinnedWeights(outDir);
}
