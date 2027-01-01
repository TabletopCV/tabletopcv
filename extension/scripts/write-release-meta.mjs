// SPDX-License-Identifier: Apache-2.0
// Write a version-1 vendor-manifest JSON describing this repository's own toolkit version,
// commit SHA, and ONNX Runtime Web version for `store-upload.mjs check --record-out`.

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

const extRoot = fileURLToPath(new URL("..", import.meta.url));
const repoRoot = resolve(extRoot, "..");

const HEX40 = /^[0-9a-f]{40}$/;

export function readToolkitVersion(rootDir = repoRoot) {
  const pyproject = readFileSync(resolve(rootDir, "pyproject.toml"), "utf-8");
  let inProject = false;
  for (const rawLine of pyproject.split(/\r?\n/)) {
    const line = rawLine.replace(/#.*$/, "").trim();
    if (line === "") continue;
    if (line.startsWith("[")) {
      inProject = line === "[project]";
      continue;
    }
    if (inProject) {
      const match = /^version\s*=\s*"([^"]+)"$/.exec(line);
      if (match?.[1]) return match[1];
    }
  }
  throw new Error("Could not find [project] version in pyproject.toml");
}

export function readOrtVersion(rootDir = repoRoot) {
  const pkg = JSON.parse(readFileSync(resolve(rootDir, "browser", "package.json"), "utf-8"));
  const raw = pkg?.dependencies?.["onnxruntime-web"] ?? pkg?.devDependencies?.["onnxruntime-web"];
  if (typeof raw !== "string" || raw.trim() === "") {
    throw new Error("Could not find onnxruntime-web version in browser/package.json");
  }
  return raw.replace(/^[~^]/, "");
}

export function buildReleaseVendorMeta({ commit, rootDir = repoRoot }) {
  if (!HEX40.test(commit)) {
    throw new Error(`--commit must be a full 40-character lowercase hex SHA (got ${JSON.stringify(commit)})`);
  }
  return {
    schemaVersion: 1,
    toolkit: {
      version: readToolkitVersion(rootDir),
      commit,
    },
    ort: {
      version: readOrtVersion(rootDir),
    },
  };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const { values } = parseArgs({
    options: {
      commit: { type: "string" },
      out: { type: "string" },
    },
  });
  if (!values.commit || !values.out) {
    console.error("usage: node scripts/write-release-meta.mjs --commit <40-hex-sha> --out <file.json>");
    process.exit(2);
  }
  const meta = buildReleaseVendorMeta({ commit: values.commit });
  const outPath = resolve(values.out);
  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, `${JSON.stringify(meta, null, 2)}\n`);
}
