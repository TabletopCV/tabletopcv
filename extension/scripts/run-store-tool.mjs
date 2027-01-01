// SPDX-License-Identifier: Apache-2.0
// Zero-dependency Node 24 runner for checked-in TypeScript store tools under browser/node/.
// Maps relative `./*.js` ESM imports inside browser/node/ to sibling `.ts` sources so privileged
// workflow jobs (store upload, release-assets, extension-release, store-status) execute immutable
// git-checked-out source directly with zero `npm ci` and zero artifact code execution.

import { existsSync } from "node:fs";
import { registerHooks } from "node:module";
import { dirname, relative, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const extRoot = fileURLToPath(new URL("..", import.meta.url));
const repoRoot = resolve(extRoot, "..");
const browserNodeDir = resolve(repoRoot, "browser", "node");

const ALLOWED_TOOLS = new Map([
  ["store-upload", resolve(browserNodeDir, "store-upload.ts")],
  ["release-decide", resolve(browserNodeDir, "release-decide.ts")],
]);

function isInside(childPath, parentDir) {
  const rel = relative(parentDir, childPath);
  return rel !== "" && !rel.startsWith("..") && !rel.startsWith("/");
}

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.startsWith(".") && specifier.endsWith(".js") && context.parentURL?.startsWith("file:")) {
      const parentFile = fileURLToPath(context.parentURL);
      if (isInside(parentFile, browserNodeDir)) {
        const tsCandidate = resolve(dirname(parentFile), `${specifier.slice(0, -3)}.ts`);
        if (isInside(tsCandidate, browserNodeDir) && existsSync(tsCandidate)) {
          return nextResolve(pathToFileURL(tsCandidate).href, context);
        }
      }
    }
    return nextResolve(specifier, context);
  },
});

export async function runStoreTool(toolName, args) {
  const entry = ALLOWED_TOOLS.get(toolName);
  if (!entry) {
    throw new Error(`Unknown store tool ${JSON.stringify(toolName)} (expected store-upload or release-decide)`);
  }
  const mod = await import(pathToFileURL(entry).href);
  if (typeof mod.main !== "function") {
    throw new Error(`Store tool ${toolName} does not export main()`);
  }
  return await mod.main(args);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [toolName, ...toolArgs] = process.argv.slice(2);
  if (!toolName || !ALLOWED_TOOLS.has(toolName)) {
    console.error("usage: node extension/scripts/run-store-tool.mjs <store-upload|release-decide> [args...]");
    process.exit(2);
  }
  const code = await runStoreTool(toolName, toolArgs);
  process.exit(typeof code === "number" ? code : 0);
}
