// SPDX-License-Identifier: Apache-2.0
// Which ONNX Runtime Web entry a build bundles. src/ort.ts imports `onnxruntime-web/all`: WebGPU
// and WebAssembly, in one WebAssembly file (ort-wasm-simd-threaded.jsep.wasm). The esbuild plugins
// here swap it for:
//   - `onnxruntime-web/jspi` (ort-wasm-simd-threaded.jspi.wasm, ~15 MiB): native W3C JSPI WebGPU
//     + CPU WebAssembly without Emscripten Asyncify (Chrome 137+, Firefox 153+);
//   - `onnxruntime-web/wasm` (ort-wasm-simd-threaded.wasm, ~13 MiB): WebAssembly only, for hosts
//     with a per-file limit or browsers without JSPI (e.g. Firefox 140–152).
// The same source is built all three ways; nothing in src/ changes.

/** The runtimes a build can bundle: the default (`all`), JSPI (`jspi`), and WebAssembly only (`wasm`). */
export const RUNTIMES = ["all", "jspi", "wasm"];

const JSPI = "onnxruntime-web/jspi";
const WASM = "onnxruntime-web/wasm";

function makeOrtSwapPlugin(name, specifier, filesModule, tag) {
  return {
    name,
    setup(build) {
      build.onResolve({ filter: /^onnxruntime-web\/all$/ }, async (args) => {
        if (args.pluginData?.[tag]) return undefined;
        const resolved = await build.resolve(specifier, { kind: args.kind, importer: args.importer, resolveDir: args.resolveDir, pluginData: { [tag]: true } });
        if (resolved.errors.length > 0) return { errors: resolved.errors };
        return { path: resolved.path, external: resolved.external, namespace: resolved.namespace, sideEffects: resolved.sideEffects };
      });
      build.onResolve({ filter: /^\.\/ort-wasm-files\.js$/ }, async (args) => {
        if (args.pluginData?.[`${tag}Files`]) return undefined;
        const resolved = await build.resolve(filesModule, {
          kind: args.kind,
          importer: args.importer,
          resolveDir: args.resolveDir,
          pluginData: { [`${tag}Files`]: true },
        });
        if (resolved.errors.length > 0) return { errors: resolved.errors };
        return { path: resolved.path, external: resolved.external, namespace: resolved.namespace, sideEffects: resolved.sideEffects };
      });
    },
  };
}

/** An esbuild plugin that resolves `onnxruntime-web/all` as `onnxruntime-web/jspi` and swaps
 *  `ort-wasm-files.js` to the JSPI filename pair. */
export const jspiOrt = makeOrtSwapPlugin("cardvision-jspi-ort", JSPI, "./ort-wasm-files-jspi.ts", "jspi");

/** An esbuild plugin that resolves `onnxruntime-web/all` as `onnxruntime-web/wasm` and swaps
 *  `ort-wasm-files.js` to the WebAssembly-only filename pair (bundled or external, as the build says). */
export const wasmOnlyOrt = makeOrtSwapPlugin("cardvision-wasm-only-ort", WASM, "./ort-wasm-files-wasm.ts", "wasmOnly");

/** The esbuild plugins for a runtime: none for the default, or the matching swap for `jspi`/`wasm`. */
export function pluginsFor(runtime) {
  if (!RUNTIMES.includes(runtime)) throw new Error(`runtime must be one of ${RUNTIMES.join(", ")}, not "${runtime}"`);
  if (runtime === "jspi") return [jspiOrt];
  if (runtime === "wasm") return [wasmOnlyOrt];
  return [];
}
