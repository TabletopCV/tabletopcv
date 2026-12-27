// SPDX-License-Identifier: Apache-2.0
// The ONNX Runtime WebAssembly pair loaded by the `--runtime jspi` build: native W3C JSPI
// (`WebAssembly.Suspending`) WebGPU + CPU WebAssembly, without Emscripten Asyncify. Swapped in by
// scripts/ort-entry.mjs so the JSPI bundle contains no `jsep` or `asyncify` references.

export const ORT_WASM_FILES = {
  mjs: "ort-wasm-simd-threaded.jspi.mjs",
  wasm: "ort-wasm-simd-threaded.jspi.wasm",
} as const;
