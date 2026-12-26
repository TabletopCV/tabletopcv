// SPDX-License-Identifier: Apache-2.0
// Generate extension PNG icons at build time from a vector SVG string using @resvg/resvg-wasm.
// No .png or .svg files are committed to git (no-binaries.yml compliant).

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";

import { initWasm, Resvg } from "@resvg/resvg-wasm";

export const ICON_SIZES = Object.freeze([16, 32, 48, 128]);

let wasmReady = false;

async function ensureWasm() {
  if (wasmReady) return;
  const require = createRequire(import.meta.url);
  const wasmPath = require.resolve("@resvg/resvg-wasm/index_bg.wasm");
  await initWasm(readFileSync(wasmPath));
  wasmReady = true;
}

/** Holo Violet + Rose TabletopCV card-reticle mark (pure vector shapes, no fonts needed). */
export function iconSvgMarkup() {
  return [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="128" height="128">',
    "  <defs>",
    '    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">',
    '      <stop offset="0%" stop-color="#171521"/>',
    '      <stop offset="100%" stop-color="#0e0d14"/>',
    "    </linearGradient>",
    '    <linearGradient id="card" x1="0" y1="0" x2="1" y2="1">',
    '      <stop offset="0%" stop-color="#c4b5fd"/>',
    '      <stop offset="55%" stop-color="#7c3aed"/>',
    '      <stop offset="100%" stop-color="#ff6b9d"/>',
    "    </linearGradient>",
    "  </defs>",
    '  <rect x="4" y="4" width="120" height="120" rx="26" fill="url(#bg)" stroke="#5b21b6" stroke-width="4"/>',
    '  <rect x="33" y="20" width="62" height="88" rx="9" fill="#1e1b2e" stroke="url(#card)" stroke-width="6"/>',
    '  <rect x="43" y="31" width="42" height="30" rx="4" fill="#2c2547" stroke="#c4b5fd" stroke-width="2.5"/>',
    '  <circle cx="64" cy="46" r="9" fill="none" stroke="#ff6b9d" stroke-width="3.5"/>',
    '  <circle cx="64" cy="46" r="3" fill="#c4b5fd"/>',
    '  <path d="M22 36 V22 H36 M92 22 H106 V36 M22 92 V106 H36 M92 106 H106 V92" fill="none" stroke="#c4b5fd" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>',
    '  <rect x="44" y="72" width="40" height="6" rx="3" fill="#c4b5fd" opacity="0.85"/>',
    '  <rect x="44" y="84" width="28" height="6" rx="3" fill="#ff6b9d" opacity="0.9"/>',
    "</svg>",
  ].join("\n");
}

export async function generateIcons(outDir) {
  await ensureWasm();
  mkdirSync(outDir, { recursive: true });
  const svg = iconSvgMarkup();
  const written = [];
  for (const size of ICON_SIZES) {
    const resvg = new Resvg(svg, { fitTo: { mode: "width", value: size } });
    const rendered = resvg.render();
    const png = rendered.asPng();
    rendered.free();
    resvg.free();
    const outFile = join(outDir, `icon${size}.png`);
    writeFileSync(outFile, png);
    written.push({ size, file: outFile, bytes: png.byteLength });
  }
  return written;
}
