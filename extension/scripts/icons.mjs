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

/** Clean fanned-cards + bold reticle TabletopCV mark in Palette #1 (obsidian, violet, warm white). */
export function iconSvgMarkup() {
  return [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="128" height="128">',
    '  <rect width="128" height="128" rx="28" fill="#0e0d14"/>',
    '  <g transform="translate(50 64) rotate(-14)">',
    '    <rect x="-28" y="-42" width="56" height="84" rx="10" fill="#8b5cf6"/>',
    "  </g>",
    '  <g transform="translate(72 67) rotate(11)">',
    '    <rect x="-32" y="-46" width="64" height="92" rx="13" fill="#0e0d14"/>',
    '    <rect x="-28" y="-42" width="56" height="84" rx="10" fill="#f7f4fa"/>',
    '    <path d="M-17 -13 V-24 H-6 M6 -24 H17 V-13 M-17 13 V24 H-6 M6 24 H17 V13" fill="none" stroke="#14121b" stroke-width="6.5" stroke-linecap="square" stroke-linejoin="miter"/>',
    '    <rect x="-8" y="-8" width="16" height="16" rx="1.5" fill="#7c3aed"/>',
    "  </g>",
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
