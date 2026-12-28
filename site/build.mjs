// SPDX-License-Identifier: Apache-2.0
// Build the complete https://tabletop.cv Cloudflare Workers Static Assets bundle into `site/dist/`:
//   /             — TabletopCV showcase landing page (`site/public/`, Holo Violet + Rose brand palette)
//   /packs/       — Portable Game Pack v1 directory & 1-command CLI workflow (`site/public/packs/`)
//   /packs/toy/   — Verified Apache-2.0 synthetic Toy Game Pack v1 derived from `--toy` (CORS `*`)
//   /privacy/     — Privacy policy for tabletop.cv and the local-only Chrome extension (`site/public/privacy/`)
//   /docs/        — Native static docs compiled from `docs/*.md` with build-time Mermaid SVGs & search
//   /brand.css    — Shared brand tokens, self-hosted variable @font-face rules, and top nav bar
//   /fonts/*      — Self-hosted Latin variable .woff2 fonts (Bricolage Grotesque, Inter, Martian Mono)
//   /demo/        — Hosted dual-tier WebGPU/WASM hover demo (One Piece first, Local, Toy practice)
//   /inspect/     — Hosted Vision Debug Inspector (4-corner quads, hands, BoardGraph, local spatial)
//   /media/*      — Optional deploy-time real match stills, card art thumbs, and 0:36 Hero Reel (--media)
//   /lib/         — Shared ONNX Runtime Web JS loader (and <=25 MiB binaries)
//   /_chunks/     — <14 MiB chunks + manifest for >25 MiB `ort-wasm-simd-threaded.jsep.wasm`
//                   streamed as a single byte-identical `application/wasm` response by `worker/index.ts`
//   /notices.txt  — Generated third-party license notices (ORT + Google + long.js + SIL OFL 1.1 fonts)
//   /favicon.svg  — Generated lock-on brand mark (no non-banner .svg committed in git)
//   /og-image.png — Generated 1200x630 Open Graph card via @resvg/resvg-wasm (no .png in git)
//
// Usage:
//   node site/build.mjs --toy /tmp/tabletopcv-toy [--media DIR] [--out site/dist]

import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join, relative, resolve, sep } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { buildDocs } from "./docs-build.mjs";

const siteRoot = fileURLToPath(new URL(".", import.meta.url));
const repoRoot = dirname(siteRoot);
const browserRoot = join(repoRoot, "browser");
const publicDir = join(siteRoot, "public");

// Cloudflare Workers Static Assets hard limit is 25 MiB per file; split above 20 MiB to keep margin.
export const CLOUDFLARE_MAX_ASSET_BYTES = 25 * 1024 * 1024;
const SPLIT_THRESHOLD_BYTES = 20 * 1024 * 1024;
const MAX_CHUNK_BYTES = 14 * 1024 * 1024;

const TOY_PACK_BASE_URL = "https://tabletop.cv/packs/toy/";
const UNIVERSAL_MODEL_PROFILE = "universal-v0.20";
const UNIVERSAL_RECOGNIZER_ID = "universal-dinov2-s-spatial";
const UNIVERSAL_DIM = 256;
const CVBANK_V1_MAGIC = Buffer.from([0x43, 0x56, 0x42, 0x41, 0x4e, 0x4b, 0x00, 0x01]);
const FP16_ONE = 0x3c00;

const FAVICON_SVG = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" role="img" aria-label="TabletopCV"><title>TabletopCV</title><rect width="64" height="64" rx="14" fill="#14121B"/><path d="M22 12 48 17 43 53 14 46Z" fill="#C4B5FD" stroke="#C4B5FD" stroke-width="5" stroke-linejoin="round"/><g fill="#F7F4FA" stroke="#14121B" stroke-width="2.5"><circle cx="22" cy="12" r="5"/><circle cx="48" cy="17" r="5"/><circle cx="43" cy="53" r="5"/><circle cx="14" cy="46" r="5"/></g></svg>\n`;

const FONT_ASSETS = [
  {
    pkg: "@fontsource-variable/bricolage-grotesque",
    label: "Bricolage Grotesque (Variable, SIL OFL 1.1)",
    file: "bricolage-grotesque-latin-opsz-normal.woff2",
  },
  {
    pkg: "@fontsource-variable/inter",
    label: "Inter (Variable, SIL OFL 1.1)",
    file: "inter-latin-wght-normal.woff2",
  },
  {
    pkg: "@fontsource-variable/martian-mono",
    label: "Martian Mono (Variable, SIL OFL 1.1)",
    file: "martian-mono-latin-wght-normal.woff2",
  },
];

let resvgInitPromise = null;

function adaptiveBrandHeader(activeRoute, repoUrl) {
  const demoCurrent = activeRoute === "demo" ? ' aria-current="page"' : "";
  const studioCurrent = activeRoute === "studio" ? ' aria-current="page"' : "";
  return `<header class="tcv-header">
  <div class="tcv-header-inner">
    <a class="tcv-brand" href="/" aria-label="TabletopCV home">
      <svg viewBox="0 0 64 64" aria-hidden="true">
        <rect class="tcv-mark-tile" width="64" height="64" rx="14" fill="#14121B"/>
        <path d="M22 12 48 17 43 53 14 46Z" fill="#C4B5FD" stroke="#C4B5FD" stroke-width="5" stroke-linejoin="round"/>
        <g fill="#F7F4FA" stroke="#14121B" stroke-width="2.5">
          <circle cx="22" cy="12" r="5"/><circle cx="48" cy="17" r="5"/><circle cx="43" cy="53" r="5"/><circle cx="14" cy="46" r="5"/>
        </g>
      </svg>
      <span>tabletop<i class="tcv-node" aria-hidden="true"></i>cv</span>
    </a>
    <nav class="tcv-nav" aria-label="Primary">
      <a href="/demo/"${demoCurrent}>Demo</a>
      <a href="/studio/"${studioCurrent}>Studio</a>
      <a href="/docs/">Docs</a>
      <a href="${repoUrl}" target="_blank" rel="noopener noreferrer">GitHub</a>
      <button type="button" class="tcv-theme-toggle" id="theme-toggle">
        <span class="theme-opt-dark">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8Z"/></svg>
          <span class="visually-hidden">Switch to dark theme</span>
        </span>
        <span class="theme-opt-light">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M4.93 19.07l1.41-1.41m11.32-11.32 1.41-1.41"/></svg>
          <span class="visually-hidden">Switch to light theme</span>
        </span>
      </button>
    </nav>
  </div>
</header>`;
}

function replaceOnce(html, needle, replacement, label) {
  const idx = html.indexOf(needle);
  if (idx < 0 || html.indexOf(needle, idx + 1) >= 0) {
    throw new Error(`${label}: expected exactly one occurrence of ${JSON.stringify(needle)}`);
  }
  return html.slice(0, idx) + replacement + html.slice(idx + needle.length);
}

function escapeAttr(text) {
  return text.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function walkFiles(dir) {
  const out = [];
  const visit = (cur) => {
    for (const entry of readdirSync(cur, { withFileTypes: true })) {
      const full = join(cur, entry.name);
      if (entry.isDirectory()) visit(full);
      else out.push({ full, rel: relative(dir, full).split(sep).join("/"), bytes: statSync(full).size });
    }
  };
  visit(dir);
  return out.sort((a, b) => (a.rel < b.rel ? -1 : 1));
}

function buildOgSvg() {
  // Reuse the exact Bricolage Grotesque vector glyph paths from .github/banner.svg so og-image.png
  // renders crisply on every OS with loadSystemFonts: false and zero committed binary assets.
  const banner = readFileSync(join(repoRoot, ".github", "banner.svg"), "utf-8");
  const pathTags = banner.match(/<path transform="translate\((?:150 176|458\.758 176|66 240)\)[^>]+\/>/g);
  if (!pathTags || pathTags.length !== 3) {
    throw new Error(".github/banner.svg: expected 3 vector typography paths for og-image.png generation");
  }
  const [wordLeft, wordRight, tagline] = pathTags;
  return `<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630">
<defs>
<radialGradient id="og-violet" cx="560" cy="40" r="480" gradientUnits="userSpaceOnUse">
  <stop offset="0" stop-color="#A78BFA" stop-opacity="0.38"/><stop offset="1" stop-color="#A78BFA" stop-opacity="0"/>
</radialGradient>
<radialGradient id="og-rose" cx="30" cy="600" r="440" gradientUnits="userSpaceOnUse">
  <stop offset="0" stop-color="#FF6B9D" stop-opacity="0.26"/><stop offset="1" stop-color="#FF6B9D" stop-opacity="0"/>
</radialGradient>
<pattern id="og-hatch" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
  <rect width="10" height="10" fill="#08070C" fill-opacity="0.55"/>
  <rect width="3.5" height="10" fill="#FF6B9D" fill-opacity="0.58"/>
</pattern>
</defs>
<rect width="1200" height="630" fill="#0E0D14"/>
<g fill="none" stroke="#F7F4FA" stroke-opacity="0.08" stroke-width="1.5">
  <rect x="615" y="64" width="540" height="502" rx="22"/>
  <path d="M615 470H1155"/>
</g>
<path d="M0 0H602L546 630H0Z" fill="#F7F4FA"/>
<path d="M0 0H602L546 630H0Z" fill="url(#og-violet)"/>
<path d="M0 0H602L546 630H0Z" fill="url(#og-rose)"/>

<!-- Left paper typography: brand mark + wordmark + tagline (exact vector outlines) -->
<g transform="translate(0 126)">
  <g transform="translate(64 124)">
    <rect width="64" height="64" rx="14" fill="#14121B"/>
    <path d="M22 12 48 17 43 53 14 46Z" fill="#C4B5FD" stroke="#C4B5FD" stroke-width="5" stroke-linejoin="round"/>
    <g fill="#F7F4FA" stroke="#14121B" stroke-width="2.5">
      <circle cx="22" cy="12" r="5"/><circle cx="48" cy="17" r="5"/><circle cx="43" cy="53" r="5"/><circle cx="14" cy="46" r="5"/>
    </g>
  </g>
  ${wordLeft}
  <circle cx="443.8" cy="167.5" r="8.5" fill="#C4B5FD" stroke="#14121B" stroke-width="3.5"/>
  ${wordRight}
  ${tagline}
</g>

<!-- Right dark camera stage: 3 tilted cards with 4-corner quads, heavy top edge, and hand hatch -->
<g transform="translate(18 118) scale(0.92)">
  <g transform="translate(742 222) rotate(-8)">
    <rect x="-71.5" y="-100" width="143" height="200" rx="7" fill="#ECE6F2"/>
    <rect x="-62.5" y="-91" width="125" height="182" rx="3" fill="none" stroke="#14121B" stroke-opacity="0.22" stroke-width="1.5"/>
    <circle cx="0" cy="-22" r="34" fill="#14121B" fill-opacity="0.78"/>
    <rect x="-50" y="38" width="100" height="7" rx="3.5" fill="#14121B" fill-opacity="0.5"/>
    <rect x="-50" y="54" width="64" height="7" rx="3.5" fill="#14121B" fill-opacity="0.28"/>
  </g>
  <g transform="translate(918 238) rotate(3)">
    <rect x="-71.5" y="-100" width="143" height="200" rx="7" fill="#ECE6F2"/>
    <rect x="-62.5" y="-91" width="125" height="182" rx="3" fill="none" stroke="#14121B" stroke-opacity="0.22" stroke-width="1.5"/>
    <path d="M-44 14 0 -62 44 14Z" fill="#14121B" fill-opacity="0.78"/>
    <rect x="-50" y="38" width="100" height="7" rx="3.5" fill="#14121B" fill-opacity="0.5"/>
    <rect x="-50" y="54" width="64" height="7" rx="3.5" fill="#14121B" fill-opacity="0.28"/>
  </g>
  <g transform="translate(1112 196) rotate(6)">
    <rect x="-100" y="-71.5" width="200" height="143" rx="7" fill="#ECE6F2"/>
    <rect x="-91" y="-62.5" width="182" height="125" rx="3" fill="none" stroke="#14121B" stroke-opacity="0.22" stroke-width="1.5"/>
    <rect x="-78" y="-46" width="92" height="13" rx="2" fill="#14121B" fill-opacity="0.78"/>
    <rect x="-78" y="-23" width="92" height="13" rx="2" fill="#14121B" fill-opacity="0.78"/>
    <rect x="-78" y="0" width="92" height="13" rx="2" fill="#14121B" fill-opacity="0.78"/>
    <rect x="-78" y="23" width="92" height="13" rx="2" fill="#14121B" fill-opacity="0.78"/>
    <rect x="32" y="-44" width="46" height="7" rx="3.5" fill="#14121B" fill-opacity="0.5"/>
    <rect x="32" y="-28" width="30" height="7" rx="3.5" fill="#14121B" fill-opacity="0.28"/>
  </g>
  <!-- Lock Violet quad -->
  <polygon points="657.3,132.9 798.9,113.0 826.7,311.1 685.1,331.0" fill="none" stroke="#08070C" stroke-opacity="0.78" stroke-width="8" stroke-linejoin="round"/>
  <polygon points="657.3,132.9 798.9,113.0 826.7,311.1 685.1,331.0" fill="#C4B5FD" fill-opacity="0.12" stroke="#C4B5FD" stroke-width="3.5" stroke-linejoin="round"/>
  <line x1="657.3" y1="132.9" x2="798.9" y2="113.0" stroke="#C4B5FD" stroke-width="7.5" stroke-linecap="round"/>
  <g fill="#C4B5FD" stroke="#0E0D14" stroke-width="2.5">
    <circle cx="657.3" cy="132.9" r="6"/><circle cx="798.9" cy="113.0" r="6"/><circle cx="826.7" cy="311.1" r="6"/><circle cx="685.1" cy="331.0" r="6"/>
  </g>
  <!-- Hold Rose dashed quad + hand hatch -->
  <polygon points="851.8,134.4 994.6,141.9 984.2,341.6 841.4,334.1" fill="none" stroke="#08070C" stroke-opacity="0.78" stroke-width="8" stroke-linejoin="round"/>
  <polygon points="851.8,134.4 994.6,141.9 984.2,341.6 841.4,334.1" fill="#FF6B9D" fill-opacity="0.12" stroke="#FF6B9D" stroke-width="3.5" stroke-linejoin="round" stroke-dasharray="10 6"/>
  <line x1="851.8" y1="134.4" x2="994.6" y2="141.9" stroke="#FF6B9D" stroke-width="7.5" stroke-linecap="round"/>
  <g fill="#FF6B9D" stroke="#0E0D14" stroke-width="2.5">
    <circle cx="851.8" cy="134.4" r="6"/><circle cx="994.6" cy="141.9" r="6"/><circle cx="984.2" cy="341.6" r="6"/><circle cx="841.4" cy="334.1" r="6"/>
  </g>
  <polygon points="948,262 1054,250 1094,560 962,560" fill="url(#og-hatch)" stroke="#FF6B9D" stroke-width="2.5" stroke-dasharray="6 6"/>
  <!-- Rotated Cyan quad -->
  <polygon points="1020.0,114.4 1218.9,135.3 1204.0,277.6 1005.1,256.7" fill="none" stroke="#08070C" stroke-opacity="0.78" stroke-width="8" stroke-linejoin="round"/>
  <polygon points="1020.0,114.4 1218.9,135.3 1204.0,277.6 1005.1,256.7" fill="#5CE1E6" fill-opacity="0.12" stroke="#5CE1E6" stroke-width="3.5" stroke-linejoin="round"/>
  <line x1="1218.9" y1="135.3" x2="1204.0" y2="277.6" stroke="#5CE1E6" stroke-width="7.5" stroke-linecap="round"/>
  <g fill="#5CE1E6" stroke="#0E0D14" stroke-width="2.5">
    <circle cx="1020.0" cy="114.4" r="6"/><circle cx="1218.9" cy="135.3" r="6"/><circle cx="1204.0" cy="277.6" r="6"/><circle cx="1005.1" cy="256.7" r="6"/>
  </g>
</g>
</svg>`;
}

async function renderOgPng(browserRequire) {
  const resvgPkgDir = dirname(browserRequire.resolve("@resvg/resvg-wasm"));
  const { initWasm, Resvg } = await import(pathToFileURL(join(resvgPkgDir, "index.mjs")).href);
  if (!resvgInitPromise) {
    resvgInitPromise = initWasm(readFileSync(join(resvgPkgDir, "index_bg.wasm")));
  }
  await resvgInitPromise;
  const rendered = new Resvg(buildOgSvg(), {
    fitTo: { mode: "width", value: 1200 },
    font: { loadSystemFonts: false },
  }).render();
  return rendered.asPng();
}

function copySafeMediaFile(mediaRoot, relPath, outMediaDir) {
  if (typeof relPath !== "string" || relPath.trim() === "") {
    throw new Error(`Invalid media path: ${JSON.stringify(relPath)}`);
  }
  const cleanRel = relPath.replace(/^\/+/, "");
  const srcFull = resolve(mediaRoot, cleanRel);
  const resolvedRoot = resolve(mediaRoot);
  if (!(srcFull === resolvedRoot || srcFull.startsWith(resolvedRoot + sep))) {
    throw new Error(`Media path escapes --media directory: ${relPath}`);
  }
  if (!existsSync(srcFull)) {
    throw new Error(`Missing media asset referenced by manifest.json: ${srcFull}`);
  }
  const dstFull = join(outMediaDir, cleanRel);
  mkdirSync(dirname(dstFull), { recursive: true });
  copyFileSync(srcFull, dstFull);
  return `/media/${cleanRel.split(sep).join("/")}`;
}

function bundleDeployMedia(mediaDir, out) {
  const manifestPath = join(mediaDir, "manifest.json");
  if (!existsSync(manifestPath)) {
    throw new Error(`--media ${mediaDir}: missing manifest.json`);
  }
  const raw = JSON.parse(readFileSync(manifestPath, "utf-8"));
  if (!raw || !Array.isArray(raw.games) || raw.games.length === 0) {
    throw new Error(`--media ${mediaDir}: manifest.json must include a non-empty games[] array`);
  }

  const outMediaDir = join(out, "media");
  mkdirSync(outMediaDir, { recursive: true });

  const rewritten = {
    ...(raw.reel ? { reel: copySafeMediaFile(mediaDir, raw.reel, outMediaDir) } : {}),
    ...(raw.reelPoster ? { reelPoster: copySafeMediaFile(mediaDir, raw.reelPoster, outMediaDir) } : {}),
    ...(raw.walkthrough ? { walkthrough: copySafeMediaFile(mediaDir, raw.walkthrough, outMediaDir) } : {}),
    ...(raw.walkthroughPoster ? { walkthroughPoster: copySafeMediaFile(mediaDir, raw.walkthroughPoster, outMediaDir) } : {}),
    defaultGame: typeof raw.defaultGame === "string" ? raw.defaultGame : raw.games[0].id,
    games: raw.games.map((game) => {
      const still = copySafeMediaFile(mediaDir, game.still, outMediaDir);
      const cards = (Array.isArray(game.cards) ? game.cards : []).map((card) => ({
        ...card,
        ...(card.thumb ? { thumb: copySafeMediaFile(mediaDir, card.thumb, outMediaDir) } : {}),
      }));
      return {
        ...game,
        still,
        cards,
      };
    }),
  };

  writeFileSync(join(outMediaDir, "manifest.json"), `${JSON.stringify(rewritten, null, 2)}\n`, "utf-8");

  const defaultGame = rewritten.games.find((g) => g.id === rewritten.defaultGame) ?? rewritten.games[0];
  const defaultCard = defaultGame.cards[defaultGame.defaultCard ?? 0] ?? defaultGame.cards[0] ?? null;

  const DEMO_GAME_MAP = [
    { manifestId: "riftbound", demoId: "riftbound", label: "Sample Riftbound match frame" },
    { manifestId: "onepiece", demoId: "one-piece", label: "Sample One Piece match frame" },
    { manifestId: "yugioh", demoId: "yugioh", label: "Sample Yu-Gi-Oh! match frame" },
  ];
  const demoSamples = {};
  for (const { manifestId, demoId, label } of DEMO_GAME_MAP) {
    const rawGame = raw.games.find((g) => g.id === manifestId);
    const rewrittenGame = rewritten.games.find((g) => g.id === manifestId);
    if (!rawGame || typeof rawGame.still !== "string") continue;
    const stillAbs = resolve(mediaDir, rawGame.still.replace(/^\/+/, ""));
    if (!existsSync(stillAbs)) continue;
    const thumbs = {};
    for (const card of rewrittenGame?.cards ?? []) {
      if (typeof card.cardId === "string" && typeof card.thumb === "string" && card.thumb.startsWith("/media/")) {
        thumbs[card.cardId] = card.thumb;
      }
    }
    demoSamples[demoId] = { file: stillAbs, label, thumbs };
  }
  const walkthroughMedia = rewritten.walkthrough
    ? { src: rewritten.walkthrough, poster: rewritten.walkthroughPoster ?? null }
    : null;
  return { rewritten, defaultGame, defaultCard, demoSamples, walkthroughMedia };
}

function sha256Hex(buf) {
  return createHash("sha256").update(buf).digest("hex");
}

function parseBinaryBankHeader(buf) {
  if (buf.byteLength < 12 || !buf.subarray(0, 8).equals(CVBANK_V1_MAGIC)) return null;
  const headerLen = buf.readUInt32LE(8);
  if (headerLen <= 0 || headerLen > buf.byteLength - 12) return null;
  try {
    const hdr = JSON.parse(buf.subarray(12, 12 + headerLen).toString("utf-8"));
    return hdr && typeof hdr === "object" && !Array.isArray(hdr) ? hdr : null;
  } catch {
    return null;
  }
}

function buildToyBinaryBank(cardIds, locale, dim = UNIVERSAL_DIM, modelName = UNIVERSAL_RECOGNIZER_ID) {
  const headerObj = {
    schemaVersion: 1,
    kind: "embedding-bank",
    game: "toy-game",
    locale,
    version: 1,
    model: modelName,
    dim,
    preprocessing: "dinov2_224",
    dtype: "fp16",
    cardCount: cardIds.length,
    entryCount: cardIds.length,
    cardIds,
  };
  const headerBytes = Buffer.from(JSON.stringify(headerObj), "utf-8");
  const lenBuf = Buffer.alloc(4);
  lenBuf.writeUInt32LE(headerBytes.byteLength, 0);
  const payload = Buffer.alloc(cardIds.length * dim * 2);
  for (let i = 0; i < cardIds.length; i += 1) {
    // Deterministic unit-length fp16 basis vector per synthetic card.
    const axis = i % dim;
    payload.writeUInt16LE(FP16_ONE, (i * dim + axis) * 2);
  }
  return Buffer.concat([CVBANK_V1_MAGIC, lenBuf, headerBytes, payload]);
}

function assertSafePackBasename(name, label) {
  if (typeof name !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(name) || name.includes("..")) {
    throw new Error(`Invalid pack asset filename for ${label}: ${JSON.stringify(name)}`);
  }
  return name;
}

function buildHostedToyPack({ toy, toyPackDir = null, out }) {
  const toyPackOut = join(out, "packs", "toy");
  mkdirSync(toyPackOut, { recursive: true });

  if (toyPackDir) {
    const srcManifestPath = join(toyPackDir, "tabletopcv-pack.json");
    if (!existsSync(srcManifestPath)) {
      throw new Error(`--toy-pack ${toyPackDir}: missing tabletopcv-pack.json`);
    }
    const srcManifest = JSON.parse(readFileSync(srcManifestPath, "utf-8"));
    const catName = assertSafePackBasename(srcManifest.catalog?.path ?? "catalog.json", "catalog.path");
    const bankEntry = (srcManifest.banks ?? []).find((b) => b.modelProfile === UNIVERSAL_MODEL_PROFILE) ?? srcManifest.banks?.[0];
    if (!bankEntry) {
      throw new Error(`--toy-pack ${toyPackDir}: manifest has no banks[] entry`);
    }
    const bankName = assertSafePackBasename(bankEntry.path ?? "bank.bin", "banks[0].path");
    const catBuf = readFileSync(join(toyPackDir, catName));
    const bankBuf = readFileSync(join(toyPackDir, bankName));
    writeFileSync(join(toyPackOut, catName), catBuf);
    writeFileSync(join(toyPackOut, bankName), bankBuf);

    const emittedFiles = [catName, bankName, "tabletopcv-pack.json"];
    const remoteBank = {
      modelProfile: bankEntry.modelProfile,
      recognizerId: bankEntry.recognizerId,
      dim: bankEntry.dim,
      url: `${TOY_PACK_BASE_URL}${bankName}`,
      sha256: sha256Hex(bankBuf),
      bytes: bankBuf.byteLength,
      acceptTau: bankEntry.acceptTau,
      acceptDelta: bankEntry.acceptDelta,
      rotationRetry: bankEntry.rotationRetry ?? true,
    };
    const spatialCandidate = bankEntry.spatialPath ?? (typeof bankEntry.spatialUrl === "string" ? bankEntry.spatialUrl.split("/").pop() : null);
    if (spatialCandidate) {
      const spName = assertSafePackBasename(spatialCandidate, "banks[0].spatialPath");
      const spBuf = readFileSync(join(toyPackDir, spName));
      writeFileSync(join(toyPackOut, spName), spBuf);
      remoteBank.spatialUrl = `${TOY_PACK_BASE_URL}${spName}`;
      remoteBank.spatialSha256 = sha256Hex(spBuf);
      remoteBank.spatialBytes = spBuf.byteLength;
      emittedFiles.push(spName);
    }

    const remoteManifest = {
      schemaVersion: 1,
      packId: "toy-game",
      displayName: "Toy Card Game",
      shortName: "Toy Game",
      version: srcManifest.version || `1.0.0+${remoteBank.sha256.slice(0, 8)}`,
      cardFormat: srcManifest.cardFormat || "standard",
      languages: Array.isArray(srcManifest.languages) && srcManifest.languages.length > 0 ? srcManifest.languages : ["en"],
      catalog: {
        url: `${TOY_PACK_BASE_URL}${catName}`,
        sha256: sha256Hex(catBuf),
        bytes: catBuf.byteLength,
        ...(srcManifest.catalog?.cardCount ? { cardCount: srcManifest.catalog.cardCount } : {}),
      },
      banks: [remoteBank],
      art: { mode: "namesOnly" },
      streamMatchers: { twitchCategories: [], youtubeTitlePatterns: [] },
      homepage: "https://tabletop.cv/packs/",
      license: "Apache-2.0",
    };
    writeFileSync(join(toyPackOut, "tabletopcv-pack.json"), `${JSON.stringify(remoteManifest, null, 2)}\n`, "utf-8");
    return {
      manifestUrl: `${TOY_PACK_BASE_URL}tabletopcv-pack.json`,
      packId: remoteManifest.packId,
      cardCount: remoteManifest.catalog.cardCount ?? null,
      files: emittedFiles.sort(),
    };
  }

  // Derive strictly from `--toy` (release/catalog.json + optional universal v0.20 bank.bin/spatial.bin).
  const releaseDir = existsSync(join(toy, "release")) ? join(toy, "release") : toy;
  const srcCatalogPath = join(releaseDir, "catalog.json");
  if (!existsSync(srcCatalogPath)) {
    throw new Error(`--toy ${toy}: missing catalog.json under ${releaseDir}`);
  }
  const rawCat = JSON.parse(readFileSync(srcCatalogPath, "utf-8"));
  if (!rawCat || !Array.isArray(rawCat.cards) || rawCat.cards.length === 0) {
    throw new Error(`--toy ${toy}: catalog.json must contain a non-empty cards[] array`);
  }
  const locale = typeof rawCat.locale === "string" && rawCat.locale.trim() ? rawCat.locale.trim() : "en";
  const cleanCatalog = {
    game: "toy-game",
    locale,
    ...(rawCat.identity ? { identity: rawCat.identity } : {}),
    ...(rawCat.facets ? { facets: rawCat.facets } : {}),
    cards: rawCat.cards.map((card) => ({
      id: String(card.id),
      name: String(card.name),
      ...(card.kind !== undefined ? { kind: card.kind } : {}),
      printingOf: card.printingOf ?? null,
      art: null,
      ...(card.facets !== undefined ? { facets: card.facets } : {}),
      ...(card.extra !== undefined ? { extra: card.extra } : {}),
    })),
  };
  const cardIds = cleanCatalog.cards.map((c) => c.id);
  const catalogBuf = Buffer.from(`${JSON.stringify(cleanCatalog, null, 2)}\n`, "utf-8");
  const catalogSha = sha256Hex(catalogBuf);

  // Reuse an existing universal-v0.20 binary bank inside --toy/release/ if present; otherwise emit a
  // deterministic 256-d CVBANK v1 bank for the universal-v0.20 profile.
  let bankBuf = null;
  let recognizerId = UNIVERSAL_RECOGNIZER_ID;
  let spatialBuf = null;
  const candidateBankPath = join(releaseDir, "bank.bin");
  if (existsSync(candidateBankPath)) {
    const existing = readFileSync(candidateBankPath);
    const hdr = parseBinaryBankHeader(existing);
    if (hdr && hdr.dim === UNIVERSAL_DIM && (hdr.preprocessing === "dinov2_224" || hdr.preprocessing?.id === "dinov2_224")) {
      bankBuf = existing;
      if (typeof hdr.model === "string" && hdr.model.trim()) {
        recognizerId = hdr.model.trim();
      }
      const candidateSpatial = join(releaseDir, "spatial.bin");
      if (existsSync(candidateSpatial)) {
        spatialBuf = readFileSync(candidateSpatial);
      }
    }
  }
  if (!bankBuf) {
    bankBuf = buildToyBinaryBank(cardIds, locale, UNIVERSAL_DIM, recognizerId);
  }
  const bankSha = sha256Hex(bankBuf);

  let releaseId = bankSha.slice(0, 8);
  const releaseJsonPath = join(releaseDir, "release.json");
  if (existsSync(releaseJsonPath)) {
    try {
      const rel = JSON.parse(readFileSync(releaseJsonPath, "utf-8"));
      if (typeof rel?.id === "string" && /^[A-Za-z0-9]{4,16}$/.test(rel.id)) {
        releaseId = rel.id.slice(0, 8);
      }
    } catch {
      // Fall back to bank hash prefix.
    }
  }

  writeFileSync(join(toyPackOut, "catalog.json"), catalogBuf);
  writeFileSync(join(toyPackOut, "bank.bin"), bankBuf);
  const emittedFiles = ["bank.bin", "catalog.json", "tabletopcv-pack.json"];

  const bankEntry = {
    modelProfile: UNIVERSAL_MODEL_PROFILE,
    recognizerId,
    dim: UNIVERSAL_DIM,
    url: `${TOY_PACK_BASE_URL}bank.bin`,
    sha256: bankSha,
    bytes: bankBuf.byteLength,
    acceptTau: 0.56,
    acceptDelta: 0.05,
    rotationRetry: true,
  };
  if (spatialBuf) {
    writeFileSync(join(toyPackOut, "spatial.bin"), spatialBuf);
    bankEntry.spatialUrl = `${TOY_PACK_BASE_URL}spatial.bin`;
    bankEntry.spatialSha256 = sha256Hex(spatialBuf);
    bankEntry.spatialBytes = spatialBuf.byteLength;
    emittedFiles.push("spatial.bin");
  }

  const manifest = {
    schemaVersion: 1,
    packId: "toy-game",
    displayName: "Toy Card Game",
    shortName: "Toy Game",
    version: `1.0.0+${releaseId}`,
    cardFormat: "standard",
    languages: [locale],
    catalog: {
      url: `${TOY_PACK_BASE_URL}catalog.json`,
      sha256: catalogSha,
      bytes: catalogBuf.byteLength,
      cardCount: cardIds.length,
    },
    banks: [bankEntry],
    art: { mode: "namesOnly" },
    streamMatchers: {
      twitchCategories: [],
      youtubeTitlePatterns: [],
    },
    homepage: "https://tabletop.cv/packs/",
    license: "Apache-2.0",
  };
  writeFileSync(join(toyPackOut, "tabletopcv-pack.json"), `${JSON.stringify(manifest, null, 2)}\n`, "utf-8");

  return {
    manifestUrl: `${TOY_PACK_BASE_URL}tabletopcv-pack.json`,
    packId: manifest.packId,
    cardCount: cardIds.length,
    files: emittedFiles.sort(),
  };
}

export async function buildSite({ toy, toyPack = null, media = null, out = join(siteRoot, "dist") }) {
  if (!toy) {
    throw new Error("--toy FOLDER is required (generate with: python tests/test_browser_fixtures.py --demo /tmp/tabletopcv-toy)");
  }

  const browserRequire = createRequire(join(browserRoot, "package.json"));
  const { build } = browserRequire("esbuild");
  const pages = await import(pathToFileURL(join(browserRoot, "scripts", "pages.mjs")).href);
  const notices = await import(pathToFileURL(join(browserRoot, "scripts", "notices.mjs")).href);

  rmSync(out, { recursive: true, force: true });
  mkdirSync(join(out, "lib"), { recursive: true });
  mkdirSync(join(out, "_chunks"), { recursive: true });
  mkdirSync(join(out, "fonts"), { recursive: true });
  mkdirSync(join(out, "packs"), { recursive: true });
  mkdirSync(join(out, "privacy"), { recursive: true });
  mkdirSync(join(out, "inspect"), { recursive: true });
  mkdirSync(join(out, "studio"), { recursive: true });

  // 1. Copy self-hosted variable Latin .woff2 fonts & collect SIL OFL 1.1 notices.
  const fontNotices = [];
  for (const font of FONT_ASSETS) {
    const pkgDir = dirname(browserRequire.resolve(`${font.pkg}/package.json`));
    copyFileSync(join(pkgDir, "files", font.file), join(out, "fonts", font.file));
    const licenseText = readFileSync(join(pkgDir, "LICENSE"), "utf-8").trimEnd();
    fontNotices.push(`${"-".repeat(78)}\n${font.label}\nPackage: ${font.pkg}\n\n${licenseText}\n`);
  }

  // 2. Copy showcase landing page (/), /packs/, /privacy/, /docs/ assets, shared brand.css, demo-hosted.css, theme scripts, favicon.svg, og-image.png, and notices.txt.
  for (const name of ["brand.css", "site.css", "site.js", "docs.css", "docs.js", "demo-hosted.css", "theme-init.js", "theme-toggle.js"]) {
    copyFileSync(join(publicDir, name), join(out, name));
  }
  copyFileSync(join(publicDir, "packs", "index.html"), join(out, "packs", "index.html"));
  copyFileSync(join(publicDir, "privacy", "index.html"), join(out, "privacy", "index.html"));
  copyFileSync(join(publicDir, "studio", "index.html"), join(out, "studio", "index.html"));
  copyFileSync(join(publicDir, "studio", "studio.css"), join(out, "studio", "studio.css"));
  const toyPackResult = buildHostedToyPack({ toy, toyPackDir: toyPack, out });

  const mediaBundle = media ? bundleDeployMedia(media, out) : null;
  const docsResult = await buildDocs({
    repoRoot,
    outDir: out,
    repoUrl: pages.REPOSITORY_URL,
    walkthroughMedia: mediaBundle?.walkthroughMedia ?? null,
  });

  let indexHtml = readFileSync(join(publicDir, "index.html"), "utf-8");
  if (mediaBundle) {
    const { defaultGame, defaultCard, walkthroughMedia } = mediaBundle;
    indexHtml = replaceOnce(
      indexHtml,
      "<!-- TABLETOPCV_MEDIA_META -->",
      '<meta name="tabletopcv-media" content="/media/manifest.json">',
      "index.html",
    );
    indexHtml = replaceOnce(
      indexHtml,
      '<div class="frame" id="stage-frame">',
      '<div class="frame" id="stage-frame" data-has-media="true">',
      "index.html",
    );
    const widthAttr = typeof defaultGame.width === "number" ? ` width="${defaultGame.width}"` : "";
    const heightAttr = typeof defaultGame.height === "number" ? ` height="${defaultGame.height}"` : "";
    indexHtml = replaceOnce(
      indexHtml,
      "<!-- TABLETOPCV_HERO_STILL -->",
      `<img class="stage-still" id="stage-still" src="${escapeAttr(defaultGame.still)}"${widthAttr}${heightAttr} fetchpriority="high" decoding="async" alt="${escapeAttr(`${defaultGame.label} real tabletop gameplay frame`)}">`,
      "index.html",
    );
    indexHtml = replaceOnce(
      indexHtml,
      "<!-- TABLETOPCV_HERO_THUMB -->",
      defaultCard?.thumb
        ? `<img class="thumb-img" src="${escapeAttr(defaultCard.thumb)}" alt="${escapeAttr(`${defaultCard.name} (${defaultCard.cardId ?? ""})`.trim())}">`
        : "",
      "index.html",
    );
    indexHtml = replaceOnce(
      indexHtml,
      "<!-- TABLETOPCV_WALKTHROUGH_MEDIA -->",
      walkthroughMedia
        ? `<div class="path-video-wrap"><div class="tcv-video-shell"><video class="path-video" controls playsinline preload="metadata" width="1280" height="720"${walkthroughMedia.poster ? ` poster="${escapeAttr(walkthroughMedia.poster)}"` : ""} src="${escapeAttr(walkthroughMedia.src)}"></video><button type="button" class="tcv-video-play" aria-label="Play 0:33 walkthrough video"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.5v13l11-6.5z" fill="currentColor"/></svg></button></div><p class="path-video-cap">0:33 walkthrough: from card list &amp; match clip to live hovers.</p></div>`
        : "",
      "index.html",
    );
  } else {
    indexHtml = replaceOnce(indexHtml, "  <!-- TABLETOPCV_MEDIA_META -->\n", "", "index.html");
    indexHtml = replaceOnce(indexHtml, "                <!-- TABLETOPCV_HERO_STILL -->\n", "", "index.html");
    indexHtml = replaceOnce(indexHtml, "                <!-- TABLETOPCV_HERO_THUMB -->\n", "", "index.html");
    indexHtml = replaceOnce(indexHtml, "                  <!-- TABLETOPCV_WALKTHROUGH_MEDIA -->\n", "", "index.html");
  }
  writeFileSync(join(out, "index.html"), indexHtml, "utf-8");
  writeFileSync(join(out, "favicon.svg"), FAVICON_SVG, "utf-8");
  writeFileSync(join(out, "og-image.png"), await renderOgPng(browserRequire));
  writeFileSync(join(out, "notices.txt"), `${notices.noticesFor(browserRoot).trimEnd()}\n\n${fontNotices.join("\n")}`, "utf-8");

  // 3. Build hosted /demo/ reusing browser/scripts/pages.mjs with v0.20.0 universal Riftbound,
  //    One Piece, and Yu-Gi-Oh! (sharing one cached ONNX weight download) + local pack loader,
  //    with preloaded sample match frames and preview card art when --media is provided.
  const demoDir = join(out, "demo");
  const demoSamples = mediaBundle?.demoSamples ?? {};
  const hasSamples = Object.keys(demoSamples).length > 0;
  await pages.buildPages({
    games: "riftbound,one-piece,yugioh,local",
    ...(hasSamples ? { samples: demoSamples } : {}),
    out: demoDir,
  });

  // Unify /demo/index.html on the shared adaptive 3-item brand header (+ theme toggle),
  // multi-game switcher, 2-column stage+rail layout, self-hosted fonts, and favicon.
  let demoHtml = readFileSync(join(demoDir, "index.html"), "utf-8");
  demoHtml = replaceOnce(
    demoHtml,
    '<meta name="viewport" content="width=device-width, initial-scale=1">',
    '<meta name="viewport" content="width=device-width, initial-scale=1">\n<meta name="color-scheme" content="light dark">\n<script src="/theme-init.js"></script>',
    "demo/index.html",
  );
  demoHtml = replaceOnce(demoHtml, "<title>Card recognition demo</title>", "<title>Live demo | TabletopCV</title>", "demo/index.html");
  demoHtml = replaceOnce(
    demoHtml,
    "style-src 'self'; base-uri 'none'",
    "style-src 'self'; font-src 'self'; base-uri 'none'",
    "demo/index.html",
  );
  demoHtml = replaceOnce(
    demoHtml,
    '<link rel="icon" href="data:,">\n<link rel="stylesheet" href="theme.css">\n<link rel="stylesheet" href="demo.css">',
    '<link rel="icon" href="/favicon.svg" type="image/svg+xml">\n<link rel="stylesheet" href="/brand.css">\n<link rel="stylesheet" href="theme.css">\n<link rel="stylesheet" href="demo.css">\n<link rel="stylesheet" href="/demo-hosted.css">',
    "demo/index.html",
  );
  const demoHeadNeedle = `<body>
<header class="page-head">
  <div>
    <h1>Card recognition demo</h1>
    <p class="lede">Drop a video or screenshot of a game, then hover a card to see its name. Nothing leaves this computer.</p>
    <p id="hosted-note" class="lede" hidden></p>
  </div>
  ${pages.HOSTED_LINKS}
</header>

<main id="page" data-step="file">`;
  const hasSampleLead = hasSamples
    ? `Real match frames for Riftbound, One Piece, and Yu-Gi-Oh! are ready to test. <span class="tcv-hov">Hover or click any card</span><span class="tcv-tap">Tap any card</span> to see it recognized live. Nothing leaves this computer.`
    : `Drop a video or screenshot of a Riftbound, One Piece, or Yu-Gi-Oh! match, then <span class="tcv-hov">hover or click a card</span><span class="tcv-tap">tap a card</span> to see its name. Nothing leaves this computer.`;
  demoHtml = replaceOnce(
    demoHtml,
    demoHeadNeedle,
    `<body class="tcv-demo-page">
${adaptiveBrandHeader("demo", pages.REPOSITORY_URL)}
<div class="tcv-demo-wrap">
<header class="tcv-demo-head">
  <h1>Card recognition demo</h1>
  <p class="lede">${hasSampleLead}</p>
  <p id="hosted-note" class="lede" hidden></p>
</header>

<div class="demo-game-bar" role="group" aria-label="Active game model">
  <div id="demo-game-tabs" class="demo-game-tabs" role="tablist" aria-label="Choose a supported game">
    <button type="button" class="demo-game-tab" role="tab" aria-selected="true" data-game-id="riftbound">Riftbound</button>
    <button type="button" class="demo-game-tab" role="tab" aria-selected="false" data-game-id="one-piece">One Piece</button>
    <button type="button" class="demo-game-tab" role="tab" aria-selected="false" data-game-id="yugioh">Yu-Gi-Oh!</button>
  </div>
  <button id="local-toggle" class="demo-local-toggle" type="button" aria-expanded="false" hidden>Load another game...</button>
</div>

<main id="page" data-step="file">`,
    "demo/index.html",
  );
  // Wrap the stage + right control rail cleanly inside `.demo-workbench` and move `#all-boxes` into the rail.
  demoHtml = replaceOnce(
    demoHtml,
    `  <!-- The file step. The stage is the drop zone: choosing or dropping a file starts. -->
  <section id="stage" class="stage" data-holds="drop" aria-label="The file">`,
    `  <div class="demo-workbench">
  <div class="demo-stage-col">
  <section id="stage" class="stage" data-holds="drop" aria-label="Match frame stage">`,
    "demo/index.html",
  );
  demoHtml = replaceOnce(
    demoHtml,
    `      <p id="hint" class="hint" hidden>Move over a face-up card</p>
    </div>`,
    `      <span id="stage-badge" class="demo-stage-badge" hidden>Sample match frame</span>
      <p id="hint" class="hint" hidden><span class="tcv-hov">Hover or click a card</span><span class="tcv-tap">Tap a card</span></p>
    </div>`,
    "demo/index.html",
  );
  demoHtml = replaceOnce(
    demoHtml,
    `  <div id="file-bar" class="bar" hidden>
    <span id="file-name" class="file-name"></span>
    <span id="file-note" class="quiet"></span>
    <button id="change-file" class="button" type="button">Change file</button>
    <label class="check"><input id="all-boxes" type="checkbox"> Show detected boxes</label>
  </div>`,
    `  <div id="file-bar" class="bar" hidden>
    <span id="file-name" class="file-name"></span>
    <span id="file-note" class="quiet"></span>
    <button id="change-file" class="button" type="button">Change file</button>
  </div>
  </div>

  <aside id="demo-rail" class="demo-rail" aria-label="Model status and file controls">
    <p id="rail-state" class="rail-status" data-tone="busy" role="status">
      <i class="rail-dot" aria-hidden="true"></i>
      <span id="rail-state-text">Loading Riftbound models (~32 MB, cached across games)...</span>
      <span id="rail-progress" class="rail-progress"></span>
    </p>
    <div class="rail-actions">
      <button id="rail-choose-clip" class="rail-btn rail-btn--primary" type="button">Use your own video or image</button>
      <button id="rail-back-sample" class="rail-btn" type="button" hidden>Back to sample</button>
    </div>
    <p id="rail-help" class="rail-help">Drop any Riftbound video or screenshot on the frame. Starts recognizing live, no extra files needed.</p>
    <label class="rail-boxes"><input id="all-boxes" type="checkbox"> Show detected boxes</label>
    <ul id="rail-facts" class="rail-facts">
      <li>Names only on uploaded files: no card art is downloaded for custom clips.</li>
      <li>Unofficial fan project, not endorsed by Riot Games.</li>
      <li><a href="${pages.DEMO_V020_PAGE}" target="_blank" rel="noopener noreferrer">Models: TabletopCV v0.20.0 universal + Riftbound names-only bank (Apache-2.0)</a></li>
    </ul>
  </aside>
  </div>`,
    "demo/index.html",
  );
  demoHtml = replaceOnce(
    demoHtml,
    `  <details id="options" class="disclosure">`,
    `  <div class="demo-disclosures">\n  <details id="options" class="disclosure">`,
    "demo/index.html",
  );
  demoHtml = replaceOnce(
    demoHtml,
    `  </details>
</main>`,
    `  </details>
  </div>
</main>

<section class="demo-pack-banner" aria-labelledby="demo-next-title">
  <div class="demo-pack-copy">
    <h2 id="demo-next-title">Using a different TCG?</h2>
    <p>Build a local pack from your card images (zero training, no GPU), then click <strong>Load another game...</strong> above.</p>
  </div>
  <div class="demo-pack-actions">
    <a class="demo-cta demo-cta--primary" href="/docs/start-here/">Read the guide</a>
    <a class="demo-cta" href="/#create">Watch 0:33 walkthrough</a>
  </div>
</section>

<footer class="demo-footer">
  <div class="demo-footer-links">
    <a href="/inspect/">Replay inspector</a>
    <a href="/packs/">Build a game pack</a>
    <a href="https://discord.gg/dsmmyU6RTG" target="_blank" rel="noopener noreferrer">Discord</a>
    <a href="/notices.txt">Third-party notices</a>
    <a href="/privacy/">Privacy</a>
  </div>
  <p class="demo-footer-note">
    Apache-2.0 open source. Independent fan and developer toolkit; not endorsed by Riot Games,
    The Pokémon Company, Bandai, Konami, or Bushiroad.
  </p>
</footer>
</div>`,
    "demo/index.html",
  );
  demoHtml = replaceOnce(
    demoHtml,
    '<script type="module" src="demo.js"></script>',
    '<script type="module" src="/theme-toggle.js"></script>\n<script type="module" src="demo.js"></script>',
    "demo/index.html",
  );
  writeFileSync(join(demoDir, "index.html"), demoHtml, "utf-8");

  // 4. Bundle hosted /inspect/ (Vision Debug Inspector) with shared adaptive brand header & fonts.
  const shared = {
    bundle: true,
    format: "esm",
    platform: "browser",
    target: "es2022",
    minify: true,
    sourcemap: false,
    logLevel: "warning",
    legalComments: "linked",
  };
  await build({
    ...shared,
    entryPoints: { inspect: join(browserRoot, "demo", "inspect.ts") },
    outdir: join(out, "inspect"),
  });
  await build({
    ...shared,
    entryPoints: { studio: join(siteRoot, "studio", "studio.ts") },
    outdir: join(out, "studio"),
  });
  for (const name of ["theme.css", "demo.css", "inspect.css"]) {
    copyFileSync(join(browserRoot, "demo", name), join(out, "inspect", name));
  }
  pages.copyToy(toy, join(out, "inspect"));

  const demoV020Base = `${pages.DEMO_V020_PAGE}/resolve/${pages.DEMO_V020_REVISION}`;
  const inspectPresets = [
    {
      label: "RiftSight (Riftbound)",
      releaseUrl: `${demoV020Base}/riftbound-release.json`,
      spatialUrl: `${demoV020Base}/riftbound-spatial.json`,
      ...(demoSamples.riftbound ? { sampleFile: "/demo/sample-riftbound.webp", sampleName: "sample-riftbound.webp" } : {}),
    },
    {
      label: "Kenbunshoku (One Piece Card Game)",
      releaseUrl: `${demoV020Base}/onepiece-release.json`,
      spatialUrl: `${demoV020Base}/onepiece-spatial.json`,
      ...(demoSamples["one-piece"] ? { sampleFile: "/demo/sample-onepiece.webp", sampleName: "sample-onepiece.webp" } : {}),
    },
    {
      label: "DuelSight (Yu-Gi-Oh!)",
      releaseUrl: `${demoV020Base}/yugioh-release.json`,
      spatialUrl: `${demoV020Base}/yugioh-spatial.json`,
      ...(demoSamples.yugioh ? { sampleFile: "/demo/sample-yugioh.webp", sampleName: "sample-yugioh.webp" } : {}),
    },
    {
      label: "Toy game (practice)",
      releaseUrl: "/inspect/games/toy/release/release.json",
      imagesBase: "/inspect/games/toy/images/",
      sampleFile: "/inspect/games/toy/table.png",
      sampleName: "table.png",
    },
  ];
  let inspectHtml = readFileSync(join(browserRoot, "demo", "inspect.html"), "utf-8");
  inspectHtml = replaceOnce(
    inspectHtml,
    '<meta name="color-scheme" content="dark">',
    '<meta name="color-scheme" content="light dark">\n<script src="/theme-init.js"></script>',
    "inspect/index.html",
  );
  inspectHtml = replaceOnce(
    inspectHtml,
    "<title>Vision Debug Inspector | TabletopCV</title>",
    `<meta name="tabletopcv-inspect-presets" content="${escapeAttr(JSON.stringify(inspectPresets))}">\n<title>Vision Debug Inspector | TabletopCV</title>`,
    "inspect/index.html",
  );
  inspectHtml = replaceOnce(
    inspectHtml,
    '<link rel="icon" href="data:,">\n<link rel="stylesheet" href="theme.css">\n<link rel="stylesheet" href="demo.css">\n<link rel="stylesheet" href="inspect.css">',
    '<link rel="icon" href="/favicon.svg" type="image/svg+xml">\n<link rel="stylesheet" href="/brand.css">\n<link rel="stylesheet" href="theme.css">\n<link rel="stylesheet" href="demo.css">\n<link rel="stylesheet" href="inspect.css">\n<link rel="stylesheet" href="/demo-hosted.css">',
    "inspect/index.html",
  );
  inspectHtml = replaceOnce(
    inspectHtml,
    '<body class="inspector-body">\n<header class="page-head">',
    `<body class="inspector-body">\n${adaptiveBrandHeader("inspect", pages.REPOSITORY_URL)}\n<header class="page-head">`,
    "inspect/index.html",
  );
  inspectHtml = replaceOnce(
    inspectHtml,
    "Inspect raw detector boxes, exact ONNX input crops, Top-5 bank matches, allowlist boost deltas, spatial patch scores, and explicit rejection reasons. Local developer tool only.",
    "Inspect 4-corner card quads, hand occlusion boxes, persistent board tracks, rectified crops, and Top-5 bank matches. Runs 100% in your browser. Nothing is uploaded.",
    "inspect/index.html",
  );
  inspectHtml = replaceOnce(
    inspectHtml,
    `<span class="page-links">\n    <a class="quiet" href="./">Demo page</a>\n    <a class="quiet" href="score.html">Scoring page</a>\n  </span>`,
    `<span class="page-links">\n    <a class="quiet" href="/demo/">Live demo</a>\n    <a class="quiet" href="/notices.txt">Third-party notices</a>\n  </span>`,
    "inspect/index.html",
  );
  inspectHtml = replaceOnce(
    inspectHtml,
    '<script type="module" src="inspect.js"></script>',
    '<script type="module" src="/theme-toggle.js"></script>\n<script type="module" src="inspect.js"></script>',
    "inspect/index.html",
  );
  writeFileSync(join(out, "inspect", "index.html"), inspectHtml, "utf-8");

  // 5. Share ONNX Runtime Web assets across /lib/ and /demo/lib/, chunking >20 MiB WASM binaries
  //    into <14 MiB static parts so every uploaded file stays strictly under Cloudflare's 25 MiB cap.
  const ortDist = dirname(browserRequire.resolve("onnxruntime-web"));
  const demoLibFiles = readdirSync(join(demoDir, "lib")).filter((f) => f.startsWith("ort-wasm-"));
  const chunkManifest = {};

  for (const name of demoLibFiles.sort()) {
    const srcPath = join(ortDist, name);
    const size = statSync(srcPath).size;
    if (name.endsWith(".wasm") && size > SPLIT_THRESHOLD_BYTES) {
      const body = readFileSync(srcPath);
      const sha256 = createHash("sha256").update(body).digest("hex");
      const parts = [];
      let offset = 0;
      let idx = 0;
      while (offset < body.length) {
        const end = Math.min(body.length, offset + MAX_CHUNK_BYTES);
        const partName = `${name}.part${idx}`;
        writeFileSync(join(out, "_chunks", partName), body.subarray(offset, end));
        parts.push(`/_chunks/${partName}`);
        offset = end;
        idx += 1;
      }
      const entry = {
        contentType: "application/wasm",
        totalBytes: body.length,
        sha256,
        parts,
      };
      chunkManifest[`/lib/${name}`] = entry;
      chunkManifest[`/demo/lib/${name}`] = entry;
      // Remove the >25 MiB raw copy from /demo/lib/ — Worker streams it from /_chunks/.
      unlinkSync(join(demoDir, "lib", name));
    } else {
      copyFileSync(srcPath, join(out, "lib", name));
    }
  }

  writeFileSync(join(out, "_chunks", "manifest.json"), `${JSON.stringify(chunkManifest, null, 2)}\n`, "utf-8");

  // 6. Enforce Cloudflare Workers Static Assets 25 MiB per-file limit across the entire output tree.
  const allFiles = walkFiles(out);
  const oversized = allFiles.filter((f) => f.bytes >= CLOUDFLARE_MAX_ASSET_BYTES);
  if (oversized.length > 0) {
    throw new Error(
      `Cloudflare 25 MiB asset limit exceeded: ${oversized.map((f) => `${f.rel} (${(f.bytes / 1048576).toFixed(2)} MiB)`).join(", ")}`,
    );
  }

  return { out, files: allFiles, chunkManifest, docs: docsResult, toyPack: toyPackResult };
}

function parseArgs(argv) {
  const args = {};
  for (let i = 0; i < argv.length; i += 1) {
    const tok = argv[i];
    if (tok === "--toy" && argv[i + 1]) args.toy = argv[++i];
    else if (tok === "--toy-pack" && argv[i + 1]) args.toyPack = argv[++i];
    else if (tok === "--media" && argv[i + 1]) args.media = argv[++i];
    else if (tok === "--out" && argv[i + 1]) args.out = argv[++i];
    else throw new Error(`Unknown or incomplete argument: ${tok}`);
  }
  return args;
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  const args = parseArgs(process.argv.slice(2));
  const result = await buildSite(args);
  const maxFile = result.files.reduce((best, cur) => (cur.bytes > best.bytes ? cur : best), { rel: "", bytes: 0 });
  const chunked = Object.keys(result.chunkManifest);
  console.log(
    `Built tabletop.cv site in ${result.out}: ${result.files.length} files, largest asset ${maxFile.rel} (${(maxFile.bytes / 1048576).toFixed(2)} MiB < 25 MiB cap); chunked WASM routes: ${chunked.join(", ") || "none"}`,
  );
}
