// SPDX-License-Identifier: Apache-2.0
// Pure procedural synthetic Toy Game table renderer (zero committed .png / .mp4 binaries).
// Draws 2x-supersampled asymmetric TCG card faces matching `tests/toy_game.py` (cream border,
// colored frame, cost orb, title + power/SITE, painterly wave + 34 deterministic triangles +
// bold offset-shadowed emblem, dense parchment rules text box, footer, and 1.4:1 landscape
// layout for `site` cards) so universal detectors classify all 20 cards cleanly as `face` and
// match the built-in bank cross-domain.
//
// Each card is pre-rendered once into an offscreen `<canvas>` cache (`Map<string, HTMLCanvasElement>`)
// so `renderToyTableFrame` runs at 60fps with zero per-frame pixel-loop overhead.

export interface ToyCardSpec {
  readonly id: string;
  readonly name: string;
  readonly color: string;
  readonly shape: "Circle" | "Square" | "Triangle" | "Diamond" | "Stripes" | "Ring";
  readonly kind: "unit" | "spell" | "site";
  readonly alternate: boolean;
}

export interface DrawnToyCard {
  readonly card: ToyCardSpec;
  /** Normalized `[0..1]` box on the canvas. */
  readonly box: { readonly x: number; readonly y: number; readonly width: number; readonly height: number };
}

export const TOY_CARD_PORTRAIT_2X = Object.freeze({ width: 480, height: 672 });
export const TOY_CARD_LANDSCAPE_2X = Object.freeze({ width: 672, height: 480 });

const COLORS: Record<string, readonly [number, number, number]> = {
  Amber: [232, 163, 23],
  Azure: [38, 132, 214],
  Coral: [240, 108, 92],
  Jade: [46, 160, 110],
  Plum: [126, 62, 150],
  Slate: [112, 130, 158],
};

export const TOY_GAME_CARDS: readonly ToyCardSpec[] = [
  { id: "TOY-001", name: "Amber Circle", color: "Amber", shape: "Circle", kind: "unit", alternate: false },
  { id: "TOY-002", name: "Azure Square", color: "Azure", shape: "Square", kind: "unit", alternate: false },
  { id: "TOY-003", name: "Coral Triangle", color: "Coral", shape: "Triangle", kind: "unit", alternate: false },
  { id: "TOY-004", name: "Jade Diamond", color: "Jade", shape: "Diamond", kind: "unit", alternate: false },
  { id: "TOY-005", name: "Plum Stripes", color: "Plum", shape: "Stripes", kind: "unit", alternate: false },
  { id: "TOY-006", name: "Slate Ring", color: "Slate", shape: "Ring", kind: "unit", alternate: false },
  { id: "TOY-007", name: "Azure Circle", color: "Azure", shape: "Circle", kind: "unit", alternate: false },
  { id: "TOY-008", name: "Coral Square", color: "Coral", shape: "Square", kind: "unit", alternate: false },
  { id: "TOY-009", name: "Jade Triangle", color: "Jade", shape: "Triangle", kind: "unit", alternate: false },
  { id: "TOY-010", name: "Plum Diamond", color: "Plum", shape: "Diamond", kind: "unit", alternate: false },
  { id: "TOY-011", name: "Slate Stripes", color: "Slate", shape: "Stripes", kind: "unit", alternate: false },
  { id: "TOY-012", name: "Amber Ring", color: "Amber", shape: "Ring", kind: "unit", alternate: false },
  { id: "TOY-013", name: "Coral Circle", color: "Coral", shape: "Circle", kind: "spell", alternate: false },
  { id: "TOY-014", name: "Jade Square", color: "Jade", shape: "Square", kind: "spell", alternate: false },
  { id: "TOY-015", name: "Plum Triangle", color: "Plum", shape: "Triangle", kind: "spell", alternate: false },
  { id: "TOY-016", name: "Slate Diamond", color: "Slate", shape: "Diamond", kind: "spell", alternate: false },
  { id: "TOY-017", name: "Amber Stripes", color: "Amber", shape: "Stripes", kind: "site", alternate: false },
  { id: "TOY-018", name: "Azure Ring", color: "Azure", shape: "Ring", kind: "site", alternate: false },
  { id: "TOY-003A", name: "Coral Triangle", color: "Coral", shape: "Triangle", kind: "unit", alternate: true },
  { id: "TOY-P01", name: "Plum Diamond", color: "Plum", shape: "Diamond", kind: "unit", alternate: true },
];

const cardCanvasCache = new Map<string, HTMLCanvasElement>();

/** Clear the cached pre-rendered card canvases (useful in unit tests). */
export function clearToyCardCache(): void {
  cardCanvasCache.clear();
}

function shadeTuple(rgb: readonly [number, number, number], factor: number): [number, number, number] {
  return [
    Math.max(0, Math.min(255, Math.round(rgb[0] * factor))),
    Math.max(0, Math.min(255, Math.round(rgb[1] * factor))),
    Math.max(0, Math.min(255, Math.round(rgb[2] * factor))),
  ];
}

function rgbCss(rgb: readonly [number, number, number]): string {
  return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
}

function shade(rgb: readonly [number, number, number], factor: number): string {
  return rgbCss(shadeTuple(rgb, factor));
}

/** SHA-512 round constants (used only to seed Python-compatible MT19937 from string seeds). */
const SHA512_K: readonly bigint[] = [
  0x428a2f98d728ae22n, 0x7137449123ef65cdn, 0xb5c0fbcfec4d3b2fn, 0xe9b5dba58189dbbcn,
  0x3956c25bf348b538n, 0x59f111f1b605d019n, 0x923f82a4af194f9bn, 0xab1c5ed5da6d8118n,
  0xd807aa98a3030242n, 0x12835b0145706fben, 0x243185be4ee4b28cn, 0x550c7dc3d5ffb4e2n,
  0x72be5d74f27b896fn, 0x80deb1fe3b1696b1n, 0x9bdc06a725c71235n, 0xc19bf174cf692694n,
  0xe49b69c19ef14ad2n, 0xefbe4786384f25e3n, 0x0fc19dc68b8cd5b5n, 0x240ca1cc77ac9c65n,
  0x2de92c6f592b0275n, 0x4a7484aa6ea6e483n, 0x5cb0a9dcbd41fbd4n, 0x76f988da831153b5n,
  0x983e5152ee66dfabn, 0xa831c66d2db43210n, 0xb00327c898fb213fn, 0xbf597fc7beef0ee4n,
  0xc6e00bf33da88fc2n, 0xd5a79147930aa725n, 0x06ca6351e003826fn, 0x142929670a0e6e70n,
  0x27b70a8546d22ffcn, 0x2e1b21385c26c926n, 0x4d2c6dfc5ac42aedn, 0x53380d139d95b3dfn,
  0x650a73548baf63den, 0x766a0abb3c77b2a8n, 0x81c2c92e47edaee6n, 0x92722c851482353bn,
  0xa2bfe8a14cf10364n, 0xa81a664bbc423001n, 0xc24b8b70d0f89791n, 0xc76c51a30654be30n,
  0xd192e819d6ef5218n, 0xd69906245565a910n, 0xf40e35855771202an, 0x106aa07032bbd1b8n,
  0x19a4c116b8d2d0c8n, 0x1e376c085141ab53n, 0x2748774cdf8eeb99n, 0x34b0bcb5e19b48a8n,
  0x391c0cb3c5c95a63n, 0x4ed8aa4ae3418acbn, 0x5b9cca4f7763e373n, 0x682e6ff3d6b2b8a3n,
  0x748f82ee5defb2fcn, 0x78a5636f43172f60n, 0x84c87814a1f0ab72n, 0x8cc702081a6439ecn,
  0x90befffa23631e28n, 0xa4506cebde82bde9n, 0xbef9a3f7b2c67915n, 0xc67178f2e372532bn,
  0xca273eceea26619cn, 0xd186b8c721c0c207n, 0xeada7dd6cde0eb1en, 0xf57d4f7fee6ed178n,
  0x06f067aa72176fban, 0x0a637dc5a2c898a6n, 0x113f9804bef90daen, 0x1b710b35131c471bn,
  0x28db77f523047d84n, 0x32caab7b40c72493n, 0x3c9ebe0a15c9bebcn, 0x431d67c49c100d4cn,
  0x4cc5d4becb3e42b6n, 0x597f299cfc657e2an, 0x5fcb6fab3ad6faecn, 0x6c44198c4a475817n,
];
const MASK64 = 0xffffffffffffffffn;

function rotr64(x: bigint, n: bigint): bigint {
  return ((x >> n) | (x << (64n - n))) & MASK64;
}

function sha512Sync(bytes: Uint8Array): Uint8Array {
  let h0 = 0x6a09e667f3bcc908n;
  let h1 = 0xbb67ae8584caa73bn;
  let h2 = 0x3c6ef372fe94f82bn;
  let h3 = 0xa54ff53a5f1d36f1n;
  let h4 = 0x510e527fade682d1n;
  let h5 = 0x9b05688c2b3e6c1fn;
  let h6 = 0x1f83d9abfb41bd6bn;
  let h7 = 0x5be0cd19137e2179n;
  const bitLen = BigInt(bytes.length) * 8n;
  const padLen = ((bytes.length + 17 + 127) >> 7) << 7;
  const buf = new Uint8Array(padLen);
  buf.set(bytes);
  buf[bytes.length] = 0x80;
  const dv = new DataView(buf.buffer);
  dv.setBigUint64(padLen - 8, bitLen, false);
  const w = new BigUint64Array(80);
  for (let off = 0; off < padLen; off += 128) {
    for (let i = 0; i < 16; i += 1) w[i] = dv.getBigUint64(off + i * 8, false);
    for (let i = 16; i < 80; i += 1) {
      const s0 = rotr64(w[i - 15]!, 1n) ^ rotr64(w[i - 15]!, 8n) ^ (w[i - 15]! >> 7n);
      const s1 = rotr64(w[i - 2]!, 19n) ^ rotr64(w[i - 2]!, 61n) ^ (w[i - 2]! >> 6n);
      w[i] = (w[i - 16]! + s0 + w[i - 7]! + s1) & MASK64;
    }
    let a = h0;
    let b = h1;
    let c = h2;
    let d = h3;
    let e = h4;
    let f = h5;
    let g = h6;
    let h = h7;
    for (let i = 0; i < 80; i += 1) {
      const s1 = rotr64(e, 14n) ^ rotr64(e, 18n) ^ rotr64(e, 41n);
      const ch = (e & f) ^ ((~e & MASK64) & g);
      const t1 = (h + s1 + ch + SHA512_K[i]! + w[i]!) & MASK64;
      const s0 = rotr64(a, 28n) ^ rotr64(a, 34n) ^ rotr64(a, 39n);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const t2 = (s0 + maj) & MASK64;
      h = g;
      g = f;
      f = e;
      e = (d + t1) & MASK64;
      d = c;
      c = b;
      b = a;
      a = (t1 + t2) & MASK64;
    }
    h0 = (h0 + a) & MASK64;
    h1 = (h1 + b) & MASK64;
    h2 = (h2 + c) & MASK64;
    h3 = (h3 + d) & MASK64;
    h4 = (h4 + e) & MASK64;
    h5 = (h5 + f) & MASK64;
    h6 = (h6 + g) & MASK64;
    h7 = (h7 + h) & MASK64;
  }
  const out = new Uint8Array(64);
  const odv = new DataView(out.buffer);
  const hs = [h0, h1, h2, h3, h4, h5, h6, h7];
  for (let i = 0; i < 8; i += 1) odv.setBigUint64(i * 8, hs[i]!, false);
  return out;
}

/** Exact Python 3 `random.Random(seedStr)` (SHA-512 string seed + MT19937) for bit-exact shard parity. */
class PyRandom {
  private readonly mt = new Uint32Array(624);
  private idx = 624;

  constructor(seedStr: string) {
    const raw = new TextEncoder().encode(seedStr);
    const digest = sha512Sync(raw);
    const combined = new Uint8Array(raw.length + digest.length);
    combined.set(raw);
    combined.set(digest, raw.length);
    let big = 0n;
    for (let i = 0; i < combined.length; i += 1) {
      big = (big << 8n) | BigInt(combined[i]!);
    }
    const key: number[] = [];
    while (big > 0n) {
      key.push(Number(big & 0xffffffffn));
      big >>= 32n;
    }
    if (key.length === 0) key.push(0);
    this.initByArray(key);
  }

  private initGenrand(s: number): void {
    this.mt[0] = s >>> 0;
    for (let i = 1; i < 624; i += 1) {
      const prev = this.mt[i - 1]!;
      this.mt[i] = (Math.imul(1812433253, prev ^ (prev >>> 30)) + i) >>> 0;
    }
    this.idx = 624;
  }

  private initByArray(key: readonly number[]): void {
    this.initGenrand(19650218);
    let i = 1;
    let j = 0;
    let k = Math.max(624, key.length);
    for (; k > 0; k -= 1) {
      const prev = this.mt[i - 1]!;
      this.mt[i] = ((this.mt[i]! ^ Math.imul(prev ^ (prev >>> 30), 1664525)) + key[j]! + j) >>> 0;
      i += 1;
      j += 1;
      if (i >= 624) {
        this.mt[0] = this.mt[623]!;
        i = 1;
      }
      if (j >= key.length) j = 0;
    }
    for (k = 623; k > 0; k -= 1) {
      const prev = this.mt[i - 1]!;
      this.mt[i] = ((this.mt[i]! ^ Math.imul(prev ^ (prev >>> 30), 1566083941)) - i) >>> 0;
      i += 1;
      if (i >= 624) {
        this.mt[0] = this.mt[623]!;
        i = 1;
      }
    }
    this.mt[0] = 0x80000000;
  }

  private genrandInt32(): number {
    if (this.idx >= 624) {
      const mag01 = [0, 0x9908b0df];
      let kk = 0;
      for (; kk < 624 - 397; kk += 1) {
        const y = (this.mt[kk]! & 0x80000000) | (this.mt[kk + 1]! & 0x7fffffff);
        this.mt[kk] = (this.mt[kk + 397]! ^ (y >>> 1) ^ mag01[y & 1]!) >>> 0;
      }
      for (; kk < 623; kk += 1) {
        const y = (this.mt[kk]! & 0x80000000) | (this.mt[kk + 1]! & 0x7fffffff);
        this.mt[kk] = (this.mt[kk + (397 - 624)]! ^ (y >>> 1) ^ mag01[y & 1]!) >>> 0;
      }
      const y = (this.mt[623]! & 0x80000000) | (this.mt[0]! & 0x7fffffff);
      this.mt[623] = (this.mt[396]! ^ (y >>> 1) ^ mag01[y & 1]!) >>> 0;
      this.idx = 0;
    }
    let y = this.mt[this.idx]!;
    this.idx += 1;
    y ^= y >>> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    y ^= y >>> 18;
    return y >>> 0;
  }

  random(): number {
    const a = this.genrandInt32() >>> 5;
    const b = this.genrandInt32() >>> 6;
    return (a * 67108864 + b) * (1 / 9007199254740992);
  }

  private randbelow(n: number): number {
    if (n <= 1) return 0;
    const k = 32 - Math.clz32(n);
    let r = this.genrandInt32() >>> (32 - k);
    while (r >= n) {
      r = this.genrandInt32() >>> (32 - k);
    }
    return r;
  }

  randrange(start: number, stop: number): number {
    return start + this.randbelow(stop - start);
  }

  uniform(a: number, b: number): number {
    return a + (b - a) * this.random();
  }
}

/** Deterministic string hash -> Mulberry32 PRNG in [0, 1) for subtle backdrop grain. */
function createSeededRng(seedStr: string): () => number {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < seedStr.length; i += 1) {
    h ^= seedStr.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  let state = h >>> 0;
  return (): number => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Rounded rectangle path compatible across all Canvas 2D implementations (and test fakes). */
function roundedRectPath(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, radius: number): void {
  const r = Math.min(radius, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function fillStrokeRounded(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  radius: number,
  fill: string,
  stroke?: string,
  lineWidth = 0,
): void {
  roundedRectPath(ctx, x, y, w, h, radius);
  ctx.fillStyle = fill;
  ctx.fill();
  if (stroke && lineWidth > 0) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lineWidth;
    ctx.stroke();
  }
}

function fillStrokeCircle(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  r: number,
  fill: string | null,
  stroke?: string,
  lineWidth = 0,
): void {
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  if (fill) {
    ctx.fillStyle = fill;
    ctx.fill();
  }
  if (stroke && lineWidth > 0) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lineWidth;
    ctx.stroke();
  }
}

function drawPolygon(
  ctx: CanvasRenderingContext2D,
  pts: ReadonlyArray<readonly [number, number]>,
  fill: string,
  stroke?: string,
  lineWidth = 0,
): void {
  if (pts.length === 0) return;
  ctx.beginPath();
  ctx.moveTo(pts[0]![0], pts[0]![1]);
  for (let i = 1; i < pts.length; i += 1) {
    ctx.lineTo(pts[i]![0], pts[i]![1]);
  }
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();
  if (stroke && lineWidth > 0) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lineWidth;
    ctx.stroke();
  }
}

/** Paint the high-entropy painterly wave backdrop inside `(ax0, ay0, aw, ah)` matching `tests/toy_game.py`. */
function paintArtBackdrop(
  ctx: CanvasRenderingContext2D,
  ax0: number,
  ay0: number,
  aw: number,
  ah: number,
  rgb: readonly [number, number, number],
  seedNum: number,
): void {
  const cDark = shadeTuple(rgb, 0.22);
  const cMid: readonly [number, number, number] = rgb;
  const cHi: readonly [number, number, number] = [255, 248, 228];

  if (typeof ctx.createImageData === "function" && typeof ctx.putImageData === "function") {
    const wave = new Float32Array(aw * ah);
    let minVal = Infinity;
    let maxVal = -Infinity;
    for (let y = 0; y < ah; y += 1) {
      const cosY = Math.cos(y * 0.031 - seedNum * 0.09);
      for (let x = 0; x < aw; x += 1) {
        const v =
          Math.sin(x * 0.035 + seedNum * 0.13) * cosY +
          0.5 * Math.sin((x + y) * 0.065 + seedNum * 0.21) +
          0.35 * Math.cos((x - y) * 0.11);
        wave[y * aw + x] = v;
        if (v < minVal) minVal = v;
        if (v > maxVal) maxVal = v;
      }
    }
    const span = maxVal - minVal + 1e-6;
    const noiseRng = createSeededRng(`toy-noise-${seedNum}`);
    const imgData = ctx.createImageData(aw, ah);
    const data = imgData.data;
    for (let i = 0; i < aw * ah; i += 1) {
      const wNorm = (wave[i]! - minVal) / span;
      let r: number;
      let g: number;
      let b: number;
      if (wNorm < 0.6) {
        const t = wNorm / 0.6;
        r = cDark[0] + (cMid[0] - cDark[0]) * t;
        g = cDark[1] + (cMid[1] - cDark[1]) * t;
        b = cDark[2] + (cMid[2] - cDark[2]) * t;
      } else {
        const t = (wNorm - 0.6) / 0.4;
        r = cMid[0] + (cHi[0] - cMid[0]) * t;
        g = cMid[1] + (cHi[1] - cMid[1]) * t;
        b = cMid[2] + (cHi[2] - cMid[2]) * t;
      }
      // Approximate normal(0, 12) via Irwin-Hall (sum of 3 uniforms centered at 0).
      const nR = (noiseRng() + noiseRng() + noiseRng() - 1.5) * 24;
      const nG = (noiseRng() + noiseRng() + noiseRng() - 1.5) * 24;
      const nB = (noiseRng() + noiseRng() + noiseRng() - 1.5) * 24;
      const p = i * 4;
      data[p] = Math.max(0, Math.min(255, Math.round(r + nR)));
      data[p + 1] = Math.max(0, Math.min(255, Math.round(g + nG)));
      data[p + 2] = Math.max(0, Math.min(255, Math.round(b + nB)));
      data[p + 3] = 255;
    }
    ctx.putImageData(imgData, ax0, ay0);
    return;
  }

  // Fallback for lightweight mock 2D contexts without createImageData/putImageData.
  const grad = ctx.createLinearGradient(ax0, ay0, ax0 + aw, ay0 + ah);
  grad.addColorStop(0, rgbCss(cDark));
  grad.addColorStop(0.6, rgbCss(cMid));
  grad.addColorStop(1, rgbCss(cHi));
  ctx.fillStyle = grad;
  ctx.fillRect(ax0, ay0, aw, ah);
}

/** Paint a single 2x-supersampled Toy Game card face at exact `480x672` (portrait) or `672x480` (landscape). */
export function paintToyCardAt2x(ctx: CanvasRenderingContext2D, spec: ToyCardSpec): { width: number; height: number } {
  const rgb = COLORS[spec.color] ?? [112, 130, 158];
  const isLandscape = spec.kind === "site";
  const w = isLandscape ? TOY_CARD_LANDSCAPE_2X.width : TOY_CARD_PORTRAIT_2X.width;
  const h = isLandscape ? TOY_CARD_LANDSCAPE_2X.height : TOY_CARD_PORTRAIT_2X.height;
  const rng = new PyRandom(`toy-v6-${spec.id}`);

  let idSum = 0;
  let seedNum = 37;
  for (let i = 0; i < spec.id.length; i += 1) {
    const code = spec.id.charCodeAt(i);
    idSum += code;
    seedNum += code * (i + 3);
  }
  const cost = (idSum % 5) + 1;
  const pwr = `${cost * 1000}`;

  // Dark canvas backing + outer cream TCG border + colored frame.
  ctx.fillStyle = "rgb(18, 16, 24)";
  ctx.fillRect(0, 0, w, h);
  fillStrokeRounded(ctx, 12, 12, w - 24, h - 24, 18, "rgb(244, 240, 232)", "rgb(40, 38, 48)", 4);
  fillStrokeRounded(
    ctx,
    22,
    22,
    w - 44,
    h - 44,
    14,
    shade(rgb, spec.alternate ? 0.45 : 0.9),
    "rgb(28, 26, 36)",
    3,
  );

  let ax0: number;
  let ay0: number;
  let ax1: number;
  let ay1: number;
  let tx0: number;
  let ty0: number;
  let tx1: number;
  let ty1: number;

  ctx.textBaseline = "top";
  if (isLandscape) {
    ax0 = 34;
    ay0 = 92;
    ax1 = 404;
    ay1 = h - 52;
    tx0 = 418;
    ty0 = 92;
    tx1 = w - 34;
    ty1 = h - 52;
    fillStrokeRounded(ctx, 34, 32, w - 68, 50, 10, "rgb(250, 248, 242)", "rgb(24, 22, 32)", 3);
    fillStrokeCircle(ctx, 57, 55, 29, shade(rgb, 0.5), "rgb(250, 248, 242)", 4);
    ctx.fillStyle = "#ffffff";
    ctx.font = "700 32px system-ui, -apple-system, sans-serif";
    ctx.fillText(String(cost), 48, 39);
    ctx.fillStyle = "rgb(20, 18, 27)";
    ctx.font = "700 28px system-ui, -apple-system, sans-serif";
    ctx.fillText(spec.name, 98, 43);
    ctx.fillStyle = "rgb(138, 32, 42)";
    ctx.font = "700 26px system-ui, -apple-system, sans-serif";
    ctx.fillText("SITE", w - 118, 44);
  } else {
    ax0 = 34;
    ay0 = 96;
    ax1 = w - 34;
    ay1 = 412;
    tx0 = 34;
    ty0 = 424;
    tx1 = w - 34;
    ty1 = h - 52;
    fillStrokeRounded(ctx, 34, 32, w - 68, 54, 10, "rgb(250, 248, 242)", "rgb(24, 22, 32)", 3);
    fillStrokeCircle(ctx, 58, 56, 30, shade(rgb, 0.5), "rgb(250, 248, 242)", 4);
    ctx.fillStyle = "#ffffff";
    ctx.font = "700 34px system-ui, -apple-system, sans-serif";
    ctx.fillText(String(cost), 48, 39);
    ctx.fillStyle = "rgb(20, 18, 27)";
    ctx.font = "700 28px system-ui, -apple-system, sans-serif";
    ctx.fillText(spec.name, 100, 45);
    ctx.fillStyle = "rgb(138, 32, 42)";
    ctx.font = "700 26px system-ui, -apple-system, sans-serif";
    ctx.fillText(pwr, w - 122, 46);
  }

  // Clipped art box: painterly backdrop + 34 deterministic triangles + bold foreground emblem.
  const aw = ax1 - ax0;
  const ah = ay1 - ay0;
  ctx.save();
  ctx.beginPath();
  ctx.rect(ax0, ay0, aw, ah);
  ctx.clip();

  paintArtBackdrop(ctx, ax0, ay0, aw, ah, rgb, seedNum);

  ctx.translate(ax0, ay0);
  for (let i = 0; i < 34; i += 1) {
    const pts: Array<[number, number]> = [
      [rng.randrange(0, aw), rng.randrange(0, ah)],
      [rng.randrange(0, aw), rng.randrange(0, ah)],
      [rng.randrange(0, aw), rng.randrange(0, ah)],
    ];
    const fill = shade(rgb, rng.uniform(0.3, 1.58));
    const hasOutline = rng.random() > 0.66;
    drawPolygon(ctx, pts, fill, hasOutline ? "#ffffff" : undefined, hasOutline ? 1 : 0);
  }

  const cx = Math.floor(aw / 2) + rng.randrange(-24, 25);
  const cy = Math.floor(ah / 2) + rng.randrange(-10, 11);
  const r = Math.floor(Math.min(aw, ah) / 3);
  const efill = shade(rgb, spec.alternate ? 0.48 : 1.22);
  const ifill = spec.alternate ? shade(rgb, 1.45) : "rgb(255, 250, 235)";

  switch (spec.shape) {
    case "Circle":
      fillStrokeCircle(ctx, cx + 8, cy + 8, r, "rgb(20, 18, 27)");
      fillStrokeCircle(ctx, cx, cy, r, efill, "rgb(20, 18, 27)", 9);
      fillStrokeCircle(ctx, cx, cy, Math.max(8, r - 20), ifill, shade(rgb, 0.45), 5);
      break;
    case "Square":
      ctx.fillStyle = "rgb(20, 18, 27)";
      ctx.fillRect(cx - r + 8, cy - r + 8, r * 2, r * 2);
      ctx.fillStyle = efill;
      ctx.fillRect(cx - r, cy - r, r * 2, r * 2);
      ctx.strokeStyle = "rgb(20, 18, 27)";
      ctx.lineWidth = 9;
      ctx.strokeRect(cx - r, cy - r, r * 2, r * 2);
      ctx.fillStyle = ifill;
      ctx.fillRect(cx - r + 22, cy - r + 22, (r - 22) * 2, (r - 22) * 2);
      ctx.strokeStyle = shade(rgb, 0.45);
      ctx.lineWidth = 5;
      ctx.strokeRect(cx - r + 22, cy - r + 22, (r - 22) * 2, (r - 22) * 2);
      break;
    case "Triangle":
      drawPolygon(
        ctx,
        [
          [cx + 8, cy - r - 2],
          [cx + r + 18, cy + r + 8],
          [cx - r - 2, cy + r + 8],
        ],
        "rgb(20, 18, 27)",
      );
      drawPolygon(
        ctx,
        [
          [cx, cy - r - 10],
          [cx + r + 10, cy + r],
          [cx - r - 10, cy + r],
        ],
        efill,
        "rgb(20, 18, 27)",
        9,
      );
      drawPolygon(
        ctx,
        [
          [cx, cy - r + 20],
          [cx + r - 18, cy + r - 18],
          [cx - r + 18, cy + r - 18],
        ],
        ifill,
      );
      break;
    case "Diamond":
      drawPolygon(
        ctx,
        [
          [cx + 8, cy - r - 4],
          [cx + r + 8, cy + 8],
          [cx + 8, cy + r + 20],
          [cx - r + 8, cy + 8],
        ],
        "rgb(20, 18, 27)",
      );
      drawPolygon(
        ctx,
        [
          [cx, cy - r - 12],
          [cx + r, cy],
          [cx, cy + r + 12],
          [cx - r, cy],
        ],
        efill,
        "rgb(20, 18, 27)",
        9,
      );
      drawPolygon(
        ctx,
        [
          [cx, cy - r + 22],
          [cx + r - 22, cy],
          [cx, cy + r - 22],
          [cx - r + 22, cy],
        ],
        ifill,
      );
      break;
    case "Stripes": {
      const step = Math.max(44, Math.floor((ah - 56) / 5));
      for (let j = 0; j < 5; j += 1) {
        const sy = 26 + j * step;
        const sx = 30 + j * 8;
        const sw = aw - 30 - (4 - j) * 8 - sx;
        fillStrokeRounded(ctx, sx, sy, sw, 26, 8, j % 2 === 0 ? efill : ifill, "rgb(20, 18, 27)", 5);
      }
      break;
    }
    case "Ring":
      fillStrokeCircle(ctx, cx, cy, r - 13, null, ifill, 26);
      fillStrokeCircle(ctx, cx, cy, r, null, "rgb(20, 18, 27)", 6);
      fillStrokeCircle(ctx, cx, cy, 30, efill, "rgb(20, 18, 27)", 5);
      break;
  }
  ctx.restore();

  // Art frame border.
  ctx.strokeStyle = "rgb(24, 22, 32)";
  ctx.lineWidth = 4;
  ctx.strokeRect(ax0, ay0, aw, ah);

  // Dense high-contrast parchment rules text box.
  fillStrokeRounded(ctx, tx0, ty0, tx1 - tx0, ty1 - ty0, 10, "rgb(252, 250, 244)", "rgb(24, 22, 32)", 3);
  fillStrokeRounded(ctx, tx0 + 12, ty0 + 12, 138, 32, 7, shade(rgb, 0.62));
  ctx.fillStyle = "#ffffff";
  ctx.font = "700 20px system-ui, -apple-system, sans-serif";
  ctx.fillText("[On Play]", tx0 + 22, ty0 + 18);

  if (!isLandscape) {
    ctx.fillStyle = "rgb(40, 36, 52)";
    ctx.font = "600 20px system-ui, -apple-system, sans-serif";
    ctx.fillText(`${spec.kind.toUpperCase()} · ${spec.color}`, tx0 + 162, ty0 + 18);
    const rules = [
      "Draw 1 card, then reveal the top card",
      `of your deck. If it shares ${spec.color}`,
      "affinity, add it to hand and gain +1000",
      "power until end of your opponent's turn.",
      "[Activate: Main] Rest this card: draw 1.",
    ];
    ctx.fillStyle = "rgb(22, 20, 28)";
    ctx.font = "500 18px system-ui, -apple-system, sans-serif";
    for (let li = 0; li < rules.length; li += 1) {
      ctx.fillText(rules[li]!, tx0 + 16, ty0 + 56 + li * 27, tx1 - tx0 - 32);
    }
  } else {
    const rules = [
      `SITE · ${spec.color}`,
      "Units here gain",
      "+1000 power.",
      "[Main] Rest this",
      "site: draw 1 card,",
      "then discard 1.",
      "Trigger: Active.",
    ];
    ctx.fillStyle = "rgb(22, 20, 28)";
    ctx.font = "500 20px system-ui, -apple-system, sans-serif";
    for (let li = 0; li < rules.length; li += 1) {
      ctx.fillText(rules[li]!, tx0 + 14, ty0 + 58 + li * 35, tx1 - tx0 - 28);
    }
  }

  // Footer line matching tests/toy_game.py.
  ctx.fillStyle = "rgb(252, 250, 244)";
  ctx.font = "600 18px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillText(`${spec.id}  R   TABLETOPCV TOY DEMO`, 38, h - 45);
  return { width: w, height: h };
}

/** Retrieve or build a cached 2x offscreen `<canvas>` for `spec` (null when `document` is absent). */
function getCachedCardCanvas(spec: ToyCardSpec): HTMLCanvasElement | null {
  if (typeof document === "undefined" || typeof document.createElement !== "function") return null;
  const cached = cardCanvasCache.get(spec.id);
  if (cached) return cached;
  const isLandscape = spec.kind === "site";
  const off = document.createElement("canvas");
  off.width = isLandscape ? TOY_CARD_LANDSCAPE_2X.width : TOY_CARD_PORTRAIT_2X.width;
  off.height = isLandscape ? TOY_CARD_LANDSCAPE_2X.height : TOY_CARD_PORTRAIT_2X.height;
  const offCtx = off.getContext("2d");
  if (!offCtx) return null;
  paintToyCardAt2x(offCtx, spec);
  cardCanvasCache.set(spec.id, off);
  return off;
}

/** Render 6 Toy Game cards on a 16:9 dark tabletop mat with gentle camera sway. */
export function renderToyTableFrame(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  cards: readonly ToyCardSpec[],
  phaseSec: number,
): DrawnToyCard[] {
  // Subtle dark slate playmat background matching the verified CWS demo table.
  const grad = ctx.createLinearGradient(0, 0, width, height);
  grad.addColorStop(0, "rgb(34, 38, 50)");
  grad.addColorStop(1, "rgb(26, 29, 40)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);

  // Subtle playmat border and center line.
  const insetX = Math.round(width * 0.028);
  const insetY = Math.round(height * 0.038);
  roundedRectPath(ctx, insetX, insetY, width - insetX * 2, height - insetY * 2, 14);
  ctx.strokeStyle = "rgba(196, 181, 253, 0.18)";
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(insetX, height / 2);
  ctx.lineTo(width - insetX, height / 2);
  ctx.stroke();

  const dx = Math.sin(phaseSec * 0.55) * 6;
  const dy = Math.cos(phaseSec * 0.42) * 4;

  // 3x2 grid slots; portrait cards use 5:7 (0.145 * width), landscape `site` cards use 7:5 centered in slot.
  const portraitW = Math.round(width * 0.145);
  const portraitH = Math.round(portraitW * 1.4);
  const cols = 3;
  const rows = 2;
  const slotW = (width - insetX * 2) / cols;
  const slotH = (height - insetY * 2) / rows;

  ctx.imageSmoothingEnabled = true;
  if ("imageSmoothingQuality" in ctx) {
    ctx.imageSmoothingQuality = "high";
  }

  const drawn: DrawnToyCard[] = [];
  const subset = cards.slice(0, cols * rows);
  for (let i = 0; i < subset.length; i += 1) {
    const spec = subset[i]!;
    const col = i % cols;
    const row = Math.floor(i / cols);
    const isLandscape = spec.kind === "site";
    const drawW = isLandscape ? portraitH : portraitW;
    const drawH = isLandscape ? portraitW : portraitH;
    const cx = insetX + slotW * (col + 0.5) + dx;
    const cy = insetY + slotH * (row + 0.5) + dy;
    const x = Math.round(cx - drawW / 2);
    const y = Math.round(cy - drawH / 2);

    // Subtle drop shadow beneath card on the dark playmat.
    ctx.fillStyle = "rgba(0, 0, 0, 0.48)";
    roundedRectPath(ctx, x + 5, y + 6, drawW, drawH, 8);
    ctx.fill();

    const cached = getCachedCardCanvas(spec);
    if (cached) {
      ctx.drawImage(cached, x, y, drawW, drawH);
    } else {
      const natW = isLandscape ? TOY_CARD_LANDSCAPE_2X.width : TOY_CARD_PORTRAIT_2X.width;
      const natH = isLandscape ? TOY_CARD_LANDSCAPE_2X.height : TOY_CARD_PORTRAIT_2X.height;
      ctx.save();
      ctx.translate(x, y);
      ctx.scale(drawW / natW, drawH / natH);
      paintToyCardAt2x(ctx, spec);
      ctx.restore();
    }

    drawn.push({
      card: spec,
      box: { x: x / width, y: y / height, width: drawW / width, height: drawH / height },
    });
  }
  return drawn;
}
