// SPDX-License-Identifier: Apache-2.0
// Pure procedural synthetic Toy Game table renderer (zero committed .png / .mp4 binaries).
// Draws the same 20 geometric cards as `tests/toy_game.py` onto a dark felt table canvas with
// gentle breathing motion so CWS reviewers and users can test TabletopCV 100% offline.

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

const COLORS: Record<string, [number, number, number]> = {
  Amber: [232, 163, 23],
  Azure: [38, 132, 214],
  Coral: [240, 108, 92],
  Jade: [46, 160, 110],
  Plum: [126, 62, 150],
  Slate: [92, 104, 122],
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

function shade(rgb: readonly [number, number, number], factor: number): string {
  const r = Math.max(0, Math.min(255, Math.round(rgb[0] * factor)));
  const g = Math.max(0, Math.min(255, Math.round(rgb[1] * factor)));
  const b = Math.max(0, Math.min(255, Math.round(rgb[2] * factor)));
  return `rgb(${r}, ${g}, ${b})`;
}

function drawToyCard(ctx: CanvasRenderingContext2D, spec: ToyCardSpec, x: number, y: number, w: number, h: number): void {
  const rgb = COLORS[spec.color] ?? [120, 120, 140];
  ctx.save();
  ctx.translate(x, y);

  // Drop shadow on felt table
  ctx.fillStyle = "rgba(0, 0, 0, 0.45)";
  ctx.fillRect(5, 6, w, h);

  // Card body & border
  ctx.fillStyle = shade(rgb, spec.alternate ? 1.25 : 0.35);
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = shade(rgb, 1.4);
  ctx.lineWidth = Math.max(2, w * 0.025);
  ctx.strokeRect(2, 2, w - 4, h - 4);

  // Title bar
  const pad = w * 0.06;
  const headerH = h * 0.1;
  ctx.fillStyle = shade(rgb, 0.7);
  ctx.fillRect(pad, pad, w - pad * 2, headerH);
  ctx.fillStyle = "#ffffff";
  ctx.font = `600 ${Math.max(10, Math.round(w * 0.085))}px system-ui, sans-serif`;
  ctx.textBaseline = "middle";
  ctx.fillText(spec.name, pad + 6, pad + headerH / 2, w - pad * 2 - 12);

  // Footer bar
  const footerH = h * 0.085;
  ctx.fillStyle = "rgb(24, 24, 28)";
  ctx.fillRect(pad, h - pad - footerH, w - pad * 2, footerH);
  ctx.fillStyle = "rgb(230, 230, 230)";
  ctx.font = `500 ${Math.max(9, Math.round(w * 0.065))}px ui-monospace, monospace`;
  ctx.fillText(`${spec.id}  ${spec.kind}`, pad + 6, h - pad - footerH / 2, w - pad * 2 - 12);

  // Center shape matching tests/toy_game.py
  const sx = w * 0.17;
  const sy = h * 0.21;
  const sw = w - sx * 2;
  const sh = h - sy - pad - footerH - h * 0.06;
  const cx = sx + sw / 2;
  const cy = sy + sh / 2;
  const fill = shade(rgb, spec.alternate ? 0.5 : 1.0);
  const stroke = shade(rgb, spec.alternate ? 0.2 : 1.5);

  ctx.fillStyle = fill;
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 3;

  switch (spec.shape) {
    case "Circle":
      ctx.beginPath();
      ctx.ellipse(cx, cy, sw / 2, sh / 2, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      break;
    case "Square":
      ctx.fillRect(sx, sy, sw, sh);
      ctx.strokeRect(sx, sy, sw, sh);
      break;
    case "Triangle":
      ctx.beginPath();
      ctx.moveTo(cx, sy);
      ctx.lineTo(sx + sw, sy + sh);
      ctx.lineTo(sx, sy + sh);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      break;
    case "Diamond":
      ctx.beginPath();
      ctx.moveTo(cx, sy);
      ctx.lineTo(sx + sw, cy);
      ctx.lineTo(cx, sy + sh);
      ctx.lineTo(sx, cy);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      break;
    case "Stripes": {
      const step = Math.max(6, Math.floor(sh / 8));
      for (let idx = 0, yy = sy; yy < sy + sh; idx += 1, yy += step) {
        ctx.fillStyle = idx % 2 === 0 ? fill : stroke;
        ctx.fillRect(sx, yy, sw, Math.min(step - 1, sy + sh - yy));
      }
      break;
    }
    case "Ring":
      ctx.beginPath();
      ctx.ellipse(cx, cy, sw / 2, sh / 2, 0, 0, Math.PI * 2);
      ctx.lineWidth = Math.max(6, w * 0.065);
      ctx.strokeStyle = fill;
      ctx.stroke();
      ctx.beginPath();
      ctx.ellipse(cx, cy, sw * 0.3, sh * 0.3, 0, 0, Math.PI * 2);
      ctx.lineWidth = 3;
      ctx.strokeStyle = stroke;
      ctx.stroke();
      break;
  }

  ctx.restore();
}

/** Render 6 Toy Game cards on a 960x540 dark tabletop mat with gentle camera sway. */
export function renderToyTableFrame(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  cards: readonly ToyCardSpec[],
  phaseSec: number,
): DrawnToyCard[] {
  // Subtle dark felt background
  const grad = ctx.createLinearGradient(0, 0, width, height);
  grad.addColorStop(0, "#151420");
  grad.addColorStop(1, "#0d0c14");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);

  // Subtle playmat grid line
  ctx.strokeStyle = "rgba(196, 181, 253, 0.14)";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(24, 24, width - 48, height - 48);
  ctx.beginPath();
  ctx.moveTo(24, height / 2);
  ctx.lineTo(width - 24, height / 2);
  ctx.stroke();

  const dx = Math.sin(phaseSec * 0.55) * 6;
  const dy = Math.cos(phaseSec * 0.42) * 4;
  const cardW = Math.round(width * 0.155);
  const cardH = Math.round(cardW * 1.4);
  const cols = 3;
  const rows = 2;
  const colGap = Math.round((width - cols * cardW) / (cols + 1));
  const rowGap = Math.round((height - rows * cardH) / (rows + 1));

  const drawn: DrawnToyCard[] = [];
  const subset = cards.slice(0, cols * rows);
  for (let i = 0; i < subset.length; i += 1) {
    const spec = subset[i]!;
    const col = i % cols;
    const row = Math.floor(i / cols);
    const x = Math.round(colGap + col * (cardW + colGap) + dx);
    const y = Math.round(rowGap + row * (cardH + rowGap) + dy);
    drawToyCard(ctx, spec, x, y, cardW, cardH);
    drawn.push({
      card: spec,
      box: { x: x / width, y: y / height, width: cardW / width, height: cardH / height },
    });
  }
  return drawn;
}
