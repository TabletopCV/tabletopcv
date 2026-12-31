// SPDX-License-Identifier: Apache-2.0
// Real-weights verification gate for the Chrome Mode A extension.
//
// Builds (or reuses) a store build against the pinned v0.25.0 universal weights, renders all 3
// Toy Game decks (18 base cards, including landscape site cards TOY-017/TOY-018) via the real
// `src/toy-renderer.ts` Canvas 2D renderer in headless Chrome at 960x540, and runs
// Python `cardvision` inference against the built `dist/toy/bank.bin` on BOTH `Quad-S` and
// `Quad-Nano`. Fails non-zero unless 18/18 base cards match by exact name with 0 wrong and 0 backs.
//
// Usage:
//   node scripts/verify-real-weights.mjs [--weights-dir DIR] [--dist DIR] [--chrome PATH] [--optional]

import { execFileSync, spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import http from "node:http";
import { homedir, tmpdir } from "node:os";
import { extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

import { build as esbuild } from "esbuild";

import { runBuild } from "./build.mjs";
import { verifyPinnedWeightsDir } from "./fetch-weights.mjs";

const extRoot = fileURLToPath(new URL("..", import.meta.url));
const repoRoot = resolve(extRoot, "..");

const FRAME_W = 960;
const FRAME_H = 540;
const DECK_OFFSETS = [0, 6, 12]; // 18 base cards (TOY-001..TOY-018, incl. landscape TOY-017/TOY-018)

function findPython() {
  const candidates = [
    process.env.PYTHON,
    join(repoRoot, ".venv", "bin", "python"),
    resolve(repoRoot, "../..", ".venv", "bin", "python"),
    "python3",
  ].filter(Boolean);
  const env = { ...process.env, PYTHONPATH: process.env.PYTHONPATH ? `${repoRoot}:${process.env.PYTHONPATH}` : repoRoot };
  for (const bin of candidates) {
    if (bin === "python3" || existsSync(bin)) {
      try {
        execFileSync(bin, ["-c", "import cardvision, onnxruntime, PIL"], { cwd: repoRoot, env, stdio: "ignore" });
        return { bin, env };
      } catch {
        // Try next Python interpreter.
      }
    }
  }
  return null;
}

function findChrome(explicitPath) {
  if (explicitPath) {
    if (!existsSync(explicitPath)) throw new Error(`Chrome binary not found at --chrome ${explicitPath}`);
    return explicitPath;
  }
  if (process.env.CHROME && existsSync(process.env.CHROME)) {
    return process.env.CHROME;
  }
  if (process.platform === "darwin") {
    const macApp = join("/", "Applications", "Google Chrome.app", "Contents", "MacOS", "Google Chrome");
    if (existsSync(macApp)) return macApp;
  }
  for (const cmd of ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser"]) {
    try {
      const found = execFileSync("which", [cmd], { encoding: "utf-8", stdio: ["ignore", "pipe", "ignore"] }).trim();
      if (found && existsSync(found)) return found;
    } catch {
      // Try next command name.
    }
  }
  throw new Error("Could not find Chrome or Chromium. Pass --chrome PATH or set CHROME=PATH.");
}

class CDPClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.nextId = 1;
    this.pending = new Map();
    this.ready = new Promise((res, rej) => {
      this.ws.addEventListener("open", res);
      this.ws.addEventListener("error", rej);
    });
    this.ws.addEventListener("message", (ev) => {
      const msg = JSON.parse(String(ev.data));
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve: res, reject: rej } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) rej(new Error(`${msg.error.message} (${msg.error.code})`));
        else res(msg.result);
      }
    });
  }

  send(method, params = {}, sessionId = undefined) {
    const id = this.nextId++;
    const payload = sessionId ? { id, method, params, sessionId } : { id, method, params };
    return new Promise((res, rej) => {
      this.pending.set(id, { resolve: res, reject: rej });
      this.ws.send(JSON.stringify(payload));
    });
  }

  close() {
    this.ws.close();
  }
}

async function renderDecksInChrome(workDir, chromeBin) {
  const pageDir = join(workDir, "render-page");
  const profileDir = join(workDir, "chrome-profile");
  mkdirSync(pageDir, { recursive: true });
  mkdirSync(profileDir, { recursive: true });

  await esbuild({
    entryPoints: [join(extRoot, "src", "toy-renderer.ts")],
    bundle: true,
    format: "esm",
    platform: "browser",
    target: "es2022",
    outfile: join(pageDir, "toy-renderer.js"),
    logLevel: "warning",
  });

  writeFileSync(
    join(pageDir, "harness.js"),
    `import { clearToyCardCache, renderToyTableFrame, TOY_GAME_CARDS } from "./toy-renderer.js";
window.__renderDeck = (offset, width, height) => {
  clearToyCardCache();
  const canvas = document.getElementById("c");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  const cards = TOY_GAME_CARDS.slice(offset, offset + 6);
  const drawn = renderToyTableFrame(ctx, width, height, cards, 0);
  return {
    dataUrl: canvas.toDataURL("image/png"),
    drawn: drawn.map((d) => ({ id: d.card.id, name: d.card.name, kind: d.card.kind, box: d.box })),
  };
};
window.__harnessReady = true;
`,
  );
  writeFileSync(
    join(pageDir, "index.html"),
    `<!doctype html><html><body><canvas id="c" width="${FRAME_W}" height="${FRAME_H}"></canvas><script type="module" src="/harness.js"></script></body></html>\n`,
  );

  const mime = { ".html": "text/html; charset=utf-8", ".js": "application/javascript; charset=utf-8" };
  const server = http.createServer((req, res) => {
    const pathname = new URL(req.url ?? "/", "http://127.0.0.1").pathname;
    const file = join(pageDir, pathname === "/" ? "index.html" : pathname.replace(/^\/+/, ""));
    if (!existsSync(file)) {
      res.writeHead(404);
      res.end("Not Found");
      return;
    }
    res.writeHead(200, { "Content-Type": mime[extname(file)] ?? "application/octet-stream" });
    res.end(readFileSync(file));
  });

  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const { port } = server.address();
  const pageUrl = `http://127.0.0.1:${port}/`;

  const chrome = spawn(
    chromeBin,
    [
      "--headless=new",
      "--remote-debugging-port=0",
      `--user-data-dir=${profileDir}`,
      "--no-first-run",
      "--no-default-browser-check",
      "--disable-background-networking",
      "--disable-sync",
      `--window-size=${FRAME_W},${FRAME_H}`,
      "about:blank",
    ],
    { stdio: ["ignore", "pipe", "pipe"] },
  );

  let cdp = null;
  try {
    const wsUrl = await new Promise((resolveWs, rejectWs) => {
      let stderr = "";
      const timer = setTimeout(() => rejectWs(new Error(`Timed out waiting for headless Chrome DevTools. stderr:\n${stderr}`)), 15_000);
      chrome.stderr.on("data", (chunk) => {
        stderr += chunk.toString();
        const m = stderr.match(/DevTools listening on (ws:\/\/[^\s]+)/);
        if (m) {
          clearTimeout(timer);
          resolveWs(m[1]);
        }
      });
      chrome.on("exit", (code) => {
        clearTimeout(timer);
        rejectWs(new Error(`Chrome exited early (${code}): ${stderr}`));
      });
    });

    cdp = new CDPClient(wsUrl);
    await cdp.ready;
    const { targetId } = await cdp.send("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true });
    await cdp.send("Page.enable", {}, sessionId);
    await cdp.send("Runtime.enable", {}, sessionId);
    await cdp.send("Page.navigate", { url: pageUrl }, sessionId);

    for (let i = 0; i < 60; i += 1) {
      const ready = await cdp.send("Runtime.evaluate", { expression: "Boolean(window.__harnessReady)", returnByValue: true }, sessionId);
      if (ready.result?.value === true) break;
      await new Promise((r) => setTimeout(r, 100));
    }

    const decks = [];
    for (let i = 0; i < DECK_OFFSETS.length; i += 1) {
      const offset = DECK_OFFSETS[i];
      const evalRes = await cdp.send(
        "Runtime.evaluate",
        { expression: `window.__renderDeck(${offset}, ${FRAME_W}, ${FRAME_H})`, returnByValue: true },
        sessionId,
      );
      if (evalRes.exceptionDetails) {
        throw new Error(`Canvas render failed for deck ${i + 1}: ${evalRes.exceptionDetails.text}`);
      }
      const { dataUrl, drawn } = evalRes.result.value;
      const b64 = String(dataUrl).replace(/^data:image\/png;base64,/, "");
      const pngPath = join(workDir, `deck-${i + 1}.png`);
      writeFileSync(pngPath, Buffer.from(b64, "base64"));
      decks.push({ deck: i + 1, offset, pngPath, drawn });
    }
    return decks;
  } finally {
    cdp?.close();
    if (chrome.exitCode === null) {
      await new Promise((r) => {
        const timer = setTimeout(() => {
          chrome.kill("SIGKILL");
          r();
        }, 2000);
        chrome.once("exit", () => {
          clearTimeout(timer);
          r();
        });
        chrome.kill("SIGTERM");
      });
    }
    server.close();
  }
}

function runPythonInferenceVerification(pythonInfo, { weightsDir, toyDir, decksManifestPath }) {
  const pyScript = `
import json, pathlib, sys
import numpy as np
from PIL import Image
from cardvision.core.catalog import load_catalog
from cardvision.infer.pipeline import Pipeline
from cardvision.recognize import AcceptRule

weights_dir = pathlib.Path(sys.argv[1])
toy_dir = pathlib.Path(sys.argv[2])
decks = json.loads(pathlib.Path(sys.argv[3]).read_text(encoding="utf-8"))

pack = json.loads((toy_dir / "tabletopcv-pack.json").read_text(encoding="utf-8"))
bank_entry = pack["banks"][0]
catalog = load_catalog(toy_dir / pack["catalog"]["path"])
bank_path = toy_dir / bank_entry["path"]
rec_path = weights_dir / "universal_dinov2_s_spatial.onnx"
rule = AcceptRule(
    tau=float(bank_entry["acceptTau"]),
    delta=float(bank_entry["acceptDelta"]),
    rotation_retry=bool(bank_entry.get("rotationRetry", True)),
)

detectors = [
    ("Quad-S", weights_dir / "yolox_s_quad_v33_960x544-int8w.onnx"),
    ("Quad-Nano", weights_dir / "yolox_nano_quad_v3_640x384-fp16w.onnx"),
]

def box_iou(a, b):
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax0 + aw, bx0 + bw)
    iy1 = min(ay0 + ah, by0 + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0

summary = []
failed = False

for label, det_path in detectors:
    pipe = Pipeline.open(det_path, rec_path, bank_path, catalog, rule)
    matched = 0
    total = 0
    wrong = 0
    backs = 0
    spurious_backs = 0
    misses = []

    for deck in decks:
        img = np.asarray(Image.open(deck["pngPath"]).convert("RGB"))
        h, w = img.shape[:2]
        res = pipe.analyze(img, name=f"deck-{deck['deck']}.png")
        frame_backs = [c for c in res.cards if c.class_name == "back"]
        matched_back_indices = set()

        faces = [c for c in res.cards if c.is_face]
        used_faces = set()
        for exp in deck["drawn"]:
            total += 1
            eb = (
                exp["box"]["x"] * w,
                exp["box"]["y"] * h,
                exp["box"]["width"] * w,
                exp["box"]["height"] * h,
            )
            for bi, back in enumerate(frame_backs):
                biou = box_iou(eb, back.box)
                if biou >= 0.3:
                    backs += 1
                    matched_back_indices.add(bi)
                    misses.append(
                        f"{label} deck-{deck['deck']} {exp['id']} ({exp['name']}): "
                        f"card misclassified as cls=back (IoU={biou:.2f}, score={back.score:.3f})"
                    )
            best_idx = None
            best_iou = 0.0
            for fi, face in enumerate(faces):
                iou = box_iou(eb, face.box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = fi
            if best_idx is None or best_iou < 0.3:
                misses.append(f"{label} deck-{deck['deck']} {exp['id']} ({exp['name']}): missed detection (best IoU {best_iou:.2f})")
                continue
            used_faces.add(best_idx)
            rec = faces[best_idx].recognition
            if rec is None or not rec.accepted:
                top_name = rec.top_name if rec is not None else None
                sim = round(rec.similarity, 3) if rec is not None else None
                misses.append(f"{label} deck-{deck['deck']} {exp['id']} ({exp['name']}): unaccepted (top={top_name}, sim={sim})")
                continue
            if rec.name != exp["name"]:
                wrong += 1
                misses.append(f"{label} deck-{deck['deck']} {exp['id']}: expected {exp['name']!r}, got {rec.name!r} (sim={rec.similarity:.3f})")
                continue
            matched += 1

        spurious_backs += len(frame_backs) - len(matched_back_indices)
        for fi, face in enumerate(faces):
            if fi not in used_faces and face.recognition is not None and face.recognition.accepted:
                wrong += 1
                misses.append(f"{label} deck-{deck['deck']}: unexpected extra accepted card {face.recognition.name!r}")

    ok = matched == total and wrong == 0 and backs == 0 and len(misses) == 0
    if not ok:
        failed = True
    summary.append({
        "detector": label,
        "matched": matched,
        "total": total,
        "wrong": wrong,
        "backs": backs,
        "spuriousBacks": spurious_backs,
        "ok": ok,
        "misses": misses,
    })

print(json.dumps({"ok": not failed, "results": summary}))
`;
  const stdout = execFileSync(
    pythonInfo.bin,
    ["-c", pyScript, weightsDir, toyDir, decksManifestPath],
    { cwd: repoRoot, env: pythonInfo.env, encoding: "utf-8", stdio: ["ignore", "pipe", "inherit"] },
  );
  return JSON.parse(stdout.trim().split("\n").at(-1));
}

async function main() {
  const { values } = parseArgs({
    options: {
      "weights-dir": { type: "string" },
      dist: { type: "string" },
      chrome: { type: "string" },
      optional: { type: "boolean", default: false },
    },
  });

  const weightsDir = resolve(
    values["weights-dir"] ?? process.env.TABLETOPCV_WEIGHTS_DIR ?? join(homedir(), "Downloads", "cardvision-weights"),
  );
  const weightErrors = verifyPinnedWeightsDir(weightsDir);
  if (weightErrors.length > 0) {
    const msg = `Pinned v0.25.0 weights unavailable in ${weightsDir}:\n  - ${weightErrors.join("\n  - ")}`;
    if (values.optional) {
      console.log(`[verify:real] SKIP (--optional): ${msg}`);
      return;
    }
    console.error(`[verify:real] FAIL: ${msg}\nRun 'npm run fetch-weights' or pass --weights-dir DIR.`);
    process.exit(1);
  }

  const pythonInfo = findPython();
  if (!pythonInfo) {
    console.error("[verify:real] FAIL: Python environment with cardvision, onnxruntime, and Pillow is required.");
    process.exit(1);
  }

  const chromeBin = findChrome(values.chrome);
  const workDir = mkdtempSync(join(tmpdir(), "tabletopcv-verify-real-"));
  try {
    let distDir;
    if (values.dist) {
      distDir = resolve(values.dist);
      if (!existsSync(join(distDir, "toy", "tabletopcv-pack.json"))) {
        throw new Error(`--dist ${distDir} is missing toy/tabletopcv-pack.json`);
      }
    } else {
      distDir = join(workDir, "dist");
      await runBuild({ store: true, weightsDir, out: distDir });
    }

    const modelsMeta = JSON.parse(readFileSync(join(distDir, "weights", "models.json"), "utf-8"));
    if (modelsMeta.standin) {
      throw new Error(`Refusing stand-in build at ${distDir}: verify:real requires real pinned v0.25.0 weights.`);
    }

    const decks = await renderDecksInChrome(workDir, chromeBin);
    const decksManifestPath = join(workDir, "decks.json");
    writeFileSync(decksManifestPath, `${JSON.stringify(decks, null, 2)}\n`, "utf-8");

    const report = runPythonInferenceVerification(pythonInfo, {
      weightsDir,
      toyDir: join(distDir, "toy"),
      decksManifestPath,
    });
    for (const row of report.results) {
      const note = row.spuriousBacks > 0 ? ` (${row.spuriousBacks} ignored non-card back sub-box)` : "";
      console.log(
        `[verify:real] ${row.detector}: ${row.matched}/${row.total} exact names matched, ${row.wrong} wrong, ${row.backs} cards misclassified as cls=back${note}`,
      );
      for (const miss of row.misses) console.error(`  - ${miss}`);
    }
    if (!report.ok) {
      process.exit(1);
    }
  } finally {
    rmSync(workDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  }
}

await main();
