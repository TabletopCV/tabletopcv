// SPDX-License-Identifier: Apache-2.0
// Headless Chrome E2E verification for TabletopCV Studio (/studio/).
// Drives Chrome directly over CDP using Node 24 built-ins (zero extra npm dependencies).
// Serves built `site/dist` through the real `site/worker/handler.ts` (including chunked WASM
// reassembly, route-scoped CSP headers, and HTTP byte-range support for video/spatial files).
//
// Usage:
//   node scripts/studio-e2e.mjs [--dist ../site/dist] [--chrome PATH] [--weights DIR] [--headed]

import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { createReadStream, existsSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { homedir, tmpdir } from "node:os";
import { delimiter, dirname, extname, join, resolve, sep } from "node:path";
import { Readable } from "node:stream";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

import { build as esbuild } from "esbuild";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const browserRoot = dirname(scriptDir);
const repoRoot = dirname(browserRoot);

const CONTENT_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".webp": "image/webp",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".mp4": "video/mp4",
  ".webm": "video/webm",
  ".woff2": "font/woff2",
  ".wasm": "application/wasm",
  ".bin": "application/octet-stream",
  ".onnx": "application/octet-stream",
  ".txt": "text/plain; charset=utf-8",
};

const HF_MOCK_PREFIX = "https://huggingface.co/ryangdev/tabletopcv-demo-v024/resolve/";
const PINNED_DETECTOR_SHA256 = "ff70a77cf4422baf2eff77f7d927f8315b116185003079d4ed58286451c32f03";
const PINNED_RECOGNIZER_SHA256 = "705cf597f61d9723bd7d7271cd9834b684119fbf9d1bd318743b1eb6fe4391f8";

function findChrome(explicitPath) {
  const direct = [explicitPath, process.env.CHROME, process.env.CHROME_PATH].filter(Boolean);
  for (const c of direct) {
    if (existsSync(c)) return c;
  }
  const names = ["google-chrome", "chromium", "chromium-browser", "chrome", "chrome-headless-shell"];
  const pathDirs = (process.env.PATH ?? "").split(delimiter).filter(Boolean);
  for (const dir of pathDirs) {
    for (const name of names) {
      const candidate = join(dir, name);
      if (existsSync(candidate)) return candidate;
    }
  }
  return null;
}

function sha256File(filePath) {
  return createHash("sha256").update(readFileSync(filePath)).digest("hex");
}

function findLocalWeights(explicitDir) {
  const dirs = [
    explicitDir,
    join(homedir(), "Downloads", "tabletopcv-v024-weights"),
    join(homedir(), "Downloads", "cardvision-weights"),
  ].filter(Boolean);
  for (const dir of dirs) {
    const det = join(dir, "yolox_s_quad_v3_960x544-int8w.onnx");
    const rec = join(dir, "universal_dinov2_s_spatial.onnx");
    if (existsSync(det) && existsSync(rec)) {
      if (sha256File(det) === PINNED_DETECTOR_SHA256 && sha256File(rec) === PINNED_RECOGNIZER_SHA256) {
        return { dir, detector: det, recognizer: rec };
      }
    }
  }
  return null;
}

function makeRangeResponse(filePath, contentType, method, rangeHeader) {
  const size = statSync(filePath).size;
  const headers = new Headers({
    "Content-Type": contentType,
    "Accept-Ranges": "bytes",
    "Access-Control-Allow-Origin": "*",
    "Cross-Origin-Resource-Policy": "cross-origin",
  });
  const match = /^bytes=(\d*)-(\d*)$/.exec(rangeHeader ?? "");
  if (match) {
    const start = match[1] ? Number(match[1]) : Math.max(0, size - Number(match[2]));
    const end = match[1] && match[2] ? Math.min(Number(match[2]), size - 1) : size - 1;
    if (!(start >= 0 && start <= end && start < size)) {
      headers.set("Content-Range", `bytes */${size}`);
      return new Response(null, { status: 416, headers });
    }
    headers.set("Content-Range", `bytes ${start}-${end}/${size}`);
    headers.set("Content-Length", String(end - start + 1));
    if (method === "HEAD") return new Response(null, { status: 206, headers });
    const stream = Readable.toWeb(createReadStream(filePath, { start, end }));
    return new Response(stream, { status: 206, headers });
  }
  headers.set("Content-Length", String(size));
  if (method === "HEAD") return new Response(null, { status: 200, headers });
  const stream = Readable.toWeb(createReadStream(filePath));
  return new Response(stream, { status: 200, headers });
}

function resolveStaticFile(distDir, pathname) {
  const decoded = decodeURIComponent(pathname);
  const rel = decoded.endsWith("/") ? `${decoded}index.html` : decoded;
  const normalized = rel.replace(/^\/+/, "");
  const full = resolve(distDir, normalized);
  const root = resolve(distDir);
  if (!(full === root || full.startsWith(root + sep))) return null;
  if (existsSync(full) && statSync(full).isFile()) return full;
  const withIndex = join(full, "index.html");
  if (existsSync(withIndex) && statSync(withIndex).isFile()) return withIndex;
  return null;
}

async function loadWorkerHandler(tempDir) {
  const out = await esbuild({
    entryPoints: [join(repoRoot, "site", "worker", "handler.ts")],
    bundle: true,
    format: "esm",
    platform: "node",
    target: "node22",
    write: false,
  });
  const handlerPath = join(tempDir, "site-worker-handler.mjs");
  writeFileSync(handlerPath, out.outputFiles[0].text, "utf-8");
  const mod = await import(pathToFileURL(handlerPath).href);
  return mod.handleRequest;
}

function buildMockPackFiles(distDir) {
  const toyDir = join(distDir, "packs", "toy");
  const manifestPath = join(toyDir, "tabletopcv-pack.json");
  if (!existsSync(manifestPath)) return null;
  const raw = JSON.parse(readFileSync(manifestPath, "utf-8"));
  const bank = raw.banks?.[0];
  if (!bank) return null;
  const catalogPath = join(toyDir, "catalog.json");
  const bankPath = join(toyDir, "bank.bin");
  if (!existsSync(catalogPath) || !existsSync(bankPath)) return null;
  const spatialPath = join(toyDir, "spatial.bin");
  const hasSpatial = existsSync(spatialPath);
  const mockBase = `${HF_MOCK_PREFIX}mock-e2e`;
  const manifest = {
    ...raw,
    packId: "riftbound",
    displayName: "Riftbound (E2E local)",
    shortName: "Riftbound",
    catalog: {
      ...raw.catalog,
      url: `${mockBase}/catalog.json`,
    },
    banks: [
      {
        ...bank,
        modelProfile: "universal-v0.24",
        // Disable 4-way rotation retry in the mock toy-bank E2E test so 26 real cards on a single
        // frame do not trigger ~100 DINOv2-S WASM passes against an unrelated 20-card bank.
        rotationRetry: false,
        url: `${mockBase}/bank.bin`,
        ...(hasSpatial ? { spatialUrl: `${mockBase}/spatial.bin` } : {}),
      },
    ],
  };
  return {
    manifestJson: JSON.stringify(manifest),
    catalogPath,
    bankPath,
    spatialPath: hasSpatial ? spatialPath : null,
  };
}

async function startSiteServer({ distDir, weights, mockPack, tempDir }) {
  const handleRequest = await loadWorkerHandler(tempDir);
  const assets = {
    async fetch(input, init) {
      const req = input instanceof Request ? input : new Request(String(input), init);
      const url = new URL(req.url);
      const filePath = resolveStaticFile(distDir, url.pathname);
      if (!filePath) return new Response("Not Found", { status: 404 });
      const ext = extname(filePath).toLowerCase();
      const ct = CONTENT_TYPES[ext] ?? "application/octet-stream";
      if (ext === ".mp4" || ext === ".webm" || ext === ".bin") {
        return makeRangeResponse(filePath, ct, req.method, req.headers.get("range"));
      }
      const data = readFileSync(filePath);
      return new Response(req.method === "HEAD" ? null : data, {
        status: 200,
        headers: {
          "Content-Type": ct,
          "Content-Length": String(data.byteLength),
        },
      });
    },
  };

  const server = createServer(async (req, res) => {
    try {
      const addr = server.address();
      const origin = `http://127.0.0.1:${addr.port}`;
      const url = new URL(req.url ?? "/", origin);

      if (url.pathname.startsWith("/__e2e_mock/")) {
        const name = url.pathname.slice("/__e2e_mock/".length);
        let mockRes = null;
        if (name === "riftbound-pack.json" && mockPack) {
          const body = Buffer.from(mockPack.manifestJson, "utf-8");
          mockRes = new Response(req.method === "HEAD" ? null : body, {
            status: 200,
            headers: {
              "Content-Type": "application/json; charset=utf-8",
              "Content-Length": String(body.byteLength),
              "Access-Control-Allow-Origin": "*",
            },
          });
        } else if (name === "catalog.json" && mockPack) {
          mockRes = makeRangeResponse(mockPack.catalogPath, "application/json; charset=utf-8", req.method ?? "GET", req.headers.range);
        } else if (name === "bank.bin" && mockPack) {
          mockRes = makeRangeResponse(mockPack.bankPath, "application/octet-stream", req.method ?? "GET", req.headers.range);
        } else if (name === "spatial.bin" && mockPack?.spatialPath) {
          mockRes = makeRangeResponse(mockPack.spatialPath, "application/octet-stream", req.method ?? "GET", req.headers.range);
        } else if (name === "detector.onnx" && weights) {
          mockRes = makeRangeResponse(weights.detector, "application/octet-stream", req.method ?? "GET", req.headers.range);
        } else if (name === "recognizer.onnx" && weights) {
          mockRes = makeRangeResponse(weights.recognizer, "application/octet-stream", req.method ?? "GET", req.headers.range);
        }
        if (!mockRes) {
          res.writeHead(404).end("Mock Not Found");
          return;
        }
        const headersObj = Object.fromEntries(mockRes.headers.entries());
        res.writeHead(mockRes.status, headersObj);
        if (mockRes.body && req.method !== "HEAD") {
          Readable.fromWeb(mockRes.body).pipe(res);
        } else {
          res.end();
        }
        return;
      }

      const pending = [];
      const ctx = { waitUntil: (p) => pending.push(p) };
      const headers = new Headers();
      for (const [k, v] of Object.entries(req.headers)) {
        if (v === undefined) continue;
        headers.set(k, Array.isArray(v) ? v.join(", ") : v);
      }
      const workerReq = new Request(url.href, { method: req.method ?? "GET", headers });
      const workerRes = await handleRequest(workerReq, { ASSETS: assets }, ctx);
      const outHeaders = Object.fromEntries(workerRes.headers.entries());
      res.writeHead(workerRes.status, outHeaders);
      if (workerRes.body && req.method !== "HEAD") {
        Readable.fromWeb(workerRes.body).pipe(res);
      } else {
        res.end();
      }
      await Promise.allSettled(pending);
    } catch (err) {
      res.writeHead(500, { "Content-Type": "text/plain" }).end(String(err));
    }
  });

  await new Promise((done) => server.listen(0, "127.0.0.1", done));
  const { port } = server.address();
  return { server, origin: `http://127.0.0.1:${port}` };
}

class CdpClient {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.ws = null;
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();
  }

  async connect() {
    this.ws = new WebSocket(this.wsUrl);
    await new Promise((resolve, reject) => {
      this.ws.addEventListener("open", resolve, { once: true });
      this.ws.addEventListener("error", reject, { once: true });
    });
    this.ws.addEventListener("message", (event) => {
      const msg = JSON.parse(String(event.data));
      if (msg.id) {
        const entry = this.pending.get(msg.id);
        if (!entry) return;
        this.pending.delete(msg.id);
        if (msg.error) entry.reject(new Error(`${entry.method}: ${msg.error.message}`));
        else entry.resolve(msg.result);
      } else if (msg.method) {
        const list = this.listeners.get(msg.method) ?? [];
        for (const fn of list) fn(msg.params, msg.sessionId);
      }
    });
  }

  on(method, fn) {
    const list = this.listeners.get(method) ?? [];
    list.push(fn);
    this.listeners.set(method, list);
  }

  send(method, params = {}, sessionId = undefined) {
    const id = this.nextId++;
    const payload = { id, method, params, ...(sessionId ? { sessionId } : {}) };
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, method });
      this.ws.send(JSON.stringify(payload));
    });
  }

  close() {
    try {
      this.ws?.close();
    } catch {
      // Ignore close error.
    }
  }
}

function assert(cond, message) {
  if (!cond) throw new Error(`Assertion failed: ${message}`);
}

async function waitFor(fn, label, timeoutMs = 15_000, pollMs = 100) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const value = await fn();
    if (value) return value;
    await new Promise((r) => setTimeout(r, pollMs));
  }
  throw new Error(`Timed out after ${timeoutMs}ms waiting for: ${label}`);
}

async function launchChrome(chromePath, headed) {
  const userDataDir = mkdtempSync(join(tmpdir(), "tabletopcv-studio-e2e-"));
  const isShell = chromePath.includes("headless-shell") || chromePath.includes("headless_shell");
  const args = [
    "--remote-debugging-port=0",
    `--user-data-dir=${userDataDir}`,
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-background-timer-throttling",
    "--disable-renderer-backgrounding",
    "--disable-backgrounding-occluded-windows",
    "--mute-audio",
    "--autoplay-policy=no-user-gesture-required",
    "--window-size=1440,1000",
    "--disable-dev-shm-usage",
    "--disable-gpu-sandbox",
    ...(headed ? [] : isShell ? [] : ["--headless=new"]),
    ...(process.platform === "linux" ? ["--no-sandbox"] : []),
    "about:blank",
  ];
  const proc = spawn(chromePath, args, { stdio: ["ignore", "pipe", "pipe"] });
  let stderr = "";
  proc.stderr.on("data", (chunk) => {
    stderr += chunk.toString();
  });
  const wsUrl = await waitFor(
    () => {
      const m = /DevTools listening on (ws:\/\/[^\s]+)/.exec(stderr);
      return m ? m[1] : null;
    },
    "Chrome DevTools WebSocket URL",
    15_000,
    50,
  );
  return {
    proc,
    wsUrl,
    async cleanup() {
      try {
        if (proc.exitCode === null && !proc.killed) {
          const exited = new Promise((resolve) => proc.once("exit", resolve));
          proc.kill("SIGTERM");
          await Promise.race([exited, new Promise((resolve) => setTimeout(resolve, 3000))]);
          if (proc.exitCode === null) {
            proc.kill("SIGKILL");
            await Promise.race([exited, new Promise((resolve) => setTimeout(resolve, 1000))]);
          }
        }
      } catch {
        // Already exited.
      }
      try {
        rmSync(userDataDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
      } catch {
        // Best-effort temp profile cleanup.
      }
    },
  };
}

function mockRedirectTarget(url, origin, hasWeights, hasMockPack) {
  if (!url.startsWith(HF_MOCK_PREFIX)) return null;
  if (url.endsWith("/riftbound-pack.json") && hasMockPack) return `${origin}/__e2e_mock/riftbound-pack.json`;
  if (url.endsWith("/catalog.json") && hasMockPack) return `${origin}/__e2e_mock/catalog.json`;
  if (url.endsWith("/bank.bin") && hasMockPack) return `${origin}/__e2e_mock/bank.bin`;
  if (url.endsWith("/spatial.bin") && hasMockPack) return `${origin}/__e2e_mock/spatial.bin`;
  if (url.endsWith("/detector.onnx") && hasWeights) return `${origin}/__e2e_mock/detector.onnx`;
  if (url.endsWith("/recognizer.onnx") && hasWeights) return `${origin}/__e2e_mock/recognizer.onnx`;
  return null;
}

async function run() {
  const { values } = parseArgs({
    options: {
      dist: { type: "string", default: join(repoRoot, "site", "dist") },
      chrome: { type: "string" },
      weights: { type: "string" },
      headed: { type: "boolean", default: false },
    },
  });

  const distDir = resolve(values.dist);
  assert(existsSync(join(distDir, "studio", "index.html")), `Missing built Studio at ${distDir}/studio/index.html`);
  assert(existsSync(join(distDir, "studio", "studio-worker.js")), `Missing built worker at ${distDir}/studio/studio-worker.js`);

  const chromePath = findChrome(values.chrome);
  assert(chromePath !== null, "No Chrome/Chromium binary found (pass --chrome PATH or set CHROME).");

  const weights = findLocalWeights(values.weights);
  const mockPack = buildMockPackFiles(distDir);
  const hasMediaManifest = existsSync(join(distDir, "media", "manifest.json"));
  const tempDir = mkdtempSync(join(tmpdir(), "tabletopcv-e2e-handler-"));
  const { server, origin } = await startSiteServer({ distDir, weights, mockPack, tempDir });
  const browser = await launchChrome(chromePath, values.headed);
  const cdp = new CdpClient(browser.wsUrl);

  const consoleErrors = [];
  const ortWarnings = [];
  const pageErrors = [];
  const cspViolations = [];
  const attachedWorkers = [];
  let sampleVerified = false;
  let videoVerified = false;
  let regressionVerified = false;
  let maxStallMs = 0;
  let workerStatus = "not-started";
  let videoControlsElementId = null;

  try {
    await cdp.connect();

    // Check /studio/studio-worker.js directly from the served site.
    const workerHttp = await fetch(`${origin}/studio/studio-worker.js`);
    assert(workerHttp.status === 200, `/studio/studio-worker.js returned HTTP ${workerHttp.status}`);

    const { targetId } = await cdp.send("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true });

    const evalJs = async (expression, awaitPromise = true) => {
      const res = await cdp.send(
        "Runtime.evaluate",
        { expression, awaitPromise, returnByValue: true },
        sessionId,
      );
      if (res.exceptionDetails) {
        throw new Error(`Page eval error: ${res.exceptionDetails.exception?.description ?? res.exceptionDetails.text}`);
      }
      return res.result?.value;
    };

    const installConsoleAndFetch = async (sid, isWorker) => {
      try {
        await cdp.send("Runtime.enable", {}, sid);
        await cdp.send("Log.enable", {}, sid).catch(() => undefined);
        // Page-level Fetch.enable intercepts dedicated worker network requests too;
        // worker CDP targets do not expose the Fetch domain.
        if (!isWorker && mockPack && weights) {
          await cdp.send(
            "Fetch.enable",
            { patterns: [{ urlPattern: `${HF_MOCK_PREFIX}*`, requestStage: "Request" }] },
            sid,
          );
        }
      } finally {
        if (isWorker) {
          await cdp.send("Runtime.runIfWaitingForDebugger", {}, sid).catch(() => undefined);
        }
      }
    };

    cdp.on("Target.attachedToTarget", async (params) => {
      if (params.targetInfo?.type === "worker" || params.targetInfo?.type === "service_worker") {
        attachedWorkers.push(params.targetInfo.url);
        await installConsoleAndFetch(params.sessionId, true).catch(() => undefined);
      }
    });

    cdp.on("Fetch.requestPaused", async (params, sid) => {
      const targetUrl = params.request?.url ?? "";
      const redirectTo = mockRedirectTarget(targetUrl, origin, Boolean(weights), Boolean(mockPack));
      if (redirectTo) {
        await cdp.send(
          "Fetch.fulfillRequest",
          {
            requestId: params.requestId,
            responseCode: 302,
            responseHeaders: [
              { name: "Location", value: redirectTo },
              { name: "Access-Control-Allow-Origin", value: "*" },
            ],
          },
          sid,
        ).catch(() => undefined);
        return;
      }
      await cdp.send("Fetch.continueRequest", { requestId: params.requestId }, sid).catch(() => undefined);
    });

    cdp.on("Runtime.consoleAPICalled", (params) => {
      if (params.type === "error") {
        const text = (params.args ?? []).map((a) => a.value ?? a.description ?? "").join(" ");
        if (text.includes("[W:onnxruntime:")) ortWarnings.push(text);
        else consoleErrors.push(text);
      }
    });

    cdp.on("Runtime.exceptionThrown", (params) => {
      pageErrors.push(params.exceptionDetails?.exception?.description ?? params.exceptionDetails?.text ?? "uncaught");
    });

    cdp.on("Log.entryAdded", (params) => {
      const entry = params.entry;
      if (entry?.level === "error") {
        const text = entry.text ?? "";
        if (text.toLowerCase().includes("content security policy")) {
          cspViolations.push(text);
        } else if (text.includes("[W:onnxruntime:")) {
          ortWarnings.push(text);
        } else {
          consoleErrors.push(`[${entry.source}] ${text}`);
        }
      }
    });

    await cdp.send("Page.enable", {}, sessionId);
    await cdp.send("Network.enable", {}, sessionId);
    await cdp.send("Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: true, flatten: true }, sessionId);
    await installConsoleAndFetch(sessionId, false);

    // Track securitypolicyviolation events inside the page too.
    await cdp.send(
      "Page.addScriptToEvaluateOnNewDocument",
      {
        source: `
          window.__e2eCspViolations = [];
          document.addEventListener("securitypolicyviolation", (e) => {
            window.__e2eCspViolations.push(e.violatedDirective + ": " + e.blockedURI);
          });
        `,
      },
      sessionId,
    );

    const studioUrl = `${origin}/studio/`;
    await cdp.send("Page.navigate", { url: studioUrl }, sessionId);
    await waitFor(
      () => evalJs(`document.readyState === "complete" && !!document.getElementById("analyze-canvas")`),
      "Studio initial load",
      15_000,
    );

    // Verify computed canvas styles (pointer-events: none, no crosshair).
    const styleCheck = await evalJs(`(() => {
      const canvas = document.getElementById("analyze-canvas");
      const pill = document.getElementById("analyze-hover-pill");
      const cs = getComputedStyle(canvas);
      const ps = getComputedStyle(pill);
      return {
        canvasPointerEvents: cs.pointerEvents,
        canvasCursor: cs.cursor,
        pillPointerEvents: ps.pointerEvents,
        bodyCursor: getComputedStyle(document.body).cursor,
      };
    })()`);
    assert(styleCheck.canvasPointerEvents === "none", `canvas pointer-events must be none, got ${styleCheck.canvasPointerEvents}`);
    assert(styleCheck.canvasCursor !== "crosshair", `canvas cursor must not be crosshair, got ${styleCheck.canvasCursor}`);
    assert(styleCheck.pillPointerEvents === "none", `hover pill pointer-events must be none, got ${styleCheck.pillPointerEvents}`);

    // Dispatch a real CDP mouse event helper.
    const moveMouse = (x, y) =>
      cdp.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: Math.round(x), y: Math.round(y), button: "none" }, sessionId);
    const clickMouse = async (x, y, clickCount = 1) => {
      const rx = Math.round(x);
      const ry = Math.round(y);
      await cdp.send("Input.dispatchMouseEvent", { type: "mousePressed", x: rx, y: ry, button: "left", clickCount }, sessionId);
      await cdp.send("Input.dispatchMouseEvent", { type: "mouseReleased", x: rx, y: ry, button: "left", clickCount }, sessionId);
    };

    if (hasMediaManifest) {
      // Wait for automatic sample load (recorded clip replay or sample photo) & detected cards.
      await waitFor(
        () => evalJs(`!document.getElementById("analyze-media-wrap").hidden && Number(document.getElementById("detected-count").textContent) > 0`),
        "sample media and detected cards",
        15_000,
      );

      // Probe first card center (from recorded replay frame or sample still manifest) and hover it.
      const hoverTarget = await evalJs(`(async () => {
        const manifest = await (await fetch("/media/manifest.json")).json();
        const game = manifest.games.find((g) => g.id === "riftbound") || manifest.games[0];
        const rect = document.getElementById("analyze-canvas").getBoundingClientRect();
        let quad = game.cards[0].quad;
        if (game.sampleReplay) {
          const replay = await (await fetch(game.sampleReplay)).json();
          if (replay?.frames?.[0]?.boxes?.[0]?.q) quad = replay.frames[0].boxes[0].q;
        }
        const cx = quad.reduce((s, p) => s + p[0], 0) / 4;
        const cy = quad.reduce((s, p) => s + p[1], 0) / 4;
        return {
          x: rect.left + cx * rect.width,
          y: rect.top + cy * rect.height,
          hasSampleClip: Boolean(game.sampleClip),
          hasSampleReplay: Boolean(game.sampleReplay),
        };
      })()`);

      // For recorded replay, verify 0-MB Timeline & exports are already live on arrival without spawning a worker.
      if (hoverTarget.hasSampleReplay) {
        const arrivalState = await evalJs(`({
          chip: document.getElementById("stage-chip-text").textContent || "",
          timelineRows: document.querySelectorAll("#timeline-list > li").length,
          copyDisabled: document.getElementById("btn-copy-primary").disabled,
          transportHidden: document.getElementById("stage-transport").hidden,
        })`);
        assert(arrivalState.chip.includes("Recorded sample"), `Expected recorded sample chip, got: ${arrivalState.chip}`);
        assert(arrivalState.timelineRows > 0, "Recorded sample should populate timeline on arrival");
        assert(arrivalState.copyDisabled === false, "Primary copy button should be live on recorded sample arrival");
        assert(arrivalState.transportHidden === false, "Custom transport bar should be visible for recorded sample clip");
        assert(attachedWorkers.length === 0, "Recorded sample arrival must not eagerly spawn a worker or download models");

        // Verify mid-clip scrubber seeking actually moves <video>.currentTime (requires HTTP 206 Range support).
        await waitFor(
          () => evalJs(`document.getElementById("analyze-video").readyState >= 1 && document.getElementById("analyze-video").duration > 5`),
          "recorded sample clip duration ready for seek check",
          10_000,
        );
        await evalJs(`(() => {
          const v = document.getElementById("analyze-video");
          v.pause();
          const s = document.getElementById("stage-scrubber");
          s.value = "500";
          s.dispatchEvent(new Event("input", { bubbles: true }));
        })()`);
        await waitFor(
          () => evalJs(`document.getElementById("analyze-video").currentTime >= 4.0`),
          "scrubber seek moved video currentTime to mid-clip instead of snapping back to 0:00",
          5_000,
        );
        await evalJs(`(() => {
          const s = document.getElementById("stage-scrubber");
          s.value = "0";
          s.dispatchEvent(new Event("input", { bubbles: true }));
        })()`);
        await waitFor(
          () => evalJs(`document.getElementById("analyze-video").currentTime < 1.0`),
          "scrubber seek returned to start",
          5_000,
        );
      }

      await moveMouse(hoverTarget.x, hoverTarget.y);
      await waitFor(
        () => evalJs(`!document.getElementById("analyze-hover-pill").hidden && getComputedStyle(document.getElementById("analyze-media-wrap")).cursor === "pointer"`),
        "hover pill shown and media wrap cursor pointer",
        5_000,
      );

      // Move off the media wrap onto the header; hover pill hides and cursor resets immediately.
      const headerPoint = await evalJs(`(() => {
        const r = document.querySelector(".studio-head").getBoundingClientRect();
        return { x: r.left + 20, y: r.top + 20 };
      })()`);
      await moveMouse(headerPoint.x, headerPoint.y);
      await waitFor(
        () => evalJs(`
          document.getElementById("analyze-hover-pill").hidden &&
          getComputedStyle(document.getElementById("analyze-media-wrap")).cursor !== "pointer" &&
          getComputedStyle(document.getElementById("analyze-media-wrap")).cursor !== "crosshair" &&
          getComputedStyle(document.body).cursor === "auto"
        `),
        "cursor reset after pointer leaves stage",
        5_000,
      );
      sampleVerified = true;

      if (hoverTarget.hasSampleClip) {
        // Trigger live browser inference via the Run live link (or already live if no recorded replay).
        const runLiveVisible = await evalJs(`!document.getElementById("btn-run-live").hidden`);
        if (runLiveVisible) {
          await evalJs(`document.getElementById("btn-run-live").click()`);
        }
        await waitFor(
          () => evalJs(`!document.getElementById("analyze-video").hidden && document.getElementById("analyze-video").readyState >= 1`),
          "sample clip video metadata loaded",
          15_000,
        );

        if (weights && mockPack) {
          await waitFor(() => attachedWorkers.length > 0, "studio-worker spawned", 15_000);
          await waitFor(
            async () => {
              const info = await evalJs(`({
                chip: document.getElementById("stage-chip-text").textContent || "",
                loadingHidden: document.getElementById("stage-loading").hidden,
                err: document.getElementById("analyze-error").textContent || "",
              })`);
              workerStatus = info.chip;
              return (info.loadingHidden && info.chip.startsWith("Live")) || info.err.length > 0;
            },
            "worker engine ready",
            60_000,
            200,
          );
          assert(workerStatus.startsWith("Live"), `Expected Live stage chip, got: ${workerStatus}`);
        } else {
          await evalJs(`document.getElementById("analyze-video").play().catch(() => {})`);
        }

        // Wait for video playback to advance.
        await waitFor(
          () => evalJs(`(() => {
            const v = document.getElementById("analyze-video");
            return !v.paused && v.currentTime > 0.05;
          })()`),
          "sample clip playback advancing",
          15_000,
          100,
        );

        // Under real weights, wait for live inference to complete at least one frame with real
        // detector boxes, and verify pointer exit from the live video stage resets cursor & pill.
        if (weights && mockPack) {
          await waitFor(
            () => evalJs(`(() => {
              const err = document.getElementById("analyze-error").textContent || "";
              if (err.length > 0) return true;
              const stage = document.getElementById("analyze-stage");
              const frames = Number(stage.dataset.liveFrames || "0");
              const boxes = Number(stage.dataset.liveBoxes || "0");
              return frames >= 1 && boxes > 0;
            })()`),
            "real-weights live frame inference result",
            30_000,
            200,
          );
          const liveState = await evalJs(`({
            err: document.getElementById("analyze-error").textContent || "",
            frames: Number(document.getElementById("analyze-stage").dataset.liveFrames || "0"),
            boxes: Number(document.getElementById("analyze-stage").dataset.liveBoxes || "0"),
          })`);
          assert(liveState.err === "", `Unexpected analyze error during live playback: ${liveState.err}`);
          assert(liveState.frames >= 1 && liveState.boxes > 0, `Expected real live frame detections, got ${JSON.stringify(liveState)}`);

          const liveStagePt = await evalJs(`(() => {
            const r = document.getElementById("analyze-media-wrap").getBoundingClientRect();
            return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
          })()`);
          await moveMouse(liveStagePt.x, liveStagePt.y);
          await new Promise((r) => setTimeout(r, 80));
          await moveMouse(headerPoint.x, headerPoint.y);
          await waitFor(
            () => evalJs(`
              document.getElementById("analyze-hover-pill").hidden &&
              getComputedStyle(document.getElementById("analyze-media-wrap")).cursor === "auto" &&
              getComputedStyle(document.body).cursor === "auto"
            `),
            "cursor reset after pointer leaves live video stage",
            5_000,
          );
        }

        // Run a 3s main-thread event-loop lag probe while clip plays and worker runs inference.
        maxStallMs = await evalJs(`new Promise((resolve) => {
          const intervalMs = 20;
          let last = performance.now();
          let maxLag = 0;
          const stopAt = last + 3000;
          const step = () => {
            const now = performance.now();
            const lag = now - last - intervalMs;
            if (lag > maxLag) maxLag = lag;
            last = now;
            if (now >= stopAt) resolve(Math.round(maxLag));
            else setTimeout(step, intervalMs);
          };
          setTimeout(step, intervalMs);
        })`);
        assert(maxStallMs < 250, `Main thread stalled ${maxStallMs}ms (>= 250ms limit) during video/worker playback`);

        // Verify custom transport controls sit cleanly below the video (unobstructed).
        const controlsProbe = await evalJs(`(() => {
          const s = document.getElementById("stage-scrubber");
          const v = document.getElementById("analyze-video");
          const sr = s.getBoundingClientRect();
          const vr = v.getBoundingClientRect();
          const hit = document.elementFromPoint(sr.left + sr.width / 2, sr.top + sr.height / 2);
          return {
            hitId: hit ? hit.id : null,
            belowVideo: sr.top >= vr.bottom - 2,
            hasNativeControls: v.controls,
          };
        })()`);
        videoControlsElementId = controlsProbe.hitId;
        assert(controlsProbe.hitId === "stage-scrubber", `Scrubber hit must reach #stage-scrubber, got #${controlsProbe.hitId}`);
        assert(controlsProbe.belowVideo === true, "Custom transport scrubber must sit below the video frame");
        assert(controlsProbe.hasNativeControls === false, "Video should use Studio custom transport instead of overlapping native controls");

        // Switch source to Your clip or photo and verify clean stop + empty dropzone + "What you get" rail.
        await evalJs(`document.getElementById("src-upload").click()`);
        await waitFor(
          () => evalJs(`!document.getElementById("stage-empty-drop").hidden && !document.getElementById("what-you-get-panel").hidden && document.getElementById("analyze-video").paused`),
          "empty dropzone and What you get restored",
          5_000,
        );
        const postClearCursor = await evalJs(`getComputedStyle(document.getElementById("analyze-media-wrap")).cursor`);
        assert(postClearCursor === "auto", `media wrap cursor after switch must be auto, got ${postClearCursor}`);
        videoVerified = true;
      }
    }

    // Smoke-test MTG honest empty state (no sample button, fallback link visible, What you get shown).
    const mtgCheck = await evalJs(`(() => {
      const sel = document.getElementById("analyze-game");
      sel.value = "mtg";
      sel.dispatchEvent(new Event("change", { bubbles: true }));
      return {
        sampleHidden: document.getElementById("src-sample").hidden,
        dropVisible: !document.getElementById("stage-empty-drop").hidden,
        wygVisible: !document.getElementById("what-you-get-panel").hidden,
        subText: document.getElementById("drop-sub").textContent || "",
      };
    })()`);
    assert(mtgCheck.sampleHidden === true, "MTG must hide the Sample match segment");
    assert(mtgCheck.dropVisible === true && mtgCheck.wygVisible === true, "MTG must show empty drop + What you get");
    assert(mtgCheck.subText.includes("no sample match"), `MTG copy must honestly state no sample: ${mtgCheck.subText}`);

    // Smoke-test Own game pack folder state.
    const ownCheck = await evalJs(`(() => {
      const sel = document.getElementById("analyze-game");
      sel.value = "open-local-folder";
      sel.dispatchEvent(new Event("change", { bubbles: true }));
      return {
        packVisible: !document.getElementById("stage-empty-pack").hidden,
        segDisabled: document.getElementById("source-segment").dataset.disabled,
      };
    })()`);
    assert(ownCheck.packVisible === true && ownCheck.segDisabled === "true", "Own pack folder state should show pack overlay and disable source segment");

    // Smoke-test Decklist boost <details> inside Decklist tab and Build view switch.
    const boostResult = await evalJs(`(() => {
      const details = document.getElementById("decklist-boost-details");
      details.open = true;
      const input = document.getElementById("decklist-boost-input");
      input.value = "4 Lightning Bolt";
      document.getElementById("btn-boost-apply").click();
      const appliedText = document.getElementById("decklist-boost-status").textContent || "";
      document.getElementById("btn-boost-clear").click();
      const clearedHidden = document.getElementById("decklist-boost-status").hidden;
      return { appliedText, clearedHidden };
    })()`);
    assert(boostResult.appliedText.length > 0, "Decklist boost apply should update status text");
    assert(boostResult.clearedHidden === true, "Decklist boost clear should hide status text");

    await evalJs(`document.getElementById("btn-open-build").click()`);
    const onBuild = await evalJs(`!document.getElementById("panel-build").hidden && document.getElementById("panel-analyze").hidden && document.getElementById("studio-title").textContent.includes("Build a game pack")`);
    assert(onBuild === true, "Opening Build view should show #panel-build and update heading");

    await evalJs(`document.getElementById("btn-back-analyze").click()`);
    const onAnalyze = await evalJs(`!document.getElementById("panel-analyze").hidden && document.getElementById("panel-build").hidden`);
    assert(onAnalyze === true, "Returning from Build view should show #panel-analyze");

    // Deterministic regression checks in a fresh tab with a controlled Worker stub:
    // 1) Stale hover pill & cursor reset when a live video frame removes the hovered card.
    // 2) Clicking a recognized card quad on a playing video keeps playback running.
    // 3) Worker error/messageerror terminates/nulls the worker, registers messageerror, stops the
    //    adaptive loop, and the next user action cleanly spawns a replacement worker.
    if (hasMediaManifest) {
      const { targetId: regTargetId } = await cdp.send("Target.createTarget", { url: "about:blank" });
      const { sessionId: regSid } = await cdp.send("Target.attachToTarget", { targetId: regTargetId, flatten: true });
      const regEval = async (expression, awaitPromise = true) => {
        const res = await cdp.send("Runtime.evaluate", { expression, awaitPromise, returnByValue: true }, regSid);
        if (res.exceptionDetails) {
          throw new Error(`Regression eval error: ${res.exceptionDetails.exception?.description ?? res.exceptionDetails.text}`);
        }
        return res.result?.value;
      };
      const regMove = (x, y) =>
        cdp.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: Math.round(x), y: Math.round(y), button: "none" }, regSid);
      const regClick = async (x, y, clickCount = 1) => {
        const rx = Math.round(x);
        const ry = Math.round(y);
        await cdp.send("Input.dispatchMouseEvent", { type: "mousePressed", x: rx, y: ry, button: "left", clickCount }, regSid);
        await cdp.send("Input.dispatchMouseEvent", { type: "mouseReleased", x: rx, y: ry, button: "left", clickCount }, regSid);
      };

      await cdp.send("Page.enable", {}, regSid);
      await cdp.send(
        "Page.addScriptToEvaluateOnNewDocument",
        {
          source: `
            window.__regWorkers = [];
            window.__regCardVisible = true;
            window.Worker = class {
              constructor() {
                this.listeners = { message: [], error: [], messageerror: [] };
                this.posts = [];
                this.terminated = false;
                window.__regWorkers.push(this);
              }
              addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
              postMessage(msg) {
                this.posts.push(msg.type);
                if (msg.type === "ensureEngine") {
                  setTimeout(() => this.emit("message", { data: {
                    type: "engineReady",
                    requestId: msg.requestId,
                    sessionToken: msg.sessionToken,
                    metadata: { key: "riftbound", label: "Riftbound", cardCount: 1, ep: "wasm", artTemplate: null, namesEntries: [["CARD-1", "Card One"]], externalIdsEntries: [] },
                    boost: { totalLines: 0, matchedLines: 0, boostedCount: 0 },
                  } }), 10);
                } else if (msg.type === "pushFrame") {
                  const boxes = window.__regCardVisible
                    ? [{ quad: [[100, 100], [500, 100], [500, 500], [100, 500]], state: "lock", cardId: "CARD-1", name: "Card One", confidenceLabel: "99%", confidencePct: 99, metaLine: "CARD-1 · Match 99%", tiltDeg: 0 }]
                    : [];
                  setTimeout(() => this.emit("message", { data: {
                    type: "frameResult",
                    requestId: msg.requestId,
                    sessionToken: msg.sessionToken,
                    summary: { key: "riftbound", label: "Riftbound", cardCount: 1, ep: "wasm" },
                    analysisUpdated: true,
                    stageBoxes: boxes,
                    frameWidth: 1280,
                    frameHeight: 720,
                    appearances: [],
                    analyzeMs: 12,
                    boost: { totalLines: 0, matchedLines: 0, boostedCount: 0 },
                  } }), 15);
                }
              }
              terminate() { this.terminated = true; }
              emit(type, ev) { for (const fn of this.listeners[type] || []) fn(ev); }
            };
          `,
        },
        regSid,
      );

      await cdp.send("Page.navigate", { url: `${origin}/studio/` }, regSid);
      await waitFor(
        () => regEval(`!!document.getElementById("btn-run-live") && !document.getElementById("btn-run-live").hidden`),
        "regression tab Run live link",
        10_000,
      );
      await regEval(`document.getElementById("btn-run-live").click()`);
      await waitFor(
        () => regEval(`!document.getElementById("analyze-video").paused && Number(document.getElementById("detected-count").textContent) === 1`),
        "regression tab playing video with detected card",
        10_000,
      );

      const cardPt = await regEval(`(() => {
        const r = document.getElementById("analyze-canvas").getBoundingClientRect();
        return {
          x: r.left + r.width * (300 / 1280),
          y: r.top + r.height * (300 / 720),
        };
      })()`);

      // Regression 3: Hover card, then remove card in next frame without moving mouse.
      await regMove(cardPt.x, cardPt.y);
      await waitFor(
        () => regEval(`!document.getElementById("analyze-hover-pill").hidden && getComputedStyle(document.getElementById("analyze-media-wrap")).cursor === "pointer"`),
        "regression tab hover pill active",
        5_000,
      );
      await regEval(`window.__regCardVisible = false`);
      await waitFor(
        () => regEval(`Number(document.getElementById("detected-count").textContent) === 0 && document.getElementById("analyze-hover-pill").hidden && getComputedStyle(document.getElementById("analyze-media-wrap")).cursor === "auto"`),
        "stale hover pill and cursor reset when card disappears",
        5_000,
      );

      // Regression 2: Restore card quad, click selects card and keeps video playing.
      await regEval(`window.__regCardVisible = true`);
      await waitFor(() => regEval(`Number(document.getElementById("detected-count").textContent) === 1`), "card restored for click check", 5_000);
      await regClick(cardPt.x, cardPt.y, 1);
      await new Promise((r) => setTimeout(r, 150));
      const afterCardClick = await regEval(`({ paused: document.getElementById("analyze-video").paused, selectedName: document.getElementById("selected-card-name").textContent })`);
      assert(afterCardClick.paused === false, "Clicking a recognized card quad must NOT pause a playing video");
      assert(afterCardClick.selectedName === "Card One", `Expected Card One selected, got ${afterCardClick.selectedName}`);

      // Pause/play via custom transport button works cleanly.
      await regEval(`document.getElementById("btn-play-pause").click()`);
      await waitFor(() => regEval(`document.getElementById("analyze-video").paused`), "custom play/pause button pauses video", 5_000);
      await regEval(`document.getElementById("btn-play-pause").click()`);
      await waitFor(() => regEval(`!document.getElementById("analyze-video").paused`), "custom play/pause button resumes video", 5_000);

      // Regression 1: Crash worker, verify terminate + messageerror listener + stopped loop + fresh worker on retry.
      const crashCheck = await regEval(`(() => {
        const w = window.__regWorkers[0];
        const hasMessageError = (w.listeners.messageerror || []).length > 0;
        w.emit("error", { message: "simulated crash" });
        return {
          hasMessageError,
          terminated: w.terminated,
          postsAtCrash: w.posts.length,
          chip: document.getElementById("stage-chip-text").textContent,
        };
      })()`);
      assert(crashCheck.hasMessageError === true, "Studio worker must register a messageerror listener");
      assert(crashCheck.terminated === true, "Studio worker must be terminated on crash");
      await new Promise((r) => setTimeout(r, 700));
      const postsAfterCrash = await regEval(`window.__regWorkers[0].posts.length`);
      assert(postsAfterCrash === crashCheck.postsAtCrash, `Dead worker must stop receiving loop posts (${crashCheck.postsAtCrash} -> ${postsAfterCrash})`);

      await regEval(`document.getElementById("src-sample").click()`);
      await waitFor(
        () => regEval(`!document.getElementById("btn-run-live").hidden`),
        "returned to recorded sample before retry",
        5_000,
      );
      await regEval(`document.getElementById("btn-run-live").click()`);
      await waitFor(
        () => regEval(`window.__regWorkers.length === 2 && !document.getElementById("analyze-video").paused && Number(document.getElementById("detected-count").textContent) === 1`),
        "replacement worker spawned and recovered",
        10_000,
      );

      // Regression 4: Delayed sample-replay.json fetch while switching source must NOT fall through
      // into openLiveSampleClip or spawn a worker.
      const { targetId: raceTargetId } = await cdp.send("Target.createTarget", { url: "about:blank" });
      const { sessionId: raceSid } = await cdp.send("Target.attachToTarget", { targetId: raceTargetId, flatten: true });
      const raceEval = async (expression, awaitPromise = true) => {
        const res = await cdp.send("Runtime.evaluate", { expression, awaitPromise, returnByValue: true }, raceSid);
        if (res.exceptionDetails) {
          throw new Error(`Race eval error: ${res.exceptionDetails.exception?.description ?? res.exceptionDetails.text}`);
        }
        return res.result?.value;
      };
      await cdp.send("Page.enable", {}, raceSid);
      await cdp.send("Page.addScriptToEvaluateOnNewDocument", {
        source: `
          (() => {
            window.__raceWorkers = 0;
            const OrigWorker = window.Worker;
            window.Worker = function(...args) {
              window.__raceWorkers += 1;
              return new OrigWorker(...args);
            };
            const origFetch = window.fetch.bind(window);
            window.fetch = function(input, init) {
              const url = typeof input === "string" ? input : (input && input.url) || "";
              if (url.includes("sample-replay.json")) {
                return new Promise((resolve, reject) => {
                  setTimeout(() => origFetch(input, init).then(resolve, reject), 350);
                });
              }
              return origFetch(input, init);
            };
          })();
        `,
      }, raceSid);
      await cdp.send("Page.navigate", { url: `${origin}/studio/` }, raceSid);
      await waitFor(() => raceEval(`Boolean(document.getElementById("src-upload"))`), "race tab DOM ready", 5_000);
      await new Promise((r) => setTimeout(r, 120));
      await raceEval(`document.getElementById("src-upload").click()`);
      await new Promise((r) => setTimeout(r, 600));
      const raceState = await raceEval(`({
        uploadVisible: !document.getElementById("stage-empty-drop").hidden,
        videoHidden: document.getElementById("analyze-video").hidden,
        loadingHidden: document.getElementById("stage-loading").hidden,
        workers: window.__raceWorkers,
      })`);
      assert(raceState.uploadVisible === true, "Stale sample-replay resolve must keep Your clip or photo dropzone visible");
      assert(raceState.videoHidden === true && raceState.loadingHidden === true, "Stale sample-replay resolve must not open live video or loading overlay");
      assert(raceState.workers === 0, `Stale sample-replay resolve must spawn 0 workers, got ${raceState.workers}`);
      await cdp.send("Target.closeTarget", { targetId: raceTargetId }).catch(() => undefined);

      // Regression 5: Cancel mid-download sends resetScanner with newer sessionToken, aborts pending
      // load cleanly, and restores the recorded sample without blocking a subsequent Run live click.
      const { targetId: cancelTargetId } = await cdp.send("Target.createTarget", { url: "about:blank" });
      const { sessionId: cancelSid } = await cdp.send("Target.attachToTarget", { targetId: cancelTargetId, flatten: true });
      const cancelEval = async (expression, awaitPromise = true) => {
        const res = await cdp.send("Runtime.evaluate", { expression, awaitPromise, returnByValue: true }, cancelSid);
        if (res.exceptionDetails) {
          throw new Error(`Cancel eval error: ${res.exceptionDetails.exception?.description ?? res.exceptionDetails.text}`);
        }
        return res.result?.value;
      };
      await cdp.send("Page.enable", {}, cancelSid);
      await cdp.send("Page.addScriptToEvaluateOnNewDocument", {
        source: `
          (() => {
            window.__cancelLog = [];
            window.__cancelAttempt = 0;
            class CancelStubWorker {
              constructor() {
                this.listeners = { message: [], error: [], messageerror: [] };
              }
              addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
              removeEventListener(type, fn) {
                this.listeners[type] = (this.listeners[type] || []).filter((f) => f !== fn);
              }
              emit(type, data) {
                for (const fn of [...(this.listeners[type] || [])]) fn({ data });
              }
              postMessage(msg) {
                window.__cancelLog.push({ type: msg.type, sessionToken: msg.sessionToken });
                if (msg.type === "ensureEngine") {
                  window.__cancelAttempt += 1;
                  if (window.__cancelAttempt === 1) {
                    setTimeout(() => this.emit("message", {
                      type: "progress",
                      requestId: msg.requestId,
                      sessionToken: msg.sessionToken,
                      message: "Downloading card recognizer...",
                      loadedBytes: 4 * 1024 * 1024,
                      totalBytes: 31 * 1024 * 1024,
                    }), 20);
                  } else {
                    setTimeout(() => this.emit("message", {
                      type: "engineReady",
                      requestId: msg.requestId,
                      sessionToken: msg.sessionToken,
                      metadata: { key: "riftbound", label: "Riftbound", cardCount: 1534, ep: "wasm", artTemplate: null, namesEntries: [], externalIdsEntries: [] },
                      boost: { totalLines: 0, matchedLines: 0, boostedCount: 0 },
                    }), 20);
                  }
                } else if (msg.type === "pushFrame") {
                  setTimeout(() => this.emit("message", {
                    type: "frameResult",
                    requestId: msg.requestId,
                    sessionToken: msg.sessionToken,
                    summary: { key: "riftbound", label: "Riftbound", cardCount: 1534, ep: "wasm" },
                    analysisUpdated: true,
                    stageBoxes: [],
                    frameWidth: 1280,
                    frameHeight: 720,
                    appearances: [],
                    analyzeMs: 8,
                    boost: { totalLines: 0, matchedLines: 0, boostedCount: 0 },
                  }), 15);
                }
              }
              terminate() {}
            }
            window.Worker = CancelStubWorker;
          })();
        `,
      }, cancelSid);
      await cdp.send("Page.navigate", { url: `${origin}/studio/` }, cancelSid);
      await waitFor(() => cancelEval(`!!document.getElementById("btn-run-live") && !document.getElementById("btn-run-live").hidden`), "cancel tab recorded sample ready", 8_000);
      await cancelEval(`document.getElementById("btn-run-live").click()`);
      await waitFor(() => cancelEval(`!document.getElementById("stage-loading").hidden && document.getElementById("loading-detail").textContent.includes("MB")`), "cancel tab streamed MB progress visible", 5_000);
      await cancelEval(`document.getElementById("btn-loading-cancel").click()`);
      await waitFor(() => cancelEval(`document.getElementById("stage-loading").hidden && !document.getElementById("btn-run-live").hidden`), "cancel restored recorded sample", 5_000);
      const cancelLog = await cancelEval(`window.__cancelLog`);
      const hadReset = cancelLog.some((e) => e.type === "resetScanner");
      assert(hadReset === true, "Cancel must post resetScanner to abort worker fetches");
      await cancelEval(`document.getElementById("btn-run-live").click()`);
      await waitFor(() => cancelEval(`document.getElementById("stage-loading").hidden && (document.getElementById("stage-chip-text").textContent || "").startsWith("Live")`), "retry after cancel succeeds immediately", 5_000);
      await cdp.send("Target.closeTarget", { targetId: cancelTargetId }).catch(() => undefined);

      await cdp.send("Target.closeTarget", { targetId: regTargetId }).catch(() => undefined);
      regressionVerified = true;
    }

    const domCspViolations = await evalJs(`window.__e2eCspViolations || []`);
    assert(domCspViolations.length === 0, `CSP violations detected: ${domCspViolations.join(" | ")}`);
    assert(cspViolations.length === 0, `Browser-logged CSP violations: ${cspViolations.join(" | ")}`);
    assert(pageErrors.length === 0, `Uncaught page errors: ${pageErrors.join(" | ")}`);
    assert(consoleErrors.length === 0, `Console errors: ${consoleErrors.join(" | ")}`);

    console.log(
      JSON.stringify(
        {
          ok: true,
          chrome: chromePath,
          sampleVerified,
          videoVerified,
          regressionVerified,
          workerCount: attachedWorkers.length,
          workerStatus,
          realWeights: Boolean(weights),
          maxMainThreadStallMs: maxStallMs,
          canvasPointerEvents: styleCheck.canvasPointerEvents,
          canvasCursor: styleCheck.canvasCursor,
          videoControlsElementId,
          cspViolations: 0,
          consoleErrors: 0,
          ortWarnings: ortWarnings.length,
          pageErrors: 0,
        },
        null,
        2,
      ),
    );
  } catch (err) {
    console.error("E2E diagnostic state:", {
      attachedWorkers,
      workerStatus,
      sampleVerified,
      videoVerified,
      regressionVerified,
      consoleErrors,
      pageErrors,
      cspViolations,
    });
    throw err;
  } finally {
    cdp.close();
    await browser.cleanup();
    server.close();
    try {
      rmSync(tempDir, { recursive: true, force: true });
    } catch {
      // Best-effort temp handler cleanup.
    }
  }
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
