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
      // Wait for automatic sample still load & detected list.
      await waitFor(
        () => evalJs(`!document.getElementById("analyze-media-wrap").hidden && Number(document.getElementById("detected-count").textContent) > 0`),
        "sample still and detected cards",
        15_000,
      );

      // Probe first card center from manifest and hover over it via real mouse events.
      const hoverTarget = await evalJs(`(async () => {
        const manifest = await (await fetch("/media/manifest.json")).json();
        const game = manifest.games.find((g) => g.id === "riftbound") || manifest.games[0];
        const card = game.cards[0];
        const rect = document.getElementById("analyze-canvas").getBoundingClientRect();
        const cx = card.quad.reduce((s, p) => s + p[0], 0) / 4;
        const cy = card.quad.reduce((s, p) => s + p[1], 0) / 4;
        return {
          x: rect.left + cx * rect.width,
          y: rect.top + cy * rect.height,
          hasSampleClip: Boolean(game.sampleClip),
        };
      })()`);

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
        // Click Play sample clip and test worker inference + native video controls + responsiveness.
        await evalJs(`document.getElementById("btn-play-sample-clip").click()`);
        await waitFor(
          () => evalJs(`!document.getElementById("analyze-video").hidden && document.getElementById("analyze-video").readyState >= 1`),
          "sample clip video metadata loaded",
          15_000,
        );

        if (weights && mockPack) {
          // Wait for worker to spawn and start/finish engine initialization.
          await waitFor(() => attachedWorkers.length > 0, "studio-worker spawned", 15_000);
          await waitFor(
            async () => {
              const t = await evalJs(`document.getElementById("analyze-status-text").textContent || ""`);
              workerStatus = t;
              return t.includes("ready (") || t.includes("Could not load") || t.includes("failed") || t.includes("error");
            },
            "worker engine ready",
            60_000,
            200,
          );
          workerStatus = await evalJs(`document.getElementById("analyze-status-text").textContent`);
          assert(workerStatus.includes("ready ("), `Expected worker ready status, got: ${workerStatus}`);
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
        if (weights && mockPack) {
          await waitFor(
            async () => {
              const info = await evalJs(`({
                status: document.getElementById("analyze-status-text").textContent || "",
                err: document.getElementById("analyze-error").textContent || "",
              })`);
              workerStatus = info.status;
              return info.status.includes("ms/frame") || info.err.length > 0 || info.status.includes("interrupted");
            },
            "worker frame inference completion (ms/frame)",
            30_000,
            250,
          );
          assert(workerStatus.includes("ms/frame"), `Expected ms/frame worker status, got: ${workerStatus}`);
        }

        // Verify native video controls strip is 100% unobstructed.
        const controlsProbe = await evalJs(`(() => {
          const v = document.getElementById("analyze-video");
          v.scrollIntoView({ block: "center" });
          const rect = v.getBoundingClientRect();
          const cx = rect.left + rect.width / 2;
          const cy = rect.bottom - 20;
          const hit = document.elementFromPoint(cx, cy);
          return {
            hitId: hit ? hit.id : null,
            cx,
            cy,
            bodyCursor: getComputedStyle(document.body).cursor,
            wrapCursor: getComputedStyle(document.getElementById("analyze-media-wrap")).cursor,
          };
        })()`);
        videoControlsElementId = controlsProbe.hitId;
        assert(
          controlsProbe.hitId === "analyze-video",
          `Bottom native controls point must hit #analyze-video, got #${controlsProbe.hitId}`,
        );

        // Move mouse into video controls band, then off to header, asserting clean cursors.
        await moveMouse(controlsProbe.cx, controlsProbe.cy);
        const postMove = await evalJs(`(() => ({
          bodyCursor: getComputedStyle(document.body).cursor,
          wrapCursor: getComputedStyle(document.getElementById("analyze-media-wrap")).cursor,
          pillHidden: document.getElementById("analyze-hover-pill").hidden,
        }))()`);
        assert(postMove.pillHidden === true, "Hover pill must stay hidden inside native video controls band");
        assert(postMove.bodyCursor === "auto", `body cursor must be auto, got ${postMove.bodyCursor}`);
        assert(postMove.wrapCursor === "auto", `media wrap cursor must be auto in controls band, got ${postMove.wrapCursor}`);

        await moveMouse(headerPoint.x, headerPoint.y);
        const headerCursors = await evalJs(`(() => ({
          bodyCursor: getComputedStyle(document.body).cursor,
          wrapCursor: getComputedStyle(document.getElementById("analyze-media-wrap")).cursor,
          pillHidden: document.getElementById("analyze-hover-pill").hidden,
        }))()`);
        assert(headerCursors.bodyCursor === "auto", `body cursor must be auto on header, got ${headerCursors.bodyCursor}`);
        assert(headerCursors.wrapCursor === "auto", `media wrap cursor must be auto on header, got ${headerCursors.wrapCursor}`);
        assert(headerCursors.pillHidden === true, "Hover pill must be hidden on header");

        // Click Clear and verify clean stop + cursor reset.
        const clearBtnPos = await evalJs(`(() => {
          const b = document.getElementById("btn-analyze-clear");
          b.scrollIntoView({ block: "center" });
          const r = b.getBoundingClientRect();
          return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
        })()`);
        await clickMouse(clearBtnPos.x, clearBtnPos.y);
        await waitFor(
          () => evalJs(`!document.getElementById("analyze-drop").hidden && document.getElementById("analyze-video").paused`),
          "dropzone restored after Clear",
          5_000,
        );
        const postClearCursor = await evalJs(`getComputedStyle(document.getElementById("analyze-media-wrap")).cursor`);
        assert(postClearCursor === "auto", `media wrap cursor after Clear must be auto, got ${postClearCursor}`);
        videoVerified = true;
      }
    }

    // Smoke-test Decklist boost <details> and Build tab switch.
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

    await evalJs(`document.getElementById("studio-tab-build").click()`);
    const onBuild = await evalJs(`!document.getElementById("panel-build").hidden && document.getElementById("panel-analyze").hidden`);
    assert(onBuild === true, "Switching to Build tab should show #panel-build and hide #panel-analyze");

    await evalJs(`document.getElementById("studio-tab-analyze").click()`);
    const onAnalyze = await evalJs(`!document.getElementById("panel-analyze").hidden && document.getElementById("panel-build").hidden`);
    assert(onAnalyze === true, "Switching back to Analyze tab should show #panel-analyze");

    // Deterministic regression checks in a fresh tab with a controlled Worker stub:
    // 1) Stale hover pill & cursor reset when a live video frame removes the hovered card.
    // 2) Clicking/double-clicking a recognized card quad on a playing video keeps playback running
    //    and does not toggle fullscreen, while clicking empty video space still pauses natively.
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
                    ? [{ quad: [[100, 100], [500, 100], [500, 500], [100, 500]], state: "lock", cardId: "CARD-1", name: "Card One", confidenceLabel: "99%", metaLine: "CARD-1 · 99%", tiltDeg: 0 }]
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
        () => regEval(`!!document.getElementById("btn-play-sample-clip") && !document.getElementById("btn-play-sample-clip").hidden`),
        "regression tab sample clip button",
        10_000,
      );
      await regEval(`document.getElementById("btn-play-sample-clip").click()`);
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
          emptyX: r.left + r.width * (1000 / 1280),
          emptyY: r.top + r.height * (200 / 720),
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

      // Regression 2: Restore card quad, click + double-click card keeps video playing and not fullscreen; empty space pauses natively.
      await regEval(`window.__regCardVisible = true`);
      await waitFor(() => regEval(`Number(document.getElementById("detected-count").textContent) === 1`), "card restored for click check", 5_000);
      await regClick(cardPt.x, cardPt.y, 1);
      await new Promise((r) => setTimeout(r, 150));
      const afterCardClick = await regEval(`({ paused: document.getElementById("analyze-video").paused, fullscreen: !!document.fullscreenElement })`);
      assert(afterCardClick.paused === false, "Clicking a recognized card quad must NOT pause a playing video");
      assert(afterCardClick.fullscreen === false, "Clicking a card quad must not enter fullscreen");

      await regClick(cardPt.x, cardPt.y, 2);
      await new Promise((r) => setTimeout(r, 150));
      const afterCardDblClick = await regEval(`({ paused: document.getElementById("analyze-video").paused, fullscreen: !!document.fullscreenElement })`);
      assert(afterCardDblClick.paused === false, "Double-clicking a recognized card quad must NOT pause a playing video");
      assert(afterCardDblClick.fullscreen === false, "Double-clicking a recognized card quad must NOT enter fullscreen");

      await regClick(cardPt.emptyX, cardPt.emptyY, 1);
      await waitFor(() => regEval(`document.getElementById("analyze-video").paused`), "empty video click pauses video natively", 5_000);

      // Resume video so we also verify crash stops the active adaptive loop.
      await regEval(`document.getElementById("analyze-video").play()`);
      await waitFor(() => regEval(`!document.getElementById("analyze-video").paused`), "video resumed before crash test", 5_000);

      // Regression 1: Crash worker, verify terminate + messageerror listener + stopped loop + fresh worker on retry.
      const crashCheck = await regEval(`(() => {
        const w = window.__regWorkers[0];
        const hasMessageError = (w.listeners.messageerror || []).length > 0;
        w.emit("error", { message: "simulated crash" });
        return {
          hasMessageError,
          terminated: w.terminated,
          postsAtCrash: w.posts.length,
          status: document.getElementById("analyze-status-text").textContent,
        };
      })()`);
      assert(crashCheck.hasMessageError === true, "Studio worker must register a messageerror listener");
      assert(crashCheck.terminated === true, "Studio worker must be terminated on crash");
      await new Promise((r) => setTimeout(r, 700));
      const postsAfterCrash = await regEval(`window.__regWorkers[0].posts.length`);
      assert(postsAfterCrash === crashCheck.postsAtCrash, `Dead worker must stop receiving loop posts (${crashCheck.postsAtCrash} -> ${postsAfterCrash})`);

      await regEval(`document.getElementById("btn-play-sample-clip").click()`);
      await waitFor(
        () => regEval(`window.__regWorkers.length === 2 && !document.getElementById("analyze-video").paused && Number(document.getElementById("detected-count").textContent) === 1`),
        "replacement worker spawned and recovered",
        10_000,
      );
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
