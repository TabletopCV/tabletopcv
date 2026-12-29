// SPDX-License-Identifier: Apache-2.0
// Headless Chrome visual, responsive-overflow, and strict-CSP QA runner for https://tabletop.cv.
//
// Serves a built `site/dist` through the exact `handleRequest` from `site/worker/handler.ts`
// (enforcing production CSP, CORP, CORS `*`, /_chunks blocking, and streaming WASM reassembly),
// opens key routes at desktop (1440x900) and mobile (390x844) in both light and dark modes,
// exercises the Mermaid diagram lightbox, asserts 0 console/page errors, 0 CSP violations, and
// 0 horizontal overflow, and saves PNG screenshots to `--out` (strictly outside git).
//
// Usage:
//   node site/scripts/qa-screenshots.mjs [--dist site/dist] [--out /tmp/tabletopcv-site-qa] [--chrome PATH]

import { execFileSync, spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import http from "node:http";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, extname, join, resolve, sep } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

const scriptDir = fileURLToPath(new URL(".", import.meta.url));
const siteRoot = dirname(scriptDir);
const repoRoot = dirname(siteRoot);
const browserRoot = join(repoRoot, "browser");

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".woff2": "font/woff2",
  ".png": "image/png",
  ".webp": "image/webp",
  ".mp4": "video/mp4",
  ".wasm": "application/wasm",
  ".bin": "application/octet-stream",
  ".txt": "text/plain; charset=utf-8",
};

const QA_ROUTES = [
  { slug: "home", path: "/" },
  { slug: "studio", path: "/studio/" },
  { slug: "packs", path: "/packs/" },
  { slug: "privacy", path: "/privacy/" },
  { slug: "docs-hover-spec", path: "/docs/hover-spec/" },
  { slug: "docs-hover-map", path: "/docs/hover-map/" },
];

const VIEWPORTS = [
  { label: "desktop", width: 1440, height: 900, mobile: false },
  { label: "mobile", width: 390, height: 844, mobile: true },
];

const THEMES = ["light", "dark"];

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

async function loadWorkerHandler(workDir) {
  const browserRequire = createRequire(join(browserRoot, "package.json"));
  const { build } = browserRequire("esbuild");
  const outFile = join(workDir, "worker-handler.mjs");
  await build({
    entryPoints: [join(siteRoot, "worker", "handler.ts")],
    bundle: true,
    format: "esm",
    platform: "node",
    target: "node22",
    outfile: outFile,
    logLevel: "warning",
  });
  return import(pathToFileURL(outFile).href);
}

function makeDiskAssetsBinding(distDir) {
  const resolvedDist = resolve(distDir);
  return {
    async fetch(input) {
      const reqUrl = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      const pathname = decodeURIComponent(new URL(reqUrl).pathname);
      let rel = pathname.replace(/^\/+/, "");
      if (rel === "" || rel.endsWith("/")) rel += "index.html";
      let full = resolve(resolvedDist, rel);
      if (!(full === resolvedDist || full.startsWith(resolvedDist + sep))) {
        return new Response("Not Found", { status: 404 });
      }
      if (existsSync(full) && statSync(full).isDirectory()) {
        full = join(full, "index.html");
      }
      if (!existsSync(full) || statSync(full).isDirectory()) {
        return new Response("Not Found", { status: 404 });
      }
      const bytes = readFileSync(full);
      const contentType = MIME[extname(full).toLowerCase()] ?? "application/octet-stream";
      return new Response(bytes, { status: 200, headers: { "Content-Type": contentType } });
    },
  };
}

class CDPClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = [];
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
      } else if (msg.method) {
        for (const fn of this.listeners) fn(msg);
      }
    });
  }

  onEvent(fn) {
    this.listeners.push(fn);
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

async function main() {
  const { values } = parseArgs({
    options: {
      dist: { type: "string", default: join(siteRoot, "dist") },
      out: { type: "string", default: join(tmpdir(), "tabletopcv-site-qa") },
      chrome: { type: "string" },
    },
  });

  const distDir = resolve(values.dist);
  const outDir = resolve(values.out);
  const resolvedRepo = resolve(repoRoot);
  if (outDir === resolvedRepo || outDir.startsWith(resolvedRepo + sep)) {
    throw new Error(`Refusing --out inside repository (${outDir}): screenshots must be saved strictly outside git.`);
  }
  if (!existsSync(join(distDir, "index.html"))) {
    throw new Error(`Missing built site at ${distDir} (run 'node site/build.mjs --toy /tmp/tabletopcv-toy' first).`);
  }

  const chromeBin = findChrome(values.chrome);
  mkdirSync(outDir, { recursive: true });
  const workDir = mkdtempSync(join(tmpdir(), "tabletopcv-site-qa-work-"));
  const profileDir = join(workDir, "chrome-profile");
  mkdirSync(profileDir, { recursive: true });

  const { handleRequest } = await loadWorkerHandler(workDir);
  const assets = makeDiskAssetsBinding(distDir);

  const server = http.createServer(async (req, res) => {
    try {
      const origin = `http://127.0.0.1:${server.address().port}`;
      const webReq = new Request(new URL(req.url ?? "/", origin), {
        method: req.method ?? "GET",
      });
      const pending = [];
      const ctx = {
        waitUntil(promise) {
          pending.push(promise);
        },
      };
      const workerRes = await handleRequest(webReq, { ASSETS: assets }, ctx);
      const headers = {};
      workerRes.headers.forEach((v, k) => {
        headers[k] = v;
      });
      res.writeHead(workerRes.status, headers);
      if (workerRes.body) {
        const buf = Buffer.from(await workerRes.arrayBuffer());
        await Promise.all(pending);
        res.end(buf);
      } else {
        await Promise.all(pending);
        res.end();
      }
    } catch (err) {
      res.writeHead(500, { "Content-Type": "text/plain; charset=utf-8" });
      res.end(String(err));
    }
  });

  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}`;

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
      "--window-size=1440,900",
      "about:blank",
    ],
    { stdio: ["ignore", "pipe", "pipe"] },
  );

  let cdp = null;
  const errors = [];
  const cspViolations = [];
  const overflows = [];
  const screenshots = [];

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

    let currentLabel = "init";
    cdp.onEvent((msg) => {
      if (msg.method === "Runtime.consoleAPICalled" && msg.params.type === "error") {
        errors.push(`[${currentLabel}] console.error: ${msg.params.args.map((a) => a.value ?? a.description).join(" ")}`);
      }
      if (msg.method === "Runtime.exceptionThrown") {
        errors.push(`[${currentLabel}] exception: ${msg.params.exceptionDetails.text}`);
      }
      if (msg.method === "Log.entryAdded" && msg.params.entry.level === "error") {
        errors.push(`[${currentLabel}] log.error (${msg.params.entry.source}): ${msg.params.entry.text}`);
      }
    });

    const { targetId } = await cdp.send("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true });
    await cdp.send("Page.enable", {}, sessionId);
    await cdp.send("Runtime.enable", {}, sessionId);
    await cdp.send("Log.enable", {}, sessionId);
    await cdp.send(
      "Page.addScriptToEvaluateOnNewDocument",
      {
        source: `window.__csp = []; document.addEventListener("securitypolicyviolation", (e) => { window.__csp.push({ directive: e.violatedDirective, effective: e.effectiveDirective, blocked: e.blockedURI, sample: e.sample }); });`,
      },
      sessionId,
    );

    const evalJs = async (expression) => {
      const res = await cdp.send(
        "Runtime.evaluate",
        { expression, awaitPromise: true, returnByValue: true, userGesture: true },
        sessionId,
      );
      if (res.exceptionDetails) {
        throw new Error(`[${currentLabel}] eval failed: ${res.exceptionDetails.text}`);
      }
      return res.result?.value;
    };

    const waitLoaded = async (url) => {
      await cdp.send("Page.navigate", { url }, sessionId);
      for (let i = 0; i < 60; i += 1) {
        if ((await evalJs("document.readyState")) === "complete") break;
        await new Promise((r) => setTimeout(r, 100));
      }
      await new Promise((r) => setTimeout(r, 200));
    };

    const capture = async (name) => {
      const { data } = await cdp.send("Page.captureScreenshot", { format: "png" }, sessionId);
      const dest = join(outDir, name);
      writeFileSync(dest, Buffer.from(data, "base64"));
      screenshots.push(dest);
    };

    const drainCsp = async (label) => {
      const found = await evalJs("(() => { const x = window.__csp || []; window.__csp = []; return x; })()");
      for (const item of found) cspViolations.push({ label, ...item });
    };

    for (const vp of VIEWPORTS) {
      await cdp.send(
        "Emulation.setDeviceMetricsOverride",
        { width: vp.width, height: vp.height, deviceScaleFactor: 2, mobile: vp.mobile },
        sessionId,
      );
      for (const theme of THEMES) {
        await cdp.send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: theme }] }, sessionId);
        for (const route of QA_ROUTES) {
          currentLabel = `${route.slug}-${vp.label}-${theme}`;
          await waitLoaded(`${baseUrl}${route.path}`);
          // Ensure clean system theme (no stale localStorage override from prior steps).
          await evalJs(`try { localStorage.removeItem("color-scheme"); } catch {} document.documentElement.removeAttribute("data-theme");`);
          await new Promise((r) => setTimeout(r, 80));

          const layout = await evalJs(`({
            scrollWidth: document.documentElement.scrollWidth,
            innerWidth: window.innerWidth,
          })`);
          if (layout.scrollWidth > layout.innerWidth) {
            overflows.push(`${currentLabel}: scrollWidth ${layout.scrollWidth} > innerWidth ${layout.innerWidth}`);
          }

          if (route.slug === "docs-hover-spec" && vp.label === "desktop") {
            const toc = await evalJs(`(() => {
              const el = document.querySelector(".docs-toc");
              const links = document.querySelectorAll(".docs-toc a").length;
              return { links, scrollHeight: el ? el.scrollHeight : -1, clientHeight: el ? el.clientHeight : -1 };
            })()`);
            if (toc.links !== 10 || toc.scrollHeight > toc.clientHeight) {
              errors.push(`[${currentLabel}] unexpected hover-spec TOC geometry: ${JSON.stringify(toc)}`);
            }
          }

          await capture(`${currentLabel}.png`);
          await drainCsp(currentLabel);

          if (route.slug === "docs-hover-map" && vp.label === "desktop") {
            const lbLabel = `${currentLabel}-lightbox`;
            currentLabel = lbLabel;
            await evalJs(`document.querySelector("figure.docs-mermaid [data-diagram-expand]").click()`);
            await new Promise((r) => setTimeout(r, 150));
            const lb = await evalJs(`(() => {
              const dlg = document.getElementById("docs-lightbox");
              const stage = document.getElementById("docs-lightbox-stage");
              return { open: Boolean(dlg?.open), zoom: stage?.getAttribute("data-zoom") };
            })()`);
            if (!lb.open || lb.zoom !== "fit") {
              errors.push(`[${lbLabel}] lightbox failed to open cleanly: ${JSON.stringify(lb)}`);
            }
            await evalJs(`for (let i = 0; i < 3; i++) document.getElementById("docs-lightbox-zoom-in").click()`);
            await new Promise((r) => setTimeout(r, 120));
            const zoomed = await evalJs(`document.getElementById("docs-lightbox-stage")?.getAttribute("data-zoom")`);
            if (zoomed !== "200") {
              errors.push(`[${lbLabel}] expected data-zoom="200", got ${JSON.stringify(zoomed)}`);
            }
            await capture(`${lbLabel}.png`);
            await evalJs(`document.getElementById("docs-lightbox-close").click()`);
            await drainCsp(lbLabel);
          }
        }
      }
    }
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
    rmSync(workDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  }

  console.log(
    `[site qa] ${screenshots.length} screenshots saved to ${outDir} | errors=${errors.length} | cspViolations=${cspViolations.length} | overflows=${overflows.length}`,
  );
  for (const e of errors) console.error(`  ERROR: ${e}`);
  for (const c of cspViolations) console.error(`  CSP: ${JSON.stringify(c)}`);
  for (const o of overflows) console.error(`  OVERFLOW: ${o}`);
  if (errors.length > 0 || cspViolations.length > 0 || overflows.length > 0) {
    process.exit(1);
  }
}

await main();
