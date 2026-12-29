// SPDX-License-Identifier: Apache-2.0
// Request handler for https://tabletop.cv Cloudflare Worker (Workers Static Assets + canonical
// apex redirect + streaming reassembly of >25 MiB ONNX Runtime WebGPU/WASM binary + route CSP).
// Kept separate from `index.ts` because workerd rejects non-handler named exports on the entrypoint.

export interface AssetsBinding {
  fetch(input: Request | URL | string, init?: RequestInit): Promise<Response>;
}

export interface WorkerEnv {
  ASSETS: AssetsBinding;
}

export interface WorkerExecutionContext {
  waitUntil(promise: Promise<unknown>): void;
}

export interface ChunkManifestEntry {
  readonly contentType: string;
  readonly totalBytes: number;
  readonly sha256: string;
  readonly parts: readonly string[];
}

export type ChunkManifest = Readonly<Record<string, ChunkManifestEntry>>;

export const CANONICAL_HOST = "tabletop.cv";
export const REDIRECT_HOSTS: ReadonlySet<string> = new Set([
  "www.tabletop.cv",
  "tabletopcv.com",
  "www.tabletopcv.com",
]);

const CHUNK_MANIFEST_PATH = "/_chunks/manifest.json";

/** Return the canonical 301 Location URL if `url` hits a secondary alias hostname, else `null`. */
export function redirectTarget(url: URL): string | null {
  const host = url.hostname.toLowerCase();
  if (!REDIRECT_HOSTS.has(host)) return null;
  return `https://${CANONICAL_HOST}${url.pathname}${url.search}`;
}

/** Return the 301 Location URL for legacy `/demo` and `/demo/*` routes, preserving query strings. */
export function demoRedirectTarget(url: URL): string | null {
  if (url.pathname === "/demo" || url.pathname.startsWith("/demo/")) {
    return `/studio/${url.search}`;
  }
  return null;
}

/** Route-scoped Content-Security-Policy header for `pathname`. */
export function cspForPath(pathname: string): string {
  if (pathname === "/inspect" || pathname.startsWith("/inspect/")) {
    return [
      "default-src 'none'",
      "script-src 'self' 'wasm-unsafe-eval'",
      "worker-src 'self' blob:",
      "connect-src 'self' https://huggingface.co/ https://*.hf.co https://*.r2.dev https://assets.riftsight.gg",
      "img-src 'self' blob: data:",
      "media-src 'self' blob:",
      "style-src 'self'",
      "font-src 'self'",
      "base-uri 'none'",
      "form-action 'none'",
      "frame-ancestors 'none'",
    ].join("; ");
  }
  if (pathname === "/studio" || pathname.startsWith("/studio/")) {
    return [
      "default-src 'none'",
      "script-src 'self' 'wasm-unsafe-eval'",
      "worker-src 'self' blob:",
      "connect-src 'self' https://huggingface.co/ https://*.hf.co",
      "img-src 'self' blob: data: https://assets.riftsight.gg https://cards.scryfall.io https://assets.tcgdex.net https://cards.lorcast.io",
      "media-src 'self' blob:",
      "style-src 'self'",
      "font-src 'self'",
      "base-uri 'none'",
      "form-action 'none'",
      "frame-ancestors 'none'",
    ].join("; ");
  }
  return [
    "default-src 'none'",
    "script-src 'self'",
    "style-src 'self'",
    "img-src 'self' data:",
    "media-src 'self'",
    "font-src 'self'",
    "connect-src 'self'",
    "base-uri 'none'",
    "form-action 'none'",
    "frame-ancestors 'none'",
  ].join("; ");
}

/** Return true when `pathname` targets hosted public Game Pack v1 assets under `/packs/toy/*`. */
export function isPublicPackPath(pathname: string): boolean {
  return pathname === "/packs/toy" || pathname.startsWith("/packs/toy/");
}

function isStudioPath(pathname: string): boolean {
  return pathname === "/studio" || pathname.startsWith("/studio/");
}

function isSeekableVideoPath(pathname: string): boolean {
  return /\.(?:mp4|webm|mov)$/i.test(pathname);
}

interface ByteRange {
  readonly start: number;
  readonly end: number;
}

function parseSingleByteRange(header: string, totalBytes: number): ByteRange | "unsatisfiable" | null {
  if (totalBytes <= 0) return "unsatisfiable";
  const trimmed = header.trim();
  if (!trimmed.toLowerCase().startsWith("bytes=")) return null;
  const spec = trimmed.slice(6).trim();
  if (!spec || spec.includes(",")) return null;
  const dash = spec.indexOf("-");
  if (dash < 0) return null;
  const startRaw = spec.slice(0, dash).trim();
  const endRaw = spec.slice(dash + 1).trim();

  if (startRaw === "") {
    if (!/^\d+$/.test(endRaw)) return null;
    const suffix = Number.parseInt(endRaw, 10);
    if (!(suffix > 0)) return "unsatisfiable";
    const start = Math.max(0, totalBytes - suffix);
    return { start, end: totalBytes - 1 };
  }

  if (!/^\d+$/.test(startRaw)) return null;
  const start = Number.parseInt(startRaw, 10);
  if (start >= totalBytes) return "unsatisfiable";
  if (endRaw === "") {
    return { start, end: totalBytes - 1 };
  }
  if (!/^\d+$/.test(endRaw)) return null;
  const end = Math.min(totalBytes - 1, Number.parseInt(endRaw, 10));
  if (end < start) return "unsatisfiable";
  return { start, end };
}

async function applyVideoRangeSupport(
  request: Request,
  assets: AssetsBinding,
  assetResponse: Response,
  pathname: string,
): Promise<Response> {
  if (!isSeekableVideoPath(pathname) || (request.method !== "GET" && request.method !== "HEAD")) {
    return assetResponse;
  }
  if (assetResponse.status !== 200) {
    return assetResponse;
  }
  const rangeHeader = request.headers.get("range");
  if (!rangeHeader) {
    const headers = new Headers(assetResponse.headers);
    headers.set("Accept-Ranges", "bytes");
    headers.set("Vary", "Range");
    return new Response(assetResponse.body, {
      status: assetResponse.status,
      statusText: assetResponse.statusText,
      headers,
    });
  }

  // Workers Static Assets can return 200 without Range slicing on cached video files, and returns
  // an empty body for HEAD requests. Fetch the full GET representation when needed so both GET
  // and HEAD Range requests compute the exact byte length and 206 slice cleanly.
  const sourceRes =
    request.method === "HEAD"
      ? await assets.fetch(new Request(request.url, { method: "GET" }))
      : assetResponse;
  if (!sourceRes.ok) {
    return assetResponse;
  }
  const fullBytes = new Uint8Array(await sourceRes.arrayBuffer());
  const parsed = parseSingleByteRange(rangeHeader, fullBytes.byteLength);
  if (parsed === null) {
    const headers = new Headers(sourceRes.headers);
    headers.set("Accept-Ranges", "bytes");
    headers.set("Vary", "Range");
    headers.set("Content-Length", String(fullBytes.byteLength));
    return new Response(request.method === "HEAD" ? null : fullBytes, {
      status: 200,
      statusText: "OK",
      headers,
    });
  }
  if (parsed === "unsatisfiable") {
    const headers = new Headers(sourceRes.headers);
    headers.delete("Content-Length");
    headers.set("Accept-Ranges", "bytes");
    headers.set("Vary", "Range");
    headers.set("Content-Range", `bytes */${fullBytes.byteLength}`);
    return new Response(null, {
      status: 416,
      statusText: "Range Not Satisfiable",
      headers,
    });
  }

  const slice = fullBytes.subarray(parsed.start, parsed.end + 1);
  const headers = new Headers(sourceRes.headers);
  headers.set("Accept-Ranges", "bytes");
  headers.set("Vary", "Range");
  headers.set("Content-Range", `bytes ${parsed.start}-${parsed.end}/${fullBytes.byteLength}`);
  headers.set("Content-Length", String(slice.byteLength));
  return new Response(request.method === "HEAD" ? null : slice, {
    status: 206,
    statusText: "Partial Content",
    headers,
  });
}

function withSecurityHeaders(response: Response, pathname: string, hostname: string): Response {
  const headers = new Headers(response.headers);
  headers.set("X-Content-Type-Options", "nosniff");
  headers.set("Referrer-Policy", "no-referrer");
  headers.set("X-Frame-Options", "DENY");
  if (hostname.toLowerCase() !== CANONICAL_HOST) {
    headers.set("X-Robots-Tag", "noindex, nofollow");
  }
  headers.set(
    "Permissions-Policy",
    isStudioPath(pathname)
      ? "camera=(self), microphone=(), geolocation=()"
      : "camera=(), microphone=(), geolocation=()",
  );

  if (isPublicPackPath(pathname)) {
    headers.set("Access-Control-Allow-Origin", "*");
    headers.set("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS");
    headers.set("Cross-Origin-Resource-Policy", "cross-origin");
  }

  const contentType = (headers.get("content-type") ?? "").toLowerCase();
  if (contentType.includes("text/html")) {
    headers.set("Content-Security-Policy", cspForPath(pathname));
    if (!headers.has("Cache-Control")) {
      headers.set("Cache-Control", "public, max-age=300");
    }
  } else if (isPublicPackPath(pathname)) {
    headers.set(
      "Cache-Control",
      pathname.endsWith("/tabletopcv-pack.json") ? "public, max-age=300" : "public, max-age=3600",
    );
  } else if (pathname.startsWith("/fonts/")) {
    headers.set("Cache-Control", "public, max-age=31536000, immutable");
  } else if (pathname === "/media/manifest.json") {
    headers.set("Cache-Control", "public, max-age=60");
  } else if (pathname === "/docs/search-index.json") {
    headers.set("Cache-Control", "public, max-age=300");
  } else if (
    pathname.startsWith("/lib/") ||
    pathname.startsWith("/media/") ||
    pathname.endsWith(".wasm")
  ) {
    headers.set("Cache-Control", "public, max-age=86400");
  }

  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

async function readChunkManifest(assets: AssetsBinding, origin: string): Promise<ChunkManifest | null> {
  const res = await assets.fetch(new URL(CHUNK_MANIFEST_PATH, origin).href);
  if (!res.ok) return null;
  try {
    return (await res.json()) as ChunkManifest;
  } catch {
    return null;
  }
}

async function serveChunkedAsset(
  entry: ChunkManifestEntry,
  method: string,
  origin: string,
  assets: AssetsBinding,
  ctx: WorkerExecutionContext,
): Promise<Response> {
  const headers = new Headers({
    "Content-Type": entry.contentType,
    "Content-Length": String(entry.totalBytes),
    "Cache-Control": "public, max-age=31536000, immutable",
    "ETag": `"${entry.sha256.slice(0, 32)}"`,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
  });

  if (method === "HEAD") {
    return new Response(null, { status: 200, headers });
  }

  const { readable, writable } = new TransformStream<Uint8Array, Uint8Array>();
  const pipeAll = (async () => {
    const writer = writable.getWriter();
    try {
      for (const partPath of entry.parts) {
        const partRes = await assets.fetch(new URL(partPath, origin).href);
        if (!partRes.ok || !partRes.body) {
          throw new Error(`Missing chunk ${partPath} (HTTP ${partRes.status})`);
        }
        const reader = partRes.body.getReader();
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value) await writer.write(value);
        }
      }
      await writer.close();
    } catch (error) {
      try {
        await writer.abort(error);
      } catch {
        // Readable side already closed or cancelled by the client.
      }
    }
  })();

  ctx.waitUntil(pipeAll);
  return new Response(readable, { status: 200, headers });
}

export async function handleRequest(
  request: Request,
  env: WorkerEnv,
  ctx: WorkerExecutionContext,
): Promise<Response> {
  const url = new URL(request.url);

  // 1. Canonical 301 redirect from www.tabletop.cv / tabletopcv.com / www.tabletopcv.com
  //    (collapsing legacy /demo* paths into a single hop to https://tabletop.cv/studio/).
  const target = redirectTarget(url);
  if (target !== null) {
    const targetUrl = new URL(target);
    const collapsedDemo = demoRedirectTarget(targetUrl);
    const location = collapsedDemo ? `https://${CANONICAL_HOST}${collapsedDemo}` : target;
    return new Response(null, {
      status: 301,
      headers: {
        Location: location,
        "Cache-Control": "public, max-age=3600",
        "X-Content-Type-Options": "nosniff",
      },
    });
  }

  // 1b. Redirect legacy /demo and /demo/* routes to the unified /studio/ workbench.
  const demoTarget = demoRedirectTarget(url);
  if (demoTarget !== null) {
    return new Response(null, {
      status: 301,
      headers: {
        Location: demoTarget,
        "Cache-Control": "public, max-age=3600",
        "X-Content-Type-Options": "nosniff",
      },
    });
  }

  // 2. Keep internal chunk storage private to the Worker.
  if (url.pathname === "/_chunks" || url.pathname.startsWith("/_chunks/")) {
    return new Response("Not Found", {
      status: 404,
      headers: { "Content-Type": "text/plain; charset=utf-8", "X-Content-Type-Options": "nosniff" },
    });
  }

  // 2b. CORS preflight for hosted public Game Pack v1 assets under /packs/toy/*.
  if (request.method === "OPTIONS" && isPublicPackPath(url.pathname)) {
    return new Response(null, {
      status: 204,
      headers: {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
        "Access-Control-Max-Age": "86400",
        "Cross-Origin-Resource-Policy": "cross-origin",
        "X-Content-Type-Options": "nosniff",
      },
    });
  }

  // 3. Stream reassembled >25 MiB ONNX Runtime WebGPU/WASM binaries from chunked static assets.
  if ((request.method === "GET" || request.method === "HEAD") && url.pathname.endsWith(".wasm")) {
    const manifest = await readChunkManifest(env.ASSETS, url.origin);
    const entry = manifest?.[url.pathname];
    if (entry) {
      return serveChunkedAsset(entry, request.method, url.origin, env.ASSETS, ctx);
    }
  }

  // 4. Serve static assets with route-scoped security headers and byte-range video seeking.
  const rawAssetResponse = await env.ASSETS.fetch(request);
  const assetResponse = await applyVideoRangeSupport(request, env.ASSETS, rawAssetResponse, url.pathname);
  return withSecurityHeaders(assetResponse, url.pathname, url.hostname);
}
