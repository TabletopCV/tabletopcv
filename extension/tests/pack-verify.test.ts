// SPDX-License-Identifier: Apache-2.0
// Unit + hostile-pack tests for pack-verify.ts:
// H1 (gzip/Content-Length bomb), H2 (redirect SSRF/downgrade + HF HTTPS redirect),
// H3 (bad SHA-256 / byte mismatch), CORS *, Consent Card origin/matcher diffs, homepage XSS.

import { createHash } from "node:crypto";

import { describe, expect, it } from "vitest";

import {
  canBypassUpdateConsent,
  canonicalizePackUrl,
  diffConsent,
  diffPreflightConsent,
  downloadRemotePackAssets,
  evaluateRemoteRedirectConsent,
  formatConsentOrigins,
  isHuggingFaceCdnOrigin,
  preflightRemotePack,
  remotePackKey,
  resolveInstallApprovedOrigins,
  safeHomepageHref,
} from "../src/pack-verify.js";

function sha256(bytes: Uint8Array): string {
  return createHash("sha256").update(bytes).digest("hex");
}

function makeStreamingResponse(
  chunks: Uint8Array[],
  opts: { url: string; status?: number; acao?: string | null; contentLength?: string; type?: ResponseType } = { url: "https://cdn.example.com/file" },
): Response {
  const headers = new Headers();
  if (opts.acao !== null) headers.set("access-control-allow-origin", opts.acao ?? "*");
  if (opts.contentLength) headers.set("content-length", opts.contentLength);
  let idx = 0;
  const body = new ReadableStream<Uint8Array>({
    pull(controller) {
      if (idx < chunks.length) {
        controller.enqueue(chunks[idx++]!);
      } else {
        controller.close();
      }
    },
  });
  const resp = new Response(body, { status: opts.status ?? 200, headers });
  Object.defineProperty(resp, "url", { value: opts.url });
  if (opts.type !== undefined) Object.defineProperty(resp, "type", { value: opts.type });
  return resp;
}

function makeValidRemoteManifest(catBytes: Uint8Array, bankBytes: Uint8Array) {
  return {
    schemaVersion: 1,
    packId: "demo-pack",
    displayName: "Demo Card Game",
    shortName: "Demo",
    version: "1.0.0",
    cardFormat: "standard",
    languages: ["en"],
    catalog: {
      url: "https://cdn.example.com/packs/demo/catalog.json",
      sha256: sha256(catBytes),
      bytes: catBytes.byteLength,
      cardCount: 1,
    },
    banks: [
      {
        modelProfile: "universal-v0.24",
        recognizerId: "universal-dinov2-s-spatial",
        dim: 4,
        url: "https://huggingface.co/demo/pack/resolve/main/bank.bin",
        sha256: sha256(bankBytes),
        bytes: bankBytes.byteLength,
        acceptTau: 0.56,
        acceptDelta: 0.05,
        rotationRetry: true,
      },
    ],
    art: { mode: "namesOnly" },
    streamMatchers: {
      twitchCategories: ["Demo TCG"],
      youtubeTitlePatterns: ["Demo Deck Profile"],
    },
    homepage: "https://example.com/demo",
    license: "Apache-2.0",
  };
}

describe("pack-verify: URL hygiene & remote pack keys", () => {
  it("canonicalizes HTTPS URLs and rejects http, IP literals, localhost, and .onnx", async () => {
    const ok = canonicalizePackUrl("https://CDN.Example.COM/packs/a/tabletopcv-pack.json#frag");
    expect(ok.ok).toBe(true);
    if (ok.ok) {
      expect(ok.url).toBe("https://cdn.example.com/packs/a/tabletopcv-pack.json");
      const key = await remotePackKey(ok.url);
      expect(key).toMatch(/^url:[0-9a-f]{64}$/);
    }

    for (const bad of [
      "http://cdn.example.com/tabletopcv-pack.json",
      "https://127.0.0.1/tabletopcv-pack.json",
      "https://[::1]/tabletopcv-pack.json",
      "https://2130706433/tabletopcv-pack.json",
      "https://localhost/tabletopcv-pack.json",
      "https://host.internal/tabletopcv-pack.json",
      "https://cdn.example.com/model.onnx",
    ]) {
      const res = canonicalizePackUrl(bad);
      expect(res.ok, bad).toBe(false);
    }
  });

  it("safeHomepageHref allows only public https: URLs and blocks XSS schemes", () => {
    expect(safeHomepageHref("https://example.com/game")).toBe("https://example.com/game");
    expect(safeHomepageHref("javascript:alert(1)")).toBeNull();
    expect(safeHomepageHref("data:text/html,<script>alert(1)</script>")).toBeNull();
    expect(safeHomepageHref("http://example.com/game")).toBeNull();
    expect(safeHomepageHref("https://127.0.0.1/admin")).toBeNull();
    expect(safeHomepageHref(null)).toBeNull();
  });
});

describe("pack-verify: H1/H2/H3 remote fetch & Consent Card diffs", () => {
  it("H1: aborts gzip/spoofed Content-Length stream bomb immediately on decoded byte overflow", async () => {
    let pulled = 0;
    const hugeChunk = new Uint8Array(128 * 1024);
    const fakeFetch: typeof fetch = async () => {
      const headers = new Headers({
        "access-control-allow-origin": "*",
        "content-length": "512", // spoofed tiny Content-Length
      });
      const body = new ReadableStream<Uint8Array>({
        pull(controller) {
          pulled += 1;
          controller.enqueue(hugeChunk);
        },
      });
      const resp = new Response(body, { status: 200, headers });
      Object.defineProperty(resp, "url", { value: "https://attacker.example.com/tabletopcv-pack.json" });
      return resp;
    };

    const res = await preflightRemotePack("https://attacker.example.com/tabletopcv-pack.json", { fetchFn: fakeFetch });
    expect(res.ok).toBe(false);
    if (!res.ok) {
      expect(res.issues[0]?.code).toBe("BYTE_CAP_EXCEEDED");
    }
    // 256 KiB cap: must abort on the 3rd 128 KiB chunk without buffering an unbounded stream.
    expect(pulled).toBeLessThanOrEqual(4);
  });

  it("H2: blocks redirect downgrade to http:// or 127.0.0.1 / [::1] / decimal IP", async () => {
    for (const redirectTarget of [
      "http://evil.example.com/tabletopcv-pack.json",
      "https://127.0.0.1/tabletopcv-pack.json",
      "https://[::1]/tabletopcv-pack.json",
      "https://2130706433/tabletopcv-pack.json",
    ]) {
      const fakeFetch: typeof fetch = async () =>
        makeStreamingResponse([new TextEncoder().encode("{}")], { url: redirectTarget, acao: "*" });
      const res = await preflightRemotePack("https://cdn.example.com/tabletopcv-pack.json", { fetchFn: fakeFetch });
      expect(res.ok, redirectTarget).toBe(false);
      if (!res.ok) expect(res.issues[0]?.code).toBe("UNSAFE_URL");
    }
  });

  it("refuses responses missing Access-Control-Allow-Origin: * unless browser CORS-filtered (type: cors)", async () => {
    // Explicit wrong origin on a CORS response is rejected.
    const wrongOrigin = await preflightRemotePack("https://cdn.example.com/tabletopcv-pack.json", {
      fetchFn: async () =>
        makeStreamingResponse([new TextEncoder().encode("{}")], {
          url: "https://cdn.example.com/tabletopcv-pack.json",
          acao: "https://other.example.com",
          type: "cors",
        }),
    });
    expect(wrongOrigin.ok).toBe(false);
    if (!wrongOrigin.ok) expect(wrongOrigin.issues[0]?.code).toBe("CORS_MISSING");

    // Non-browser/default response omitting ACAO is rejected.
    const defaultMissing = await preflightRemotePack("https://cdn.example.com/tabletopcv-pack.json", {
      fetchFn: async () =>
        makeStreamingResponse([new TextEncoder().encode("{}")], {
          url: "https://cdn.example.com/tabletopcv-pack.json",
          acao: null,
          type: "default",
        }),
    });
    expect(defaultMissing.ok).toBe(false);
    if (!defaultMissing.ok) expect(defaultMissing.issues[0]?.code).toBe("CORS_MISSING");

    // Opaque response is rejected with CORS_MISSING.
    const opaqueResp = new Response(null, { status: 200 });
    Object.defineProperty(opaqueResp, "type", { value: "opaque" });
    Object.defineProperty(opaqueResp, "ok", { value: false });
    Object.defineProperty(opaqueResp, "status", { value: 0 });
    Object.defineProperty(opaqueResp, "url", { value: "" });
    const opaqueRes = await preflightRemotePack("https://cdn.example.com/tabletopcv-pack.json", {
      fetchFn: async () => opaqueResp,
    });
    expect(opaqueRes.ok).toBe(false);
    if (!opaqueRes.ok) expect(opaqueRes.issues[0]?.code).toBe("CORS_MISSING");

    // Real browser cross-origin CORS response (type: "cors", ACAO stripped per Fetch spec) is accepted.
    const catBytes = new TextEncoder().encode(JSON.stringify({ game: "demo", locale: "en", cards: [{ id: "D-1", name: "Card", art: null }] }));
    const bankBytes = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const manifestBytes = new TextEncoder().encode(JSON.stringify(makeValidRemoteManifest(catBytes, bankBytes)));
    const browserCorsOk = await preflightRemotePack("https://cdn.example.com/tabletopcv-pack.json", {
      fetchFn: async () =>
        makeStreamingResponse([manifestBytes], {
          url: "https://cdn.example.com/tabletopcv-pack.json",
          acao: null,
          type: "cors",
        }),
    });
    expect(browserCorsOk.ok).toBe(true);
    if (browserCorsOk.ok) {
      const dlOk = await downloadRemotePackAssets(browserCorsOk.manifest, browserCorsOk.bank, {
        fetchFn: async (input) => {
          const u = String(input);
          return makeStreamingResponse([u.includes("catalog.json") ? catBytes : bankBytes], {
            url: u,
            acao: null,
            type: "cors",
          });
        },
      });
      expect(dlOk.ok).toBe(true);
    }
  });

  it("H2+H3: allows HTTPS Hugging Face redirect, surfaces redirected origin, and catches SHA-256 tampering", async () => {
    const catBytes = new TextEncoder().encode(JSON.stringify({ game: "demo", locale: "en", cards: [{ id: "D-1", name: "Card", art: null }] }));
    const bankBytes = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const manifest = makeValidRemoteManifest(catBytes, bankBytes);
    const manifestBytes = new TextEncoder().encode(JSON.stringify(manifest));

    const pre = await preflightRemotePack("https://packs.example.com/demo/tabletopcv-pack.json", {
      fetchFn: async () =>
        makeStreamingResponse([manifestBytes], { url: "https://packs.example.com/demo/tabletopcv-pack.json", acao: "*" }),
    });
    expect(pre.ok).toBe(true);
    if (!pre.ok) return;
    expect(pre.consent.artMode).toBe("namesOnly");
    expect(pre.consent.origins).toEqual([
      "https://cdn.example.com",
      "https://huggingface.co",
      "https://packs.example.com",
    ]);

    // Simulate HF 302 redirect to us.aws.cdn.hf.co on bank.bin: allowed and surfaced in finalOrigins.
    const dlOk = await downloadRemotePackAssets(pre.manifest, pre.bank, {
      fetchFn: async (input) => {
        const u = String(input);
        if (u.includes("catalog.json")) {
          return makeStreamingResponse([catBytes], { url: u, acao: "*" });
        }
        return makeStreamingResponse([bankBytes], { url: "https://us.aws.cdn.hf.co/lfs/bank.bin", acao: "*" });
      },
    });
    expect(dlOk.ok).toBe(true);
    if (dlOk.ok) {
      expect(dlOk.assets.finalOrigins).toContain("https://us.aws.cdn.hf.co");
    }

    // Tampered bank byte (same length, wrong SHA-256) must fail with BAD_SHA256.
    const badBank = new Uint8Array([9, 2, 3, 4, 5, 6, 7, 8]);
    const dlBad = await downloadRemotePackAssets(pre.manifest, pre.bank, {
      fetchFn: async (input) => {
        const u = String(input);
        return makeStreamingResponse([u.includes("catalog.json") ? catBytes : badBank], { url: u, acao: "*" });
      },
    });
    expect(dlBad.ok).toBe(false);
    if (!dlBad.ok) expect(dlBad.issues[0]?.code).toBe("BAD_SHA256");
  });

  it("rejects optIn art mode in Mode A v0.1", async () => {
    const catBytes = new TextEncoder().encode("{}");
    const bankBytes = new Uint8Array(8);
    const manifest = { ...makeValidRemoteManifest(catBytes, bankBytes), art: { mode: "optIn" } };
    const manifestBytes = new TextEncoder().encode(JSON.stringify(manifest));
    const res = await preflightRemotePack("https://packs.example.com/demo/tabletopcv-pack.json", {
      fetchFn: async () => makeStreamingResponse([manifestBytes], { url: "https://packs.example.com/demo/tabletopcv-pack.json", acao: "*" }),
    });
    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.issues.some((i) => i.code === "UNSUPPORTED_ART_MODE")).toBe(true);
  });

  it("accepts valid template art mode in Mode A v0.1 remote preflight while excluding art host from consent origins", async () => {
    const catBytes = new TextEncoder().encode("{}");
    const bankBytes = new Uint8Array(8);
    const manifest = {
      ...makeValidRemoteManifest(catBytes, bankBytes),
      art: {
        mode: "template",
        urlTemplate: "https://cards.scryfall.io/normal/front/{ext.scryfallId:0:1}/{ext.scryfallId:1:2}/{ext.scryfallId}.jpg",
        attribution: "Card art via Scryfall",
        attributionUrl: "https://scryfall.com",
      },
    };
    const manifestBytes = new TextEncoder().encode(JSON.stringify(manifest));
    const res = await preflightRemotePack("https://packs.example.com/demo/tabletopcv-pack.json", {
      fetchFn: async () => makeStreamingResponse([manifestBytes], { url: "https://packs.example.com/demo/tabletopcv-pack.json", acao: "*" }),
    });
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    expect(res.consent.artMode).toBe("template");
    expect(res.consent.artOrigin).toBe("https://cards.scryfall.io");
    expect(res.consent.artAttribution).toBe("Card art via Scryfall");
    expect(res.consent.origins).toEqual([
      "https://cdn.example.com",
      "https://huggingface.co",
      "https://packs.example.com",
    ]);
    expect(res.consent.origins).not.toContain("https://cards.scryfall.io");

    // Download fetches only catalog + selected bank and never contacts the art host.
    const fetchedUrls: string[] = [];
    const dl = await downloadRemotePackAssets(res.manifest, res.bank, {
      fetchFn: async (input) => {
        const u = String(input);
        fetchedUrls.push(u);
        return makeStreamingResponse([u.includes("catalog.json") ? catBytes : bankBytes], { url: u, acao: "*" });
      },
    });
    expect(dl.ok).toBe(true);
    expect(fetchedUrls.map((u) => new URL(u).origin)).not.toContain("https://cards.scryfall.io");
    if (dl.ok) {
      expect(dl.assets.finalOrigins).not.toContain("https://cards.scryfall.io");
    }
  });

  it("collects consent origins only for the selected universal-v0.24 bank on multi-bank manifests", async () => {
    const catBytes = new TextEncoder().encode("{}");
    const bankBytes = new Uint8Array(8);
    const base = makeValidRemoteManifest(catBytes, bankBytes);
    const manifest = {
      ...base,
      banks: [
        {
          ...base.banks[0]!,
          modelProfile: "universal-v0.20",
          url: "https://legacy-host.example.com/old-bank.bin",
        },
        base.banks[0]!,
      ],
    };
    const manifestBytes = new TextEncoder().encode(JSON.stringify(manifest));
    const res = await preflightRemotePack("https://packs.example.com/demo/tabletopcv-pack.json", {
      fetchFn: async () => makeStreamingResponse([manifestBytes], { url: "https://packs.example.com/demo/tabletopcv-pack.json", acao: "*" }),
    });
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    expect(res.consent.origins).not.toContain("https://legacy-host.example.com");
    expect(res.consent.origins).toEqual([
      "https://cdn.example.com",
      "https://huggingface.co",
      "https://packs.example.com",
    ]);
  });

  it("still rejects hostile or malformed template art manifests in Mode A v0.1 remote preflight", async () => {
    const catBytes = new TextEncoder().encode("{}");
    const bankBytes = new Uint8Array(8);
    const hostileCases = [
      {
        name: "XSS attribution",
        art: {
          mode: "template",
          urlTemplate: "https://cards.scryfall.io/normal/front/{cardId}.jpg",
          attribution: "<img src=x onerror=alert(1)>",
        },
        code: "XSS_MARKUP",
      },
      {
        name: "non-HTTPS urlTemplate",
        art: {
          mode: "template",
          urlTemplate: "http://cards.scryfall.io/normal/front/{cardId}.jpg",
          attribution: "Card art via Scryfall",
        },
        code: "UNSAFE_URL",
      },
      {
        name: "host placeholder",
        art: {
          mode: "template",
          urlTemplate: "https://{ext.sub}.example.com/{cardId}.jpg",
          attribution: "Bad Host",
        },
        code: "UNSAFE_URL",
      },
    ] as const;

    for (const tc of hostileCases) {
      const manifest = { ...makeValidRemoteManifest(catBytes, bankBytes), art: tc.art };
      const manifestBytes = new TextEncoder().encode(JSON.stringify(manifest));
      const res = await preflightRemotePack("https://packs.example.com/demo/tabletopcv-pack.json", {
        fetchFn: async () => makeStreamingResponse([manifestBytes], { url: "https://packs.example.com/demo/tabletopcv-pack.json", acao: "*" }),
      });
      expect(res.ok, tc.name).toBe(false);
      if (!res.ok) {
        expect(res.issues.map((i) => i.code), tc.name).toContain(tc.code);
      }
    }
  });

  it("diffConsent flags any origin or Twitch matcher change for Consent Card re-prompt", () => {
    const same = diffConsent(
      { origins: ["https://a.example.com"], twitchCategories: ["Demo TCG"] },
      { origins: ["https://A.example.com"], twitchCategories: ["demo tcg"] },
    );
    expect(same.changed).toBe(false);

    const addedOrigin = diffConsent(
      { origins: ["https://a.example.com"], twitchCategories: ["Demo TCG"] },
      { origins: ["https://a.example.com", "https://b.example.com"], twitchCategories: ["Demo TCG"] },
    );
    expect(addedOrigin.changed).toBe(true);
    expect(addedOrigin.addedOrigins).toEqual(["https://b.example.com"]);

    const addedMatcher = diffConsent(
      { origins: ["https://a.example.com"], twitchCategories: ["Demo TCG"] },
      { origins: ["https://a.example.com"], twitchCategories: ["Demo TCG", "Other TCG"] },
    );
    expect(addedMatcher.changed).toBe(true);
    expect(addedMatcher.addedMatchers).toEqual(["Other TCG"]);
  });

  it("handles Hugging Face 302 -> us.aws.cdn.hf.co installs & updates cleanly while still re-prompting on unrelated redirect origins", async () => {
    const catBytes = new TextEncoder().encode(JSON.stringify({ game: "hf-demo", locale: "en", cards: [{ id: "H-1", name: "Card", art: null }] }));
    const bankBytes = new Uint8Array([10, 20, 30, 40, 50, 60, 70, 80]);
    const spatialBytes = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    const hfBase = "https://huggingface.co/datasets/community/demo-pack/resolve/main";
    const manifest = {
      schemaVersion: 1,
      packId: "hf-demo-pack",
      displayName: "HF Demo Game",
      shortName: "HF Demo",
      version: "1.0.0",
      cardFormat: "standard",
      languages: ["en"],
      catalog: {
        url: `${hfBase}/catalog.json`,
        sha256: sha256(catBytes),
        bytes: catBytes.byteLength,
        cardCount: 1,
      },
      banks: [
        {
          modelProfile: "universal-v0.24",
          recognizerId: "universal_dinov2_s_spatial",
          dim: 256,
          url: `${hfBase}/bank.bin`,
          sha256: sha256(bankBytes),
          bytes: bankBytes.byteLength,
          spatialUrl: `${hfBase}/spatial.bin`,
          spatialSha256: sha256(spatialBytes),
          spatialBytes: spatialBytes.byteLength,
          acceptTau: 0.56,
          acceptDelta: 0.05,
          rotationRetry: true,
        },
      ],
      art: { mode: "namesOnly" },
      streamMatchers: {
        twitchCategories: ["HF Demo TCG"],
        youtubeTitlePatterns: [],
      },
      homepage: "https://huggingface.co/datasets/community/demo-pack",
      license: "Apache-2.0",
    };
    const manifestBytes = new TextEncoder().encode(JSON.stringify(manifest));

    // Step 1: Preflight resolves 307 on huggingface.co and discloses *.hf.co CDN upfront.
    const pre = await preflightRemotePack(`${hfBase}/tabletopcv-pack.json`, {
      fetchFn: async () =>
        makeStreamingResponse([manifestBytes], {
          url: "https://huggingface.co/api/resolve-cache/abc/tabletopcv-pack.json",
          acao: null,
          type: "cors",
        }),
    });
    expect(pre.ok).toBe(true);
    if (!pre.ok) return;
    expect(pre.consent.origins).toEqual(["https://huggingface.co"]);
    expect(formatConsentOrigins(pre.consent.origins)).toContain("*.hf.co");

    // Step 2: Download follows 302 redirects to us.aws.cdn.hf.co for both bank.bin and spatial.bin.
    const dl = await downloadRemotePackAssets(pre.manifest, pre.bank, {
      fetchFn: async (input) => {
        const u = String(input);
        if (u.endsWith("catalog.json")) {
          return makeStreamingResponse([catBytes], { url: "https://huggingface.co/api/resolve-cache/abc/catalog.json", acao: null, type: "cors" });
        }
        if (u.endsWith("bank.bin")) {
          return makeStreamingResponse([bankBytes], { url: "https://us.aws.cdn.hf.co/xet-bridge-us/bank.bin", acao: null, type: "cors" });
        }
        return makeStreamingResponse([spatialBytes], { url: "https://us.aws.cdn.hf.co/xet-bridge-us/spatial.bin", acao: null, type: "cors" });
      },
    });
    expect(dl.ok).toBe(true);
    if (!dl.ok) return;
    expect(dl.assets.finalOrigins).toContain("https://us.aws.cdn.hf.co");

    // Step 3: Companion *.hf.co redirect from huggingface.co requires no redundant second consent prompt, while recording the CDN origin.
    const redirectEval = evaluateRemoteRedirectConsent(pre.consent.origins, dl.assets.assetRedirects);
    expect(redirectEval.needsReconsent).toBe(false);
    expect(redirectEval.mergedOrigins).toEqual(["https://huggingface.co", "https://us.aws.cdn.hf.co"]);
    expect(formatConsentOrigins(redirectEval.mergedOrigins)).toContain("other *.hf.co file CDN redirects");

    // Step 4: Subsequent "Check Update" does not falsely flag us.aws.cdn.hf.co as a removed origin.
    const updateDiff = diffPreflightConsent(
      { origins: redirectEval.mergedOrigins, twitchCategories: pre.consent.twitchCategories },
      { origins: pre.consent.origins, twitchCategories: pre.consent.twitchCategories },
    );
    expect(updateDiff.changed).toBe(false);
    expect(updateDiff.removedOrigins).toEqual([]);
    expect(
      resolveInstallApprovedOrigins({
        existingOrigins: redirectEval.mergedOrigins,
        preflightOrigins: pre.consent.origins,
        bypassConsent: true,
      }),
    ).toEqual(["https://huggingface.co", "https://us.aws.cdn.hf.co"]);

    // Step 5: Unrelated third-party redirect STILL triggers re-consent even from huggingface.co.
    const untrustedEval = evaluateRemoteRedirectConsent(["https://huggingface.co"], [
      { sourceOrigin: "https://huggingface.co", finalOrigin: "https://evil-cdn.example.com" },
    ]);
    expect(untrustedEval.needsReconsent).toBe(true);
    expect(untrustedEval.diff.addedOrigins).toEqual(["https://evil-cdn.example.com"]);

    // Step 6: Spoofed/malformed domains, non-default ports, and non-HF assets redirecting to hf.co are NOT auto-covered.
    expect(isHuggingFaceCdnOrigin("https://us.aws.cdn.hf.co")).toBe(true);
    expect(isHuggingFaceCdnOrigin("https://cdn-lfs.hf.co")).toBe(true);
    expect(isHuggingFaceCdnOrigin("https://evilhf.co")).toBe(false);
    expect(isHuggingFaceCdnOrigin("https://..hf.co")).toBe(false);
    expect(isHuggingFaceCdnOrigin("https://a..b.hf.co")).toBe(false);
    expect(isHuggingFaceCdnOrigin("https://-bad.hf.co")).toBe(false);
    expect(isHuggingFaceCdnOrigin("https://bad-.hf.co")).toBe(false);
    expect(isHuggingFaceCdnOrigin("https://us.aws.cdn.hf.co:8443")).toBe(false);
    expect(isHuggingFaceCdnOrigin("http://us.aws.cdn.hf.co")).toBe(false);

    const nonHfRedirect = evaluateRemoteRedirectConsent(["https://packs.example.com"], [
      { sourceOrigin: "https://packs.example.com", finalOrigin: "https://us.aws.cdn.hf.co" },
    ]);
    expect(nonHfRedirect.needsReconsent).toBe(true);
    expect(nonHfRedirect.diff.addedOrigins).toEqual(["https://us.aws.cdn.hf.co"]);

    // Mixed manifest: even if huggingface.co is approved elsewhere in the manifest, a redirect
    // from a non-HF asset (https://packs.example.com) to *.hf.co MUST still require re-consent.
    const mixedAssetRedirect = evaluateRemoteRedirectConsent(
      ["https://huggingface.co", "https://packs.example.com"],
      [
        { sourceOrigin: "https://huggingface.co", finalOrigin: "https://us.aws.cdn.hf.co" },
        { sourceOrigin: "https://packs.example.com", finalOrigin: "https://cdn-lfs.hf.co" },
      ],
    );
    expect(mixedAssetRedirect.needsReconsent).toBe(true);
    expect(mixedAssetRedirect.diff.addedOrigins).toEqual(["https://cdn-lfs.hf.co"]);
  });

  it("drops removed origins on update confirmation so removed huggingface.co / us.aws.cdn.hf.co require re-consent", () => {
    const prevOrigins = ["https://huggingface.co", "https://packs.example.com", "https://us.aws.cdn.hf.co"];
    const nextPreflightOrigins = ["https://packs.example.com"];
    const preflightDiff = diffPreflightConsent(
      { origins: prevOrigins, twitchCategories: [] },
      { origins: nextPreflightOrigins, twitchCategories: [] },
    );
    expect(preflightDiff.changed).toBe(true);
    expect(preflightDiff.removedOrigins).toEqual(["https://huggingface.co", "https://us.aws.cdn.hf.co"]);

    const approved = resolveInstallApprovedOrigins({
      existingOrigins: prevOrigins,
      preflightOrigins: nextPreflightOrigins,
      bypassConsent: false,
    });
    expect(approved).toEqual(["https://packs.example.com"]);
    expect(approved).not.toContain("https://huggingface.co");
    expect(approved).not.toContain("https://us.aws.cdn.hf.co");

    const afterRedirect = evaluateRemoteRedirectConsent(approved, [
      { sourceOrigin: "https://packs.example.com", finalOrigin: "https://us.aws.cdn.hf.co" },
    ]);
    expect(afterRedirect.needsReconsent).toBe(true);
    expect(afterRedirect.diff.addedOrigins).toEqual(["https://us.aws.cdn.hf.co"]);
  });

  it("rejects a universal-v0.20-only remote manifest with UNKNOWN_MODEL_PROFILE", async () => {
    const catBytes = new TextEncoder().encode(
      JSON.stringify({ game: "demo", locale: "en", cards: [{ id: "C-1", name: "Alpha", art: null }] }),
    );
    const bankBytes = new Uint8Array([1, 2, 3, 4]);
    const manifest = makeValidRemoteManifest(catBytes, bankBytes);
    manifest.banks[0]!.modelProfile = "universal-v0.20";
    const manifestBytes = new TextEncoder().encode(JSON.stringify(manifest));
    const url = "https://cdn.example.com/packs/demo/tabletopcv-pack.json";

    const res = await preflightRemotePack(url, {
      fetchFn: async () =>
        new Response(manifestBytes, {
          status: 200,
          headers: { "access-control-allow-origin": "*" },
        }),
    });
    expect(res.ok).toBe(false);
    if (!res.ok) {
      expect(res.issues.map((i) => i.code)).toContain("UNKNOWN_MODEL_PROFILE");
    }
  });

  it("triggers re-consent when declared card art origin is added, changed, or removed on update", () => {
    const added = diffPreflightConsent(
      { origins: ["https://huggingface.co"], twitchCategories: [], artOrigin: null },
      { origins: ["https://huggingface.co"], twitchCategories: [], artOrigin: "https://cards.scryfall.io" },
    );
    expect(added.changed).toBe(true);
    expect(added.artOriginChanged).toEqual({ prev: null, next: "https://cards.scryfall.io" });

    const swapped = diffPreflightConsent(
      { origins: ["https://huggingface.co"], twitchCategories: [], artOrigin: "https://cards.scryfall.io" },
      { origins: ["https://huggingface.co"], twitchCategories: [], artOrigin: "https://evil.example.com" },
    );
    expect(swapped.changed).toBe(true);
    expect(swapped.artOriginChanged).toEqual({ prev: "https://cards.scryfall.io", next: "https://evil.example.com" });

    const removed = diffPreflightConsent(
      { origins: ["https://huggingface.co"], twitchCategories: [], artOrigin: "https://cards.scryfall.io" },
      { origins: ["https://huggingface.co"], twitchCategories: [], artOrigin: null },
    );
    expect(removed.changed).toBe(true);
    expect(removed.artOriginChanged).toEqual({ prev: "https://cards.scryfall.io", next: null });

    const unchanged = diffPreflightConsent(
      { origins: ["https://huggingface.co", "https://us.aws.cdn.hf.co"], twitchCategories: [], artOrigin: "https://cards.scryfall.io" },
      { origins: ["https://huggingface.co"], twitchCategories: [], artOrigin: "https://CARDS.SCRYFALL.IO" },
    );
    expect(unchanged.changed).toBe(false);
    expect(unchanged.artOriginChanged).toBeNull();
  });

  it("canBypassUpdateConsent only skips the Consent Card when diff is clean and card art host was already approved", () => {
    // Any diff (origins, matchers, or artOrigin change) MUST show the Consent Card.
    expect(
      canBypassUpdateConsent({
        diffChanged: true,
        nextArtOrigin: "https://cards.scryfall.io",
        existingArtEnabled: true,
        existingApprovedArtOrigin: "https://cards.scryfall.io",
      }),
    ).toBe(false);

    // Previously opted-out pack (`artEnabled: false`) MUST re-show Consent Card before enabling art.
    expect(
      canBypassUpdateConsent({
        diffChanged: false,
        nextArtOrigin: "https://cards.scryfall.io",
        existingArtEnabled: false,
        existingApprovedArtOrigin: null,
      }),
    ).toBe(false);

    // Stale or mismatched `approvedArtOrigin` MUST re-show Consent Card.
    expect(
      canBypassUpdateConsent({
        diffChanged: false,
        nextArtOrigin: "https://cards.scryfall.io",
        existingArtEnabled: true,
        existingApprovedArtOrigin: "https://stale.example.com",
      }),
    ).toBe(false);

    // Unchanged pack with matching `approvedArtOrigin` and `artEnabled: true` may update silently.
    expect(
      canBypassUpdateConsent({
        diffChanged: false,
        nextArtOrigin: "https://cards.scryfall.io",
        existingArtEnabled: true,
        existingApprovedArtOrigin: "https://CARDS.SCRYFALL.IO",
      }),
    ).toBe(true);

    // Unchanged pack with no declared art host may update silently.
    expect(
      canBypassUpdateConsent({
        diffChanged: false,
        nextArtOrigin: null,
        existingArtEnabled: false,
        existingApprovedArtOrigin: null,
      }),
    ).toBe(true);
  });

  it("propagates AbortSignal and idleTimeoutMs cleanly through preflight and download", async () => {
    const ac = new AbortController();
    ac.abort(new Error("user cancelled"));
    const pre = await preflightRemotePack("https://cdn.example.com/tabletopcv-pack.json", {
      signal: ac.signal,
      idleTimeoutMs: 50,
      fetchFn: async () => {
        throw new Error("should not run after abort");
      },
    });
    expect(pre.ok).toBe(false);
    if (!pre.ok) {
      expect(pre.issues[0]?.code).toBe("FETCH_ERROR");
      expect(pre.issues[0]?.message).toMatch(/cancel|abort/i);
    }

    const catBytes = new TextEncoder().encode("{}");
    const bankBytes = new Uint8Array(8);
    const manifest = makeValidRemoteManifest(catBytes, bankBytes);
    const dl = await downloadRemotePackAssets(
      manifest as unknown as Parameters<typeof downloadRemotePackAssets>[0],
      manifest.banks[0] as unknown as Parameters<typeof downloadRemotePackAssets>[1],
      {
        idleTimeoutMs: 30,
        fetchFn: (_url, init) =>
          new Promise<Response>((_resolve, reject) => {
            init?.signal?.addEventListener("abort", () => reject(init.signal?.reason ?? new Error("aborted")));
          }),
      },
    );
    expect(dl.ok).toBe(false);
    if (!dl.ok) {
      expect(dl.issues[0]?.code).toBe("FETCH_ERROR");
      expect(dl.issues[0]?.message).toMatch(/timed out|abort/i);
    }
  });
});
