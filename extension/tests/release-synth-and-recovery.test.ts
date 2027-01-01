// SPDX-License-Identifier: Apache-2.0
// Tests for offline release synthesis (`release-synth.ts` -> `browser/src/release.ts` parity),
// GPU-loss recovery (`recovery.ts`), and H10 externally_connectable origin enforcement.

import { createHash } from "node:crypto";

import { type PackBankEntry, type PackManifestV1 } from "@tabletopcv/pack";
import { loadReleaseData, parseRelease } from "@tabletopcv/release";
import { describe, expect, it } from "vitest";

import { focusOrOpenExtensionPage, handleExternalSiteMessage } from "../src/background.js";
import { createPackRecoveryTracker, decideRuntimeRecovery, excludeQuery, parseExcludedProviders, planRecovery } from "../src/recovery.js";
import { type BundledModelsMeta, synthesizePackRelease } from "../src/release-synth.js";

function sha256(bytes: Uint8Array): string {
  return createHash("sha256").update(bytes).digest("hex");
}

function makeBinaryBank(cardIds: string[], dim: number): Uint8Array {
  const hdr = new TextEncoder().encode(
    JSON.stringify({
      kind: "embedding-bank",
      version: 1,
      model: "universal-dinov2-s-spatial",
      dim,
      preprocessing: "dinov2_224",
      dtype: "fp16",
      entryCount: cardIds.length,
      cardIds,
    }),
  );
  const magic = new Uint8Array([0x43, 0x56, 0x42, 0x41, 0x4e, 0x4b, 0x00, 0x01]);
  const len = new Uint8Array(4);
  new DataView(len.buffer).setUint32(0, hdr.byteLength, true);
  const payload = new Uint8Array(cardIds.length * dim * 2);
  for (let i = 0; i < cardIds.length; i += 1) {
    payload[i * dim * 2] = 0x00;
    payload[i * dim * 2 + 1] = 0x3c; // 1.0 in fp16
  }
  const out = new Uint8Array(magic.byteLength + len.byteLength + hdr.byteLength + payload.byteLength);
  out.set(magic, 0);
  out.set(len, 8);
  out.set(hdr, 12);
  out.set(payload, 12 + hdr.byteLength);
  return out;
}

describe("release-synth: 100% parity with browser/src/release.ts", () => {
  it("synthesizes a VisionRelease accepted by parseRelease + loadReleaseData for both WebGPU (quad-s) and CPU WASM (quad-nano)", async () => {
    const detSBytes = new Uint8Array([10, 20, 30, 40]);
    const detNBytes = new Uint8Array([50, 60, 70]);
    const recBytes = new Uint8Array([80, 90, 100, 110, 120]);
    const catalogBytes = new TextEncoder().encode(
      JSON.stringify({
        game: "toy-game",
        locale: "en",
        cards: [
          { id: "TOY-001", name: "Amber Circle", art: null },
          { id: "TOY-002", name: "Coral Triangle", art: null },
          { id: "TOY-002A", name: "Coral Triangle", printingOf: "TOY-002", art: null },
        ],
      }),
    );
    const bankBytes = makeBinaryBank(["TOY-001", "TOY-002", "TOY-002A"], 4);

    const bankEntry: PackBankEntry = {
      modelProfile: "universal-v0.24",
      recognizerId: "universal-dinov2-s-spatial",
      dim: 4,
      path: "bank.bin",
      sha256: sha256(bankBytes),
      bytes: bankBytes.byteLength,
      acceptTau: 0.56,
      acceptDelta: 0.05,
      rotationRetry: true,
    };
    const manifest: PackManifestV1 = {
      schemaVersion: 1,
      packId: "toy-game",
      displayName: "Toy Card Game",
      shortName: "Toy",
      version: "0.1.0",
      cardFormat: "standard",
      languages: ["en"],
      catalog: { path: "catalog.json", sha256: sha256(catalogBytes), bytes: catalogBytes.byteLength, cardCount: 3 },
      banks: [bankEntry],
      art: { mode: "namesOnly" },
      streamMatchers: { twitchCategories: [], youtubeTitlePatterns: [] },
      homepage: null,
      license: "Apache-2.0",
    };
    const models: BundledModelsMeta = {
      schemaVersion: 1,
      standin: false,
      modelProfile: "universal-v0.24",
      ortWeb: "1.29.0",
      recognizer: {
        path: "weights/rec.onnx",
        version: "universal-dinov2-s-spatial",
        weights: "int8w",
        sha256: sha256(recBytes),
        bytes: recBytes.byteLength,
        dim: 4,
        inputName: "image",
        outputName: "embedding",
        preprocessing: "dinov2_224",
      },
      detectors: {
        webgpu: {
          tier: "quad-s",
          path: "weights/s.onnx",
          version: "yolox-s-quad-v3",
          weights: "int8w",
          sha256: sha256(detSBytes),
          bytes: detSBytes.byteLength,
          inputWidth: 960,
          inputHeight: 544,
          inputName: "images",
          outputName: "output",
          classes: ["face", "back", "hand"],
          quadOutput: true,
        },
        wasm: {
          tier: "quad-nano",
          path: "weights/nano.onnx",
          version: "yolox-nano-quad-v3",
          weights: "fp16w",
          sha256: sha256(detNBytes),
          bytes: detNBytes.byteLength,
          inputWidth: 640,
          inputHeight: 384,
          inputName: "images",
          outputName: "output",
          classes: ["face", "back", "hand"],
          quadOutput: true,
        },
      },
    };

    for (const useWebGpu of [true, false]) {
      const synth = await synthesizePackRelease({
        manifest,
        bank: bankEntry,
        catalogBlob: new Blob([catalogBytes.slice().buffer]),
        bankBlob: new Blob([bankBytes.slice().buffer]),
        spatialBlob: null,
        models,
        detectorBlob: new Blob([(useWebGpu ? detSBytes : detNBytes).slice().buffer]),
        recognizerBlob: new Blob([recBytes.slice().buffer]),
        useWebGpu,
      });

      expect(synth.detectorTier).toBe(useWebGpu ? "quad-s" : "quad-nano");
      expect(synth.providers).toEqual(useWebGpu ? ["webgpu", "wasm"] : ["wasm"]);

      const releaseJson = JSON.parse(await synth.files["release.json"]!.text()) as unknown;
      const parsed = parseRelease(releaseJson);
      expect("release" in parsed, JSON.stringify(parsed)).toBe(true);

      // Verify full loadReleaseData (canonical id + all file hashes + identity-groups + bank cross-check).
      const loaded = await loadReleaseData(
        "file:///release.json",
        {
          fetchFn: async (u) => {
            const name = u.replace("file:///", "");
            const blob = synth.files[name];
            if (!blob) return { ok: false, status: 404, arrayBuffer: async () => new ArrayBuffer(0) };
            return { ok: true, status: 200, arrayBuffer: () => blob.arrayBuffer() };
          },
          digestSha256Hex: async (buf: ArrayBuffer) => sha256(new Uint8Array(buf)),
        },
        { ortWeb: "1.29.0" },
      );
      expect(loaded.ok, JSON.stringify(loaded)).toBe(true);
    }
  });
});

describe("recovery: WebGPU loss fallback to WASM Nano", () => {
  it("excludes webgpu on first recovery and gives up if wasm also fails", () => {
    expect(parseExcludedProviders("?packKey=foo&exclude=webgpu")).toEqual(["webgpu"]);
    expect(excludeQuery(["webgpu"])).toBe("exclude=webgpu");

    const r1 = planRecovery({ executionProviders: ["webgpu", "wasm"], inUse: ["webgpu"], hasFallbackTier: true }, []);
    expect(r1).toEqual({ kind: "recreate", exclude: ["webgpu"], from: ["webgpu"], to: ["wasm"] });

    const r2 = planRecovery({ executionProviders: ["webgpu", "wasm"], inUse: ["wasm"], hasFallbackTier: true }, ["webgpu"]);
    expect(r2.kind).toBe("give-up");

    expect(decideRuntimeRecovery("webgpu", "request timed out", [])).toEqual({
      kind: "recreate",
      exclude: ["webgpu"],
      from: ["webgpu"],
      to: ["wasm"],
    });
    expect(decideRuntimeRecovery("wasm", "worker error", [])).toEqual({ kind: "ignore" });
    expect(decideRuntimeRecovery(null, "WebGPU device lost", [])).toEqual({
      kind: "recreate",
      exclude: ["webgpu"],
      from: ["webgpu"],
      to: ["wasm"],
    });
    expect(decideRuntimeRecovery(null, "no available backend found", [])).toEqual({
      kind: "recreate",
      exclude: ["webgpu"],
      from: ["webgpu"],
      to: ["wasm"],
    });
    expect(decideRuntimeRecovery(null, "InferenceSession createSession failed", [])).toEqual({
      kind: "recreate",
      exclude: ["webgpu"],
      from: ["webgpu"],
      to: ["wasm"],
    });
    expect(decideRuntimeRecovery(null, "Failed to request WebGPU adapter", [])).toEqual({
      kind: "recreate",
      exclude: ["webgpu"],
      from: ["webgpu"],
      to: ["wasm"],
    });
    expect(decideRuntimeRecovery("wasm", "worker error", ["webgpu"]).kind).toBe("give-up");
  });

  it("stops remounting a pack after terminal give-up until pack changes or resets", () => {
    const tracker = createPackRecoveryTracker();

    expect(tracker.shouldMount("url:a")).toBe(true);
    // 1. WebGPU failure switches to ?exclude=webgpu and stays mountable.
    expect(tracker.onFailure("url:a", "webgpu", "WebGPU device lost").kind).toBe("recreate");
    expect(tracker.excluded()).toEqual(["webgpu"]);
    expect(tracker.shouldMount("url:a")).toBe(true);
    // 2. Subsequent WASM failure hits give-up and suppresses remounting url:a.
    expect(tracker.onFailure("url:a", "wasm", "worker error").kind).toBe("give-up");
    expect(tracker.shouldMount("url:a")).toBe(false);
    // 3. Switching to another pack allows mounting again and clears failed state.
    expect(tracker.shouldMount("url:b")).toBe(true);
    expect(tracker.shouldMount("url:a")).toBe(true);
    // 4. Explicit reset (pause/resume or pack update) also clears give-up suppression.
    expect(tracker.onFailure("url:a", "wasm", "worker error").kind).toBe("give-up");
    expect(tracker.shouldMount("url:a")).toBe(false);
    tracker.resetFailed();
    expect(tracker.shouldMount("url:a")).toBe(true);
  });
});

describe("background: focusOrOpenExtensionPage preserves active manager downloads", () => {
  it("delivers install URLs via in-page message instead of force-reloading an open manager tab", async () => {
    const updated: Array<{ tabId: number; props: { url?: string; active?: boolean } }> = [];
    const sent: Array<{ tabId: number; msg: Record<string, unknown> }> = [];
    await focusOrOpenExtensionPage("manager.html", "install=https%3A%2F%2Fcdn.example.com%2Fp.json", {
      getUrl: (p) => `chrome-extension://abc/${p}`,
      queryTabs: async () => [{ id: 7, windowId: 2 }],
      updateTab: async (tabId, props) => {
        updated.push({ tabId, props });
      },
      createTab: async () => ({ windowId: 2 }),
      sendTabMessage: async (tabId, msg) => {
        sent.push({ tabId, msg });
        return { ok: true };
      },
    });
    expect(sent).toEqual([{ tabId: 7, msg: { type: "open-install-url", url: "https://cdn.example.com/p.json" } }]);
    expect(updated).toEqual([{ tabId: 7, props: { active: true } }]);

    // Falls back to URL reload only if the existing tab cannot receive the message.
    const fallbackUpdated: Array<{ tabId: number; props: { url?: string; active?: boolean } }> = [];
    await focusOrOpenExtensionPage("manager.html", "install=https%3A%2F%2Fcdn.example.com%2Fp.json", {
      getUrl: (p) => `chrome-extension://abc/${p}`,
      queryTabs: async () => [{ id: 7, windowId: 2 }],
      updateTab: async (tabId, props) => {
        fallbackUpdated.push({ tabId, props });
      },
      createTab: async () => ({ windowId: 2 }),
      sendTabMessage: async () => {
        throw new Error("no receiver");
      },
    });
    expect(fallbackUpdated.at(-1)?.props.url).toBe("chrome-extension://abc/manager.html?install=https%3A%2F%2Fcdn.example.com%2Fp.json");
  });

  it("serializes concurrent calls so rapid install-pack IPC never opens duplicate manager tabs", async () => {
    const tabs: Array<{ id: number; windowId: number; url: string; active: boolean }> = [];
    const events: string[] = [];
    const sent: Array<{ tabId: number; msg: Record<string, unknown> }> = [];
    let nextTabId = 40;
    let createCalls = 0;

    const deps = {
      getUrl: (p: string) => `chrome-extension://abc/${p}`,
      queryTabs: async () => {
        events.push(`query:${tabs.length}`);
        await new Promise((r) => setTimeout(r, 5));
        return tabs.map((t) => ({ id: t.id, windowId: t.windowId }));
      },
      updateTab: async (tabId: number, props: { url?: string; active?: boolean }) => {
        events.push(`update:${tabId}`);
        const found = tabs.find((t) => t.id === tabId);
        if (found) {
          if (props.url !== undefined) found.url = props.url;
          if (props.active !== undefined) found.active = props.active;
        }
      },
      createTab: async (props: { url: string; active: boolean }) => {
        createCalls += 1;
        events.push(`create:start:${createCalls}`);
        await new Promise((r) => setTimeout(r, 15));
        const tab = { id: ++nextTabId, windowId: 3, url: props.url, active: props.active };
        tabs.push(tab);
        events.push(`create:end:${tab.id}`);
        return { windowId: tab.windowId };
      },
      sendTabMessage: async (tabId: number, msg: Record<string, unknown>) => {
        events.push(`msg:${tabId}:${String(msg.url ?? "")}`);
        sent.push({ tabId, msg });
        return { ok: true };
      },
      focusWindow: async (windowId: number) => {
        events.push(`focus:${windowId}`);
      },
    };

    await Promise.all([
      focusOrOpenExtensionPage("manager.html", "install=https%3A%2F%2Fcdn.example.com%2Fa.json", deps),
      focusOrOpenExtensionPage("manager.html", "install=https%3A%2F%2Fcdn.example.com%2Fb.json", deps),
      focusOrOpenExtensionPage("manager.html", "", deps),
    ]);

    expect(createCalls).toBe(1);
    expect(tabs).toHaveLength(1);
    expect(tabs[0]?.url).toBe("chrome-extension://abc/manager.html?install=https%3A%2F%2Fcdn.example.com%2Fa.json");
    expect(sent).toEqual([
      { tabId: 41, msg: { type: "open-install-url", url: "https://cdn.example.com/b.json" } },
    ]);
    // Verify call 2 queried only after call 1 finished creating the tab.
    expect(events.indexOf("create:end:41")).toBeLessThan(events.indexOf("query:1"));
  });

  it("keeps the page-open queue healthy when an earlier call rejects", async () => {
    let createdCount = 0;
    const failingCall = focusOrOpenExtensionPage("manager.html", "install=https%3A%2F%2Fcdn.example.com%2Ffail.json", {
      getUrl: (p) => `chrome-extension://abc/${p}`,
      queryTabs: async () => [],
      updateTab: async () => undefined,
      createTab: async () => {
        await new Promise((r) => setTimeout(r, 5));
        throw new Error("tab creation failed");
      },
      sendTabMessage: async () => ({ ok: true }),
    });
    const succeedingCall = focusOrOpenExtensionPage("manager.html", "install=https%3A%2F%2Fcdn.example.com%2Fok.json", {
      getUrl: (p) => `chrome-extension://abc/${p}`,
      queryTabs: async () => [],
      updateTab: async () => undefined,
      createTab: async () => {
        createdCount += 1;
        return { windowId: 1 };
      },
      sendTabMessage: async () => ({ ok: true }),
    });

    await expect(failingCall).rejects.toThrow("tab creation failed");
    await expect(succeedingCall).resolves.toBeUndefined();
    expect(createdCount).toBe(1);
  });

  it("serializes per basePath so an in-flight manager open does not stall toy-table opens", async () => {
    let releaseManagerCreate!: () => void;
    const managerGate = new Promise<void>((res) => {
      releaseManagerCreate = res;
    });
    const order: string[] = [];

    const managerCall = focusOrOpenExtensionPage("manager.html", "", {
      getUrl: (p) => `chrome-extension://abc/${p}`,
      queryTabs: async () => [],
      updateTab: async () => undefined,
      createTab: async () => {
        order.push("manager:start");
        await managerGate;
        order.push("manager:end");
        return { windowId: 1 };
      },
      sendTabMessage: async () => ({ ok: true }),
    });

    const toyCall = focusOrOpenExtensionPage("toy-table.html", "", {
      getUrl: (p) => `chrome-extension://abc/${p}`,
      queryTabs: async () => [],
      updateTab: async () => undefined,
      createTab: async () => {
        order.push("toy:done");
        return { windowId: 1 };
      },
      sendTabMessage: async () => ({ ok: true }),
    });

    await toyCall;
    expect(order).toEqual(["manager:start", "toy:done"]);
    releaseManagerCreate();
    await managerCall;
    expect(order).toEqual(["manager:start", "toy:done", "manager:end"]);
  });

  it("discovers existing extension tabs via runtime.getContexts without tabs permission and deduplicates loading-tab bursts", async () => {
    // 1. Existing manager tab discovered via getContexts even when tabs.query({ url }) returns [].
    const focusedViaCtx: Array<{ tabId: number; props: { url?: string; active?: boolean } }> = [];
    const sentViaCtx: Array<{ tabId: number; msg: Record<string, unknown> }> = [];
    let createdViaCtx = 0;
    await focusOrOpenExtensionPage("manager.html", "install=https%3A%2F%2Fcdn.example.com%2Fp.json", {
      getUrl: (p) => `chrome-extension://ctx-ext/${p}`,
      queryTabs: async () => [],
      getContexts: async () => [
        { tabId: 88, windowId: 5, documentUrl: "chrome-extension://ctx-ext/manager.html2" },
        { tabId: 89, windowId: 5, documentUrl: "about:blank" },
        { tabId: 90, windowId: 5, documentUrl: "chrome-extension://ctx-ext/manager.html?install=old" },
      ],
      updateTab: async (tabId, props) => {
        focusedViaCtx.push({ tabId, props });
      },
      createTab: async () => {
        createdViaCtx += 1;
        return { id: 99, windowId: 5 };
      },
      sendTabMessage: async (tabId, msg) => {
        sentViaCtx.push({ tabId, msg });
        return { ok: true };
      },
    });
    expect(createdViaCtx).toBe(0);
    expect(focusedViaCtx).toEqual([{ tabId: 90, props: { active: true } }]);
    expect(sentViaCtx).toEqual([
      { tabId: 90, msg: { type: "open-install-url", url: "https://cdn.example.com/p.json" } },
    ]);

    // 2. Rapid burst while newly created tab is still "loading" (not yet in getContexts) reuses the
    //    single tab, skips redundant reload for identical install URL, updates for different install URL,
    //    and never hijacks a tab once it finishes navigating away.
    const liveTabs = new Map<number, { id: number; windowId: number; url: string; status: string }>();
    const urlUpdates: Array<{ tabId: number; url?: string }> = [];
    let nextId = 200;
    let nowMs = 10_000;
    let contexts: Array<{ tabId: number; windowId: number; documentUrl: string }> = [];

    const deps = {
      getUrl: (p: string) => `chrome-extension://burst-ext/${p}`,
      queryTabs: async () => [],
      getContexts: async () => contexts,
      getTab: async (tabId: number) => liveTabs.get(tabId),
      updateTab: async (tabId: number, props: { url?: string; active?: boolean }) => {
        urlUpdates.push({ tabId, url: props.url });
        const t = liveTabs.get(tabId);
        if (t && props.url !== undefined) t.url = props.url;
      },
      createTab: async (props: { url: string; active: boolean }) => {
        const id = ++nextId;
        liveTabs.set(id, { id, windowId: 4, url: props.url, status: "loading" });
        return { id, windowId: 4 };
      },
      sendTabMessage: async () => {
        throw new Error("Receiving end does not exist");
      },
      now: () => nowMs,
    };

    // Three concurrent calls: identical URL, different URL, and bare open.
    await Promise.all([
      focusOrOpenExtensionPage("manager.html", "install=https%3A%2F%2Fcdn.example.com%2Fa.json", deps),
      focusOrOpenExtensionPage("manager.html", "install=https%3A%2F%2Fcdn.example.com%2Fa.json", deps),
      focusOrOpenExtensionPage("manager.html", "install=https%3A%2F%2Fcdn.example.com%2Fb.json", deps),
      focusOrOpenExtensionPage("manager.html", "", deps),
    ]);
    expect(liveTabs.size).toBe(1);
    expect(liveTabs.get(201)?.url).toBe("chrome-extension://burst-ext/manager.html?install=https%3A%2F%2Fcdn.example.com%2Fb.json");
    // Identical URL call activated tab 201 without forcing a redundant navigation; only b.json navigated.
    expect(urlUpdates.filter((u) => u.url !== undefined)).toEqual([
      { tabId: 201, url: "chrome-extension://burst-ext/manager.html?install=https%3A%2F%2Fcdn.example.com%2Fb.json" },
    ]);

    // Simulate user navigating tab 201 away to another page (status complete, absent from getContexts).
    liveTabs.get(201)!.status = "complete";
    contexts = [];
    nowMs += 500;
    await focusOrOpenExtensionPage("manager.html", "", deps);
    // Must open a fresh tab (202) instead of hijacking tab 201.
    expect(liveTabs.size).toBe(2);
    expect(liveTabs.get(202)?.url).toBe("chrome-extension://burst-ext/manager.html");

    // Simulate tab 202 finishing load right between initial getContexts() and getTab() -> re-check reuses tab 202.
    liveTabs.get(202)!.status = "complete";
    let getContextsCall = 0;
    await focusOrOpenExtensionPage("manager.html", "", {
      ...deps,
      getContexts: async () => {
        getContextsCall += 1;
        return getContextsCall === 1
          ? []
          : [{ tabId: 202, windowId: 4, documentUrl: "chrome-extension://burst-ext/manager.html" }];
      },
    });
    expect(liveTabs.size).toBe(2);

    // Simulate a stuck loading tab past PENDING_TAB_WINDOW_MS (6s later) -> pending entry expires and opens fresh tab.
    const expiryTabs = new Map<number, { id: number; windowId: number; url: string; status: string }>();
    let expId = 300;
    let expNow = 20_000;
    const expDeps = {
      getUrl: (p: string) => `chrome-extension://expiry-ext/${p}`,
      queryTabs: async () => [],
      getContexts: async () => [],
      getTab: async (tabId: number) => expiryTabs.get(tabId),
      updateTab: async () => undefined,
      createTab: async (props: { url: string; active: boolean }) => {
        const id = ++expId;
        expiryTabs.set(id, { id, windowId: 1, url: props.url, status: "loading" });
        return { id, windowId: 1 };
      },
      sendTabMessage: async () => {
        throw new Error("no receiver");
      },
      now: () => expNow,
    };
    await focusOrOpenExtensionPage("manager.html", "", expDeps);
    expect(expiryTabs.size).toBe(1);
    expNow += 6_000;
    await focusOrOpenExtensionPage("manager.html", "", expDeps);
    expect(expiryTabs.size).toBe(2);
  });
});

describe("background: H10 externally_connectable origin enforcement", () => {
  it("allows strictly https://tabletop.cv and opens manager.html (never silent install)", async () => {
    const opened: string[] = [];
    const deps = {
      version: "0.1.0",
      openManager: async (url: string) => {
        opened.push(url);
      },
    };

    // Reject spoofed/non-tabletop.cv origins.
    for (const badOrigin of [
      undefined,
      "http://tabletop.cv",
      "https://tabletop.cv.evil.com",
      "https://sub.tabletop.cv",
      "https://evil.example.com",
    ]) {
      const res = await handleExternalSiteMessage(
        { type: "install-pack", url: "https://cdn.example.com/tabletopcv-pack.json" },
        badOrigin,
        deps,
      );
      expect(res.ok, String(badOrigin)).toBe(false);
    }
    expect(opened).toHaveLength(0);

    // Ping succeeds from https://tabletop.cv.
    const ping = await handleExternalSiteMessage({ type: "ping" }, "https://tabletop.cv", deps);
    expect(ping).toEqual({ ok: true, version: "0.1.0", mode: "mode-a" });

    // Reject unsafe URL even from https://tabletop.cv.
    const badUrl = await handleExternalSiteMessage(
      { type: "install-pack", url: "http://127.0.0.1/tabletopcv-pack.json" },
      "https://tabletop.cv",
      deps,
    );
    expect(badUrl.ok).toBe(false);

    // Valid HTTPS pack URL opens manager.html for explicit Consent Card approval.
    const ok = await handleExternalSiteMessage(
      { type: "install-pack", url: "https://cdn.example.com/packs/demo/tabletopcv-pack.json#top" },
      "https://tabletop.cv",
      deps,
    );
    expect(ok).toEqual({ ok: true, openedManager: true });
    expect(opened).toEqual(["https://cdn.example.com/packs/demo/tabletopcv-pack.json"]);
  });
});

describe("parse-client: cleans up worker on synchronous postMessage throw", () => {
  it("terminates worker and resolves cleanly with error when postMessage throws synchronously", async () => {
    const { parsePackInIsolatedWorker } = await import("../src/parse-client.js");
    let terminated = false;
    const res = await parsePackInIsolatedWorker(
      {
        expectedMode: "local",
        manifestBytes: new Uint8Array([123, 125]),
        catalogBytes: new Uint8Array([123, 125]),
        bankBytes: new Uint8Array([1, 2, 3]),
        spatialBytes: null,
      },
      {
        timeoutMs: 5_000,
        workerFactory: {
          create: () => ({
            onmessage: null,
            onerror: null,
            postMessage() {
              throw new Error("DataCloneError: allocation failed");
            },
            terminate() {
              terminated = true;
            },
          }),
        },
      },
    );
    expect(terminated).toBe(true);
    expect(res.ok).toBe(false);
    if (!res.ok) {
      expect(res.issues[0]?.message).toContain("allocation failed");
    }
  });
});
