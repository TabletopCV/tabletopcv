<!-- SPDX-License-Identifier: Apache-2.0 -->

# TabletopCV Chrome Extension (Mode A `v0.1`)

Official bring-your-own-pack Chrome MV3 extension for [TabletopCV](https://tabletop.cv). Ships zero
publisher card data or card images: it bundles only TabletopCV's pinned universal `v0.24.0` ONNX
weights (`universal_dinov2_s_spatial.onnx`, `yolox_s_quad_v3_960x544-int8w.onnx`,
`yolox_nano_quad_v3_640x384-fp16w.onnx`) and an Apache-2.0 synthetic **Toy Game** with an offline
**"Test on Toy Table"** page.

## Architecture highlights

- **Chrome MV3 only (`v0.1`):** `permissions: ["storage"]` (no `unlimitedStorage`, no `offscreen`,
  no `optional_host_permissions`), `host_permissions: ["https://www.youtube.com/*", "https://www.twitch.tv/*"]`,
  and `externally_connectable` pinned strictly to `https://tabletop.cv/*`.
- **Hidden extension-origin compute iframe (`compute.html` + `worker.js`):** Reuses
  `browser/src/host/push-compute.ts` and `push-port.ts` for zero-copy `ImageBitmap` transfer over a
  128-bit nonce-bound private `MessagePort`, real WebGPU (`yolox_s`), and automatic CPU-WASM Nano
  fallback (including `?exclude=webgpu` recovery after GPU loss).
- **Isolated pack validation (`parse-worker.js`):** Untrusted Game Pack v1 files are validated
  against `@tabletopcv/core`'s Pack v1 schema and pre-allocation ceilings inside an ephemeral
  zero-API Web Worker with a 15-second watchdog before touching IndexedDB.
- **Full-tab Pack Manager (`manager.html`):** Hosts `"Load local folder"` (`<input webkitdirectory>`),
  `"Add pack by HTTPS URL"` (CORS `*`, HTTPS-only redirects, decoded byte caps, SHA-256 check),
  Consent Card showing every resolved origin and re-prompting on origin/matcher changes, storage
  usage, and Remove.
- **Atomic IndexedDB storage (`tabletopcv-packs-v1`):** Packs are keyed by
  `url:<sha256(canonicalPackUrl)>` or `local:<uuid>` (never raw `packId`). Updates stage under
  `activeGen + 1` and swap atomically in one transaction so failed updates keep the prior pack intact.
- **Consent-gated card art with strict origin lock & `textContent`-only rendering:** Zero
  `innerHTML` and zero bundled card artwork. Packs declaring `art.mode: "template"` surface their
  exact HTTPS art host on the Consent Card (enabled on fresh install unless unchecked, defaulted
  off whenever an update introduces or changes the art host) with a per-pack **Show/Hide Card
  Art** toggle; approved card images load strictly inside the isolated `view.html` iframe with
  `referrerpolicy="no-referrer"`, falling back cleanly to names only when disabled, absent, or
  offline.
- **Stream activation:** Exact Twitch category match (ties of 2+ packs stay idle with a picker) and
  manual per-tab / remembered per-channel YouTube selection (never auto-activates from titles in `v0.1`).

## Commands

Build `browser/` first (from the repository root):

```bash
(cd browser && npm ci && npm run build)
(cd extension && npm ci)
```

### Fast offline dev/CI build (stand-in assets, no 33 MB weight download)

```bash
cd extension
npm run build:standin
npm test
npm run lint
```

### Full build with pinned universal `v0.24.0` weights

1. Download & SHA-256-verify the pinned weights from GitHub Releases into gitignored
   `extension/dist-cache/weights/`:

```bash
cd extension
npm run fetch-weights
```

2. Build the unpacked Chrome extension (`extension/dist/`) and optional Chrome Web Store ZIP
   (`extension/dist-cache/tabletopcv-mode-a-0.1.0-store.zip`):

```bash
cd extension
npm run build:store
npm run package
```

3. Load `extension/dist/` via `chrome://extensions` → **Developer mode** → **Load unpacked**.

See [docs/cws-reviewer-notes.md](../docs/cws-reviewer-notes.md) for the Chrome Web Store reviewer
walkthrough and pre-submission checklist.
