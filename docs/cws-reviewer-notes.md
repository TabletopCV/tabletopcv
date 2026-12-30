<!-- SPDX-License-Identifier: Apache-2.0 -->

# Chrome Web Store Reviewer Notes: TabletopCV `v0.1.0` (Mode A)

> Copy-pasteable reviewer walkthrough and pre-submission checklist for the **Unlisted** Mode A
> `v0.1.0` Chrome Web Store submission.

## 1. Reviewer Walkthrough (Works 100% Offline & Without GPU)

TabletopCV is a local card hover overlay for trading card game streams and videos on YouTube
and Twitch. All neural network inference runs locally inside the user's browser: **no video frames,
URLs, browsing history, or analytics are ever transmitted to any server.**

### Step A: Offline Toy Table Demo (No Network, No GPU Required)

1. Click the **TabletopCV** toolbar icon.
2. Below the primary **Browse Game Packs** button, click **Test on Toy Table** (also available in
   the top-right header of **Manage Packs**). This opens the extension's built-in offline
   `toy-table.html` page showing synthetic Apache-2.0 cards (`Amber Circle`, `Azure Square`,
   `Coral Triangle`, `Jade Diamond`, `Plum Stripes`, `Slate Ring`, etc.).
3. Wait a few seconds for the status bar to read `Ready (Toy Game · ... · 100% offline)`.
   - On machines without WebGPU (including virtualized review environments), the extension
     automatically routes to the bundled lightweight CPU WebAssembly detector (`quad-nano`).
   - Reviewers can also toggle **Force CPU WASM (Nano)** to test CPU-only mode directly.
4. Hover the mouse over any synthetic card on the table: an isolated tooltip appears with the
   recognized card name (**card names only**; no images are fetched from any network).

### Step B: Pack Manager (`manager.html`)

1. Click the **TabletopCV** toolbar icon, then click **Install Game Packs** (or **Manage / Add Packs**).
2. A persistent browser tab (`manager.html`) opens showing:
   - a top-right **Test on Toy Table** button for quick offline testing;
   - **Installed Packs** at the top: shows active game status, local IndexedDB storage usage, the
     built-in read-only **Toy Card Game (Built-in Demo)** pack, and **Set Active / Pause**,
     **Show Card Art / Hide Card Art** (for packs declaring an art host), **Disable/Enable**,
     **Check Update**, and **Remove** controls;
   - **Reference Packs**: 1-click install cards straight inside the extension plus links to
     **Browse Community Packs** (`https://tabletop.cv/packs/`) and **Build a Pack in Browser (No CLI)**
     (`https://tabletop.cv/studio/#build`). Every install opens a centered native `<dialog>`
     **Consent Card** listing every resolved download origin, an opt-in **Card Art Host** checkbox
     (for packs with `art.mode: "template"`, enabled on fresh install unless unchecked and defaulted
     off if an update introduces or changes the art host), and inline download/SHA-256 progress;
   - **Custom URL & Local Folder**:
     - **Add Pack by HTTPS URL** (fetches a user-supplied JSON manifest and binary embedding bank
       over HTTPS with CORS enforcement, streamed byte caps, SHA-256 verification, and the same
       centered Consent Card modal);
     - **Load Local Folder** (loads an offline Pack v1 folder built in the browser studio or with
       the open-source CLI `tabletopcv pack build`).

### Step C: YouTube Hover Test (Sticky Active Pack & In-Player Drawer)

1. Open the public 30-second Toy Game Table demo video on YouTube:
   `<INSERT PUBLIC YOUTUBE TOY GAME VIDEO URL BEFORE SUBMISSION>`
2. Click the **TabletopCV** toolbar icon (or click the collapsible right-edge handle on the video
   player / press `Alt+Shift+T`). Choose **Toy Card Game (Built-in Demo)** under **Active game
   pack** (TabletopCV never silently activates on YouTube videos from video titles; once selected,
   your active pack stays selected across video clicks until switched or paused).
3. Hover any synthetic card in the YouTube video player: its card name tooltip appears beside the
   card, scalable from `70%` to `140%` via the **Card hover size** slider.

## 2. Permission & Policy Justifications

| Manifest Field | Value | Justification |
|---|---|---|
| `permissions` | `["storage"]` | Stores the user's per-channel YouTube/Twitch pack preferences locally (no sync, no `unlimitedStorage`, no `offscreen`, no `tabs`). |
| `host_permissions` | `["https://www.youtube.com/*", "https://www.twitch.tv/*"]` | Allows the content script to read frames from the active `<video>` element locally and display the isolated hover card-name overlay on YouTube and Twitch watch pages. |
| `externally_connectable` | `["https://tabletop.cv/*"]` | Enables the 1-click **"Add to TabletopCV"** button on the official pack directory (`https://tabletop.cv/packs/`), which opens `manager.html` with the pack's Consent Card and never installs silently. |
| `content_security_policy` | `script-src 'self' 'wasm-unsafe-eval'; object-src 'self'` | Required solely to compile the bundled `onnxruntime-web` WebAssembly runtime (`ort-wasm-simd-threaded.jsep.wasm`). No `'unsafe-eval'`, no remote code. |

### Remotely Hosted Code Attestation

- Every JavaScript file, WebAssembly binary (`ort-wasm-simd-threaded.jsep.wasm`), and universal
  ONNX model weight file (`universal_dinov2_s_spatial.onnx`,
  `yolox_s_quad_v3_960x544-int8w.onnx`, `yolox_nano_quad_v3_640x384-fp16w.onnx`) is bundled inside
  the uploaded `.zip` package.
- User-added Game Packs contain **static data only** (a JSON card-name catalog and fp16 numerical
  embedding vectors). Packs cannot include JavaScript, WebAssembly, custom ONNX models, or HTML.
  If a user explicitly approves a pack's disclosed HTTPS `art.urlTemplate` host on the Consent
  Card, the isolated `view.html` iframe loads hovered card images directly via `<img referrerpolicy="no-referrer">`
  from that single approved HTTPS origin (with zero video URL or browsing context sent); unchecking
  art or using a `namesOnly` pack makes zero external image requests.

## 3. Pre-Submission Checklist (Maintainer Sign-Off Required)

- [ ] Build with pinned universal `v0.24.0` weights (`cd extension && npm run fetch-weights && npm run build:store && npm run verify:real && npm run package`).
- [ ] Run live unpacked Chrome QA on `extension/dist/` (Toy Table on WebGPU + Force CPU WASM, Manager Browse Community Packs / Browser Studio links + local folder + HTTPS Consent Card + Hugging Face redirect + Remove, YouTube manual picker, Twitch category match).
- [ ] Record & publish a 30-second public YouTube video of the synthetic Toy Game cards (zero third-party publisher IP) and paste its URL into Step C above.
- [ ] Capture 1-2 store listing screenshots (Toy Table hover + Pack Manager Consent Card).
- [ ] Confirm live `https://tabletop.cv/packs/`, `https://tabletop.cv/studio/#build`, and `https://tabletop.cv/privacy/` return HTTP 200 and match the local-only inference + opt-in pack art host disclosures.
- [ ] Submit to Chrome Web Store as **Unlisted** (maintainer action only).
