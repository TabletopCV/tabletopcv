<!-- SPDX-License-Identifier: Apache-2.0 -->

# Extension: browser extensions for your game

When `tabletopcv try` and the demo page name your cards on your video
([Your game](your-game.md), or [Train](train.md), step 8), you have two paths to bring live
card hovers to YouTube and Twitch. **Each viewer installs an extension from a browser's store;
it is not a stream-side overlay.**

## Option 1: Built-in TabletopCV Chrome Extension (`extension/`, Mode A BYO-Pack)

Starting in `v0.22.0`, this repository includes a zero-bundled-publisher-IP Manifest V3 Chrome
extension under [`extension/`](../extension/README.md). Instead of shipping a separate
extension per TCG, the extension bundles only the shared Apache-2.0 universal `v0.25.0` models
(capability-routed to `yolox_s` on WebGPU and `yolox_nano` on CPU WebAssembly) plus a synthetic
20-card Toy Game starter pack.

Viewers load any community or local game via a portable **`tabletopcv-pack.json` v1** manifest
([pack-spec.md](pack-spec.md), <https://tabletop.cv/packs/>):

1. Build a pack either in the browser with no CLI at
   <https://tabletop.cv/studio/#build> (drop your card images, download a Hosted Pack `.zip` to
   load directly into the extension or publish on free CORS-enabled HTTPS hosting such as GitHub
   Pages or Hugging Face), or from your `tabletopcv try` output with the CLI:
   ```bash
   tabletopcv pack build --release "$GAME/cardvision-try" --out "$GAME/my-game-pack"
   tabletopcv pack verify "$GAME/my-game-pack"
   ```
2. Open the extension's full-tab **Pack Manager**, choose **Load Local Pack (.zip or Folder)**
   (or drag and drop a `.zip` archive) or **Add pack
   by HTTPS URL** (verified against SHA-256 hashes, byte caps, CORS `*`, and an origin consent
   card before saving to IndexedDB), and enable your game.
3. Hover cards on YouTube or Twitch. The extension bundles zero publisher artwork and requests
   minimal permissions (`storage` only, scoped strictly to YouTube and Twitch). When a pack
   declares an attributed HTTPS art host (`art.mode: "template"`), the Consent Card discloses
   that exact host (enabled on fresh install unless unchecked; defaulted off whenever an update
   introduces or changes the art host) so viewers see full card art on hover (fetched directly
   by the browser with `referrerpolicy="no-referrer"` inside the isolated `view.html` iframe),
   or switch any pack to names-only at any time via **Show/Hide Card Art**. Packs with
   `art.mode: "namesOnly"` render card names and IDs with zero remote image requests.

See [extension/README.md](../extension/README.md) to build and load the extension locally.

## Option 2: Build a dedicated standalone extension

If you want a standalone single-game extension with custom branding, custom model weights, or
optional card artwork hosted on your own CDN, build on TabletopCV's shared extension session
kit below.

**Video:** [Make it yours: your own browser extension](https://www.youtube.com/watch?v=tRTTq4P3sRU).

The browser runtime answers one question: with the pointer here, over this picture, which
card would be shown? It loads your release, analyzes frames and applies the accept and hover
rules. A standalone extension adds everything around that: finding the video on a website and
the pointer over it, capturing the frame under the pointer, a tooltip beside the card, a
settings file and its on/off switch, the permissions for the sites it runs on, and a package
for a browser's store. This repository provides both the built-in BYO-Pack extension
(`extension/`) and the reusable two-halves session kit ([below](#the-sessions-two-halves)) for
custom extensions.

A working example does: the One Piece example extension, Kenbunshoku
(<https://github.com/ryangswe/kenbunshoku>), an Apache-2.0 Chrome extension built on this
runtime for YouTube and Twitch. Its models, bank and card list all come from the release
folder it is built with. What makes it Kenbunshoku (its names, icons, sites, hosts, settings
address and the rule for printed numbers) is one file, `kenbunshoku.config.json`, and the build
refuses a file with a problem, saying which. So you copy the repository, edit that file, add
your release and its legal files, and build. Kenbunshoku's README says it is looking for a
maintainer: a copy is yours to maintain, so plan for that.

Its guide, [Make it yours: an extension for another card game](https://github.com/ryangswe/kenbunshoku/blob/main/docs/make-it-yours.md),
has the detail and the exact files. Its steps are:

1. **Copy the repository, then `npm ci` and `npm test`.**
2. **Edit `kenbunshoku.config.json`:** name, icons, video sites, image hosts, settings
   address, printed-number rule, geometric stage on or off, and links.
3. **Your models:** pass your release folder with `--release` and rewrite `release-legal/`
   (license, notice and provenance of your models). The build refuses a release whose id the
   notice does not name.
4. **Card pictures: choose one.** Names only, or your own image host. Host only pictures you
   have the right to serve; if you do not have that right, use names only.
5. **Extra accuracy (the geometric stage), on or off** ([Measure](measure.md), step 7).
6. **Your own extension ID:** make your own key pair. Do not reuse the example's key.
7. **Delete the One Piece text** that no longer applies.
8. **Build, load and check on a local video** before you try a website.
9. **Before a store listing:** explain every permission and every host the extension
   requests, and say plainly that it is unofficial and not affiliated with your game's
   publisher.

Its guide says its steps were checked on this repository's toy release: with names only, the
extra-accuracy stage off, no host at all and Twitch only, the copy's tests passed, it built,
and in Chrome for Testing on the local test page it named the cards under the pointer.

That check used the demo's toy release, `$WORK/demo/release`, which
`python tests/test_browser_fixtures.py --demo "$WORK/demo"` writes ([browser/README.md](../browser/README.md),
"The demo page", step 1), not the release of Train, step 6. To repeat it, build with
`--release "$WORK/demo/release"`. The release of Train, step 6, `$WORK/release`, builds too,
but its ten-step detector finds nothing (Train, step 7), so an extension built with it names no
card. With the released models and your own bank, use the release folder of
[Your game](your-game.md): `$GAME/cardvision-try/release` from `cardvision try`, or
`$GAME/release` from its step 6; with your own trained models, your own release folder.

## The session's two halves

An extension often cannot run a session in the video page itself, so it splits it in two: a
content script in the video page watches the video and the pointer and takes a picture when
asked, and a compute frame, a hidden page of the extension inside the video page, runs the
session and the worker. The toolkit builds both halves, `dist/page-capture.js` and
`dist/compute-session.js`, and in the content script's half a controller,
`createCaptureControl`, that gives the compute frame pictures only on the authority of the
viewer's own pointer events. [extension-session.md](extension-session.md) describes the messages
between them, the controller's rule, and what stays the extension's: the tooltip, the site's
rules, card details and the store's wording. [hover-spec.md](hover-spec.md) states how hovers
behave, clause by clause, each with the test that checks it, and [hover-map.md](hover-map.md)
maps the code that carries them out. Both entries are
[experimental](stability.md#experimental).

## Card pictures

**Names only is the default, and the safe choice.** The tooltip then shows each card's name,
from your release's catalog, and the extension requests no picture from anywhere. Showing card
pictures means serving them from a host of your own (step 4 above) or, with changes of your
own to the copy, bundling them in the extension. Either is your choice and your responsibility under the rules of your game's
publisher: serve or bundle only pictures you have the right to distribute. **Never put another
publisher's card art in a public repository**, your copy of the extension included. This
repository contains no card art for any game.

## The maintenance kit

An extension does not import the runtime from a package registry: it vendors a copy, built
from one tagged commit of this repository, into a folder of its own such as
`vendor/cardvision-browser/`. `npm ci && npm run build` in `browser/` writes `browser/dist/`:
`cardvision.js` and `worker.js` (the runtime), `compute-session.js` and `page-capture.js`
(the [two halves of a session](#the-sessions-two-halves)), `remote-release.js` (the
[remote releases](remote-releases.md) the settings file can point to), ONNX Runtime's
WebAssembly files (`ort-wasm-*`), OpenCV.js for the geometric stage (`opencv.mjs`,
`opencv_js.wasm`, when `scripts/build-opencv.mjs` has built it), `node/verify-release.mjs`,
`node/package-zip.mjs`, `node/store-upload.mjs` and `node/release-decide.mjs` (the Node tools its
release, package, [store upload](store-uploads.md) and release-on-merge workflows call),
`node/realm-check.mjs` (experimental: `node realm-check.mjs FILE_OR_DIR...` fails with exit 1,
naming the file and the mark, when a built file holds a runtime module's code twice; 2 for bad
arguments, an unreadable path or no script to check), the license
notices (`*.LEGAL.txt`, `THIRD-PARTY-NOTICES.txt`), and the demo page (`demo/`), which an
extension does not need. The build
writes no TypeScript declarations. The product's own vendoring script copies the files it uses
and adds a `VENDOR.json` beside `cardvision.js` recording what it vendored: its
`onnxruntimeWeb` key is the ONNX Runtime version, which `verify-release.mjs` checks a release
against. When `VENDOR.json` is there without that key, the script exits 2 unless `--ort-web
VERSION` is given; without `VENDOR.json` it takes `--ort-web`, else the `onnxruntime-web`
package Node finds. Other keys, such as the commit, are the product's own. On the publishing side it uses
[`cardvision cdn`](cdn.md) and, for each card update, [`cardvision refresh`](refresh-rule-template.md)
([playbooks/refresh-set.md](../playbooks/refresh-set.md)). To update, vendor a newer tagged
commit, run the extension's tests and ship it as a store release: code never arrives through
the settings file. The session halves, the remote-release module, the Node tools and both
commands are
[experimental](stability.md#experimental). To show cards in the viewer's language, see
[languages.md](languages.md).

## With a coding agent

[playbooks/make-extension.md](../playbooks/make-extension.md) has the same steps as numbered commands
for a coding agent, each with what to expect, and the rules it follows about pictures.
