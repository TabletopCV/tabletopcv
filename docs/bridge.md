<!-- SPDX-License-Identifier: Apache-2.0 -->

# Live broadcast bridge (`tabletopcv bridge`)

`tabletopcv bridge` runs a local, zero-build OBS broadcast daemon and digital table view using
Python's standard-library HTTP server, `BoardGraph` temporal tracking, and Server-Sent Events
(`BridgeEventV1`).

It serves three surfaces from one process:

- **`/overlay`**: Transparent OBS Browser Source displaying the active spotlight card with violet
  lock-on corners and zero chrome when idle.
- **`/desk`**: Obsidian producer desk with a live 16:9 digital table view, live cards rail,
  decklist prior editor, exclusion-region masks, spotlight controls, and optional browser webcam
  push.
- **`/events`, `/v2/events`, `/v1/*`, and `/v2/state`**: Structured JSON and SSE APIs for custom
  overlays, Stream Deck buttons, or capture scripts.

## Quick start

```sh
tabletopcv bridge \
  --weights ./weights \
  --pack ./packs/my-game \
  --camera 0 \
  --fps 2.0
```

Load a release folder instead of a pack with `--release ./release`. Omit `--camera` and `--video`
to drive the bridge via `POST /v1/frame` or the **Start Browser Camera** button in `/desk`.

## Docker

The repository `Dockerfile` and `docker-compose.yml` support `tabletopcv bridge` with the same
image (no local Python setup required). Start the optional `bridge` profile with host port
`127.0.0.1:8788` (passes `--enforce-loopback-host` to keep the DNS rebinding guard active inside
the container):

```sh
TABLETOPCV_WEIGHTS=~/Downloads/tabletopcv-weights \
TABLETOPCV_PACK=~/Downloads/my-game-pack \
docker compose --profile bridge up --build bridge
```

Then open `http://127.0.0.1:8788/desk` and drive frames using **Start Browser Camera** or
`POST /v1/frame`, and add `http://127.0.0.1:8788/overlay` as an OBS Browser Source.

## CLI flags

| Flag | Default | Purpose |
| --- | --- | --- |
| `--weights DIR` | none | Folder containing universal detector and recognizer ONNX files (required with `--pack`). |
| `--pack [GAME=]PATH_OR_URL` | none | Local Game Pack v1 folder, `tabletopcv-pack.json`, or `https://.../tabletopcv-pack.json` URL (SHA-256 verified; remote URLs are cached locally). |
| `--pack-cache-dir DIR` | `$TABLETOPCV_PACK_CACHE_DIR`, `$XDG_CACHE_HOME/tabletopcv/packs`, or `~/.cache/tabletopcv/packs` | Cache directory for verified remote HTTPS `--pack` downloads. |
| `--refresh-packs` | off | Re-download and re-verify remote HTTPS `--pack` URLs even when already cached. |
| `--release [GAME=]PATH` | none | Local release folder or `release.json` (local paths only). |
| `--camera INDEX` | none | Optional OpenCV camera index (`>= 0`). |
| `--video FILE` | none | Optional video file playback source. |
| `--loop` | off | Loop `--video` playback continuously for OBS setup and testing. |
| `--fps HZ` | `2.0` | Analysis cadence in frames per second, clamped to `0.25..10.0`. |
| `--decklist FILE` | none | Initial soft decklist prior (one card ID or card name per line; `#` comments allowed). |
| `--allowlist-boost FLOAT` | `0.06` | Soft cosine boost applied to cards in the decklist prior (`0.0..0.5`). |
| `--layout LAYOUT` | `2p_tb` | Physical seat layout preset (`2p_lr`, `2p_lr_upright`, `2p_tb`, `solo`, or `unset`). |
| `--table-roi X,Y,W,H` | none | Optional normalized table ROI box in `0..1` `X,Y,W,H` coordinates (cards outside the ROI are excluded). |
| `--exclude-rect X,Y,W,H` | none | Repeatable normalized exclusion box in `0..1` `X,Y,W,H` coordinates (facecam or HUD overlay). |
| `--host HOST` | `127.0.0.1` | Bind address (`0.0.0.0` opt-in only on a trusted LAN). |
| `--port PORT` | `8788` | TCP listen port. |
| `--enforce-loopback-host` | off | Enforce the loopback `Host` allowlist even when bound to `0.0.0.0` (recommended inside Docker). |
| `--no-track-gate` | off | Disable track-gated CPU skipping and re-embed every face on every frame (all-4-look reference mode). |
| `--threads N` | `min(4, cpu)` | ONNX Runtime CPU intra-op thread count (`1..64`). |

OpenCV is optional when pushing frames over HTTP (`POST /v1/frame`) or using the browser webcam in
`/desk`.

## OBS Browser Source setup

1. In OBS, add a **Browser** source.
2. Set **URL** to `http://127.0.0.1:8788/overlay` (or copy it from `/desk`).
3. Set **Width** to `1920` and **Height** to `1080`.
4. Leave the background transparent (no chroma key needed).

Query parameters customize placement and scale:

- `corner=bl|br|tl|tr` (default `bl`)
- `scale=0.5..2.0` (default `1.0`)

Example: `http://127.0.0.1:8788/overlay?corner=br&scale=1.15`

## Producer Desk and Live Digital Table View (`/desk`)

- **Live Digital Table View**: Virtual 16:9 playmat showing each confirmed card at its normalized
  table coordinates and tilt angle. Cards are color-coded: violet (`#C4B5FD`) for locked or on-air,
  cyan (`#5CE1E6`) for tapped or rotated, and rose (`#FF6B9D`) for held, occluded, or suspect HUD
  overlays. Detected hand boxes appear in rose, configured `excludeRects` appear as dashed masks,
  and an active `tableRoi` dims outside-ROI margins with a dashed violet outline. Click any card on
  the table to spotlight it on `/overlay`.
- **Layout and Table ROI Setup**: Choose `2P Left / Right` (`2p_lr`), `2P L/R (Upright)`
  (`2p_lr_upright`, for left/right seats whose untapped cards stand vertically upright to the
  camera), `2P Top / Bottom` (`2p_tb`), `Solo` (`solo`), or `Unset` (`unset`) in two clicks; when
  layout is `unset` and a confident suggestion is available, click **Apply suggested layout**. Use
  **Draw Table ROI** to drag a single
  playmat rectangle on the 16:9 preview (or **Clear ROI** to remove it).
- **Live Cards Rail**: Lists confirmed cards with confidence score, angle, state badges (including
  a rose `SUSPECT HUD` pill when flagged), `externalIds`, **Spotlight**, card-wide **Suppress** /
  **Restore**, and per-instance **Hide instance** / **Show instance** controls (hiding one copy such
  as a HUD card without suppressing tabletop copies of the same card).
- **On-Air Control Bar**: Shows the active spotlight preview with TTL countdown, **Clear Air**,
  manual card-ID pin, **Auto-Spotlight** toggle (with TTL and cooldown), **Decklist Prior** editor,
  and **Exclude Regions** editor (including a top-right facecam preset `[0.78, 0.0, 0.22, 0.28]`).
- **Start Browser Camera**: Captures frames from `getUserMedia` and posts JPEG frames to
  `POST /v1/frame` at `0.5`, `1.0`, `1.5`, or `2.0` Hz with an in-flight guard.
- **Load Clip / Photo (Rehearsal)**: Click **Load Clip / Photo** beside **Start Browser Camera**
  or drag and drop a local video clip (`MP4`, `WebM`, `MOV`) or still photo (`PNG`, `JPEG`, `WebP`)
  onto the 16:9 table stage. Photos are downscaled to at most `1280px` wide and analyzed once via
  `POST /v1/frame` (JPEG `0.85`). Video clips are decoded first before replacing active media so
  unreadable files never interrupt live capture or wipe chapters; once decoded, loading a clip
  stops any active camera or prior clip, resets session chapters
  (`POST /v1/operator/chapters/reset`), exposes compact Play/Pause, Loop, and Stop Clip controls,
  and posts frames with `?tSec=<clipTime>` at the selected Hz while playing (and once on load or
  seek). Starting the browser camera stops any active clip; click **Reset Chapters** if switching
  from a stopped clip back to live camera or photos so the live elapsed clock starts fresh at
  `0:00`.
- **Session Chapters**: Live preview of recorded session cards and YouTube-ready chapter lines
  (`0:00 Match start` first, folding cards rounded to `0:00` onto the opening line, merging
  same-second cards with `, `, excluding card-wide suppressed cards). Provides **Refresh**,
  **Copy YouTube Chapters**, **Download JSON**, and **Reset Chapters**.

## Security and dual-PC LAN usage

- Default bind host is **`127.0.0.1`** (loopback only).
- The bridge has no built-in authentication. Pass `--host 0.0.0.0` only on a trusted private LAN
  for dual-PC OBS setups, and never expose port `8788` to the public internet.
- Cross-origin browser `POST` requests to `/v1/frame` and `/v1/operator/*` are rejected (`403`).
- Built-in HTML pages ship with strict Content-Security-Policy (`script-src 'self'`,
  `style-src 'self'`, `img-src 'self' data:` on `/overlay` and `img-src 'self' data: blob:` plus
  `media-src 'self' blob: mediastream:` on `/desk` for local previews, along with the loaded pack's
  exact art origin when template art is configured) and render all card data via `textContent` and
  DOM nodes without `innerHTML`.
- Requests using `Transfer-Encoding` or malformed/duplicate `Content-Length` headers are rejected.

## Pack template art support

When a loaded Game Pack v1 manifest declares `art.mode = "template"` with `urlTemplate`, optional
`attribution`, and optional `attributionUrl`, the bridge expands `{cardId}`, `{ext.<key>}`, and
`{ext.<key>:start:end}` tokens with strict path-segment checks and HTTPS origin invariance.
Resolved `artUrl`, `artAttribution`, and `artAttributionUrl` fields are emitted on cards and
spotlights, and are `null` for `namesOnly` packs or missing external IDs.

## HTTP API

- `GET /v1/health`: Server status, version, loaded game, capture source, active SSE subscriber
  count, frame count, target FPS, and `trackGate` skip/latency telemetry.
- `GET /v1/state`: Current `table.snapshot` `BridgeEventV1` envelope (includes additive
  `suppressedInstances` and `layoutSuggestion`, plus `instanceId` and `suspectOverlay` on cards).
- `GET /v2/state`: Current V2 `table.snapshot` envelope (`schemaVersion: 2`, `seq`, `tMs`, `tSec`,
  and payload containing `cards`, `layout`, `tableRoi`, `excludeRects`, `layoutSuggestion`,
  `suspectOverlays`, `suppressedCardIds`, and `suppressedInstanceIds`) without consuming a
  published SSE sequence number.
- `GET /v1/chapters`: Recorded per-session card appearances (capped at 500 unique cards) and
  strictly ascending YouTube-ready `chaptersText`. Uses explicit `tSec` values when supplied (for
  example dropped clip playback or `--video`) and elapsed seconds from session start or last reset
  for live frames without `tSec`. Card-wide suppressed cards are excluded from `count`,
  `appearances`, and `chaptersText`, and reappear if unsuppressed.
- `POST /v1/operator/chapters/reset`: Same-origin POST that clears recorded session chapters and
  resets the live chapter clock without disturbing live table tracks. Returns
  `{"schemaVersion": 1, "reset": true, "count": 0, "chaptersText": "", "appearances": []}`.
- `GET /events`: Server-Sent Events stream (`text/event-stream`). Sends an immediate
  `table.snapshot` event on connect, live updates as they occur, and periodic `: keepalive`
  comments.
- `GET /v2/events`: Version-2 Server-Sent Events stream backed by a bounded ring buffer (512
  events). Supports `Last-Event-ID` replay when the requested sequence is still buffered; sends a
  fresh `table.snapshot` when the header is absent, invalid, or evicted. Slow V2 SSE subscribers
  drop the oldest queued events (matching V1). Emits `table.reset` on discontinuity or via the
  Python API hook `BridgeState.reset_tracking()` instead of fake mass `card.left` events.
- `POST /v1/frame`: Push one raw `image/jpeg`, `image/png`, or `image/webp` body, or JSON
  `{"imageBase64": "...", "tSec": 1.25}` (32 MiB body cap, 64 MP image cap). Runs detection,
  updates `BoardGraph`, broadcasts SSE events, and returns the updated `table.snapshot`.
- `POST /v1/operator/spotlight`: `{"cardId": "...", "name": "...", "artUrl": "...", "ttlSec": 8}`
  (`name`, `artUrl`, and `ttlSec` optional; explicit `artUrl` must match the pack art origin).
- `POST /v1/operator/clear`: Clear the active spotlight.
- `POST /v1/operator/suppress`: Card-wide `{"cardId": "...", "suppressed": true}` or
  instance-scoped `{"instanceId": "1:3", "suppressed": true}` (also accepts live
  `{"trackId": "T<id>", "suppressed": true}`, case-insensitive or integer). Instance suppression hides
  only that single copy from auto-spotlight and marks it suppressed across V1 and V2 state without
  affecting other copies.
- `POST /v1/operator/config`: Update any combination of `autoSpotlight`, `autoSpotlightTtlSec`,
  `autoSpotlightCooldownSec`, `deckPrior`, `allowlistBoost`, `excludeRects`, `layout`, and
  `tableRoi` (`[x, y, w, h]` normalized rects in JSON, or `tableRoi: null` to clear).

## `BridgeEventV1` SSE schema

Every event uses the envelope:

```json
{
  "schemaVersion": 1,
  "seq": 42,
  "ts": 1735430000.123,
  "kind": "table.snapshot",
  "payload": {}
}
```

Event kinds:

- `table.snapshot`: Full current state (`game`, `displayName`, `captureSource`, `frameCount`,
  `frameWidth`, `frameHeight`, `fps`, `targetFps`, `tSec`, `cards[]`, `hands[]`, `spotlight`,
  `autoSpotlight`, `autoSpotlightTtlSec`, `autoSpotlightCooldownSec`, `deckPrior`,
  `allowlistBoost`, `suppressed`, `excludeRects`).
- `card.entered`: Emitted once when a track locks onto a card identity.
- `card.left`: Emitted when a previously locked track leaves the table.
- `card.spotlight`: Emitted when the active spotlight changes, expires, or clears.
- `operator.updated`: Emitted when suppression or operator configuration changes.
