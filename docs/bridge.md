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
- **`/events` and `/v1/*`**: Structured JSON and SSE API for custom overlays, Stream Deck
  buttons, or capture scripts.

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
| `--pack [GAME=]PATH` | none | Local Game Pack v1 folder or `tabletopcv-pack.json` (verified with SHA-256). |
| `--release [GAME=]PATH` | none | Local release folder or `release.json`. |
| `--camera INDEX` | none | Optional OpenCV camera index (`>= 0`). |
| `--video FILE` | none | Optional video file playback source. |
| `--loop` | off | Loop `--video` playback continuously for OBS setup and testing. |
| `--fps HZ` | `2.0` | Analysis cadence in frames per second, clamped to `0.25..10.0`. |
| `--decklist FILE` | none | Initial soft decklist prior (one card ID or card name per line; `#` comments allowed). |
| `--allowlist-boost FLOAT` | `0.06` | Soft cosine boost applied to cards in the decklist prior (`0.0..0.5`). |
| `--host HOST` | `127.0.0.1` | Bind address (`0.0.0.0` opt-in only on a trusted LAN). |
| `--port PORT` | `8788` | TCP listen port. |
| `--enforce-loopback-host` | off | Enforce the loopback `Host` allowlist even when bound to `0.0.0.0` (recommended inside Docker). |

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
  cyan (`#5CE1E6`) for tapped or rotated, and rose (`#FF6B9D`) for held or occluded. Detected hand
  boxes appear in rose, and configured `excludeRects` appear as dashed masks. Click any card on the
  table to spotlight it on `/overlay`.
- **Live Cards Rail**: Lists confirmed cards with confidence score, angle, state badges,
  `externalIds`, and **Spotlight** / **Suppress** actions.
- **On-Air Control Bar**: Shows the active spotlight preview with TTL countdown, **Clear Air**,
  manual card-ID pin, **Auto-Spotlight** toggle (with TTL and cooldown), **Decklist Prior** editor,
  and **Exclude Regions** editor (including a top-right facecam preset `[0.78, 0.0, 0.22, 0.28]`).
- **Start Browser Camera**: Captures frames from `getUserMedia` and posts JPEG frames to
  `POST /v1/frame` at `0.5`, `1.0`, `1.5`, or `2.0` Hz with an in-flight guard.

## Security and dual-PC LAN usage

- Default bind host is **`127.0.0.1`** (loopback only).
- The bridge has no built-in authentication. Pass `--host 0.0.0.0` only on a trusted private LAN
  for dual-PC OBS setups, and never expose port `8788` to the public internet.
- Cross-origin browser `POST` requests to `/v1/frame` and `/v1/operator/*` are rejected (`403`).
- Built-in HTML pages ship with strict Content-Security-Policy (`script-src 'self'`,
  `style-src 'self'`, `img-src 'self' data:` plus the loaded pack's exact art origin when template
  art is configured) and render all card data via `textContent` and DOM nodes without `innerHTML`.
- Requests using `Transfer-Encoding` or malformed/duplicate `Content-Length` headers are rejected.

## Pack template art support

When a loaded Game Pack v1 manifest declares `art.mode = "template"` with `urlTemplate`, optional
`attribution`, and optional `attributionUrl`, the bridge expands `{cardId}`, `{ext.<key>}`, and
`{ext.<key>:start:end}` tokens with strict path-segment checks and HTTPS origin invariance.
Resolved `artUrl`, `artAttribution`, and `artAttributionUrl` fields are emitted on cards and
spotlights, and are `null` for `namesOnly` packs or missing external IDs.

## HTTP API

- `GET /v1/health`: Server status, version, loaded game, capture source, active SSE subscriber
  count, frame count, and target FPS.
- `GET /v1/state`: Current `table.snapshot` `BridgeEventV1` envelope.
- `GET /events`: Server-Sent Events stream (`text/event-stream`). Sends an immediate
  `table.snapshot` event on connect, live updates as they occur, and periodic `: keepalive`
  comments.
- `POST /v1/frame`: Push one raw `image/jpeg`, `image/png`, or `image/webp` body, or JSON
  `{"imageBase64": "...", "tSec": 1.25}` (32 MiB body cap, 64 MP image cap). Runs detection,
  updates `BoardGraph`, broadcasts SSE events, and returns the updated `table.snapshot`.
- `POST /v1/operator/spotlight`: `{"cardId": "...", "name": "...", "artUrl": "...", "ttlSec": 8}`
  (`name`, `artUrl`, and `ttlSec` optional; explicit `artUrl` must match the pack art origin).
- `POST /v1/operator/clear`: Clear the active spotlight.
- `POST /v1/operator/suppress`: `{"cardId": "...", "suppressed": true}`.
- `POST /v1/operator/config`: Update any combination of `autoSpotlight`, `autoSpotlightTtlSec`,
  `autoSpotlightCooldownSec`, `deckPrior`, `allowlistBoost`, and `excludeRects`.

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
