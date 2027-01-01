<!-- SPDX-License-Identifier: Apache-2.0 -->

# Local HTTP & OpenAPI server (`tabletopcv serve`)

Run TabletopCV as a local HTTP service with zero extra Python dependencies beyond `tabletopcv` itself. Load one or more portable Game Pack v1 folders (`--pack`) with shared universal weights (`--weights`), or load full release folders (`--release`), and call it from any language.

## At a glance

Send any JPEG, PNG, or WebP frame to `POST /v1/recognize` on `127.0.0.1:8787` and get recognized card names, IDs, 4-corner quads, angles, and detected hands back:

```sh
curl -sS -X POST "http://127.0.0.1:8787/v1/recognize" \
  -H "Content-Type: image/jpeg" \
  --data-binary @frame.jpg
```

```json
{
  "game": "riftbound",
  "cards": [
    {
      "cardId": "VEN-068A",
      "name": "Jayce, Brilliant Inventor",
      "quad": [[1115.6, 16.1], [1268.2, 29.4], [1254.3, 233.8], [1102.3, 221.2]],
      "angleDeg": 3.8,
      "score": 0.849,
      "margin": 0.29
    }
  ],
  "hands": [
    {
      "quad": [[151.5, 572.9], [532.0, 534.2], [500.6, 825.5], [127.3, 859.2]],
      "score": 0.747
    }
  ],
  "rejectedCount": 2
}
```

## Quick start

1. Install TabletopCV (add `[video]` if you plan to call `POST /v1/timeline`):

```sh
pip install tabletopcv
# Optional: enable POST /v1/timeline video scanning
pip install "tabletopcv[video]"
```

2. Download the pinned universal weights once:

```sh
tabletopcv fetch-weights ./weights
```

3. Start the server with one or more local packs (or `--release` folders):

```sh
# Single game pack
tabletopcv serve \
  --weights ./weights \
  --pack ./packs/my-game

# Multiple games sharing one loaded detector and recognizer in RAM
tabletopcv serve \
  --weights ./weights \
  --pack riftbound=./packs/riftbound \
  --pack onepiece=./packs/onepiece \
  --pack yugioh=./packs/yugioh
```

By default the server listens on `http://127.0.0.1:8787`. Open `http://127.0.0.1:8787/openapi.json` to inspect the full OpenAPI 3.1 schema.

## CLI options

| Flag | Default | Description |
| --- | --- | --- |
| `--pack [GAME=]PATH_OR_URL` | (none) | Local Game Pack v1 folder, `tabletopcv-pack.json`, or `https://.../tabletopcv-pack.json` URL. Repeatable. |
| `--pack-cache-dir DIR` | `$TABLETOPCV_PACK_CACHE_DIR`, `$XDG_CACHE_HOME/tabletopcv/packs`, or `~/.cache/tabletopcv/packs` | Cache directory for verified remote HTTPS `--pack` downloads. |
| `--refresh-packs` | (off) | Re-download and re-verify remote HTTPS `--pack` URLs even when already cached. |
| `--release [GAME=]PATH` | (none) | Local `release/` folder or `release.json` (local paths only). Repeatable. |
| `--weights DIR` | (none) | Folder holding the universal detector and recognizer `.onnx` files (required with `--pack`). |
| `--host HOST` | `127.0.0.1` | Bind address. Keep `127.0.0.1` for local use; pass `0.0.0.0` only inside a container or private LAN. |
| `--port PORT` | `8787` | TCP listen port. |
| `--cors-origin ORIGIN` | (off) | Optional `Access-Control-Allow-Origin` header value for local web apps (for example `http://localhost:3000`). |

## Endpoints

| Method & Path | Purpose | Body cap |
| --- | --- | --- |
| `GET /v1/health` | Status, TabletopCV version, loaded games, and model filenames. | 0 |
| `GET /v1/games` | Detailed metadata for each loaded game (card counts, spatial status, accept thresholds). | 0 |
| `GET /openapi.json` | Complete OpenAPI 3.1.0 schema. | 0 |
| `POST /v1/recognize` | Detect and recognize cards and hands in a single image (JSON base64 or raw `image/jpeg`, `image/png`, `image/webp`). | 32 MiB |
| `POST /v1/timeline` | Scan a video clip into debounced card appearances and YouTube chapters (JSON base64 or raw video bytes). | 128 MiB |

When only one game is loaded, `game` is optional. When multiple games are loaded, pass `game` in the JSON body or query string (`?game=onepiece`). If a catalog card defines optional `externalIds` (such as `scryfallId`, `tcgplayerId`, `ygoprodeckId`, or `decklogId`), `cards[]`, `topK[]`, and `appearances[]` include `externalIds` automatically.

## Examples

### curl (raw image upload)

```sh
curl -sS -X POST "http://127.0.0.1:8787/v1/recognize?game=riftbound&topK=3" \
  -H "Content-Type: image/jpeg" \
  --data-binary @frame.jpg
```

### curl (video timeline)

```sh
curl -sS -X POST "http://127.0.0.1:8787/v1/timeline?game=riftbound&every=1.0&boardGraph=true" \
  -H "Content-Type: video/mp4" \
  --data-binary @clip.mp4
```

Pass `boardGraph=true` as a query parameter on raw video uploads, or `"boardGraph": true` in JSON requests, to enable `BoardGraph` multi-frame consensus pooling, glare and sharpness gating, hand-occlusion carry, and ambiguity-gated deck priors (default `false`). When `boardGraph` is enabled and `confirmFrames` is omitted, `confirmFrames` defaults to `1`; an explicit `confirmFrames` value is always honored. Non-boolean values return HTTP `400`.

### Python (JSON with optional deck prior)

```python
import base64
import json
import urllib.request

image_b64 = base64.b64encode(open("frame.jpg", "rb").read()).decode("ascii")
payload = {
    "game": "riftbound",
    "imageBase64": image_b64,
    "deckPrior": ["OGN-001", "OGN-015"],
    "allowlistMode": "boost",
    "topK": 3,
}
req = urllib.request.Request(
    "http://127.0.0.1:8787/v1/recognize",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req) as resp:
    result = json.loads(resp.read().decode("utf-8"))

for card in result["cards"]:
    print(card["cardId"], card["name"], card["score"], card.get("externalIds"))
```

### JavaScript (`fetch`)

```js
const bytes = await file.arrayBuffer();
const res = await fetch("http://127.0.0.1:8787/v1/recognize?game=onepiece", {
  method: "POST",
  headers: { "Content-Type": "image/jpeg" },
  body: bytes,
});
const data = await res.json();
console.log(data.cards, data.hands, data.rejectedCount);
```

## Docker

Build from this repository root and start `tabletopcv serve` with weights and a Game Pack v1
folder mounted read-only (host port stays on loopback `127.0.0.1:8787`):

```sh
TABLETOPCV_WEIGHTS=~/Downloads/tabletopcv-weights \
TABLETOPCV_PACK=~/Downloads/my-game-pack \
docker compose up --build
```

Or build and run directly:

```sh
docker build -t tabletopcv-serve .

docker run --rm -p 127.0.0.1:8787:8787 \
  -v "$HOME/Downloads/tabletopcv-weights:/data/weights:ro" \
  -v "$HOME/Downloads/my-game-pack:/data/pack:ro" \
  tabletopcv-serve
```

The container uses `ENTRYPOINT ["tabletopcv"]`, so you can override `CMD` to pass multiple
`--pack` arguments or launch `tabletopcv bridge` from the same image. Upgrading from `0.23.0`:
custom `docker run` commands must now include the `serve` subcommand (for example `tabletopcv-serve serve --weights ...`) because `serve` moved from `ENTRYPOINT` into default `CMD`. See
[examples/api-integrations/README.md](../examples/api-integrations/README.md) for zero-dependency
Python (`recognize-frame.py`) and Node.js 20+ (`timeline-to-chapters.mjs`) integration scripts.

## Security defaults

- Binds to `127.0.0.1` by default so the server is never exposed to the network unless you pass `--host 0.0.0.0`.
- Enforces hard request body caps (32 MiB for images, 128 MiB for videos) before decoding, returning HTTP `413` JSON errors when exceeded. Because JSON base64 adds roughly 33% overhead, decoded JSON payloads are effectively capped at about 24 MiB for images and 96 MiB for videos; send raw binary uploads for larger files.
- Enforces an explicit 64-megapixel decoded image cap and accepts only JPEG, PNG, and WebP inputs.
- Every `--pack` is checked with Pack v1 SHA-256, schema, and binary pre-allocation verification before loading. Local `--pack` and `--release` paths stay 100% offline. Remote `https://` `--pack` URLs reject `http://`, `file://`, credentials, local/private hosts, unsafe redirects (capped at 5 hops), and oversized decoded streams before writing atomically to the local cache; CLI downloads do not require CORS headers.
- Zero shell commands are executed on request payloads; temporary video files use safe random names and are removed after each request.
