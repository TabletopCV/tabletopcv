<!-- SPDX-License-Identifier: Apache-2.0 -->

# API integration recipes (`tabletopcv serve`)

Run `tabletopcv serve` in Docker with zero local Python setup, then call `POST /v1/recognize` and
`POST /v1/timeline` from Node.js 20+, Python 3.10+, or `curl`.

Both helper scripts in this folder have zero extra dependencies.

## 1. Start `tabletopcv serve` with Docker

Build and start the container using `docker-compose.yml` from the repository root (host port is
bound strictly to `127.0.0.1:8787`, with weights and pack mounted read-only):

```sh
TABLETOPCV_WEIGHTS=~/Downloads/tabletopcv-weights \
TABLETOPCV_PACK=~/Downloads/my-game-pack \
docker compose up --build
```

Or run directly with `docker`:

```sh
docker build -t tabletopcv-serve .

docker run --rm -p 127.0.0.1:8787:8787 \
  -v "$HOME/Downloads/tabletopcv-weights:/data/weights:ro" \
  -v "$HOME/Downloads/my-game-pack:/data/pack:ro" \
  tabletopcv-serve
```

Check health:

```sh
curl -sS http://127.0.0.1:8787/v1/health
```

## 2. Recognize a single image (`POST /v1/recognize`)

Using the stdlib-only Python script:

```sh
python3 examples/api-integrations/recognize-frame.py frame.jpg --top-k 3
```

With an optional soft decklist prior (one card ID or card name per line; blank lines, `#`
comments, and leading counts like `4 ` or `3x ` are supported):

```sh
python3 examples/api-integrations/recognize-frame.py frame.jpg \
  --deck deck.txt \
  --allowlist-mode boost \
  --json
```

When a Game Pack catalog includes `externalIds`, `recognize-frame.py` resolves reference links:

- `scryfallId` -> `https://api.scryfall.com/cards/{scryfallId}` (JSON response includes `scryfall_uri` for the web card page)
- `tcgdexPath` -> `https://assets.tcgdex.net/en/{tcgdexPath}/high.webp`
- `tcgdexId` -> `https://api.tcgdex.net/v2/en/cards/{tcgdexId}`
- `lorcastId` -> `https://api.lorcast.com/v0/cards/{lorcastId}`

Raw `curl`:

```sh
curl -sS -X POST "http://127.0.0.1:8787/v1/recognize?topK=3" \
  -H "Content-Type: image/jpeg" \
  --data-binary @frame.jpg
```

Each entry in `cards[]` includes `cardId`, `name`, `score`, `margin`, `angleDeg`, 4-corner `quad`,
`topK[]`, and optional `externalIds`.

## 3. Turn a video clip into YouTube chapters and Decklog CSV (`POST /v1/timeline`)

Using the zero-dependency Node.js 20+ ESM script (enables `boardGraph=true` by default for
multi-frame consensus pooling, glare/sharpness gating, and hand-occlusion carry):

```sh
node examples/api-integrations/timeline-to-chapters.mjs match.mp4 \
  --every 0.5 \
  --csv decklist.csv \
  --json timeline.json
```

With an optional decklist prior or multi-game server:

```sh
node examples/api-integrations/timeline-to-chapters.mjs match.mp4 \
  --game mtg \
  --deck deck.txt \
  --every 1.0 \
  --csv decklist.csv
```

Stdout prints YouTube chapter lines:

```text
00:00 Card Name A
00:14 Card Name B
```

The generated CSV uses these columns (aggregated by unique `card_id`, with `quantity` set to `1`
because repeated sightings in a video cannot distinguish a second deck copy from a replay of the
same card):

```text
quantity,name,card_id,scryfall_id,tcgdex_path,lorcast_id,first_seen_sec,sightings
```

Values that start with spreadsheet formula triggers (`=`, `+`, `-`, `@`, `\t`, `\r`, even after
leading whitespace) are prefixed with `'` before RFC 4180 quoting.

Raw `curl`:

```sh
curl -sS -X POST "http://127.0.0.1:8787/v1/timeline?boardGraph=true&every=0.5" \
  -H "Content-Type: video/mp4" \
  --data-binary @match.mp4
```

## Notes

- Send raw binary bytes when `--deck` is omitted to use the full server upload limits (32 MiB for
  images, 128 MiB for videos). JSON base64 uploads (used automatically when `--deck` is passed)
  add about 33% encoding overhead.
- Keep published Docker ports bound to `127.0.0.1` unless running on a trusted private LAN.
- Both scripts reject non-`http(s)` base URLs and exit non-zero on validation, network, or HTTP
  errors.
