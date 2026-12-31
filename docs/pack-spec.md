<!-- SPDX-License-Identifier: Apache-2.0 -->

# TabletopCV Game Pack v1 (`tabletopcv-pack.json`)

A Game Pack v1 bundle lets any TabletopCV runtime (CLI, `@tabletopcv/core`, hosted demo, or Mode A browser extension) load a game's catalog, reference embedding bank, and optional spatial index on top of the shared universal detector and recognizer — **without shipping model weights inside the pack**.

## Design invariants

1. **Flat and self-contained:** Every asset URL/path, byte length, SHA-256 hash, and accept threshold lives directly in `tabletopcv-pack.json`. There is no nested `release.json` indirection, so a client can display every origin (`packOrigins(manifest)`) on an install consent card before fetching a single binary.
2. **Mode separation (zero network fallback for local packs):** Every file reference inside one pack uses either remote HTTPS `url` fields (`catalog.url`, `banks[].url`, optional `banks[].spatialUrl`) **or** local flat relative basenames (`catalog.path`, `banks[].path`, optional `banks[].spatialPath`) — never mixed. Local folder packs never fall back to the network.
3. **No executable or custom model files:** Packs never reference `.onnx` binaries (`FORBIDDEN_ONNX_ASSET`). Packs default to `art: { "mode": "namesOnly" }`, or may opt into an attributed HTTPS URL template (`art.mode: "template"`), with no `details` field.
4. **Hard caps and pre-allocation checks:** Decoded bytes are stream-counted against hard caps (`manifest <= 256 KiB`, `catalog <= 15 MiB`, `bank <= 50 MiB`, `spatial <= 40 MiB`), and SHA-256 + binary headers (`CVBANK\0\x01`, `CVSPAT\0\x01|\x02`) are validated before allocating float arrays.
5. **Safe URLs and HTTPS-only redirects:** Remote asset URLs and `homepage` require `https://` on a public hostname (rejecting `http:`, `javascript:`, `data:`, raw IPv4/IPv6 including integer/hex/octal IPv4 forms, `localhost`, `*.local`, embedded credentials, and path traversal). Redirects (such as Hugging Face `resolve/` `307`/`302` to `us.aws.cdn.hf.co`) must remain HTTPS on safe public hosts and serve `Access-Control-Allow-Origin: *`.
6. **Bounded plain-text stream matchers:** `streamMatchers` accepts at most `10` combined entries across `twitchCategories` and `youtubeTitlePatterns`, each at least `4` characters after NFKC normalization, matched via NFKC + case-fold plain substring search only (zero RegEx, no `priority` field).

## Schema summary (`schemaVersion: 1`)

The canonical Draft 2020-12 JSON Schema lives at `cardvision/pack/pack_schema.json`. Python (`cardvision.pack.schema`) and TypeScript (`@tabletopcv/core` `browser/src/pack.ts`) enforce identical rules and machine-readable error codes.

```json
{
  "schemaVersion": 1,
  "packId": "my-game-en",
  "displayName": "My Game",
  "shortName": "My Game",
  "version": "1.0.0+a1b2c3d4",
  "cardFormat": "standard",
  "languages": ["en"],
  "catalog": {
    "path": "catalog.json",
    "sha256": "<64 lowercase hex>",
    "bytes": 12345,
    "cardCount": 250
  },
  "banks": [
    {
      "modelProfile": "universal-v0.24",
      "recognizerId": "universal-dinov2-s-spatial",
      "dim": 384,
      "path": "bank.bin",
      "sha256": "<64 lowercase hex>",
      "bytes": 192512,
      "spatialPath": "spatial.bin",
      "spatialSha256": "<64 lowercase hex>",
      "spatialBytes": 1152512,
      "acceptTau": 0.56,
      "acceptDelta": 0.05,
      "rotationRetry": true
    }
  ],
  "art": { "mode": "namesOnly" },
  "streamMatchers": {
    "twitchCategories": ["My Game TCG"],
    "youtubeTitlePatterns": ["My Game Deck Profile"]
  },
  "homepage": "https://example.com/my-game-pack",
  "license": "Apache-2.0"
}
```

Note: `universal-v0.24` is the current universal `modelProfile` (shared by the `v0.24.0` and `v0.25.0` weights, since `universal_dinov2_s_spatial.onnx` is unchanged); `universal-v0.20` remains recognized as the prior universal profile.

## Art modes (`art`)

Packs declare one of two standard art modes (a reserved `"optIn"` mode remains rejected with `UNSUPPORTED_ART_MODE` unless explicitly enabled by a caller flag):

1. **Names only (default):**
   ```json
   { "mode": "namesOnly" }
   ```
   No external card artwork URLs are resolved or fetched.

2. **Attributed HTTPS URL template (`"template"`):**
   ```json
   {
     "mode": "template",
     "urlTemplate": "https://cards.scryfall.io/normal/front/{ext.scryfallId:0:1}/{ext.scryfallId:1:2}/{ext.scryfallId}.jpg",
     "attribution": "Card art via Scryfall",
     "attributionUrl": "https://scryfall.com"
   }
   ```
   - `urlTemplate` (required string, 10 to 512 chars): public `https://` URL with no whitespace, backslashes, query string (`?`), fragment (`#`), credentials, raw IP hosts, local hosts, path traversal (`..`, `%2e`, `%2f`, `%5c`), or `.onnx` suffix. Must contain at least one placeholder, and placeholders may appear only in the URL **path** (never in scheme, host, port, userinfo, query, or fragment).
   - Allowed placeholder syntax (any other `{...}`, nested `{`, or unmatched `{`/`}` is rejected with `INVALID_SCHEMA`):
     - `{cardId}`
     - `{ext.<key>}` where `<key>` matches `^[a-zA-Z][a-zA-Z0-9_]{0,39}$` and is not `__proto__`, `constructor`, or `prototype`
     - `{ext.<key>:<start>:<end>}` where `<start>` and `<end>` are canonical non-negative integers with `0 <= start < end <= 8`
   - `attribution` (required string, 1 to 80 chars): plain text checked against HTML angle brackets, control/bidi characters, and dangerous URI schemes (`XSS_MARKUP`).
   - `attributionUrl` (optional string or `null`, 10 to 512 chars): when non-null, validated as a public HTTPS URL. Informational only (never fetched, excluded from `packOrigins`).
   - **Origin disclosure:** `pack_art_origin(manifest)` / `packArtOrigin(manifest)` extracts the normalized `urlTemplate` origin, and `pack_origins(manifest)` / `packOrigins(manifest)` includes it (sorted and deduplicated) so consent cards and CSP disclose external art hosts up front.
   - **Runtime resolution:** `resolve_pack_card_art_url(art, card_id, external_ids)` / `resolvePackCardArtUrl(art, card)` returns `null` if a required value is missing or empty, a slice runs past the end of the value (`len(val) < end`), any substituted value fails safety checks, or the resolved URL changes origin or introduces traversal. Non-`*Path` values and `{cardId}` must match a single segment `^[A-Za-z0-9._-]+$` (never `.` or `..`); `*Path` keys (such as `tcgdexPath`) allow up to 6 segments `^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+){0,5}$` with no `.` or `..` segments.

Built-in `tabletopcv pack build --art-provider` presets:

| Provider | `urlTemplate` | `attribution` | `attributionUrl` |
| --- | --- | --- | --- |
| `riftsight` | `https://assets.riftsight.gg/cards/{cardId}.webp` | `Card art via RiftSight` | `https://riftsight.gg` |
| `scryfall` | `https://cards.scryfall.io/normal/front/{ext.scryfallId:0:1}/{ext.scryfallId:1:2}/{ext.scryfallId}.jpg` | `Card art via Scryfall` | `https://scryfall.com` |
| `tcgdex` | `https://assets.tcgdex.net/en/{ext.tcgdexPath}/high.webp` | `Card art via TCGdex` | `https://tcgdex.dev` |
| `lorcast` | `https://cards.lorcast.io/card/digital/normal/{ext.lorcastId}.avif` | `Card art via Lorcast` | `https://lorcast.com` |

Note: `--art-provider tcgdex` uses `/en/`. For non-English TCGdex packs, pass `--art-template https://assets.tcgdex.net/<lang>/{ext.tcgdexPath}/high.webp` along with `--art-attribution "Card art via TCGdex"` and `--art-attribution-url https://tcgdex.dev`.

## CLI commands

Build a portable local pack from a `tabletopcv try` or `release/` folder:

```bash
tabletopcv pack build --release "$WORK/cardvision-try" --out "$WORK/my-game-pack"
```

Build a hosted HTTPS pack with an attributed art template preset (or custom `--art-template` + `--art-attribution`):

```bash
tabletopcv pack build --release "$WORK/cardvision-try" \
  --out "$WORK/my-game-pack-hosted" \
  --base-url https://cdn.example.com/packs/my-game/ \
  --art-provider scryfall
```

Verify a local pack folder or live HTTPS pack URL (including CORS `*`, HTTPS redirects, byte caps, and SHA-256):

```bash
tabletopcv pack verify "$WORK/my-game-pack"
tabletopcv pack verify https://cdn.example.com/packs/my-game/tabletopcv-pack.json
```
