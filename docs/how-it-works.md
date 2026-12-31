<!-- SPDX-License-Identifier: Apache-2.0 -->

# How it works

This page describes the pipeline from a video frame to a card name. It is written from the
code, and each section names the module that is the final word. The whole process around it,
from your card list to numbers you can state, is in [Start here](start-here.md).

```
frame
  │  brought to a width between 720 and 1920 px
  ▼
4-corner quad detector (yolox_s_quad_v33 / yolox_nano_quad_v3)
  │  face quads, card backs, and hand boxes (Polygon NMS)
  │  faces only; crops under 24 px are dropped
  ▼
projective homography warp (224x224) ──► dual-output DINOv2-S recognizer (int8w)
                                            │  384-d global vector + 16x16 spatial patch tokens
                                            ▼
                                       bank.bin + optional spatial.bin v2 (zero OpenCV)
                                            │  best match, margin, and hand-visibility masking
                                            ▼
                                       accept rule (tau, delta), with rotation retry
                                            │  hover rule + optional BoardGraph board memory
                                            ▼
                                       a card name, or nothing
```

Two shared universal models do the work. The **detector** finds 4-corner card faces, card
backs, and hands and knows nothing about which card is which. The **recognizer** turns each
projectively rectified crop into a global `384-d` embedding plus `16×16` spatial patch tokens
and knows nothing about any list of cards. A game's list of cards lives in a **bank**
(`bank.bin`) and optional **spatial index** (`spatial.bin` v2), computed once from clean card
images and packaged as a release or a portable **`tabletopcv-pack.json` v1** Game Pack
([pack-spec.md](pack-spec.md)). To add a card or support a new TCG you update the bank — no
model is retrained.

Two rules decide what is said. The **accept rule** decides whether a match is trusted enough
to name a card. The **hover rule** decides which card a pointer is on, while optional
**`BoardGraph`** temporal tracking holds card identities across hand passes and overlapping
stacks. Saying nothing is a normal result: the design treats a wrong name as worse than a
missing one.

> **Legacy `v0.1.0` path:** Historical modules and releases from `v0.1.0` (axis-aligned
> 2-class `YOLOX-Nano` + `128×128` MobileNetV3-Small `128-d` vectors + 16-view banks +
> optional OpenCV ORB geometric stage) remain supported for backward compatibility and are
> noted in each section below.

## At a glance

```mermaid
flowchart TD
    FR["Video frame"] --> DET["4-corner quad detector:<br/>face quads, backs, and hands"]
    DET --> SUP1["Polygon NMS:<br/>overlap 0.45 + hand boxes"]
    SUP1 -- "back" --> BACK["Reported,<br/>never named"]
    SUP1 -- "face" --> WARP["Projective homography warp<br/>(dinov2_224)"]
    WARP --> REC["Dual-output DINOv2-S (int8w):<br/>384-d global + 16x16 spatial tokens"]
    REC --> BANK["bank.bin: best match<br/>and identity margin"]
    BANK --> ACC{"Accept rule:<br/>tau and delta"}
    BANK -.-> SPAT["spatial.bin v2 (zero OpenCV):<br/>occlusion-aware patch verification"]
    SPAT -.-> ACC
    ACC -- "Upright look<br/>not accepted" --> ROT["Rotation retry:<br/>three quarter turns"]
    ROT --> REC
    ACC --> SUP2["Suppression among boxes<br/>that reach tau: overlap 0.3"]
    SUP2 --> HOV["Hover rule: smallest kept<br/>quad under the pointer"]
    HOV -- "Accepted" --> NAME["Its name"]
    HOV -- "Not accepted" --> NONE["Nothing"]
    SUP2 -.-> BG["Optional BoardGraph:<br/>Hyb_Pow3 pooling & hand memory"]
```

**How to read it.** Two universal models do the work and two rules decide what is said. A
dashed line is optional or belongs to multi-frame tracking.

1. **The frame** is brought to a width between 720 and 1920 pixels.
2. **The detector** (`yolox_s_quad_v33_960x544-int8w.onnx` on WebGPU/Python or
   `yolox_nano_quad_v3_640x384-fp16w.onnx` on CPU WebAssembly) predicts 4-corner card
   quadrilaterals for **face** and **back**, plus **hand** boxes for occlusion masking.
   Overlapping proposals are thinned by Polygon NMS (`0.45` overlap). A back is reported and
   never named; crops under 24 pixels are dropped.
3. **The crop.** Each face quad is straightened by pure projective homography (`warp_quad_rgb`)
   and prepared under the `dinov2_224` preprocessing contract (`224×224` RGB). *(Legacy
   `v0.1.0` releases cut an axis-aligned box and pool to `128×128` via `full128`.)*
4. **The recognizer** (`universal_dinov2_s_spatial.onnx`, `int8w`) runs a single forward pass
   returning a unit-length `384-d` global vector plus `16×16` L2-normalized spatial patch
   tokens. It knows nothing about any list of cards. *(Legacy `v0.1.0` uses MobileNetV3-Small
   emitting a `128-d` vector.)*
5. **The bank and spatial index.** `bank.bin` holds one embedding per card computed from clean
   card art (1-view for universal DINOv2-S; 16-view for legacy MobileNetV3). The optional
   multi-scale **`spatial.bin` v2** index stores `16×16` patch descriptors for zero-OpenCV
   re-ranking and occlusion masking whenever a hand overlaps the card. To add a card you
   append a row to the bank (or ship an updated `tabletopcv-pack.json` v1 pack); no model is
   retrained.
6. **The accept rule.** A look is accepted when its score is at least `tau` and its margin over
   the best different identity is at least `delta` (with optional `minRawScore` out-of-bank
   floor). Saying nothing is a normal result: a wrong name is treated as worse than a missing
   one.
7. **The rotation retry.** The upright look is tried first; when it is accepted, turned looks
   are skipped. Otherwise the three quarter turns are evaluated and compete. *(Legacy
   axis-aligned releases may also enable the tilted retry below.)*
8. **Optional verification stages.** Universal `v0.20`–`v0.22` releases use **`spatial.bin` v2**
   from the recognizer's own `16×16` patch tokens (zero OpenCV). Legacy `v0.1.0` releases can
   still enable the optional OpenCV ORB **geometric stage** (section 10).
9. **The second suppression.** Face detections reaching `tau` are visited highest-score first
   and thinned at an overlap of `0.3` (`accepted-nms`).
10. **The hover rule** picks the topmost (smallest) kept detection under the pointer and shows
    its name if accepted, or nothing if it failed margin (so a doubtful card on top hides the
    card beneath it).
11. **Persistent board tracking (`BoardGraph`).** In multi-frame pipelines (Python
    `tabletopcv infer --board-graph` and `@tabletopcv/core/experimental` `BoardGraph`),
    continuous `q^3` (`Hyb_Pow3`) quality-weighted top-K cosine pooling, ambiguity-gated soft
    priors (capped at `0.06` combined boost), and hand-overlap memory hold card identities
    through hand passes and overlapping stacks. Single-frame hover tooltips answer from the
    current frame and never block on temporal tracking.

Each step has a section of its own below, which names its module.

In a browser extension, the runtime around these steps decides when to look and which card stays
shown as the pointer moves. [hover-map.md](hover-map.md) draws it, and [hover-spec.md](hover-spec.md)
states its rules one by one.

## The catalog: the one file a game supplies

Module: `cardvision/core/catalog.py`. Template: `games/_template/`.

```json
{
  "game": "toy",
  "locale": "en",
  "cards": [
    {"id": "TOY-001", "name": "Amber Circle", "kind": "unit", "printingOf": null, "art": "TOY-001.png"},
    {"id": "TOY-003A", "name": "Coral Triangle", "kind": "unit", "printingOf": "TOY-003", "art": "TOY-003A.png"}
  ]
}
```

- `id` is unique and is what every tool reports.
- `name` is the card's name. Unless the catalog says otherwise (below), it is also the
  card's **identity**. Two entries with exactly the same name are printings of
  one card. Naming one as the other is not an error, and a close score between them is not
  doubt. Names are compared character for character.
- `kind` is a free label for the card's type. The tools that generate training images read
  it, and the labeling tool filters its card list by it.
- `printingOf` records which card an alternate printing reprints. Under the default rule
  recognition does not read it; identity goes by name.
- `art` says where the card's image is: a path inside a folder you pass on the command line,
  or a full URL. **The catalog holds no image.** The repository holds none either. `null`
  marks a card without art, one known by its id and name with no image yet: labels can name it.
  A bank built from the catalog has no row for it (a bank extended from one that had a row
  keeps it), so it is never named by its own row; a printing of it that has art still names
  its identity.
- `token` (optional) marks a card that is made during play and is in no deck.
- `extra` (optional) is an object of the game's own data about the card (rules text, rarity,
  an upstream id). Nothing reads it; it is kept with the card, and the browser runtime's
  `session.cards()` gives it back.

**Identity is a rule the catalog states.** An optional top-level `"identity"` says which
entries count as the same card. Left out, it is `"name"`, as described above: right for a
game where a name is one card and its printings differ only in their picture. A game where
different cards share a name states `"identity": "printing"`. There an entry whose
`printingOf` is `null` is a card of its own, every entry whose `printingOf` is that entry's id
is the same card, and two entries with the same name are different cards. A printing must
point straight at its card: a printing of a printing is refused. One piece of code reads the
rule (`Catalog.identity_of`), and the bank's identity groups, the accept rule's margin,
every evaluation and the recognizer's training all ask it.

An optional `kinds` block says how the generator of training scenes treats each kind: which
kinds are landscape, how often a kind is foil, which carry dice, which fill the slots of a
generated board. `games/riftbound/catalog.json` has a filled-in example.

An optional `facets` list declares the other properties the labeling tool filters its card list
by (color, cost, set and the like), and each card gives its values under its own `facets`.
No model, bank or measure reads them. `games/_template/README.md` shows the format, and
`cardvision/core/catalog.py` ("Facets") states the rules.

A game may add two small files beside its catalog:

- `accept.json`, the accept rule's three settings (below);
- `sources.json`, the kinds of footage its label manifests name beyond the built-in ones
  (`data/SCHEMA.md`, "Source types").

## 1. The frame

Module: `cardvision/infer/frames.py`.

The detector analyzes a frame whose width is between 720 and 1920 pixels. A narrower frame is
enlarged and a wider one reduced, with Pillow's bilinear filter, keeping its shape. Boxes are
reported in the pixels of the original frame.

For a video, `cardvision infer --every SECONDS` sets the time between analyzed frames (1
second by default). Each frame is analyzed on its own. The Python tools do not track a card
from one frame to the next.

## 2. The detector

Modules: `cardvision/detect/letterbox.py`, `decode.py`, `quad.py`, `detector.py` (browser:
`browser/src/detector/quad.ts`, `decode.ts`).

The shipped universal `v0.25.0` stack ships two **4-corner quad YOLOX** detectors (`yolox_s_quad_v3` shipped in `v0.20`–`v0.24`):

- **`yolox_s_quad_v33_960x544-int8w.onnx`** (9.1 MB, `960×544` canvas) — primary detector for
  Python and WebGPU browsers.
- **`yolox_nano_quad_v3_640x384-fp16w.onnx`** (1.9 MB, `640×384` canvas) — lightweight
  fallback for CPU WebAssembly and low-end devices.

Each anchor row carries `13 + C` outputs: box center/size, 4 exact card corners (`8` offsets),
objectness, and scores for three general classes — **face**, **back**, and **hand** (used for
occlusion masking in `SpatialStage` and `BoardGraph`). Overlapping card detections are thinned
by pure-NumPy/TypeScript **Polygon NMS** (`nms.polygon: true`) rather than axis-aligned IoU,
so tightly rotated or fanned cards do not suppress each other.

**Legacy `v0.1.0` detector:** Earlier `v0.1.0` releases use an axis-aligned 2-class YOLOX-Nano
(`640×384` canvas, 5,040 anchors, **face** and **back** only):

**Input.** The frame is resized to fit the detector canvas (`960×544` or `640×384`) without
changing its shape, placed in the top-left corner, and padded with gray (value 114). Channels
stay in blue-green-red order on the 0–255 scale, matching YOLOX conventions.

**Output.** Turning rows into boxes happens outside the model:

1. a row's score is its objectness times its best class score;
2. rows scoring under the score threshold (`0.3` default; optional per-class `handThreshold`
   for hands) are dropped;
3. overlapping card detections are thinned by Polygon NMS (quad detectors) or greedy IoU NMS
   at `0.45`, ignoring face vs. back class;
4. at most **80** card boxes (plus bounded hand proposals) are kept;
5. coordinates are scaled back to frame pixels.

**What happens to a box.**

- A box whose crop would be under **24 pixels** on either side, in the analyzed frame, is
  dropped. So little of a card cannot be compared.
- A **back** is reported and never named. No crop is cut for it.
- A **hand** is passed to `SpatialStage` and `BoardGraph` to compute per-card visibility masks
  so fingers covering a card never corrupt its identity.
- A **face** goes to the recognizer.

## 3. The crop

Modules: `cardvision/recognize/crops.py`, `cardvision/detect/quad.py`,
`cardvision/core/preprocess.py`.

For the universal 4-corner quad stack (`dinov2_224` contract), each face quadrilateral is
straightened directly from the analyzed frame by **pure projective homography**
(`warp_quad_rgb`, browser `warpQuadRgba`) into an upright `224×224` RGB crop normalized with
ImageNet channel statistics. Because the four exact corners are warped directly, arbitrary
tabletop angles and perspective skew are removed before the recognizer runs — without needing
an axis-aligned tilted retry.

**Legacy `v0.1.0` (`full128` contract):** Axis-aligned releases cut the integer-truncated box
out of the analyzed frame with no margin and pool it onto a `128×128` grid (each cell is the
mean of pixels that fall in it; empty cells copy the nearest populated row/column), scaled to
`−1..1` channel-first.

Treat `preprocess.py` as a contract. A change to its arithmetic changes every vector and
makes every published bank useless.

## 4. The recognizer

Modules: `cardvision/recognize/recognizer.py`, `cardvision/spatial/`,
`cardvision/train_recognizer/model.py`.

The shipped universal `v0.20`–`v0.22` recognizer (`universal_dinov2_s_spatial.onnx`, 22.3 MB,
`int8w`) is a fine-tuned **DINOv2-Small** dual-output encoder:

- **Global output:** a unit-length **`384-d`** embedding vector for fast cosine search against
  `bank.bin`.
- **Spatial output:** a **`16×16` grid of L2-normalized patch tokens** emitted in the same
  forward pass, feeding **`spatial.bin` v2** (`SpatialStage` / `LazyRangeSpatialIndex`, zero
  OpenCV) for single-pass local verification and hand-occlusion visibility masking.

Training pulls gameplay crops toward clean card art and away from hard negatives across
multiple TCGs, allowing **zero-shot transfer** to unseen card games from clean 1-view card
images alone (see [model-card.md](model-card.md) and the README benchmark table).

**Legacy `v0.1.0` recognizer:** Earlier releases use a MobileNetV3-Small encoder projecting
`full128` crops to a unit `128-d` vector (single output, no spatial tokens).

## 5. The bank

Modules: `cardvision/bank/build.py`, `views.py`, `refresh.py`, `art.py`,
`cardvision/core/bank.py`, `cardvision/core/bank_binary.py`, `cardvision/spatial/index.py`.

The bank holds one row per card (`384-d` float16 for universal DINOv2-S, or `128-d` for legacy
MobileNetV3), stored as compact binary **`bank.bin`** (`CVBANK\0\x01`) or JSON. It is
**computed from card images** with `tabletopcv build-bank` (or automatically by `tabletopcv try`).
For universal DINOv2-S (`--contract dinov2_224`), a **1-view clean card art** bank paired with
a multi-scale **`spatial.bin` v2** index (`tabletopcv build-spatial --preset dinov2`) is the
default. For legacy MobileNetV3 (`full128`), each row averages **16 damaged views** seeded by
the card id and view number.

Each row also records which image it was computed from, as `artV`: the first 16 lower-case
hexadecimal digits of the SHA-256 of the bytes of the image file (of the bytes fetched, when
the images come from a URL). A row looks like
`{"cardId": "TOY-001", "vec": "<base64>", "artV": "<16 hex digits>"}`. Nothing scores with
`artV`. It is there so that a row made from an earlier image of a card can be found. A bank
written before the field existed has none, and loads as before.

Both `bank.bin` and JSON banks give the exact same rows bit for bit
([release-files.md](release-files.md#the-binary-bank-bankbin)). Canonical artwork deduplication
(`build-bank --dedupe-canonical`) can optionally collapse identical-art reprints that share an
identity.

**Adding cards.** A published bank is extended, never rebuilt: `build-bank --base old.json`
keeps the old rows in their order and appends the new cards. The reason is that results
measured with a bank hold for a later bank only if the old rows did not move, and row values
can differ in their last bits between processor architectures and library versions.
`cardvision check-refresh` checks the new bank against the old one. Adding cards can still
change a decision on an old card, because a new card can come close to it; `cardvision
evaluate compare` measures that.

**When a card's image changes.** For each old row, the refresh compares the row's `artV` with
the hash of the image now in the art folder. If they are equal, the row is copied byte for
byte. If they differ, the row is computed again from the current image, in the same position,
and the command lists it. `check-refresh` accepts a changed row only when both banks record an
`artV` for it and the two values differ, and lists it with both values. Any other changed row
is an error that names the row. A row computed again did move, so `evaluate compare` is how
to see what it changed. The hash is of the file, not of the picture: the same picture saved
again in another format, or compressed again, counts as a changed image.

**A row can lag behind a card's current image.** A refresh reuses every row whose image did
not change, and it cannot check a row that records no image. A bank written before rows
recorded their image has no `artV` at all: the refresh keeps those rows and lists them as
"image not recorded, reused". `build-bank --base old.json --reembed-unrecorded` computes them
again instead. A row is also kept when its image is not in the art folder to compare. To
check any bank, run `cardvision check-bank-art bank.json --catalog catalog.json --art
FOLDER`. It prints how many rows match the image there now, which rows were computed from a
different image, how many record no image, and how many have no image in the folder. It only
reports: it changes nothing, and it exits with 0 whatever it finds. It fails only when the
bank or the catalog cannot be read.

**Images that deserve a second look.** A folder of card images for a whole game usually has a
few that are not what their file name says. `build-bank` lists, after the bank is written:
pictures that look like placeholders (tiny, or one flat color), image files that cards of
different identities share, and cards of different identities whose rows have a cosine of 0.99
or more. The last usually means the same picture filed under two cards, or one card's image
filed under another's id, and the accept rule can name neither of such a pair.
`check-bank-art` lists the same for a bank. With no bank (`cardvision check-bank-art
--catalog catalog.json --art FOLDER`) it reads the image of every card of the catalog
and also names the files that hold no picture: empty, a vector file, a web page saved under an
image's name. These lists are for a person to look at. Neither command fails because of them,
except that `build-bank` cannot embed a file that holds no picture and stops at the first.
Module: `cardvision/bank/suspect.py`.

**Identity groups.** Beside the bank, `build-bank` writes the list of identities that have two
or more card ids, and the rule that made them. Under the default rule that is the exact name
and nothing else. Under `"printing"` it is a card and the entries that are printings of it.
A release records the rule too, and `verify-release` refuses a release whose document, groups
file and catalog do not state the same one.

## 6. A look: the best match and its margin

Module: `cardvision/recognize/looks.py`.

One embedding of a crop is a *look*. Its similarity to a bank row is a dot product, which for
unit vectors is the cosine. Two numbers summarize a look:

- the **score**: the highest similarity, and the row that has it;
- the **margin**: the score minus the best similarity among rows of a **different identity**:
  by default, of a different name.

Another printing of the same card never narrows the margin. Under the `"printing"` rule a
different card of the same name does.

## 7. The accept rule

Module: `cardvision/recognize/accept.py`. File: `games/<game>/accept.json`.

```json
{"tau": 0.62, "delta": 0.05, "rotationRetry": true}
```

A look is **accepted** when its score is at least `tau` **and** its margin is at least
`delta`.

- `tau` refuses crops that look like nothing in the bank: a card the bank lacks, a playmat, a
  hand.
- `delta` refuses crops that look like two different cards about equally.

An accepted look names its best row's card. Otherwise the result is **nothing**. The best
guess is still reported (`topId`, `topName`) so that a person or a later stage can see it.

The file has exactly these three keys. A missing or unknown key is an error, so a misspelled
setting cannot be silently ignored.

`tau` and `delta` belong to one model and one bank. The values above were calibrated for the
released Riftbound models on crops of real footage. A retrained model or another game needs
its own, and `cardvision calibrate` chooses them on labeled frames
([Measure](measure.md), tier 2 of the adapt guide).

## 8. The rotation retry

Modules: `cardvision/recognize/accept.py`, `cardvision/core/preprocess.py` (`rot4`).

A card can lie sideways or upside down. Training crops show the card upright, give or take
a small tilt. So a crop can be looked at in four orientations: upright and three quarter
turns.

- If the upright look is accepted, it is used. The turned looks are never computed. This is
  the common case and it costs one model run.
- Otherwise, when `rotationRetry` is true, the three turned looks are computed and all four
  compete. If any look is accepted, the accepted look with the highest score wins. If none
  is, nothing is named.

With `rotationRetry` false only the upright look is used. That suits footage where every card
is known to be upright.

In the output, `look` is the orientation that was used (0 upright, `k` for `k` quarter turns
counter-clockwise) and `retried` says whether the turned looks were computed.

### The tilted retry

Module: `cardvision/recognize/tilt.py` (browser: `browser/src/tilt.ts`).

A detector box is axis-aligned. When the card in it is turned by a few degrees, the crop holds
the card at that angle and the corners of whatever lies around it, and its look may fall short
of the accept rule. The tilted retry gives such a crop a second chance. It is off unless the
release has a `tiltedRetry` block, and it never touches a crop that is already accepted.

1. **The tilt.** The crop is shrunk to at most 128 pixels a side, turned grey and
   differentiated with a 3 × 3 Sobel filter. In the outer fifth of the crop, where the card's
   outline lies, the strongest quarter of the gradients vote for their direction modulo 90
   degrees, each weighted by its strength. The votes are smoothed and the peak, refined by a
   parabola, is the tilt, between -45 and 45 degrees. A card turned by a quarter gives the
   same tilt as an upright one; the look settles the quarter turn.
2. **The rectangles.** The card's sides are solved from the box's width and height and the
   tilt. Near 45 degrees, or when the solve gives a shape unlike a card, a card in the
   proportions 63 × 88, upright or sideways, is fitted to the box instead. Rectangles at 0.95,
   1.0 and 1.05 times that size, centered on the box and turned by the tilt, are sampled from
   the frame (bilinear, black outside it) and go through the recognizer's own preprocessing.
3. **One look each.** Each rectangle is looked at in the orientation of the crop's best look,
   the one with the highest score among those computed. That is three more model runs per
   crop.
4. **The decision.** A rectangle counts only if its look passes the same accept rule. If one
   or more pass, the one with the highest score names the card, the earlier scale in the list
   winning a tie; if none does, the crop keeps its answer. A crop named this way enters the second
   suppression with the turned looks.

It runs after the geometric stage, if any, on what that stage left unaccepted. The tracker
still pools the crop's own look.

In the output a crop the retry was tried on carries `tilted`: the estimated `tilt`, the
`scale` of the rectangle that named the card (or null), and the answer `before` the retry.
`cardvision evaluate crops` counts named crops by look, with the tilted retry apart.

The block's `maxFacesPerFrame` (8 by default) caps how many crops of one frame the browser
runtime retries, those under the pointer first when the page passes it as `focus`. The session
passes it only in focus scope (in a still picture's full pass, only once the stage is ready); with
scope `"all"` the cap takes the best-scoring faces, and a card at the pointer it leaves out is not
named on that frame. No product turns the retry on yet; this is to settle before one does. `budgetMs`
(1500 by default) is how long the retry may take of a frame: over it on two frames in a row,
the browser runtime turns the retry off for the session and reports why (`tilted-status`). The
Python tools retry every crop and keep no budget, so on a frame with more unaccepted crops than
the cap they count retries the browser runtime does not make.

Choosing a budget: the default only catches a machine on which the retry is far too slow to be
of use. A product that analyzes frames at a steady pace should measure the retry's `tiltedMs` on
the slowest machines it supports, on footage with many unaccepted crops, and set `budgetMs` a few
times above that measure's 90th percentile and well below the time between two analyses. A
retry measured at about 100 ms at the 90th percentile, for example, fits a budget of 500 ms. Too
low a budget turns the retry off after two ordinary busy frames; too high a budget lets a slow
machine delay the next analysis before the watchdog acts. A crop of a card that is exactly upright
reads a tilt of +0.5 degree: the votes are counted in one-degree bins centered on half degrees.

The threshold search (`cardvision calibrate`) refuses a release with the retry, because the
retry needs the frame and the search works on looks alone.

### The outline of a tilted card

A detector box is axis-aligned, so an outline drawn from it, or a hit test against it, takes in
the table around a card that sits at an angle. `outline_rect` (browser: `outlineRect`) gives the
card's own rectangle from the same crop, for hover outlines and hit tests that follow tilted cards:
the tilt estimate and the rectangle solve above, centered on the box, at scale 1. It is the box
itself when the tilt is under `OUTLINE_MIN_TILT`, 1 degree (an upright card reads a fraction of a
degree, which is noise), and when the solve is not exact (the card-aspect prior: near 45 degrees,
or a box no tilted card fits). It needs no release block and decides nothing: no answer, no accept
and no box changes. The browser runtime computes it only when asked (`rotatedOutlines`), once for
each face whose look reaches tau, and a named card is then drawn and hit-tested by it.

## 9. The hover rule

Module: `cardvision/evaluate/hover.py`.

In a video player the result is shown when the pointer rests on a card. The hover rule says
what a pointer at one position of a frame shows. It has three parts.

**Which boxes take part, and how they stack.** The released configuration uses the selection
called `accepted-nms`:

- the face boxes whose chosen look reaches `tau` take part;
- they are visited by similarity, highest first, and a box is kept unless it overlaps a kept
  box by an IoU of 0.3 or more;
- among the kept boxes **the smallest is on top**.

**Which box the pointer hits.** The topmost box that contains the point. A point exactly on
an edge is inside.

**What is shown.** The hit box's name, if its look is accepted. Otherwise nothing. A box that
reaches `tau` but fails the margin still takes the pointer and shows nothing: it hides
whatever lies under it, so a doubtful card on top does not show the name of a card beneath.

Card backs are never candidates.

The release document also records `maxAgeMs` (2000): how old a result may be, against the
picture on screen, and still be shown.

`cardvision evaluate hover` scores exactly this rule on labeled positions
([method](method.md)).

## 10. An optional geometric stage

Modules: `cardvision/spatial/` (`spatial.bin` v2, zero OpenCV — default for universal
`v0.20`–`v0.22` models) and `cardvision/geometric/` (`config.py`, `features.py`, `index.py`,
`stage.py`, `commands.py` — legacy OpenCV ORB stage for `v0.1.0` MobileNet releases).

**On the universal `v0.20`–`v0.22` stack**, `spatial.bin` v2 (`tabletopcv build-spatial`)
replaces OpenCV keypoint extraction by reusing the `16×16` patch tokens already emitted by
`universal_dinov2_s_spatial.onnx`, applying hand-visibility masking (`computeHandVisibilityMask`)
so occluded patches are excluded before re-ranking. No OpenCV.js bundle is required in the
browser.

**Legacy OpenCV geometric stage (`cardvision/geometric/`):** **It is off unless you ask for
it.** Nothing above depends on it, and a release does not name it. Without `--geometric` every
command gives exactly the output it gave before the stage existed. It needs OpenCV, from the
`geometric` extra (`python -m pip install -e ".[geometric]"`), which is imported only when the
stage runs.

**What it does.** The recognizer compares one vector of the crop with one vector per card.
Two cards whose pictures are alike in color and layout can end up close in that comparison
even when their details differ. The stage looks again at a few candidates, by their details:

1. it takes keypoints from the crop, scaled to a set size (ORB, AKAZE or SIFT, all from
   OpenCV);
2. the candidates are the recognizer's best few cards (`embeddingTopK`), and, if asked, the
   cards whose keypoints are nearest to the most crop keypoints over the whole catalog
   (`voteTopN`, exhaustive or with OpenCV's approximate FLANN matcher);
3. each candidate's keypoints, computed once from its card image, are matched with the crop's,
   and a geometric model (a homography, an affine map or a similarity) is fitted with RANSAC.
   The matches the model explains are its **inliers**. A fit that maps the card image onto an
   implausible shape or area of the crop does not count;
4. the inliers are fused with the cosine: a candidate with enough inliers gains up to
   `weight`, one with too few can lose `penalty`, a card not verified keeps its cosine.

The fused scores then go through the same accept rule. One setting, `reorder`, decides the
stage's role:

- **re-ranker** (`reorder` true): the best fused score names the card. For a game where the
  misses are mostly a different card in first place.
- **accept booster** (`reorder` false): the identity of the recognizer's best card stays the
  answer, named by that identity's best fused printing, and only its score and margin are
  fused, so a right card just under `tau` can be named. For a game where the right card is
  usually first but often under the threshold.

Either way a crop gets one answer: one name with its fused score, or nothing.

**Where it runs: the gate.** A stage that helps on one kind of footage can cost on another (on
a game client's crisp crops the embedding may already be as good as it gets, and the stage
then only adds wrong names). Two settings, both off by default, keep it where it helps:

- `gate.belowAccept` true: the stage runs only on crops the embedding's own decision did not
  accept (score under `tau`, or margin under `delta`). A crop the embedding accepts keeps its
  answer exactly.
- `gate.sources`: a list of source types or patterns, such as `["physical/*"]`. The stage runs
  only on crops whose source type matches. The source type is a manifest row's `source_type`
  (`generated` for scenes from `make-composites`). Where it is not known, as for
  `cardvision infer` on a file, the stage runs only when there is no list (`infer` says so).

A crop the stage did not run on is reported as if there were no stage.

**Identity.** With the stage on and a release given, which cards are one identity is read from
the release's identity groups file, as the browser runtime reads it (`verify-release` has
checked that it groups the bank as the catalog's rule does). Without a release it is the
catalog's rule.

**With the stage on, the accept rule means something else.** `tau` and `delta` were calibrated
on cosines, and a fused score is not a cosine: it can exceed 1, and so can `similarity` in
what `cardvision infer` prints. In practice `minInliers` with `weight` becomes the accept rule,
since a candidate with enough inliers is lifted over `tau` almost whatever its cosine. So
choose the fusion settings on data you do not test on, under a bar on wrong names that you
write down first and measure on real negatives (pointer positions off the cards, card backs),
and check the result with `cardvision evaluate compare --other-geometric`. `cardvision
calibrate` does not run the stage and says nothing about it.

**Orientation.** The stage sees one look of the crop: the one the orientation rule (section 8)
chose on the cosines, with that look's ranking of the cards. Local features do not depend on
how the crop is turned, so no turned look is needed, but the stage cannot change which look's
ranking it was given. Each card enters the ranking by its best bank row.

Every number is in the settings file, and the loaded settings are recorded in full in each
evaluation report beside the hashes of the files:

```json
{
 "index": {"path": "bank.features.json", "sha256": "<64 hex digits>"},
 "seed": 0,
 "features": {"type": "orb", "maxFeatures": 300, "artLongSide": 320, "mask": [], "params": {}},
 "crop": {"longSide": 320, "maxFeatures": 500},
 "candidates": {"embeddingTopK": 5, "voteTopN": 0},
 "vote": {"matcher": "bf", "ratio": 0.8, "lshTables": 12, "lshKeySize": 20, "lshProbes": 2,
          "kdTrees": 4, "checks": 64},
 "match": {"ratio": 0.8},
 "ransac": {"model": "homography", "method": "ransac", "threshold": 6.0, "maxIters": 2000,
            "confidence": 0.995, "minAreaRatio": 0.25, "maxAreaRatio": 4.0},
 "fusion": {"weight": 0.1, "minInliers": 8, "fullInliers": 30, "penalty": 0.0,
            "baseline": "none", "reorder": true},
 "gate": {"belowAccept": false, "sources": null}
}
```

A block or a key left out takes the value shown; a misspelled key is an error. The module
docstring of `cardvision/geometric/config.py` defines each one. Two that need a word here:
`features.mask` lists rectangles, as fractions of a card image, from which no keypoint is
taken (a watermark printed over every image of a catalog, which a real card does not carry);
`fusion.baseline` `median` subtracts the median inlier count of a crop's candidates before
fusing, since the cards of one game share a frame and printed symbols that give every
candidate some inliers. `candidates.embeddingTopK` counts card ids: printings of one name
count one each, even under the default identity rule. The vote's ratio test is waived when a
keypoint's two nearest neighbours are of one card, one identity or one image. The seed is given
to OpenCV's random number generator before each crop and before the vote's approximate matcher
is trained, so a crop gives the same answer every time with the same index and OpenCV build
(version and platform: the arm64 and x86-64 builds of one version can resize differently, and
the version warning below does not catch that); the RANSAC fits use OpenCV's own fixed-seed
generator. Across OpenCV versions or builds, expect the
same rates but not the same per-crop decisions: a fit often chooses between near-equal consensus
sets, so a crop near the inlier floor can fall either way. Compare stage settings by their rates
over many crops (`cardvision evaluate compare`), never by individual crops.

**The descriptor index.** `cardvision build-features` computes every card's keypoints once
and writes them beside the bank:

```
cardvision build-features --config geometric.json --catalog catalog.json --art FOLDER \
    --bank bank.json --pin
```

It is one JSON document in the same canonical form as the bank, so the same images and
settings give the same bytes. `--pin` writes the index's path and SHA-256 into the settings
file; the stage refuses an index whose bytes do not have that hash, or that was built with
other `features` settings. `--base OLD` extends an older index with new cards instead of
building it again (below, "Adding cards without changing the old shards").

**An index serves one bank.** Every card of the bank must be in the index, and where the bank's
row records its image (`artV`) the index's entry must record the same one. Then the bank is
served if it is the one the index records (same SHA-256), or if every row records its image (a
bank of another recognizer built from the same images, say). Anything else is refused: a card
the index lacks would never be verified, and a card whose image changed would be verified
against the wrong picture. `build-features --bank` holds to the same: it refuses a card whose
image is not the one the bank row records (refresh the bank first), and `--skip-missing-art`
cannot be used with `--bank`. So in `cardvision evaluate compare`, when the base
has `--geometric` and the candidate is another release or has another bank, say the
candidate's stage with `--other-geometric FILE`, or `--other-geometric none` to score it
without one. The format:

| Key | Meaning |
| --- | --- |
| `schemaVersion`, `kind` | `1`, `cardvision-geometric-index` |
| `game`, `locale` | From the catalog |
| `opencv` | The OpenCV version that took the keypoints; another may take slightly different ones. Each evaluation report records it as `indexOpencv` beside the running version, and `infer` and `evaluate` warn when the two differ |
| `features` | The settings block the keypoints were taken with, every key filled in |
| `descriptor` | `{"dtype": "uint8", "width": 32, "norm": "hamming"}` for ORB (AKAZE: width 61); `float32` and `l2` for SIFT |
| `bank` | `{"version", "sha256"}` of the bank it was built beside, or `null` |
| `cardCount`, `featureCount` | Cards, and keypoints over all cards |
| `cards` | One entry per card, in the bank's order: `cardId`; `artV`, the image it came from, as in the bank; `width` and `height` of the scaled image; `n` keypoints; `xy`, their positions as little-endian `float32` pairs, and `desc`, their descriptors, both base64 |

**The packed index, for a web page.** `cardvision pack-features --index bank.features.json
--out DIR [--config geometric.json]` repacks the index into `manifest.json` and eight shards,
`shard-0.bin` to `shard-7.bin`, and takes no keypoint again: every descriptor and position is
copied. With `--config` it refuses an index whose SHA-256 is not the one the settings file pins.
It unpacks what it wrote and refuses unless every descriptor and every position is identical to
the index's, and the same index always gives the same bytes. A shard holds the rows of whole
cards, the descriptors first (`rows * 32` bytes), then the positions (`rows * 2` little-endian
`float32` values, x then y); the shards in order hold the index's rows in order. The index
stores its positions as `float32` and the Python stage reads them as `float32`, so the packed
positions are the stage's own values, bit for bit. The manifest is canonical JSON:

| Key | Meaning |
| --- | --- |
| `schemaVersion`, `kind` | `1`, `geometric-index-packed` |
| `source.sha256` | SHA-256 of the index file it was packed from (the settings file's `index.sha256`) |
| `bank.sha256` | The bank the index records; a page uses the index only with that bank, and only if the index has an entry for every one of the bank's cards |
| `opencv`, `features` | As in the index |
| `cards` | In the index's order: `cardId`, `artV`, `width`, `height`, `n`, and where the rows are: `shard`, and `offset`, the card's first row inside that shard |
| `shards` | `path`, `sha256` and `rows` of each shard; a page checks every shard's hash each time it starts |

**Adding cards without changing the old shards.** A new card set would change every one of the
eight shards, so a page that keeps the index would download all of it again. Instead, extend
the index and its pack, as `build-bank --base` extends a bank:

```
cardvision build-features --config geometric.json --catalog catalog.json --art FOLDER \
    --bank new-bank.json --base old.features.json --out new.features.json
cardvision pack-features --index new.features.json --base SERIES/manifest-OLD.json \
    --out SERIES --manifest-name manifest-NEW.json
```

`build-features --base` copies every card of the old index unchanged and in its order, and takes
keypoints only for the new cards, after them, in the bank's order (or the catalog's, without
`--bank`). It refuses an old index built with other `features` settings, another OpenCV version,
or for another game or locale; an old card the bank (or, without a bank, the catalog) no longer
lists; and an old card whose image changed. It knows the image from the bank row's `artV`; where
the row records none, or without a bank, it reads the image at the art location and hashes it.
Build such an index again without `--base`. When the bank was extended with `build-bank --base`,
its new rows also come after the old ones, so on the same OpenCV build the extended index is byte
for byte the file a full build gives, and the stage's results are the same. The OpenCV version
string alone does not promise that: two builds of one version (an arm64 Mac and x86-64 Linux,
or other SIMD) can take different keypoints from the same image, so extend an index on the
machine and build it was made with. Without a bank, a new card listed among the old ones in the
catalog goes to the end instead of its place: the cards are the same and only the order
differs, which changes which of two equally near rows the vote gives a crop keypoint, so a vote
count can differ by a few.

`pack-features --base` keeps the old manifest's shards, byte for byte and at the same paths, and
deals only the new cards to new shards after them, each at most as large as the old manifest's
largest. Shards are named by their content, `shard-<16 hex digits of SHA-256>.bin`; the base's
must be too, so a series starts with a pack made with `--content-names` (which also leaves out
empty shards), and a pack with shards named by position cannot be extended. It refuses an index
that does not begin with the old manifest's cards unchanged, or that was taken with other
settings or another OpenCV version. The old shards are copied into `--out` when it is another
folder; `--manifest-name` names the new manifest, which may not replace the base's. The rows
keep their order, so a page assembles the same rows as from a pack in one step. The new manifest
names the new index and its bank; for the same cards with another bank (a retrained recognizer)
it names no new shard at all.

To let a page reuse the old shards, host a series in one folder that never moves, for example
`vision/geo/<series>/`, holding `manifest-<16 hex digits of the source SHA-256>.json` for each
pack and every shard beside them. Nothing there is ever overwritten; the folder only grows. The
page keeps shards by address, so it downloads only the new ones, and its cache keeps that
folder. When `--base` refuses, pack in one step with `--content-names` into a new series folder.
The manifest format is unchanged (`schemaVersion` 1): a page that loads a manifest today loads
an extended one.

**What it costs.** With the default ORB settings an index takes about 15 KB per card (300
keypoints of 32 bytes and two `float32` coordinates, in base64), so about 15 MB per thousand
cards. On the toy game, on an Apple-silicon laptop, verifying five candidates takes about
60 ms per crop with the `homography` model and about 4 ms with `affine`: almost all the time
is the RANSAC fit, and it grows with `embeddingTopK`.

The vote is the expensive option: it compares every keypoint of the crop with every keypoint
of the catalog, so its cost is the crop's keypoints times all the catalog's keypoints. On a
catalog of about 5,000 cards, with ORB at 160 px, the `affine` model and ten embedding
candidates, measured on an Apple-silicon laptop: the index takes about 15 KB per card (about
78 MB); the stage takes about 6.5 ms per crop without the vote, and about 0.25 s of wall time
per crop with the exhaustive (`bf`) vote, which keeps about 7 cores busy (the approximate
`flann` vote was slower there). On generated scenes of that catalog the stage without the vote
gave roughly half to two thirds of the gain the stage with the vote gave.

**In the browser runtime** (`browser/src/geometric/`) the stage is a port of one measured
configuration: ORB keypoints, the exhaustive vote, OpenCV's `affine` fit. It reads the same
settings file (the same defaults, checks and messages), takes the crop's keypoints, matches
and fits with OpenCV.js, runs the vote on WebGPU for every crop of a frame at once, and fuses
in Python's order of operations, so that for the same keypoints it gives the same candidates,
votes, matches and fused scores. The index is a repack of the pinned one, loaded after the
release. The stage is off, and the runtime gives exactly what it gives without it, where the
browser has no WebGPU, while the index loads, when the index does not serve the release's
bank, and for the rest of a session once it fails during a frame (that frame is answered
without it), once its GPU device is lost, or once it has taken more than 1.5 s of two frames in
a row.
A crop it verifies is answered on the fused scores and keeps the orientation the cosines
chose; the tracker is still given the cosine looks. Keypoints taken by another OpenCV build can differ slightly, as above.

**Python and the browser.** The port was checked against the Python stage with the One Piece
example's models and settings ([adapt-your-game.md](adapt-your-game.md#measured-on-another-game-the-one-piece-card-game)),
in Chrome with WebGPU, on development data only (394 generated scenes and the 23 real
training frames; never the held-out frames), under a rule written before the run. The rates
matched. On the generated scenes, named right was 74.76 % in Python and 74.76 % in the browser
(difference +0.00 points, 95 % interval −0.33 to +0.34) and wrong of shown 3.07 % and 2.94 %
(−0.13 points, −0.50 to +0.20), within bars of −3.0 and +1.0 points; the stage's gain held in
the browser (named right 61.62 % to 74.76 %, +13.15 points, +11.35 to +15.10; wrong of shown
4.34 % to 2.94 %, −1.39 points, −2.22 to −0.59). On the real frames, named right was 94.08 %
on both sides, and wrong of shown 1.46 % in Python and 1.10 % in the browser. A stricter check
missed its bar: on faces whose grayscale input was byte-identical on both sides, the rule asked
for identical vote counts and identical matches on at least 95 % of faces, and they were
identical on 78.04 % and 91.17 %. The cause is ORB's keypoint angle, which differs by under
0.01 degrees between the native OpenCV build Python used and OpenCV.js and so flips a few descriptor bits
on about 1 % of keypoints; where every keypoint agreed, votes and matches agreed too. The final
answers on those faces were identical: 622 hover events, 0 disagreements. The One Piece
example turns the stage on in its browser extension by its maintainer's decision, with this
disclosed; [browser/README.md](../browser/README.md), "Python and the browser", has the
detail.

**Only the faces at the pointer.** In a browser session with a pointer (`geometricScope:
"focus"`, [browser/README.md](../browser/README.md)), the stage need not run on every face of
every analysis. It verifies the faces whose box holds the pointer and the faces linked to them by
overlaps of the suppression's IoU (0.3) or more, so that the suppression, which runs on the
scores after the stage, sees the same scores for the boxes that compete at the pointer as it
does when every face is verified. The tilted retry, if a release has one, takes every
not-yet-accepted face of that group without its per-frame cap, so the answer at the pointer is
the one a full analysis gives with no cap. The other faces the stage applies to are left unnamed
on that analysis instead of being named by the embedding alone; the hover layer draws nothing for
them, and the track layer behaves as in a full analysis. Nothing is named at a point whose
overlapping faces include one that was not verified, and a held tooltip ends there, so the card
beneath an unverified neighbour never shows in its place. The `others` boxes that come with a
shown card are those of a full analysis when no face is unverified, and, when some are unverified,
every face of their overlap groups. This changes how much work one analysis does and which faces it names, not what the
stage computes for a face; the Python package's `evaluate` still verifies every face, so replay
results do not move.

**When it helps, and when it does not.** It helps where a crop is large enough to show
detail and the recognizer's mistakes are near misses among its first few cards. It cannot
help a crop too small or blurred to give keypoints, or a card whose right answer is not among
the candidates. Measure it like any other change, with `cardvision evaluate compare
--other-geometric geometric.json` against the same configuration without it, under a rule
written down first, and choose its settings on data you do not test on
([method.md](method.md)).

## The release document

Module: `cardvision/bank/release.py`.

A detector, a recognizer, a bank, identity groups, a catalog and a handful of thresholds
only mean something together. Accuracy is measured for one exact combination. A **release**
names the combination: one JSON document that points at each file with its SHA-256 and size,
and writes down every setting that is not a file (the detector's decode, the crop
preprocessing, the accept rule, the hover rule, the runtime settings). Its `id` is the first
16 hex digits of the SHA-256 of its own content. One block is optional: `tiltedRetry` turns on
the tilted retry ([its section](#the-tilted-retry)). `cardvision build-release` writes it when
the `--settings` file has a `tiltedRetry` key; the keys it gives replace the defaults, so
`{"tiltedRetry": {}}` gives all of them. A runtime older than 0.8.0 refuses a release with the
block, rather than run it without the retry.

A release is all or nothing. `cardvision verify-release` returns every reason a release
cannot be used, and any reason at all means it must not be. There is no partial load and no
fallback to another file. When a release passes, the command also prints how many bank rows
record their source image. A release does not require that they do.

**Portable Game Packs (`tabletopcv-pack.json` v1):** When a game runs on the shared universal
`v0.20` models, you do not need to distribute `.onnx` weights inside every game bundle.
`tabletopcv pack build` packages only your `catalog.json`, `bank.bin`, and optional
`spatial.bin` into a flat, SHA-256-verified `tabletopcv-pack.json` v1 manifest
([pack-spec.md](pack-spec.md)) ready for `tabletopcv pack verify`, `@tabletopcv/core`, and the
built-in Chrome extension (`extension/`).

## Where the files come from

```mermaid
flowchart LR
    subgraph TRAIN["Optional fine-tuning (universal v0.20 weights ship ready)"]
        LAB["Labeled frames<br/>label manifest"]
        GEN["Generated scenes<br/>make-composites"]
        TD["train-detector"]
        TR["train-recognizer"]
        LAB --> TD
        GEN --> TD
        LAB --> TR
        GEN --> TR
        TD --> EXD["export detector"]
        TR --> EXR["export recognizer"]
    end
    CAT["catalog.json"] --> BB["build-bank"]
    ART["Card images"] --> BB
    ART --> TR
    EXD --> DET["quad detector .onnx"]
    EXR --> RECO["DINOv2-S spatial .onnx"]
    RECO --> BB
    BB --> BANK["bank.bin +<br/>identity groups"]
    BANK --> BS["build-spatial"]
    ART --> BS
    BS --> SPAT["spatial.bin v2"]
    ACC["accept.json"] --> BR["build-release"]
    DET --> BR
    RECO --> BR
    BANK --> BR
    CAT --> BR
    BR --> REL["release.json:<br/>pinned by SHA-256"]
    REL --> VR["verify-release"]
    REL --> INF["tabletopcv infer<br/>(+ --board-graph)"]
    REL --> WEB["@tabletopcv/core"]
    REL --> PK["pack build"]
    SPAT --> PK
    PK --> PACK["tabletopcv-pack.json v1"]
    PACK --> EXT["Chrome extension (extension/)"]
    ART -.-> BF["Legacy: build-features<br/>& pack-features (ORB)"]
    BF -.-> WEB
```

**How to read it.** Each box with a command's name is a `tabletopcv` / `cardvision`
subcommand; dashed arrows mark the legacy OpenCV geometric path.

- **Training** is optional: the universal `v0.20.0` models work zero-shot across TCGs. When
  you do fine-tune, trainers read labeled frames (a label manifest) and generated scenes from
  `make-composites`, and `cardvision export` writes ONNX files.
- **The bank and spatial index** are built from the catalog, clean card images, and the
  recognizer (`build-bank` + `build-spatial`), needing zero gameplay labels.
- **The release and Game Pack.** `build-release` pins models, bank, identity groups, catalog,
  and accept rule into `release.json` (`verify-release` checks every hash). `tabletopcv pack
  build` packages the data-only files (`catalog.json`, `bank.bin`, optional `spatial.bin`) into
  a portable `tabletopcv-pack.json` v1 pack for the Chrome extension (`extension/`) and
  `@tabletopcv/core`.
- **Legacy geometric stage** (`build-features` / `pack-features`) remains available for `v0.1.0`
  MobileNet releases.

## Where it runs

The tools here run the models in Python with ONNX Runtime on the CPU. They are the reference:
`cardvision infer` prints, for each frame, every box with its class, score, name, and the
numbers behind the decision, and `cardvision infer --board-graph` adds Layer-2 persistent
tabletop tracks (`cardvision/infer/board_graph.py`) with `Hyb_Pow3` quality-weighted temporal
pooling and ambiguity-gated soft priors.

**The browser runtime is in `browser/` (published on npm as `@tabletopcv/core`).** It loads
the same release or Game Pack v1 manifest on ONNX Runtime Web (WebGPU with automatic CPU
WebAssembly fallback) and powers <https://tabletop.cv/demo/>, the built-in BYO-Pack Chrome
extension (`extension/`), and products such as RiftSight, Kenbunshoku, and DuelSight. It adds
what interactive players and broadcast tools need:

- **When a frame is analyzed.** Only around pointer activity: at a fast cadence for ten seconds
  after the pointer last moved over the picture (every 2 s while it rests where the newest look
  found no card), at a slow cadence while it rests on a card that is being shown (not at all under
  a reading hold), and not at all otherwise. A pointer that moves over a picture whose newest
  result is stale asks for an analysis at once. In pointer mode a still picture is analyzed once
  (twice in focus scope with a ready stage: a focus look, then a full pass), and its repeats reuse
  that analysis.
- **Layout registration.** For a product that already knows the board from another source, the
  runtime can find where that board sits in the picture from the cards it names, and say when
  the placement can be trusted ([browser/README.md](../browser/README.md#layout-registration)).
- **What may still be shown.** A result from before a seek or a cut is dropped, and so is one
  whose frame is further from the picture on screen than the release's `hover.maxAgeMs` of
  video time.
- **Tracks.** Beside the hover layer, which answers from one frame, a tracker follows each
  card across frames and reads its identity from the mean of the embeddings of its last five
  detections. That layer is shown only after three analyzed frames in a row recognized a
  card, and is for steady outlines; a tooltip never waits for it. It stops being shown after
  three analyzed frames in a row that recognized none, and a track is dropped after three
  analyzed frames in a row without a matching detection. The browser extension this runtime
  came from also uses a small scene classifier to decide when ambient outlines are drawn: the
  board classifier described in [what-we-tried.md](what-we-tried.md), which is not part of
  this repository, and tooltips do not depend on it.

A session on a `<video>` or image element reports, for a pointer position, the name, card id
and box that would be shown, or nothing. It draws nothing itself.

To look at it, write a toy release with stand-in models (they have no skill: the detector
returns the boxes of the cards in `table.png` whatever the image) and serve the demo page.
`$WORK` is a folder of yours outside the repository:

```
python tests/test_browser_fixtures.py --demo "$WORK/demo"
cd browser
npm ci
npm run demo -- --release "$WORK/demo/release"
```

```
wrote $WORK/demo/release/release.json, $WORK/demo/art and $WORK/demo/table.png
the cards on the table: Amber Circle, Coral Triangle, Azure Circle, Slate Stripes, Amber Stripes, and a card back
for the scoring page: $WORK/demo/table.webm and $WORK/demo/labels/table.manifest.jsonl (3 rows)
added 57 packages, and audited 58 packages in 1s
dist/cardvision.js 892 KB, dist/worker.js 878 KB, dist/demo/demo.js 39 KB, dist/demo/score.js 28 KB, 8 ONNX Runtime files copied
demo: http://127.0.0.1:8765/
scoring page: http://127.0.0.1:8765/score.html
release folder: $WORK/demo/release (served at /release/)
```

Open the address and drop `$WORK/demo/table.png` on the page, or choose it with the page's
button. With the pointer on the first card the page outlines it and shows `Amber Circle`; on
the card back it shows nothing.

The demo page shows a video or image file from your disk and the card under the pointer.
**It is a way to look at the pipeline on a local file. It is not a browser extension and it
does not attach to any website.** [browser/README.md](../browser/README.md) has the steps and
the API.

**Where Python and the browser runtime differ.** `tests/test_browser_agreement.py` runs both
on the same generated frames and requires the same boxes, the same decisions and the same card
under every pointer position of a grid. What is known not to match bit for bit:

- Scores agree to about five decimals, not to the last bit: the two ONNX Runtime builds and the
  two dot products round differently. The test's detector scores are equal to the last bit only
  because its stand-in detector returns fixed rows; with real weights they agree to about
  0.00001 too, and what must match is the boxes found, their classes, the names and the
  decisions.
- A picture outside the analysis width is resized by Pillow here and by the browser's canvas
  there, and a video is decoded by OpenCV here and by the browser there. Those pixels are not
  the same. The scoring page of `browser/` measures the runtime on the browser's own pixels:
  see [method.md](method.md), "Scoring the browser runtime on a video file".

## What `cardvision infer` prints

One JSON object per frame on standard output. Progress and warnings go to standard error.

| Field | Meaning |
| --- | --- |
| `source`, `frame`, `t` | The file, the frame's name, and a time in seconds at which the frame is on screen in its video: halfway between the frame's own timestamp and the next frame's (0 for an image) |
| `frameW`, `frameH` | The frame's size |
| `analysisW`, `analysisH` | The size the detector analyzed |
| `boxes` | The cards, best detector score first |

Each box:

| Field | Meaning |
| --- | --- |
| `i` | Its position in the list |
| `box` | `[x, y, width, height]`: the top-left corner and the size, in pixels of the original frame (`frameW` by `frameH`, not the analyzed size), clipped to the frame, to three decimals |
| `score` | The detector's score |
| `class` | `face` or `back` |

A face also has:

| Field | Meaning |
| --- | --- |
| `outcome` | `named` or `nothing` |
| `name`, `cardId` | The card named, or `null` |
| `topId`, `topName` | The best bank row, accepted or not |
| `similarity`, `margin` | The chosen look's score and margin |
| `look`, `retried` | The orientation used, and whether the turned looks were computed |
| `tauPassed`, `accepted` | Whether the score reached `tau`, and whether the rule passed |

With the geometric stage (`--geometric`), `topId`, `similarity`, `margin` and the outcome are
those of the fused scores (so `similarity` can exceed 1), and a face also has `geometric`: `before`, the `topId`,
`similarity`, `margin` and `accepted` the recognizer would have reported without the stage,
and `candidates`, each verified card with its `cosine`, `foundBy` (`embedding`, `vote` or
`both`), `votes`, `matches`, `inliers`, `evidence` and `fused` score.

**On standard error**, the last line counts the run: frames, faces, backs and cards named.
When the detector keeps no box in some frames, lines before it say how many frames, the
detector's score threshold, and for each of the first few such frames the highest score the
detector gave anything in it, before the threshold. A frame whose boxes were all dropped for
being too small to read (see [what happens to a box](#2-the-detector)) is said so instead. These
lines are not part of the JSON.
