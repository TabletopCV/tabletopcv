<!-- SPDX-License-Identifier: Apache-2.0 -->

# Start here

TabletopCV finds trading cards in a video frame and names them using shared universal
zero-shot models (`v0.24.0`), so viewers can hover cards on YouTube and Twitch or build
local overlays and VOD tools for any TCG without training from scratch. Pick the line that
fits you.

## Where to go

1. **Just curious?** Open [Studio](https://tabletop.cv/studio/) or browse
   [Game Packs](https://tabletop.cv/packs/): nothing to install. Play a recorded sample match,
   drop a clip or photo, point a webcam at your table, or load a local pack folder. The models
   run locally in your browser.
2. **Want live OBS overlays or a local HTTP API?** Run [`tabletopcv bridge`](bridge.md) for a
   transparent OBS Browser Source (`/overlay`) and live producer desk (`/desk`), or run
   [`tabletopcv serve`](serve.md) for a local REST & OpenAPI 3.1 server (`POST /v1/recognize`,
   `POST /v1/timeline`) with zero cloud fees.
3. **You have a list of your game's cards, such as a spreadsheet, and their images?** Put them
   and a video in `my-game` in your Downloads folder (`cards.csv`, `images/`, `video.mp4`);
   then three lines, after the two folders, take you to card names, a report, and a ready-to-import
   `tabletopcv-pack.json` v1 pack ([Your game](your-game.md) has the details and the steps
   behind them). Run them from the repository's folder, once the [quickstart](quickstart.md)'s
   steps 0 and 1 have installed it (`tabletopcv` is the primary command name; `cardvision`
   remains an identical alias):

   ```
   . .venv/bin/activate
   export GAME="$HOME/Downloads/my-game"
   export WEIGHTS="$HOME/Downloads/tabletopcv-weights"
   tabletopcv fetch-weights --out "$WEIGHTS"
   tabletopcv try "$GAME/cards.csv" --images "$GAME/images" --video "$GAME/video.mp4" --weights "$WEIGHTS"
   open "$GAME/cardvision-try/report.html"
   ```

   A list with another name goes inside the quotes as it is: `"$GAME/My Cards.csv"`. If its
   image column names a folder (`HD/x.jpg`), keep that folder inside `images/`
   (`images/HD/x.jpg`). The [quickstart](quickstart.md) shows the tools on a toy game.
   Lost between steps? `tabletopcv next "$GAME"` says where you are and what to do next, with
   the command to paste.
4. **Names show on your video?** Package your game as a portable
   [Game Pack v1](pack-spec.md) (`tabletopcv pack build`) for the built-in TabletopCV Chrome
   extension (`extension/`), or build your own standalone browser extension:
   [Extension](extension.md).
5. **They don't, or too few?** Train both models for your game: [Train](train.md). Be ready for
   a GPU (a rented one will do), some labeling and about a weekend.
6. **You want numbers you can publish?** Calibrate, then score held-out recordings once:
   [Measure](measure.md).

A coding agent follows the same path in [AGENTS.md](../AGENTS.md). Building a web app, OBS
overlay, or VOD tool on `@tabletopcv/core`? [Stability](stability.md) says what is kept
stable.

## What you do

```mermaid
flowchart TD
    subgraph T0["Tier 0: Try"]
        A["Import your card list"] --> B["Build a bank with<br/>the released models"]
        B --> C["Run it on a video"]
        C --> D["Read the result"]
    end
    D --> E{"Names show?"}
    E -- "Yes" --> EXT["Extension: a browser<br/>extension viewers install"]
    subgraph T1["Tier 1: Train"]
        F["Generate training scenes"] --> H["Hold recordings out by a seeded<br/>shuffle (a fixed random split)"]
        H --> L["Label a sitting (one labeling<br/>session) of 10 to 15 frames"]
        L --> TR["Train both models"]
        TR --> DV["Check on the small<br/>development set"]
        DV -- "Improved: repeat" --> L
        DV -- "A sitting no longer helps" --> R["Build a bank and<br/>pin a release"]
        RULES["Rules for a sitting:<br/>many recordings and setups,<br/>1 to 3 frames per video"] -.- L
    end
    E -- "No, go on" --> F
    R --> EXT
    subgraph T2["Tier 2: Measure"]
        M1["Label a test set from<br/>recordings never used"] --> M2["Choose the accept rule<br/>before scoring"]
        M2 --> M3["Score the test set once"]
    end
    R --> M1
```

**How to read it.** Boxes are steps, the diamond a decision, a dashed line a note.

1. **Tier 0: Try.** `cardvision try` imports your card list, builds a bank from your card
   images with the released recognizer, runs the released models on a video and reports what
   they named. A laptop, no GPU.
2. **Names show?** If the cards you care about are named, go on to an extension. If not,
   tier 1 is the way forward.
3. **Tier 1: Train.** Generate training scenes from your card images. Before you train, split
   the recordings by a seeded shuffle (a fixed random split, so that no one picks the test
   videos): one you train on can never measure anything again. Label a sitting (one labeling
   session) of 10 to 15 frames, train both models, check them on frames you do not train on,
   and repeat while it helps. Then pin a release: one document that fixes the models, bank,
   catalog and accept rule together.
4. **Extension.** Load your `tabletopcv-pack.json` v1 pack directly into the built-in
   TabletopCV Chrome extension (`extension/`), or build a dedicated extension for your game
   ([Extension](extension.md)).
5. **Tier 2: Measure** (once per decision). Label a separate test set from recordings never
   used for training or development. Settle the accept rule (`tau`, `delta`) on other
   recordings before you score. Then score the test set once, and report those figures.

## What you need

| What | For |
| --- | --- |
| macOS, Linux, or Ubuntu under WSL 2 on Windows | Everything. A native Windows shell is not supported ([quickstart](quickstart.md), "Which computer?") |
| Python 3.11, 3.12, 3.13 or 3.14 | Everything |
| Node 22 or later. On macOS: the installer from <https://nodejs.org>, or `brew install node` | The demo page, and an extension |
| A GPU | Train only. Nothing before it needs one |

## Your work folders

Everything you make stays outside the repository: images, videos and model files never go
into it. The pages use three folders in your Downloads folder, where you can find them:

| Folder | Holds | Set by |
| --- | --- | --- |
| `$WORK`, `cardvision-toy` | The toy game and what the toy steps write | The [quickstart](quickstart.md), [Train](train.md) and [Measure](measure.md) |
| `$GAME`, `my-game` | Your card list, images and video, and what the steps write for your game | [Your game](your-game.md) |
| `$WEIGHTS`, `cardvision-weights` | The released models | [Your game](your-game.md), "The three lines" ([Getting the released weights](release-files.md)) |

A new terminal forgets these variables and the virtual environment: from the repository's folder,
run `. .venv/bin/activate` and paste the page's `export` lines again.

## Prefer to watch?

Six walkthrough videos follow the same steps on the toy game, in
[one playlist](https://www.youtube.com/playlist?list=PLMxsDo8Cxri0):

- [The big picture](https://www.youtube.com/watch?v=4iPA6dzdODM)
- [Try the toy game: quickstart and demo page](https://www.youtube.com/watch?v=Xq8Dwal1f6E)
- [Label frames with the labeling tool](https://www.youtube.com/watch?v=eL0gChfpS_w)
- [Train for your game](https://www.youtube.com/watch?v=pu6TV2CmvwM)
- [Measure it](https://www.youtube.com/watch?v=sznZuj5Z6Uw)
- [Make it yours: your own browser extension](https://www.youtube.com/watch?v=tRTTq4P3sRU)

How the pipeline works, frame by frame, is in [how it works](how-it-works.md). Every other
page is listed in the [reference](reference.md).
