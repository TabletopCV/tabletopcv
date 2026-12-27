# SPDX-License-Identifier: Apache-2.0
"""Draw a toy card game: 20 card images made of plain shapes, colors and text, plus a catalog.

The tests need card images, and no real game's art belongs in this repository, so the images
are generated. The drawing is deterministic: the same call always gives the same pixels.

Two styles are supported:
- ``"simple"`` (default): plain geometric shapes used by the stand-in unit tests and calibration
  fixtures.
- ``"tcg"``: 2x-supersampled asymmetric TCG card faces (border, frame, cost orb, header,
  painterly wave + deterministic triangles + emblem, parchment rules box, footer) so universal
  card detectors classify every card cleanly as a face.

Run it to look at the result::

    python tests/toy_game.py OUT_DIR [--style simple|tcg]

which writes ``OUT_DIR/catalog.json`` and ``OUT_DIR/art/<id>.png``.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PORTRAIT = (240, 336)  # width, height
LANDSCAPE = (336, 240)

_COLORS = {
    "Amber": (232, 163, 23),
    "Azure": (38, 132, 214),
    "Coral": (240, 108, 92),
    "Jade": (46, 160, 110),
    "Plum": (126, 62, 150),
    "Slate": (92, 104, 122),
}
_TCG_COLORS = {
    **_COLORS,
    "Slate": (112, 130, 158),
}
_SHAPES = ("Circle", "Square", "Triangle", "Diamond", "Stripes", "Ring")

# (id, name, kind, printingOf). Eighteen base cards and two alternate printings: one with a
# letter suffix and one with promotional numbering, each sharing its base card's name.
_BASE = [
    (f"TOY-{number:03d}", f"{color} {shape}", kind)
    for number, (color, shape, kind) in enumerate(
        [
            ("Amber", "Circle", "unit"), ("Azure", "Square", "unit"), ("Coral", "Triangle", "unit"),
            ("Jade", "Diamond", "unit"), ("Plum", "Stripes", "unit"), ("Slate", "Ring", "unit"),
            ("Azure", "Circle", "unit"), ("Coral", "Square", "unit"), ("Jade", "Triangle", "unit"),
            ("Plum", "Diamond", "unit"), ("Slate", "Stripes", "unit"), ("Amber", "Ring", "unit"),
            ("Coral", "Circle", "spell"), ("Jade", "Square", "spell"), ("Plum", "Triangle", "spell"),
            ("Slate", "Diamond", "spell"), ("Amber", "Stripes", "site"), ("Azure", "Ring", "site"),
        ],
        start=1,
    )
]
CARDS: list[tuple[str, str, str, str | None]] = [
    *[(card_id, name, kind, None) for card_id, name, kind in _BASE],
    ("TOY-003A", "Coral Triangle", "unit", "TOY-003"),
    ("TOY-P01", "Plum Diamond", "unit", "TOY-010"),
]

KINDS = {
    "landscape": ["site"],
    "foilProbability": {"unit": 0.1, "spell": 0.0},
    "boost": {"shareKind": "site", "share": 0.1},
}


def _shade(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return tuple(max(0, min(255, round(channel * factor))) for channel in color)


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _draw_shape(draw: ImageDraw.ImageDraw, shape: str, box: tuple[int, int, int, int], fill, outline) -> None:
    left, top, right, bottom = box
    cx, cy = (left + right) // 2, (top + bottom) // 2
    if shape == "Circle":
        draw.ellipse(box, fill=fill, outline=outline, width=4)
    elif shape == "Square":
        draw.rectangle(box, fill=fill, outline=outline, width=4)
    elif shape == "Triangle":
        draw.polygon([(cx, top), (right, bottom), (left, bottom)], fill=fill, outline=outline)
    elif shape == "Diamond":
        draw.polygon([(cx, top), (right, cy), (cx, bottom), (left, cy)], fill=fill, outline=outline)
    elif shape == "Stripes":
        step = max(6, (bottom - top) // 8)
        for index, y in enumerate(range(top, bottom, step)):
            draw.rectangle((left, y, right, min(bottom, y + step - 1)), fill=fill if index % 2 == 0 else outline)
    elif shape == "Ring":
        draw.ellipse(box, outline=fill, width=18)
        inset = 36
        draw.ellipse((left + inset, top + inset, right - inset, bottom - inset), outline=outline, width=6)
    else:
        raise ValueError(f"unknown shape {shape!r}")


def draw_card(card_id: str, name: str, kind: str, alternate: bool = False) -> Image.Image:
    """One card image. An alternate printing keeps the name and changes the look."""
    color_name, shape = name.split()
    color = _COLORS[color_name]
    width, height = LANDSCAPE if kind == "site" else PORTRAIT
    background = _shade(color, 0.35 if not alternate else 1.25)
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    # Frame, title bar and footer, like a card's layout.
    draw.rectangle((4, 4, width - 5, height - 5), outline=_shade(color, 1.4), width=6)
    draw.rectangle((14, 14, width - 15, 44), fill=_shade(color, 0.7))
    draw.text((20, 22), name, fill=(255, 255, 255), font=font)
    draw.rectangle((14, height - 40, width - 15, height - 15), fill=(24, 24, 28))
    draw.text((20, height - 34), f"{card_id}  {kind}", fill=(230, 230, 230), font=font)

    # The picture: one large shape, and a scatter of small blocks seeded by the card id so that
    # two cards with the same shape and color would still differ.
    margin = 40
    picture = (margin, 60, width - margin, height - 56)
    fill = color if not alternate else _shade(color, 0.5)
    _draw_shape(draw, shape, picture, fill, _shade(color, 1.5 if not alternate else 0.2))
    scatter = random.Random(card_id)
    for _ in range(14):
        x = scatter.randrange(18, width - 30)
        y = scatter.randrange(52, height - 56)
        size = scatter.randrange(4, 12)
        tone = scatter.choice([(255, 255, 255), (16, 16, 20), _shade(color, 1.6)])
        draw.rectangle((x, y, x + size, y + size), fill=tone)
    return image


def draw_tcg_card(card_id: str, name: str, kind: str, alternate: bool = False) -> Image.Image:
    """One 2x-supersampled asymmetric TCG card face (zero external assets/fonts).

    An alternate printing keeps the name and changes the frame tone and emblem palette.
    """
    color_name, shape = name.split()
    rgb = _TCG_COLORS[color_name]
    out_w, out_h = LANDSCAPE if kind == "site" else PORTRAIT
    w, h = out_w * 2, out_h * 2
    rng = random.Random(f"toy-v6-{card_id}")
    cost = (sum(ord(ch) for ch in card_id) % 5) + 1
    pwr = f"{cost * 1000}"

    img = Image.new("RGB", (w, h), (18, 16, 24))
    d = ImageDraw.Draw(img)

    # Outer cream TCG border + colored frame.
    d.rounded_rectangle([12, 12, w - 12, h - 12], radius=18, fill=(244, 240, 232), outline=(40, 38, 48), width=4)
    d.rounded_rectangle(
        [22, 22, w - 22, h - 22],
        radius=14,
        fill=_shade(rgb, 0.90 if not alternate else 0.45),
        outline=(28, 26, 36),
        width=3,
    )

    if w > h:
        ax0, ay0, ax1, ay1 = 34, 92, 404, h - 52
        tx0, ty0, tx1, ty1 = 418, 92, w - 34, h - 52
        d.rounded_rectangle([34, 32, w - 34, 82], radius=10, fill=(250, 248, 242), outline=(24, 22, 32), width=3)
        d.ellipse([28, 26, 86, 84], fill=_shade(rgb, 0.50), outline=(250, 248, 242), width=4)
        d.text((48, 36), str(cost), fill=(255, 255, 255), font=_font(32))
        d.text((98, 42), name, fill=(20, 18, 27), font=_font(28))
        d.text((w - 118, 44), "SITE", fill=(138, 32, 42), font=_font(26))
    else:
        ax0, ay0, ax1, ay1 = 34, 96, w - 34, 412
        tx0, ty0, tx1, ty1 = 34, 424, w - 34, h - 52
        d.rounded_rectangle([34, 32, w - 34, 86], radius=10, fill=(250, 248, 242), outline=(24, 22, 32), width=3)
        d.ellipse([28, 26, 88, 86], fill=_shade(rgb, 0.50), outline=(250, 248, 242), width=4)
        d.text((48, 36), str(cost), fill=(255, 255, 255), font=_font(34))
        d.text((100, 44), name, fill=(20, 18, 27), font=_font(28))
        d.text((w - 122, 46), pwr, fill=(138, 32, 42), font=_font(26))

    # High-entropy painterly procedural backdrop inside art box.
    aw, ah = ax1 - ax0, ay1 - ay0
    seed_num = sum(ord(ch) * (idx + 3) for idx, ch in enumerate(card_id)) + 37
    yy, xx = np.mgrid[0:ah, 0:aw]
    wave = (
        np.sin(xx * 0.035 + seed_num * 0.13) * np.cos(yy * 0.031 - seed_num * 0.09)
        + 0.5 * np.sin((xx + yy) * 0.065 + seed_num * 0.21)
        + 0.35 * np.cos((xx - yy) * 0.11)
    )
    wave = (wave - wave.min()) / (wave.max() - wave.min() + 1e-6)
    art_arr = np.zeros((ah, aw, 3), dtype=np.float32)
    c_dark, c_mid, c_hi = np.array(_shade(rgb, 0.22)), np.array(rgb), np.array([255, 248, 228])
    for ch_i in range(3):
        art_arr[:, :, ch_i] = np.where(
            wave < 0.6,
            c_dark[ch_i] + (c_mid[ch_i] - c_dark[ch_i]) * (wave / 0.6),
            c_mid[ch_i] + (c_hi[ch_i] - c_mid[ch_i]) * ((wave - 0.6) / 0.4),
        )
    art_arr += np.random.default_rng(seed_num).normal(0, 12, (ah, aw, 3))
    art_im = Image.fromarray(np.clip(art_arr, 0, 255).astype(np.uint8), "RGB")
    ad = ImageDraw.Draw(art_im)
    for _ in range(34):
        pts = [(rng.randrange(0, aw), rng.randrange(0, ah)) for _ in range(3)]
        ad.polygon(
            pts,
            fill=_shade(rgb, rng.uniform(0.30, 1.58)),
            outline=(255, 255, 255) if rng.random() > 0.66 else None,
        )

    # Bold high-contrast foreground emblem with subtle offset shadow.
    cx, cy = aw // 2 + rng.randrange(-24, 25), ah // 2 + rng.randrange(-10, 11)
    r = min(aw, ah) // 3
    efill = _shade(rgb, 1.22 if not alternate else 0.48)
    ifill = (255, 250, 235) if not alternate else _shade(rgb, 1.45)
    if shape == "Circle":
        ad.ellipse([cx - r + 8, cy - r + 8, cx + r + 8, cy + r + 8], fill=(20, 18, 27))
        ad.ellipse([cx - r, cy - r, cx + r, cy + r], fill=efill, outline=(20, 18, 27), width=9)
        ad.ellipse([cx - r + 20, cy - r + 20, cx + r - 20, cy + r - 20], fill=ifill, outline=_shade(rgb, 0.45), width=5)
    elif shape == "Square":
        ad.rectangle([cx - r + 8, cy - r + 8, cx + r + 8, cy + r + 8], fill=(20, 18, 27))
        ad.rectangle([cx - r, cy - r, cx + r, cy + r], fill=efill, outline=(20, 18, 27), width=9)
        ad.rectangle([cx - r + 22, cy - r + 22, cx + r - 22, cy + r - 22], fill=ifill, outline=_shade(rgb, 0.45), width=5)
    elif shape == "Triangle":
        ad.polygon([(cx + 8, cy - r - 2), (cx + r + 18, cy + r + 8), (cx - r - 2, cy + r + 8)], fill=(20, 18, 27))
        ad.polygon([(cx, cy - r - 10), (cx + r + 10, cy + r), (cx - r - 10, cy + r)], fill=efill, outline=(20, 18, 27), width=9)
        ad.polygon([(cx, cy - r + 20), (cx + r - 18, cy + r - 18), (cx - r + 18, cy + r - 18)], fill=ifill)
    elif shape == "Diamond":
        ad.polygon([(cx + 8, cy - r - 4), (cx + r + 8, cy + 8), (cx + 8, cy + r + 20), (cx - r + 8, cy + 8)], fill=(20, 18, 27))
        ad.polygon([(cx, cy - r - 12), (cx + r, cy), (cx, cy + r + 12), (cx - r, cy)], fill=efill, outline=(20, 18, 27), width=9)
        ad.polygon([(cx, cy - r + 22), (cx + r - 22, cy), (cx, cy + r - 22), (cx - r + 22, cy)], fill=ifill)
    elif shape == "Stripes":
        step = max(44, (ah - 56) // 5)
        for j in range(5):
            sy = 26 + j * step
            ad.rounded_rectangle(
                [30 + j * 8, sy, aw - 30 - (4 - j) * 8, sy + 26],
                radius=8,
                fill=efill if j % 2 == 0 else ifill,
                outline=(20, 18, 27),
                width=5,
            )
    elif shape == "Ring":
        ad.ellipse([cx - r, cy - r, cx + r, cy + r], outline=ifill, width=26)
        ad.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(20, 18, 27), width=6)
        ad.ellipse([cx - 30, cy - 30, cx + 30, cy + 30], fill=efill, outline=(20, 18, 27), width=5)
    else:
        raise ValueError(f"unknown shape {shape!r}")

    img.paste(art_im, (ax0, ay0))
    d.rectangle([ax0, ay0, ax1, ay1], outline=(24, 22, 32), width=4)

    # Dense high-contrast parchment rules text box.
    d.rounded_rectangle([tx0, ty0, tx1, ty1], radius=10, fill=(252, 250, 244), outline=(24, 22, 32), width=3)
    d.rounded_rectangle([tx0 + 12, ty0 + 12, tx0 + 150, ty0 + 44], radius=7, fill=_shade(rgb, 0.62))
    d.text((tx0 + 22, ty0 + 16), "[On Play]", fill=(255, 255, 255), font=_font(20))
    if w < h:
        d.text((tx0 + 162, ty0 + 16), f"{kind.upper()} · {color_name}", fill=(40, 36, 52), font=_font(20))
        rules = [
            "Draw 1 card, then reveal the top card",
            f"of your deck. If it shares {color_name}",
            "affinity, add it to hand and gain +1000",
            "power until end of your opponent's turn.",
            "[Activate: Main] Rest this card: draw 1.",
        ]
        for li, ln in enumerate(rules):
            d.text((tx0 + 16, ty0 + 54 + li * 27), ln, fill=(22, 20, 28), font=_font(18))
    else:
        rules = [
            f"SITE · {color_name}",
            "Units here gain",
            "+1000 power.",
            "[Main] Rest this",
            "site: draw 1 card,",
            "then discard 1.",
            "Trigger: Active.",
        ]
        for li, ln in enumerate(rules):
            d.text((tx0 + 14, ty0 + 56 + li * 35), ln, fill=(22, 20, 28), font=_font(20))

    d.text((38, h - 45), f"{card_id}  R   TABLETOPCV TOY DEMO", fill=(252, 250, 244), font=_font(18))
    return img.resize((out_w, out_h), Image.Resampling.LANCZOS)


def catalog_document() -> dict:
    """The toy game's catalog, with ``art`` given as file names."""
    return {
        "game": "toy",
        "locale": "en",
        "cards": [
            {"id": card_id, "name": name, "kind": kind, "printingOf": printing_of, "art": f"{card_id}.png"}
            for card_id, name, kind, printing_of in CARDS
        ],
        "kinds": KINDS,
    }


def write_toy_game(out_dir: str | Path, *, style: str = "simple") -> tuple[Path, Path]:
    """Write the catalog and the card images. Returns ``(catalog path, art folder)``.

    ``style="simple"`` writes the plain shapes used by the unit-test suite; ``style="tcg"``
    writes the 2x-supersampled asymmetric TCG faces used by the real-weights extension demo.
    """
    if style == "simple":
        renderer = draw_card
    elif style == "tcg":
        renderer = draw_tcg_card
    else:
        raise ValueError(f"unknown style {style!r}; expected 'simple' or 'tcg'")
    out_dir = Path(out_dir)
    art_dir = out_dir / "art"
    art_dir.mkdir(parents=True, exist_ok=True)
    for card_id, name, kind, printing_of in CARDS:
        renderer(card_id, name, kind, alternate=printing_of is not None).save(art_dir / f"{card_id}.png")
    catalog_path = out_dir / "catalog.json"
    catalog_path.write_text(json.dumps(catalog_document(), indent=2) + "\n", encoding="utf-8")
    return catalog_path, art_dir


if __name__ == "__main__":
    args = sys.argv[1:]
    style = "simple"
    if len(args) == 3 and args[1] == "--style":
        out_arg, style = args[0], args[2]
    elif len(args) == 1 and not args[0].startswith("-"):
        out_arg = args[0]
    else:
        sys.exit("usage: python tests/toy_game.py OUT_DIR [--style simple|tcg]")
    path, folder = write_toy_game(out_arg, style=style)
    print(f"wrote {path} and {len(CARDS)} images in {folder}")
