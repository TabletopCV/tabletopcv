# SPDX-License-Identifier: Apache-2.0
"""Optional ``externalIds`` across catalog parsing, check-catalog, import-catalog, and Pack v1 validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from cardvision import cli
from cardvision.core.catalog import (
    EXTERNAL_ID_MAX_KEYS,
    EXTERNAL_ID_MAX_VALUE_LENGTH,
    CatalogError,
    load_catalog,
    parse_catalog,
)
from cardvision.import_catalog import ImportOptions, import_catalog
from cardvision.pack.schema import validate_pack_catalog


def _base_doc(cards: list[dict] | None = None) -> dict:
    return {
        "game": "demo",
        "locale": "en",
        "cards": cards
        if cards is not None
        else [
            {
                "id": "C-001",
                "name": "Alpha",
                "art": "c1.png",
                "externalIds": {"scryfallId": "e8d3e4f1-1234-5678-9abc-def012345678", "tcgplayerId": "12345"},
            },
            {"id": "C-002", "name": "Beta", "art": None},
        ],
    }


def test_parse_catalog_accepts_optional_external_ids_and_is_backwards_compatible() -> None:
    cat = parse_catalog(_base_doc())
    assert cat.card("C-001").external_ids == {
        "scryfallId": "e8d3e4f1-1234-5678-9abc-def012345678",
        "tcgplayerId": "12345",
    }
    assert cat.card("C-002").external_ids == {}


@pytest.mark.parametrize(
    ("bad_ext", "match"),
    [
        (["not", "a", "dict"], "JSON object"),
        ({"bad key": "123"}, "externalIds key"),
        ({"__proto__": "123"}, "externalIds key"),
        ({"constructor": "123"}, "externalIds key"),
        ({"prototype": "123"}, "externalIds key"),
        ({"1startsWithDigit": "123"}, "externalIds key"),
        ({"a" * 33: "123"}, "externalIds key"),
        ({"tcgplayerId": 12345}, "non-empty string"),
        ({"tcgplayerId": ""}, "non-empty string"),
        ({"tcgplayerId": " 12345 "}, "whitespace"),
        ({"tcgplayerId": "x" * (EXTERNAL_ID_MAX_VALUE_LENGTH + 1)}, "maximum length"),
        ({"tcgplayerId": "123\x0045"}, "control or bidi"),
        ({"tcgplayerId": "123\u202e45"}, "control or bidi"),
        ({f"k{i}": str(i) for i in range(EXTERNAL_ID_MAX_KEYS + 1)}, "at most"),
    ],
)
def test_parse_catalog_rejects_invalid_external_ids(bad_ext: object, match: str) -> None:
    doc = _base_doc([{"id": "C-001", "name": "Alpha", "art": None, "externalIds": bad_ext}])
    with pytest.raises(CatalogError, match=match):
        parse_catalog(doc)


def test_pack_catalog_validation_checks_external_ids_xss_and_allows_clean() -> None:
    clean_bytes = json.dumps(_base_doc()).encode("utf-8")
    clean_ref = {
        "path": "catalog.json",
        "sha256": hashlib.sha256(clean_bytes).hexdigest(),
        "bytes": len(clean_bytes),
        "cardCount": 2,
    }
    issues, card_ids = validate_pack_catalog(clean_bytes, clean_ref)
    assert issues == []
    assert card_ids == ["C-001", "C-002"]

    for payload in ("<script>alert(1)</script>", "javascript:alert(1)"):
        hostile = _base_doc([{"id": "C-001", "name": "Alpha", "art": None, "externalIds": {"tcgplayerId": payload}}])
        raw = json.dumps(hostile).encode("utf-8")
        ref = {"path": "catalog.json", "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "cardCount": 1}
        bad_issues, ids = validate_pack_catalog(raw, ref)
        assert ids is None
        assert any(i.code == "XSS_MARKUP" and "externalIds.tcgplayerId" in i.path for i in bad_issues)


def test_check_catalog_reports_external_ids_and_fails_on_invalid(tmp_path: Path, capsys) -> None:
    good = tmp_path / "good.json"
    good.write_text(json.dumps(_base_doc()), encoding="utf-8")
    assert cli.main(["check-catalog", str(good)]) == 0
    out = capsys.readouterr().out.strip()
    assert "externalIds: 1 cards (scryfallId, tcgplayerId)" in out

    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps(_base_doc([{"id": "C-001", "name": "Alpha", "art": None, "externalIds": {"tcgplayerId": 99}}])),
        encoding="utf-8",
    )
    assert cli.main(["check-catalog", str(bad)]) == 1
    assert "non-empty string" in capsys.readouterr().err


def test_import_catalog_csv_external_id_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "cards.csv"
    csv_path.write_text(
        "id,name,kind,image,scryfall_id,tcgplayer_id,ygoprodeck_id,external_id_decklogId,external_id_custom_db,notes\n"
        "C-1,Sol Ring,Artifact,c1.png,uuid-1,1001,,DL-99,DB-7,staple\n"
        "C-2,Blue-Eyes,Monster,c2.png,,2002,89631139,,,iconic\n"
        "C-3,Token,Token,c3.png,,,,,,plain\n",
        encoding="utf-8",
    )
    out = tmp_path / "catalog.json"
    report = import_catalog(csv_path, out, ImportOptions(game="mixed"))
    assert report.written == str(out)
    assert report.errors == []
    cat = load_catalog(out)
    assert cat.card("C-1").external_ids == {
        "scryfallId": "uuid-1",
        "tcgplayerId": "1001",
        "decklogId": "DL-99",
        "customDb": "DB-7",
    }
    assert cat.card("C-2").external_ids == {"tcgplayerId": "2002", "ygoprodeckId": "89631139"}
    assert cat.card("C-3").external_ids == {}
    assert cat.card("C-1").extra == {"notes": "staple"}
    # Ensure omitted on cards with no external IDs in raw JSON.
    raw_doc = json.loads(out.read_text(encoding="utf-8"))
    assert "externalIds" not in raw_doc["cards"][2]


def test_import_catalog_scryfall_json(tmp_path: Path) -> None:
    src = tmp_path / "scryfall.json"
    src.write_text(
        json.dumps(
            {
                "object": "list",
                "data": [
                    {
                        "object": "card",
                        "id": "e8d3e4f1-1234-5678-9abc-def012345678",
                        "oracle_id": "11111111-2222-3333-4444-555555555555",
                        "name": "Black Lotus",
                        "type_line": "Artifact",
                        "tcgplayer_id": 12345,
                        "cardmarket_id": 67890,
                        "mtgo_id": 54321,
                        "arena_id": 99999,
                        "image_uris": {"normal": "https://cards.scryfall.io/normal/front/e/8/lotus.jpg"},
                    },
                    {
                        "object": "card",
                        "id": "22222222-3333-4444-5555-666666666666",
                        "name": "Delver of Secrets // Insectile Aberration",
                        "type_line": "Creature",
                        "card_faces": [
                            {"image_uris": {"normal": "https://cards.scryfall.io/normal/front/2/2/delver.jpg"}}
                        ],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "mtg-catalog.json"
    report = import_catalog(src, out, ImportOptions(game="mtg"))
    assert report.written == str(out)
    cat = load_catalog(out)
    lotus = cat.card("e8d3e4f1-1234-5678-9abc-def012345678")
    assert lotus.kind == "Artifact"
    assert lotus.art == "https://cards.scryfall.io/normal/front/e/8/lotus.jpg"
    assert lotus.external_ids == {
        "scryfallId": "e8d3e4f1-1234-5678-9abc-def012345678",
        "oracleId": "11111111-2222-3333-4444-555555555555",
        "tcgplayerId": "12345",
        "cardmarketId": "67890",
        "mtgoId": "54321",
        "arenaId": "99999",
    }
    delver = cat.card("22222222-3333-4444-5555-666666666666")
    assert delver.art == "https://cards.scryfall.io/normal/front/2/2/delver.jpg"
    assert delver.external_ids == {"scryfallId": "22222222-3333-4444-5555-666666666666"}


def test_import_catalog_ygoprodeck_json(tmp_path: Path) -> None:
    src = tmp_path / "ygo.json"
    src.write_text(
        json.dumps(
            {
                "data": [
                    {
                        "id": 89631139,
                        "name": "Blue-Eyes White Dragon",
                        "type": "Normal Monster",
                        "frameType": "normal",
                        "card_images": [
                            {"id": 89631139, "image_url": "https://images.ygoprodeck.com/images/cards/89631139.jpg"}
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "ygo-catalog.json"
    report = import_catalog(src, out, ImportOptions(game="yugioh"))
    assert report.written == str(out)
    cat = load_catalog(out)
    card = cat.card("89631139")
    assert card.name == "Blue-Eyes White Dragon"
    assert card.kind == "Normal Monster"
    assert card.art == "https://images.ygoprodeck.com/images/cards/89631139.jpg"
    assert card.external_ids == {"ygoprodeckId": "89631139"}


def test_import_catalog_avoids_false_positive_scryfall_and_ygoprodeck_tagging(tmp_path: Path) -> None:
    # 1. Empty CSV columns named oracle_id or frameType must NOT trigger Scryfall/YGOProDeck auto-tagging.
    csv_path = tmp_path / "custom.csv"
    csv_path.write_text(
        "id,name,oracle_id,frameType\n"
        "MY-001,Custom Dragon,,\n",
        encoding="utf-8",
    )
    out_csv = tmp_path / "custom-catalog.json"
    rep = import_catalog(csv_path, out_csv, ImportOptions(game="custom"))
    assert rep.written == str(out_csv)
    assert load_catalog(out_csv).card("MY-001").external_ids == {}

    # 2. Mapping --map id=collector_number on a Scryfall-like sheet without a real Scryfall UUID id
    #    must NOT tag collector_number as scryfallId; and when a Scryfall JSON row HAS a UUID "id"
    #    alongside "collector_number", mapping id=collector_number must tag scryfallId from the UUID, not "042".
    csv_mapped = tmp_path / "mapped.csv"
    csv_mapped.write_text(
        "collector_number,name,oracle_id\n"
        "042,Lightning Bolt,11111111-2222-3333-4444-555555555555\n",
        encoding="utf-8",
    )
    out_mapped = tmp_path / "mapped-catalog.json"
    rep_m = import_catalog(csv_mapped, out_mapped, ImportOptions(game="mtg", mapping={"id": "collector_number"}))
    assert rep_m.written == str(out_mapped)
    ext_m = load_catalog(out_mapped).card("042").external_ids
    assert ext_m == {"oracleId": "11111111-2222-3333-4444-555555555555"}
    assert "scryfallId" not in ext_m

    scry_mapped = tmp_path / "scry-mapped.json"
    scry_mapped.write_text(
        json.dumps(
            [
                {
                    "object": "card",
                    "id": "e8d3e4f1-1234-5678-9abc-def012345678",
                    "collector_number": "042",
                    "name": "Black Lotus",
                }
            ]
        ),
        encoding="utf-8",
    )
    out_scry_m = tmp_path / "scry-mapped-catalog.json"
    rep_sm = import_catalog(scry_mapped, out_scry_m, ImportOptions(game="mtg", mapping={"id": "collector_number"}))
    assert rep_sm.written == str(out_scry_m)
    assert load_catalog(out_scry_m).card("042").external_ids == {
        "scryfallId": "e8d3e4f1-1234-5678-9abc-def012345678"
    }


def test_import_catalog_tcgdex_and_lorcast_json_and_csv(tmp_path: Path) -> None:
    # 1. TCGdex JSON array with /en/ and /fr/ image URLs and optional /high.webp tail.
    tcgdex_src = tmp_path / "tcgdex.json"
    tcgdex_src.write_text(
        json.dumps(
            [
                {
                    "id": "swsh3-136",
                    "localId": "136",
                    "name": "Furret",
                    "category": "Pokemon",
                    "image": "https://assets.tcgdex.net/en/swsh/swsh3/136",
                },
                {
                    "id": "sv01-001",
                    "localId": "001",
                    "name": "Sprigatito",
                    "category": "Pokemon",
                    "image": "https://assets.tcgdex.net/fr/sv/sv01/001/high.webp",
                },
                {
                    "id": "bad-001",
                    "name": "Traversal",
                    "image": "https://assets.tcgdex.net/en/swsh/../secret",
                },
            ]
        ),
        encoding="utf-8",
    )
    tcgdex_out = tmp_path / "tcgdex-catalog.json"
    rep_t = import_catalog(tcgdex_src, tcgdex_out, ImportOptions(game="pokemon"))
    assert rep_t.written == str(tcgdex_out)
    cat_t = load_catalog(tcgdex_out)
    assert cat_t.card("swsh3-136").external_ids == {
        "tcgdexId": "swsh3-136",
        "tcgdexPath": "swsh/swsh3/136",
    }
    assert cat_t.card("sv01-001").external_ids == {
        "tcgdexId": "sv01-001",
        "tcgdexPath": "sv/sv01/001",
    }
    assert cat_t.card("bad-001").external_ids == {}

    # 2. Lorcast {"results": [...]} object must NOT be misidentified as Scryfall.
    lorcast_src = tmp_path / "lorcast.json"
    lorcast_src.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "id": "crd_1111222233334444",
                        "name": "Mickey Mouse",
                        "type": ["Character"],
                        "tcgplayer_id": 555666,
                        "image_uris": {
                            "digital": {
                                "normal": "https://cards.lorcast.io/card/digital/normal/crd_1111222233334444.avif",
                            }
                        },
                    },
                    {
                        "id": "crd_9999888877776666",
                        "name": "Donald Duck",
                        "type": ["Action", "Song"],
                        "tcgplayer_id": "",
                        "image_uris": {
                            "digital": {
                                "normal": "https://cards.lorcast.io/card/digital/normal/crd_9999888877776666.avif",
                            }
                        },
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    lorcast_out = tmp_path / "lorcast-catalog.json"
    rep_l = import_catalog(lorcast_src, lorcast_out, ImportOptions(game="lorcana"))
    assert rep_l.written == str(lorcast_out)
    assert rep_l.errors == []
    cat_l = load_catalog(lorcast_out)
    mickey = cat_l.card("crd_1111222233334444")
    assert mickey.kind == "Character"
    assert mickey.art == "https://cards.lorcast.io/card/digital/normal/crd_1111222233334444.avif"
    assert mickey.external_ids == {
        "lorcastId": "crd_1111222233334444",
        "tcgplayerId": "555666",
    }
    donald = cat_l.card("crd_9999888877776666")
    assert donald.kind == "Action / Song"
    assert donald.external_ids == {"lorcastId": "crd_9999888877776666"}

    # Empty or non-string list entries in kind are rejected cleanly.
    for bad_kind in ([], [123], ["  "]):
        bad_src = tmp_path / "bad-kind.json"
        bad_src.write_text(json.dumps([{"id": "K-1", "name": "Bad", "type": bad_kind}]), encoding="utf-8")
        bad_rep = import_catalog(bad_src, tmp_path / "bad-kind-out.json", ImportOptions(game="lorcana"))
        assert bad_rep.written is None
        assert bad_rep.errors

    # 3. CSV headers tcgdex_id, tcgdex_path, lorcast_id.
    csv_src = tmp_path / "ext_providers.csv"
    csv_src.write_text(
        "id,name,tcgdex_id,tcgdex_path,lorcast_id\n"
        "C-1,Pikachu,base1-58,base/base1/58,\n"
        "C-2,Stitch,,,crd_stitch01\n",
        encoding="utf-8",
    )
    csv_out = tmp_path / "ext-providers-catalog.json"
    rep_c = import_catalog(csv_src, csv_out, ImportOptions(game="mixed"))
    assert rep_c.written == str(csv_out)
    cat_c = load_catalog(csv_out)
    assert cat_c.card("C-1").external_ids == {"tcgdexId": "base1-58", "tcgdexPath": "base/base1/58"}
    assert cat_c.card("C-2").external_ids == {"lorcastId": "crd_stitch01"}

