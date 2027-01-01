# SPDX-License-Identifier: Apache-2.0
"""Tests for cached, SHA-256-verified remote HTTPS packs across loader, serve, bridge, and events."""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cardvision import cli
from cardvision.bridge import cli as bridge_cli
from cardvision.core import bank_binary
from cardvision.infer import events_cli
from cardvision.infer.frames import Frame
from cardvision.pack.build import PACK_MANIFEST_NAME, build_pack
from cardvision.pack.remote_cache import (
    _CACHE_META_NAME,
    _cache_entry_key,
    _canonicalize_manifest_url,
    fetch_and_cache_remote_pack,
    resolve_pack_cache_dir,
)
from cardvision.pack.schema import PACK_MAX_CATALOG_BYTES, PACK_MAX_MANIFEST_BYTES, PackError
from cardvision.pack.verify import FetchedResource, verify_local_pack
from cardvision.serve import cli as serve_cli
from cardvision.serve.loader import ServeLoadError, load_registry, parse_game_pack_target, parse_game_target
from cardvision.spatial import index as spatial_index


def _build_bank(
    card_ids: list[str],
    *,
    model: str = "synthetic-dinov2-s",
    dim: int = 4,
    preprocessing: str = "dinov2_224",
) -> bytes:
    vec = np.zeros(dim, dtype=np.float16)
    vec[0] = np.float16(1.0)
    vec_b64 = base64.b64encode(vec.tobytes()).decode("ascii")
    doc = {
        "kind": "embedding-bank",
        "version": 1,
        "model": model,
        "dim": dim,
        "preprocessing": preprocessing,
        "dtype": "fp16",
        "entryCount": len(card_ids),
        "entries": [{"cardId": cid, "vec": vec_b64} for cid in card_ids],
    }
    return bank_binary.encode(doc)


def _build_spatial(card_ids: list[str], bank_sha256: str) -> bytes:
    cells = np.zeros((len(card_ids), 4, 8), dtype=np.float32)
    cells[:, :, 0] = 1.0
    return spatial_index.encode_spatial(
        card_ids,
        cells,
        grid=(2, 2),
        layer="patch_tokens",
        bits=2,
        bank_sha256=bank_sha256,
    )


def _make_pack_bundle(
    *,
    pack_id: str = "arcane-demo",
    version: str = "1.0.0",
    mode: str = "local",
    base_url: str = "https://packs.example.com/arcane/",
    card_ids: tuple[str, ...] = ("pack_card_1", "pack_card_2"),
    profiles: tuple[str, ...] = ("universal-v0.24",),
    with_spatial: bool = True,
    art: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, bytes]]:
    catalog_doc = {
        "game": pack_id,
        "locale": "en",
        "cards": [{"id": cid, "name": f"Card {cid}", "art": None} for cid in card_ids],
    }
    catalog_bytes = json.dumps(catalog_doc, separators=(",", ":")).encode("utf-8")
    cat_sha = hashlib.sha256(catalog_bytes).hexdigest()

    if mode == "local":
        cat_ref: dict[str, Any] = {
            "path": "catalog.json",
            "sha256": cat_sha,
            "bytes": len(catalog_bytes),
            "cardCount": len(card_ids),
        }
        url_table: dict[str, bytes] = {f"{base_url}catalog.json": catalog_bytes}
    else:
        cat_ref = {
            "url": f"https://catalog-cdn.example.com/{pack_id}/catalog.json",
            "sha256": cat_sha,
            "bytes": len(catalog_bytes),
            "cardCount": len(card_ids),
        }
        url_table = {cat_ref["url"]: catalog_bytes}

    banks: list[dict[str, Any]] = []
    for idx, profile in enumerate(profiles):
        bank_bytes = _build_bank(list(card_ids), model=f"rec-{profile}")
        bank_sha = hashlib.sha256(bank_bytes).hexdigest()
        bank_fname = "bank.bin" if len(profiles) == 1 else f"bank-{idx}.bin"
        bank_entry: dict[str, Any] = {
            "modelProfile": profile,
            "recognizerId": f"rec-{profile}",
            "dim": 4,
            "sha256": bank_sha,
            "bytes": len(bank_bytes),
            "acceptTau": 0.56,
            "acceptDelta": 0.05,
            "rotationRetry": True,
        }
        if mode == "local":
            bank_entry["path"] = bank_fname
            url_table[f"{base_url}{bank_fname}"] = bank_bytes
        else:
            bank_entry["url"] = f"https://banks-cdn.example.com/{pack_id}/{bank_fname}"
            url_table[bank_entry["url"]] = bank_bytes

        if with_spatial:
            spatial_bytes = _build_spatial(list(card_ids), bank_sha)
            spatial_sha = hashlib.sha256(spatial_bytes).hexdigest()
            spatial_fname = "spatial.bin" if len(profiles) == 1 else f"spatial-{idx}.bin"
            bank_entry["spatialSha256"] = spatial_sha
            bank_entry["spatialBytes"] = len(spatial_bytes)
            if mode == "local":
                bank_entry["spatialPath"] = spatial_fname
                url_table[f"{base_url}{spatial_fname}"] = spatial_bytes
            else:
                bank_entry["spatialUrl"] = f"https://spatial-cdn.example.com/{pack_id}/{spatial_fname}"
                url_table[bank_entry["spatialUrl"]] = spatial_bytes
        banks.append(bank_entry)

    manifest: dict[str, Any] = {
        "schemaVersion": 1,
        "packId": pack_id,
        "displayName": "Arcane Demo",
        "shortName": "Arcane",
        "version": version,
        "cardFormat": "standard",
        "languages": ["en"],
        "catalog": cat_ref,
        "banks": banks,
        "art": art
        if art is not None
        else {
            "mode": "template",
            "urlTemplate": "https://art.example.com/cards/{cardId}.webp",
            "attribution": "Card art via Example",
            "attributionUrl": "https://example.com",
        },
        "streamMatchers": {"twitchCategories": ["Arcane Demo"], "youtubeTitlePatterns": []},
        "homepage": "https://example.com/arcane",
        "license": "Apache-2.0",
    }
    return manifest, url_table


def _dict_fetcher(
    table: dict[str, bytes],
    *,
    calls: list[str] | None = None,
    redirects: dict[str, str] | None = None,
    headers: dict[str, str] | None = None,
):
    def _fetch(url: str, _max_bytes: int, _path: str) -> FetchedResource:
        if calls is not None:
            calls.append(url)
        if url not in table:
            return FetchedResource(url, url, 404, dict(headers or {}), b"not found")
        final_url = (redirects or {}).get(url, url)
        return FetchedResource(url, final_url, 200, dict(headers or {}), table[url])

    return _fetch


def test_parse_game_pack_target_handles_urls_query_equals_and_rejections(tmp_path: Path) -> None:
    bare_url = "https://packs.example.com/mtg/tabletopcv-pack.json"
    query_url = "https://packs.example.com/mtg/tabletopcv-pack.json?v=1&ref=main"
    upper_url = "HTTPS://packs.example.com/mtg/tabletopcv-pack.json"

    assert parse_game_pack_target(bare_url) == (None, bare_url)
    assert parse_game_pack_target(query_url) == (None, query_url)
    assert parse_game_pack_target(upper_url) == (None, upper_url)
    assert parse_game_pack_target(f"mtg={bare_url}") == ("mtg", bare_url)
    assert parse_game_pack_target(f"mtg={query_url}") == ("mtg", query_url)
    assert parse_game_pack_target(f"slot_1={tmp_path}") == ("slot_1", tmp_path)

    # Local path containing '=' still resolves as a local Path when it exists.
    eq_dir = tmp_path / "pack=local"
    eq_dir.mkdir()
    assert parse_game_pack_target(str(eq_dir)) == (None, eq_dir)

    for bad in (
        "http://packs.example.com/mtg/tabletopcv-pack.json",
        "http://packs.example.com/mtg/tabletopcv-pack.json?v=1",
        "file:///tmp/tabletopcv-pack.json",
        "ftp://packs.example.com/tabletopcv-pack.json",
        "mtg=http://packs.example.com/mtg/tabletopcv-pack.json",
        "mtg=file:///tmp/tabletopcv-pack.json",
        "bad slug=https://packs.example.com/tabletopcv-pack.json",
        "mtg=",
        "   ",
    ):
        with pytest.raises(ServeLoadError):
            parse_game_pack_target(bad)

    # Legacy parse_game_target and --release stay strictly local-only.
    for remote in (bare_url, f"mtg={bare_url}", "http://packs.example.com/pack.json"):
        with pytest.raises(ServeLoadError, match="pass a local path") as exc_info:
            parse_game_target(remote)
        assert "--pack" not in str(exc_info.value)
    with pytest.raises(ServeLoadError, match="--release"):
        load_registry(releases=[bare_url])


def test_resolve_pack_cache_dir_and_canonical_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    explicit = tmp_path / "explicit-cache"
    env_dir = tmp_path / "env-cache"
    xdg_dir = tmp_path / "xdg-cache"

    monkeypatch.setenv("TABLETOPCV_PACK_CACHE_DIR", str(env_dir))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_dir))
    assert resolve_pack_cache_dir(explicit) == explicit
    assert resolve_pack_cache_dir(None) == env_dir

    monkeypatch.delenv("TABLETOPCV_PACK_CACHE_DIR")
    assert resolve_pack_cache_dir(None) == xdg_dir / "tabletopcv" / "packs"

    monkeypatch.setenv("XDG_CACHE_HOME", "relative/path")
    assert resolve_pack_cache_dir(None) == Path.home() / ".cache" / "tabletopcv" / "packs"

    key_a = _cache_entry_key(_canonicalize_manifest_url("HTTPS://Packs.Example.com:443/mtg/tabletopcv-pack.json#frag"))
    key_b = _cache_entry_key(_canonicalize_manifest_url("https://packs.example.com/mtg/tabletopcv-pack.json"))
    key_v2 = _cache_entry_key(_canonicalize_manifest_url("https://packs.example.com/mtg/tabletopcv-pack.json?v=2"))
    key_prof = _cache_entry_key(
        _canonicalize_manifest_url("https://packs.example.com/mtg/tabletopcv-pack.json"),
        profile="universal-v0.24",
    )
    assert key_a == key_b
    assert key_a != key_v2
    assert key_a != key_prof
    assert len(key_a) == 64


def test_remote_cache_blocks_ssrf_redirects_oversize_bad_hashes_traversal_and_symlinks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "cache"
    calls: list[str] = []

    def _never_called(url: str, _max_bytes: int, _path: str) -> FetchedResource:
        calls.append(url)
        raise AssertionError(f"fetcher should not be called for {url}")

    # 1. URL validation blocks non-HTTPS, credentials, localhost, IPs, private suffixes, traversal, control chars, >2048, .onnx.
    unsafe_urls = (
        "http://packs.example.com/pack.json",
        "file:///etc/passwd",
        "https://user:pass@" + "packs.example.com/pack.json",
        "https://localhost/pack.json",
        "https://127.0.0.1/pack.json",
        "https://[::1]/pack.json",
        "https://printer" + ".local/pack.json",
        "https://service.internal/pack.json",
        "https://intranet/pack.json",
        "https://packs.example.com/v1/../pack.json",
        "https://packs.example.com/bad\x00/pack.json",
        "https://packs.example.com/" + ("a" * 2050) + ".json",
        "https://packs.example.com/model.onnx",
    )
    for bad_url in unsafe_urls:
        with pytest.raises(PackError):
            fetch_and_cache_remote_pack(bad_url, cache_dir=cache_dir, fetcher=_never_called)
    assert calls == []
    assert not cache_dir.exists()

    manifest, assets = _make_pack_bundle(mode="local")
    manifest_url = "https://packs.example.com/arcane/tabletopcv-pack.json"
    table = {manifest_url: json.dumps(manifest).encode("utf-8"), **assets}

    # 2. Redirect to unsafe final URL (http or loopback) rejected before writing cache.
    for unsafe_final in ("http://packs.example.com/arcane/pack.json", "https://127.0.0.1/ssrf.json"):
        with pytest.raises(PackError):
            fetch_and_cache_remote_pack(
                manifest_url,
                cache_dir=cache_dir,
                fetcher=_dict_fetcher(table, redirects={manifest_url: unsafe_final}),
            )
    assert not cache_dir.exists()

    # 2b. DNS-to-private-IP host (e.g. 127.0.0.1.nip.io) rejected before opening any socket or creating cache dir.
    import socket

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))],
    )
    with pytest.raises(PackError, match="UNSAFE_URL"):
        fetch_and_cache_remote_pack("https://127.0.0.1.nip.io/arcane/tabletopcv-pack.json", cache_dir=cache_dir)
    assert not cache_dir.exists()

    # 3. Live redirect loop enforces >5 redirect cap and rejects redirect downgrade via _NoRedirectHandler.
    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self.status = 200
            self.headers: dict[str, str] = {}
            self._bio = io.BytesIO(body)

        def read(self, n: int = -1) -> bytes:
            return self._bio.read(n)

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_exc: Any) -> None:
            return None

    class _LoopRedirectOpener:
        def open(self, req: urllib.request.Request, timeout: float = 30.0) -> _FakeResp:
            raise urllib.error.HTTPError(
                req.full_url,
                302,
                "Found",
                {"Location": "https://packs.example.com/hop/tabletopcv-pack.json"},  # type: ignore[arg-type]
                None,
            )

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_a, **_kw: _LoopRedirectOpener())
    with pytest.raises(PackError, match="exceeded 5 redirects"):
        fetch_and_cache_remote_pack(manifest_url, cache_dir=cache_dir)

    class _DowngradeRedirectOpener:
        def open(self, req: urllib.request.Request, timeout: float = 30.0) -> _FakeResp:
            raise urllib.error.HTTPError(
                req.full_url,
                302,
                "Found",
                {"Location": "http://127.0.0.1/evil.json"},  # type: ignore[arg-type]
                None,
            )

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_a, **_kw: _DowngradeRedirectOpener())
    with pytest.raises(PackError, match="unsafe redirect"):
        fetch_and_cache_remote_pack(manifest_url, cache_dir=cache_dir)

    # 4. Oversized manifest and oversized catalog rejected before touching cache dir.
    oversized_manifest_table = {manifest_url: b" " * (PACK_MAX_MANIFEST_BYTES + 1)}
    with pytest.raises(PackError, match="BYTE_CAP_EXCEEDED"):
        fetch_and_cache_remote_pack(manifest_url, cache_dir=cache_dir, fetcher=_dict_fetcher(oversized_manifest_table))

    oversized_cat_table = dict(table)
    oversized_cat_table["https://packs.example.com/arcane/catalog.json"] = b"x" * (PACK_MAX_CATALOG_BYTES + 1)
    with pytest.raises(PackError, match="BYTE_CAP_EXCEEDED"):
        fetch_and_cache_remote_pack(manifest_url, cache_dir=cache_dir, fetcher=_dict_fetcher(oversized_cat_table))

    # 5. Tampered SHA-256 on bank rejected before creating cache entry.
    bad_sha_table = dict(table)
    raw_bank = bytearray(bad_sha_table["https://packs.example.com/arcane/bank.bin"])
    raw_bank[-1] ^= 0xFF
    bad_sha_table["https://packs.example.com/arcane/bank.bin"] = bytes(raw_bank)
    with pytest.raises(PackError, match="BAD_SHA256"):
        fetch_and_cache_remote_pack(manifest_url, cache_dir=cache_dir, fetcher=_dict_fetcher(bad_sha_table))
    assert not cache_dir.exists()

    # 6. Path traversal and reserved/colliding local filenames rejected before caching.
    traversal_manifest = copy.deepcopy(manifest)
    traversal_manifest["banks"][0]["path"] = "../evil.bin"
    with pytest.raises(PackError, match="PATH_TRAVERSAL"):
        fetch_and_cache_remote_pack(
            manifest_url,
            cache_dir=cache_dir,
            fetcher=_dict_fetcher({manifest_url: json.dumps(traversal_manifest).encode("utf-8")}),
        )

    reserved_manifest = copy.deepcopy(manifest)
    reserved_manifest["catalog"]["path"] = PACK_MANIFEST_NAME
    with pytest.raises(PackError, match="PATH_TRAVERSAL"):
        fetch_and_cache_remote_pack(
            manifest_url,
            cache_dir=cache_dir,
            fetcher=_dict_fetcher({manifest_url: json.dumps(reserved_manifest).encode("utf-8")}),
        )

    collision_manifest = copy.deepcopy(manifest)
    collision_manifest["banks"][0]["path"] = "catalog.json"
    coll_calls: list[str] = []
    with pytest.raises(PackError, match="ASSET_MISMATCH"):
        fetch_and_cache_remote_pack(
            manifest_url,
            cache_dir=cache_dir,
            fetcher=_dict_fetcher({manifest_url: json.dumps(collision_manifest).encode("utf-8"), **assets}, calls=coll_calls),
        )
    assert coll_calls == [manifest_url]

    # Case-insensitive reserved name, case-insensitive collision, and trailing dot fail before asset downloads.
    case_reserved = copy.deepcopy(manifest)
    case_reserved["catalog"]["path"] = "TabletopCV-Pack.json"
    cr_calls: list[str] = []
    with pytest.raises(PackError, match="PATH_TRAVERSAL"):
        fetch_and_cache_remote_pack(
            manifest_url,
            cache_dir=cache_dir,
            fetcher=_dict_fetcher({manifest_url: json.dumps(case_reserved).encode("utf-8"), **assets}, calls=cr_calls),
        )
    assert cr_calls == [manifest_url]

    case_collision = copy.deepcopy(manifest)
    case_collision["banks"][0]["path"] = "Catalog.json"
    cc_calls: list[str] = []
    with pytest.raises(PackError, match="ASSET_MISMATCH"):
        fetch_and_cache_remote_pack(
            manifest_url,
            cache_dir=cache_dir,
            fetcher=_dict_fetcher({manifest_url: json.dumps(case_collision).encode("utf-8"), **assets}, calls=cc_calls),
        )
    assert cc_calls == [manifest_url]

    trailing_dot = copy.deepcopy(manifest)
    trailing_dot["catalog"]["path"] = "catalog.json."
    td_calls: list[str] = []
    with pytest.raises(PackError, match="PATH_TRAVERSAL"):
        fetch_and_cache_remote_pack(
            manifest_url,
            cache_dir=cache_dir,
            fetcher=_dict_fetcher({manifest_url: json.dumps(trailing_dot).encode("utf-8"), **assets}, calls=td_calls),
        )
    assert td_calls == [manifest_url]

    # 7. Symlinked and non-directory cache entries refused with 0 fetch calls without deleting target.
    cache_dir.mkdir(parents=True)
    outside = tmp_path / "outside-target"
    outside.mkdir()
    entry_link = cache_dir / _cache_entry_key(manifest_url)
    entry_link.symlink_to(outside)
    sym_calls: list[str] = []
    with pytest.raises(PackError, match="symlink"):
        fetch_and_cache_remote_pack(manifest_url, cache_dir=cache_dir, fetcher=_dict_fetcher(table, calls=sym_calls))
    assert sym_calls == []
    assert entry_link.is_symlink() and outside.is_dir()

    entry_link.unlink()
    entry_link.write_bytes(b"not a directory")
    file_calls: list[str] = []
    with pytest.raises(PackError, match="not a directory"):
        fetch_and_cache_remote_pack(manifest_url, cache_dir=cache_dir, fetcher=_dict_fetcher(table, calls=file_calls))
    assert file_calls == []
    assert entry_link.read_bytes() == b"not a directory"

    # 8. Broken symlink cache_dir and regular-file cache_dir fail cleanly with PackError (0 fetch calls).
    broken_cache = tmp_path / "broken-cache-link"
    broken_cache.symlink_to(tmp_path / "does-not-exist-target")
    broken_calls: list[str] = []
    with pytest.raises(PackError, match="FETCH_ERROR"):
        fetch_and_cache_remote_pack(manifest_url, cache_dir=broken_cache, fetcher=_dict_fetcher(table, calls=broken_calls))
    assert broken_calls == []

    file_cache = tmp_path / "cache-is-file"
    file_cache.write_bytes(b"file")
    with pytest.raises(PackError, match="not a directory"):
        fetch_and_cache_remote_pack(manifest_url, cache_dir=file_cache, fetcher=_dict_fetcher(table, calls=broken_calls))
    assert broken_calls == []


def test_remote_cache_local_and_remote_manifests_warm_hit_corruption_refresh_profiles_and_concurrency(
    tmp_path: Path,
) -> None:
    # 1. Hosted local-mode manifest with redirect and NO CORS headers caches by URL SHA-256.
    cache_dir = tmp_path / "cache-local"
    manifest_v1, assets_v1 = _make_pack_bundle(version="1.0.0", mode="local")
    manifest_url = "https://packs.example.com/arcane/tabletopcv-pack.json?v=1"
    redirected_base = "https://cdn.example.com/releases/v1/"
    table_v1: dict[str, bytes] = {manifest_url: json.dumps(manifest_v1).encode("utf-8")}
    for url, body in assets_v1.items():
        fname = url.rsplit("/", 1)[-1]
        table_v1[redirected_base + fname] = body

    calls: list[str] = []
    cached_path = fetch_and_cache_remote_pack(
        manifest_url,
        cache_dir=cache_dir,
        fetcher=_dict_fetcher(
            table_v1,
            calls=calls,
            redirects={manifest_url: redirected_base + "tabletopcv-pack.json"},
            headers={},  # No CORS headers allowed for CLI downloads.
        ),
    )
    expected_key = _cache_entry_key(_canonicalize_manifest_url(manifest_url))
    assert cached_path == cache_dir / expected_key / PACK_MANIFEST_NAME
    assert "arcane-demo" not in str(cached_path)
    assert verify_local_pack(cached_path.parent).ok is True
    assert len(calls) == 4  # manifest + catalog + bank + spatial

    # Warm cache fast-path makes 0 fetcher calls.
    calls.clear()
    cached_again = fetch_and_cache_remote_pack(
        manifest_url,
        cache_dir=cache_dir,
        fetcher=_dict_fetcher(table_v1, calls=calls),
    )
    assert cached_again == cached_path
    assert calls == []

    # 2. Corrupted cached bank.bin re-fetches and self-heals when fetcher succeeds.
    bank_file = cached_path.parent / "bank.bin"
    original_bank = bank_file.read_bytes()
    bank_file.write_bytes(b"corrupted-bank")
    calls.clear()
    healed = fetch_and_cache_remote_pack(
        manifest_url,
        cache_dir=cache_dir,
        fetcher=_dict_fetcher(
            table_v1,
            calls=calls,
            redirects={manifest_url: redirected_base + "tabletopcv-pack.json"},
        ),
    )
    assert healed == cached_path
    assert len(calls) == 4
    assert bank_file.read_bytes() == original_bank

    # Corrupted cache with failing network fails loudly without serving tampered bytes.
    bank_file.write_bytes(b"tampered-again")
    with pytest.raises(PackError, match="FETCH_ERROR"):
        fetch_and_cache_remote_pack(manifest_url, cache_dir=cache_dir, fetcher=_dict_fetcher({}))
    assert bank_file.read_bytes() == b"tampered-again"

    # Heal again so refresh test starts from a valid v1 cache.
    fetch_and_cache_remote_pack(
        manifest_url,
        cache_dir=cache_dir,
        fetcher=_dict_fetcher(
            table_v1,
            redirects={manifest_url: redirected_base + "tabletopcv-pack.json"},
        ),
    )

    # 3. Failed refresh=True raises PackError and preserves existing valid v1 cache intact.
    with pytest.raises(PackError, match="FETCH_ERROR"):
        fetch_and_cache_remote_pack(manifest_url, cache_dir=cache_dir, refresh=True, fetcher=_dict_fetcher({}))
    assert json.loads(cached_path.read_text(encoding="utf-8"))["version"] == "1.0.0"
    assert verify_local_pack(cached_path.parent).ok is True

    # Successful refresh=True atomically replaces v1 with v2 and leaves no temp/backup dirs.
    manifest_v2, assets_v2 = _make_pack_bundle(version="2.0.0", mode="local")
    table_v2: dict[str, bytes] = {manifest_url: json.dumps(manifest_v2).encode("utf-8")}
    for url, body in assets_v2.items():
        fname = url.rsplit("/", 1)[-1]
        table_v2[redirected_base + fname] = body
    refreshed = fetch_and_cache_remote_pack(
        manifest_url,
        cache_dir=cache_dir,
        refresh=True,
        fetcher=_dict_fetcher(
            table_v2,
            redirects={manifest_url: redirected_base + "tabletopcv-pack.json"},
        ),
    )
    assert refreshed == cached_path
    assert json.loads(cached_path.read_text(encoding="utf-8"))["version"] == "2.0.0"
    assert verify_local_pack(cached_path.parent).ok is True
    assert not any(p.name.startswith((".tmp-", ".old-")) for p in cache_dir.iterdir())

    # 4. Hosted remote-mode manifest (url / spatialUrl) materializes into a valid local-mode cache.
    remote_cache = tmp_path / "cache-remote-mode"
    remote_manifest, remote_assets = _make_pack_bundle(
        pack_id="starforge-demo",
        mode="remote",
        profiles=("universal-v0.20", "universal-v0.24"),
    )
    remote_url = "https://packs.example.com/starforge/tabletopcv-pack.json"
    remote_table = {remote_url: json.dumps(remote_manifest).encode("utf-8"), **remote_assets}

    # Fetch single profile v0.20, then v0.24, then full pack (profile=None): distinct cache keys, zero thrashing.
    remote_calls: list[str] = []
    cached_v020 = fetch_and_cache_remote_pack(
        remote_url,
        cache_dir=remote_cache,
        profile="universal-v0.20",
        fetcher=_dict_fetcher(remote_table, calls=remote_calls),
    )
    assert verify_local_pack(cached_v020.parent, model_profile="universal-v0.20").ok is True
    assert len(remote_calls) == 4  # manifest + catalog + 1 bank + 1 spatial

    remote_calls.clear()
    cached_v024 = fetch_and_cache_remote_pack(
        remote_url,
        cache_dir=remote_cache,
        profile="universal-v0.24",
        fetcher=_dict_fetcher(remote_table, calls=remote_calls),
    )
    assert verify_local_pack(cached_v024.parent, model_profile="universal-v0.24").ok is True
    assert cached_v024.parent != cached_v020.parent
    assert len(remote_calls) == 4

    remote_calls.clear()
    cached_all = fetch_and_cache_remote_pack(
        remote_url,
        cache_dir=remote_cache,
        profile=None,
        fetcher=_dict_fetcher(remote_table, calls=remote_calls),
    )
    assert verify_local_pack(cached_all.parent).ok is True
    assert cached_all.parent not in (cached_v020.parent, cached_v024.parent)
    assert len(remote_calls) == 6  # manifest + catalog + 2 banks + 2 spatials
    meta = json.loads((cached_all.parent / _CACHE_META_NAME).read_text(encoding="utf-8"))
    assert meta["selectedProfile"] is None
    assert meta["canonicalUrl"] == _canonicalize_manifest_url(remote_url)

    # Alternating back across v0.20, v0.24, and None hits warm cache with 0 calls each time.
    for prof in ("universal-v0.20", "universal-v0.24", None, "universal-v0.20"):
        remote_calls.clear()
        fetch_and_cache_remote_pack(
            remote_url,
            cache_dir=remote_cache,
            profile=prof,
            fetcher=_dict_fetcher(remote_table, calls=remote_calls),
        )
        assert remote_calls == [], f"unexpected cache miss thrash for profile={prof!r}"

    # Missing or mismatched .tabletopcv-cache.json forces a verified re-fetch rather than masquerading.
    meta_path = cached_all.parent / _CACHE_META_NAME
    meta_path.unlink()
    remote_calls.clear()
    fetch_and_cache_remote_pack(
        remote_url,
        cache_dir=remote_cache,
        profile=None,
        fetcher=_dict_fetcher(remote_table, calls=remote_calls),
    )
    assert len(remote_calls) == 6
    assert meta_path.is_file()

    bad_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    bad_meta["canonicalUrl"] = "https://other.example.com/tabletopcv-pack.json"
    meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
    remote_calls.clear()
    fetch_and_cache_remote_pack(
        remote_url,
        cache_dir=remote_cache,
        profile=None,
        fetcher=_dict_fetcher(remote_table, calls=remote_calls),
    )
    assert len(remote_calls) == 6
    assert json.loads(meta_path.read_text(encoding="utf-8"))["canonicalUrl"] == _canonicalize_manifest_url(remote_url)

    # 5. Concurrent cold-cache fetches converge cleanly without leftover temp dirs.
    conc_cache = tmp_path / "cache-concurrent"
    errors: list[BaseException] = []
    results: list[Path] = []
    res_lock = threading.Lock()
    barrier = threading.Barrier(4)

    def _worker() -> None:
        try:
            barrier.wait(timeout=5.0)
            out = fetch_and_cache_remote_pack(
                remote_url,
                cache_dir=conc_cache,
                fetcher=_dict_fetcher(remote_table),
            )
            with res_lock:
                results.append(out)
        except BaseException as exc:  # pragma: no cover
            with res_lock:
                errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert errors == []
    assert len(results) == 4 and len(set(results)) == 1
    assert verify_local_pack(results[0].parent).ok is True
    assert not any(p.name.startswith((".tmp-", ".old-")) for p in conc_cache.iterdir())


def test_cli_remote_pack_flags_and_stub_bridge_art_without_cv2_or_onnx(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Runs even in minimal Python environments without optional cv2/onnx packages."""
    from cardvision.serve import loader as serve_loader

    manifest, assets = _make_pack_bundle(mode="local", with_spatial=False)
    manifest_url = "https://packs.example.com/arcane/tabletopcv-pack.json"
    table = {manifest_url: json.dumps(manifest).encode("utf-8"), **assets}
    weights_dir = tmp_path / "stub-weights"
    weights_dir.mkdir()
    (weights_dir / "detector.onnx").write_bytes(b"det")
    (weights_dir / "recognizer.onnx").write_bytes(b"rec")
    cache_dir = tmp_path / "stub-cache"
    calls: list[str] = []

    class _DummyDet:
        pass

    class _DummyRule:
        tau = 0.56
        delta = 0.05

    class _DummyRec:
        rule = _DummyRule()

    class _DummyPipe:
        recognizer = _DummyRec()

        def __init__(self, _det: Any, _rec: Any) -> None:
            pass

    monkeypatch.setattr(serve_loader.Detector, "open", staticmethod(lambda *_a, **_kw: _DummyDet()))
    monkeypatch.setattr(serve_loader, "create_session", lambda *_a, **_kw: object())
    monkeypatch.setattr(serve_loader, "output_width", lambda _sess: 4)
    monkeypatch.setattr(serve_loader, "Recognizer", lambda *_a, **_kw: object())
    monkeypatch.setattr(serve_loader, "Pipeline", _DummyPipe)

    reg = load_registry(
        packs=[f"slot_1={manifest_url}"],
        weights_dir=weights_dir,
        pack_cache_dir=cache_dir,
        pack_fetcher=_dict_fetcher(table, calls=calls),
    )
    slot = reg.resolve_game("slot_1")
    assert slot.art_config == manifest["art"]
    assert calls.count(manifest_url) == 1

    # Broken symlink cache_dir translates cleanly to ServeLoadError instead of raw OSError.
    broken_cache = tmp_path / "broken-link"
    broken_cache.symlink_to(tmp_path / "missing-dir")
    with pytest.raises(ServeLoadError, match="FETCH_ERROR"):
        load_registry(
            packs=[f"slot_1={manifest_url}"],
            weights_dir=weights_dir,
            pack_cache_dir=broken_cache,
            pack_fetcher=_dict_fetcher(table),
        )

    # Empty / whitespace --pack-cache-dir rejected by argparse on serve, bridge, and events.
    parser = cli.build_parser()
    for subcmd in (
        ["serve", "--pack", manifest_url, "--weights", str(weights_dir)],
        ["bridge", "--pack", manifest_url, "--weights", str(weights_dir)],
        ["events", str(tmp_path / "v.mp4"), "--pack", manifest_url, "--weights", str(weights_dir)],
    ):
        for bad_val in ("", "   "):
            with pytest.raises(SystemExit) as exc_exit:
                parser.parse_args([*subcmd, "--pack-cache-dir", bad_val])
            assert exc_exit.value.code == 2

    # Forwarding check on serve, bridge, and events CLIs (no cv2/onnx needed).
    forwarded: dict[str, Any] = {}

    def _capture_load(**kwargs: Any) -> Any:
        forwarded.clear()
        forwarded.update(kwargs)
        raise ServeLoadError("stop")

    monkeypatch.setattr(serve_cli, "load_registry", _capture_load)
    args_serve = parser.parse_args(
        ["serve", "--pack", f"slot_1={manifest_url}", "--weights", str(weights_dir), "--pack-cache-dir", str(cache_dir), "--refresh-packs"]
    )
    assert serve_cli.run(args_serve) == 1
    assert forwarded["packs"] == [f"slot_1={manifest_url}"]
    assert forwarded["pack_cache_dir"] == cache_dir
    assert forwarded["refresh_packs"] is True

    monkeypatch.setattr(bridge_cli, "load_registry", _capture_load)
    args_bridge = parser.parse_args(
        ["bridge", "--pack", f"slot_1={manifest_url}", "--weights", str(weights_dir), "--pack-cache-dir", str(cache_dir), "--refresh-packs"]
    )
    assert bridge_cli.run(args_bridge) == 1
    assert forwarded["packs"] == (f"slot_1={manifest_url}",)
    assert forwarded["pack_cache_dir"] == cache_dir
    assert forwarded["refresh_packs"] is True

    dummy_video = tmp_path / "clip.mp4"
    dummy_video.write_bytes(b"placeholder")
    monkeypatch.setattr(events_cli, "load_registry", _capture_load)
    args_events = parser.parse_args(
        ["events", str(dummy_video), "--pack", manifest_url, "--weights", str(weights_dir), "--pack-cache-dir", str(cache_dir), "--refresh-packs"]
    )
    assert events_cli.run(args_events) == 1
    assert forwarded["packs"] == (manifest_url,)
    assert forwarded["pack_cache_dir"] == cache_dir
    assert forwarded["refresh_packs"] is True

    # Verify bridge forwards slot.art_config with a single manifest fetch (stubbed loader).
    bridge_calls: list[str] = []
    captured_art: dict[str, Any] = {}
    orig_load = load_registry

    def _bridge_load(**kwargs: Any) -> Any:
        return orig_load(**kwargs, pack_fetcher=_dict_fetcher(table, calls=bridge_calls))

    class _StopServer:
        server_address = ("127.0.0.1", 8788)

        def __init__(self) -> None:
            self.stop_event = threading.Event()

        def serve_forever(self) -> None:
            return None

        def server_close(self) -> None:
            return None

    def _fake_bridge_server(state: Any, **_kwargs: Any) -> tuple[_StopServer, None]:
        captured_art["cfg"] = state.art_cfg
        return _StopServer(), None

    monkeypatch.setattr(bridge_cli, "load_registry", _bridge_load)
    monkeypatch.setattr(bridge_cli, "create_bridge_server", _fake_bridge_server)
    assert bridge_cli.run(args_bridge) == 0
    assert captured_art["cfg"] == manifest["art"]
    assert bridge_calls.count(manifest_url) == 1


def test_end_to_end_load_registry_bridge_and_events_cli_with_remote_pack(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys,
) -> None:
    pytest.importorskip("cv2")
    pytest.importorskip("onnx")
    import test_browser_fixtures

    demo_dir = tmp_path / "demo"
    test_browser_fixtures.write_demo(demo_dir)
    capsys.readouterr()

    release_dir = demo_dir / "release"
    pack_dir = tmp_path / "local-built-pack"
    build_pack(
        release_dir,
        pack_dir,
        pack_id="toy-remote",
        display_name="Toy Remote Pack",
        art_template="https://art.example.com/toy/{cardId}.webp",
        art_attribution="Toy Art",
        art_attribution_url="https://example.com/toy",
    )

    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    for fname in ("detector.onnx", "recognizer.onnx"):
        (weights_dir / fname).write_bytes((release_dir / fname).read_bytes())

    base_url = "https://packs.example.com/toy/"
    manifest_url = base_url + PACK_MANIFEST_NAME
    table = {base_url + f.name: f.read_bytes() for f in pack_dir.iterdir() if f.is_file()}

    cache_dir = tmp_path / "pack-cache"
    calls: list[str] = []
    fetcher = _dict_fetcher(table, calls=calls)

    # 1. Cold load_registry fetches once, caches, and stores art_config on GameSlot.
    reg_cold = load_registry(
        packs=[f"custom_slot={manifest_url}"],
        weights_dir=weights_dir,
        pack_cache_dir=cache_dir,
        pack_fetcher=fetcher,
    )
    slot = reg_cold.resolve_game("custom_slot")
    assert slot.source_kind == "pack"
    assert slot.art_config == {
        "mode": "template",
        "urlTemplate": "https://art.example.com/toy/{cardId}.webp",
        "attribution": "Toy Art",
        "attributionUrl": "https://example.com/toy",
    }
    assert len(calls) >= 3

    # 2. Warm load_registry makes 0 fetcher calls.
    calls.clear()
    reg_warm = load_registry(
        packs=[f"custom_slot={manifest_url}"],
        weights_dir=weights_dir,
        pack_cache_dir=cache_dir,
        pack_fetcher=fetcher,
    )
    assert reg_warm.resolve_game("custom_slot").art_config == slot.art_config
    assert calls == []

    # 3. bridge CLI reads art_config from GameSlot without double-fetching.
    bridge_cache = tmp_path / "bridge-cache"
    bridge_calls: list[str] = []
    captured_art: dict[str, Any] = {}
    orig_load_registry = bridge_cli.load_registry

    def _bridge_load_registry(**kwargs: Any) -> Any:
        assert kwargs["pack_cache_dir"] == bridge_cache
        assert kwargs["refresh_packs"] is True
        return orig_load_registry(**kwargs, pack_fetcher=_dict_fetcher(table, calls=bridge_calls))

    class _StopServer:
        server_address = ("127.0.0.1", 8788)

        def __init__(self) -> None:
            self.stop_event = threading.Event()

        def serve_forever(self) -> None:
            return None

        def server_close(self) -> None:
            return None

    def _fake_create_bridge_server(state: Any, **_kwargs: Any) -> tuple[_StopServer, None]:
        captured_art["cfg"] = state.art_cfg
        return _StopServer(), None

    monkeypatch.setattr(bridge_cli, "load_registry", _bridge_load_registry)
    monkeypatch.setattr(bridge_cli, "create_bridge_server", _fake_create_bridge_server)

    assert (
        cli.main(
            [
                "bridge",
                "--pack",
                f"custom_slot={manifest_url}",
                "--weights",
                str(weights_dir),
                "--pack-cache-dir",
                str(bridge_cache),
                "--refresh-packs",
            ]
        )
        == 0
    )
    assert captured_art["cfg"] == slot.art_config
    # Exactly one manifest fetch (no second fetch for art metadata).
    assert bridge_calls.count(manifest_url) == 1

    # 4. events CLI forwards --pack-cache-dir and --refresh-packs and works end-to-end with a remote HTTPS pack.
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"placeholder")
    from PIL import Image

    rgb = np.asarray(Image.open(demo_dir / "table.png").convert("RGB"))
    events_cache = tmp_path / "events-cache"
    events_calls: list[str] = []
    orig_events_load = events_cli.load_registry

    def _events_load_registry(**kwargs: Any) -> Any:
        assert kwargs["pack_cache_dir"] == events_cache
        assert kwargs["refresh_packs"] is False
        return orig_events_load(**kwargs, pack_fetcher=_dict_fetcher(table, calls=events_calls))

    def _fake_read_video(path: Path, every: float = 1.0):
        yield Frame(name="frame_1.png", source=str(path), t=0.0, rgb=rgb)

    out_jsonl = tmp_path / "events.jsonl"
    monkeypatch.setattr(events_cli, "load_registry", _events_load_registry)
    monkeypatch.setattr(events_cli, "read_video", _fake_read_video)
    assert (
        cli.main(
            [
                "events",
                str(video_path),
                "--pack",
                manifest_url,
                "--weights",
                str(weights_dir),
                "--pack-cache-dir",
                str(events_cache),
                "--out",
                str(out_jsonl),
            ]
        )
        == 0
    )
    assert out_jsonl.exists()
    assert events_calls.count(manifest_url) == 1

    # 5. serve CLI parser accepts remote --pack, --pack-cache-dir, and --refresh-packs and forwards them.
    parser = cli.build_parser()
    parsed = parser.parse_args(
        [
            "serve",
            "--pack",
            f"custom_slot={manifest_url}",
            "--weights",
            str(weights_dir),
            "--pack-cache-dir",
            str(cache_dir),
            "--refresh-packs",
        ]
    )
    forwarded: dict[str, Any] = {}

    def _capture_serve_load(**kwargs: Any) -> Any:
        forwarded.update(kwargs)
        raise ServeLoadError("stop")

    monkeypatch.setattr(serve_cli, "load_registry", _capture_serve_load)
    assert serve_cli.run(parsed) == 1
    assert forwarded["packs"] == [f"custom_slot={manifest_url}"]
    assert forwarded["pack_cache_dir"] == cache_dir
    assert forwarded["refresh_packs"] is True


def test_repro_concurrent_refresh_and_swap_double_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import os

    manifest_v1, assets_v1 = _make_pack_bundle(version="1.0.0", mode="local")
    manifest_v2, assets_v2 = _make_pack_bundle(version="2.0.0", mode="local")
    manifest_url = "https://packs.example.com/arcane/tabletopcv-pack.json"
    table_v1 = {manifest_url: json.dumps(manifest_v1).encode("utf-8"), **assets_v1}
    table_v2 = {manifest_url: json.dumps(manifest_v2).encode("utf-8"), **assets_v2}

    # 1. 4-thread barrier calling refresh=True against an existing valid cache (5 trials).
    cache_dir = tmp_path / "refresh-race"
    cached_path = fetch_and_cache_remote_pack(manifest_url, cache_dir=cache_dir, fetcher=_dict_fetcher(table_v1))
    assert json.loads(cached_path.read_text(encoding="utf-8"))["version"] == "1.0.0"

    for trial in range(5):
        errors: list[BaseException] = []
        results: list[Path] = []
        res_lock = threading.Lock()
        barrier = threading.Barrier(4)
        payload = table_v2 if trial % 2 == 0 else table_v1

        def _refresh_worker(data: dict[str, bytes] = payload) -> None:
            try:
                barrier.wait(timeout=5.0)
                out = fetch_and_cache_remote_pack(
                    manifest_url,
                    cache_dir=cache_dir,
                    refresh=True,
                    fetcher=_dict_fetcher(data),
                )
                with res_lock:
                    results.append(out)
            except BaseException as exc:
                with res_lock:
                    errors.append(exc)

        threads = [threading.Thread(target=_refresh_worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        assert errors == [], f"trial {trial} failed with concurrent refresh errors: {errors}"
        assert len(results) == 4 and len(set(results)) == 1
        assert verify_local_pack(results[0].parent).ok is True

    # 2. Single rename failure after entry_dir -> backup_dir restores v1 cleanly.
    real_rename = os.rename
    rollback_cache = tmp_path / "rollback-single"
    rollback_manifest = fetch_and_cache_remote_pack(
        manifest_url, cache_dir=rollback_cache, fetcher=_dict_fetcher(table_v1)
    )
    rename_calls = 0

    def _fail_second_rename(src: Any, dst: Any) -> None:
        nonlocal rename_calls
        rename_calls += 1
        if rename_calls == 2:
            raise OSError("simulated stage commit failure")
        real_rename(src, dst)

    monkeypatch.setattr(os, "rename", _fail_second_rename)
    with pytest.raises(PackError, match="FETCH_ERROR"):
        fetch_and_cache_remote_pack(
            manifest_url, cache_dir=rollback_cache, refresh=True, fetcher=_dict_fetcher(table_v2)
        )
    monkeypatch.setattr(os, "rename", real_rename)
    assert rollback_manifest.is_file()
    assert json.loads(rollback_manifest.read_text(encoding="utf-8"))["version"] == "1.0.0"
    assert verify_local_pack(rollback_manifest.parent).ok is True
    assert not any(p.name.startswith((".tmp-", ".old-")) for p in rollback_cache.iterdir())

    # 3. Double rename failure (stage->entry AND rollback backup->entry fail) preserves backup_dir.
    double_cache = tmp_path / "rollback-double"
    double_manifest = fetch_and_cache_remote_pack(
        manifest_url, cache_dir=double_cache, fetcher=_dict_fetcher(table_v1)
    )
    double_calls = 0

    def _fail_commit_and_rollback(src: Any, dst: Any) -> None:
        nonlocal double_calls
        double_calls += 1
        if double_calls in (2, 3):
            raise OSError(f"simulated rename failure #{double_calls}")
        real_rename(src, dst)

    monkeypatch.setattr(os, "rename", _fail_commit_and_rollback)
    with pytest.raises(PackError, match="FETCH_ERROR"):
        fetch_and_cache_remote_pack(
            manifest_url, cache_dir=double_cache, refresh=True, fetcher=_dict_fetcher(table_v2)
        )
    monkeypatch.setattr(os, "rename", real_rename)
    backups = [p for p in double_cache.iterdir() if p.name.startswith(".old-")]
    assert not double_manifest.exists()
    assert len(backups) == 1, f"expected surviving backup_dir to be preserved, found {list(double_cache.iterdir())}"
    assert verify_local_pack(backups[0]).ok is True

