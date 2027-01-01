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
        with pytest.raises(ServeLoadError):
            parse_game_target(remote)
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
    assert key_a == key_b
    assert key_a != key_v2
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
        "https://user:pass@packs.example.com/pack.json",
        "https://localhost/pack.json",
        "https://127.0.0.1/pack.json",
        "https://[::1]/pack.json",
        "https://printer.local/pack.json",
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
    with pytest.raises(PackError, match="ASSET_MISMATCH"):
        fetch_and_cache_remote_pack(
            manifest_url,
            cache_dir=cache_dir,
            fetcher=_dict_fetcher({manifest_url: json.dumps(collision_manifest).encode("utf-8"), **assets}),
        )

    # 7. Symlinked cache entry refused without following or deleting target.
    cache_dir.mkdir(parents=True)
    outside = tmp_path / "outside-target"
    outside.mkdir()
    entry_link = cache_dir / _cache_entry_key(manifest_url)
    entry_link.symlink_to(outside)
    with pytest.raises(PackError, match="symlink"):
        fetch_and_cache_remote_pack(manifest_url, cache_dir=cache_dir, fetcher=_dict_fetcher(table))
    assert entry_link.is_symlink() and outside.is_dir()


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

    # Fetch single profile first.
    remote_calls: list[str] = []
    cached_v020 = fetch_and_cache_remote_pack(
        remote_url,
        cache_dir=remote_cache,
        profile="universal-v0.20",
        fetcher=_dict_fetcher(remote_table, calls=remote_calls),
    )
    assert verify_local_pack(cached_v020.parent, model_profile="universal-v0.20").ok is True
    assert len(remote_calls) == 4  # manifest + catalog + 1 bank + 1 spatial

    # Warm hit for same profile uses 0 calls.
    remote_calls.clear()
    fetch_and_cache_remote_pack(
        remote_url,
        cache_dir=remote_cache,
        profile="universal-v0.20",
        fetcher=_dict_fetcher(remote_table, calls=remote_calls),
    )
    assert remote_calls == []

    # Requesting full pack (profile=None) after a single-profile subset re-fetches all banks.
    remote_calls.clear()
    cached_all = fetch_and_cache_remote_pack(
        remote_url,
        cache_dir=remote_cache,
        profile=None,
        fetcher=_dict_fetcher(remote_table, calls=remote_calls),
    )
    assert verify_local_pack(cached_all.parent).ok is True
    assert len(remote_calls) == 6  # manifest + catalog + 2 banks + 2 spatials
    meta = json.loads((cached_all.parent / _CACHE_META_NAME).read_text(encoding="utf-8"))
    assert meta["selectedProfile"] is None

    # Requesting either individual profile now hits warm cache with 0 calls.
    remote_calls.clear()
    fetch_and_cache_remote_pack(
        remote_url,
        cache_dir=remote_cache,
        profile="universal-v0.24",
        fetcher=_dict_fetcher(remote_table, calls=remote_calls),
    )
    assert remote_calls == []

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
