# SPDX-License-Identifier: Apache-2.0
"""Pack v1 schema, hostile-fixture parity, CLI build/verify, and binary pre-allocation hardening tests."""

from __future__ import annotations

import base64
import copy
import gzip
import hashlib
import io
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cardvision import cli
from cardvision.core import bank_binary
from cardvision.core.json_schema import schema_errors
from cardvision.pack.build import PACK_ART_PROVIDERS, build_pack, infer_model_profile
from cardvision.pack.schema import (
    PACK_ACCEPT_DELTA_MAX,
    PACK_ACCEPT_DELTA_MIN,
    PACK_ACCEPT_TAU_MAX,
    PACK_ACCEPT_TAU_MIN,
    clamp_pack_accept,
    load_pack_schema,
    match_stream_title,
    pack_art_origin,
    pack_origins,
    resolve_pack_card_art_url,
    validate_pack_bank_bytes,
    validate_pack_catalog,
    validate_pack_manifest,
    validate_pack_spatial_bytes,
)
from cardvision.pack.verify import (
    CORS_PROBE_ORIGIN,
    FetchedResource,
    _FetchFailure,
    _is_global_public_ip,
    _PinnedHTTPSConnection,
    _read_decoded_capped,
    fetch_https_verified,
    verify_local_pack,
    verify_remote_pack,
    verify_staged_remote_pack,
)
from cardvision.spatial import index as spatial_index

ROOT = Path(__file__).resolve().parents[1]
CASES_PATH = ROOT / "tests" / "fixtures" / "packs" / "cases.json"


def _build_bank_bytes(spec: dict[str, Any], patch: dict[str, Any] | None = None) -> bytes:
    patch = patch or {}
    bomb = patch.get("rawBomb")
    if bomb == "huge-header-len":
        return bank_binary.MAGIC + struct.pack("<I", 0x7FFFFFFF) + b"{}"
    if bomb == "huge-dim-count":
        hdr = json.dumps(
            {
                "kind": "embedding-bank",
                "version": 1,
                "model": spec["model"],
                "dim": 999_999,
                "preprocessing": spec["preprocessing"],
                "dtype": "fp16",
                "entryCount": len(spec["cardIds"]),
                "cardIds": spec["cardIds"],
            },
            separators=(",", ":"),
        ).encode("utf-8")
        return bank_binary.MAGIC + struct.pack("<I", len(hdr)) + hdr + b"\x00" * 16

    dim = int(spec["dim"])
    vec = np.zeros(dim, dtype=np.float16)
    vec[0] = np.float16(1.0)
    vec_b64 = base64.b64encode(vec.tobytes()).decode("ascii")
    doc = {
        "kind": "embedding-bank",
        "version": 1,
        "model": spec["model"],
        "dim": dim,
        "preprocessing": spec["preprocessing"],
        "dtype": "fp16",
        "entryCount": len(spec["cardIds"]),
        "entries": [{"cardId": cid, "vec": vec_b64} for cid in spec["cardIds"]],
    }
    if spec.get("format") == "json":
        return json.dumps(doc, separators=(",", ":")).encode("utf-8")
    return bank_binary.encode(doc)


def _build_spatial_bytes(spec: dict[str, Any], bank_sha256: str, patch: dict[str, Any] | None = None) -> bytes:
    patch = patch or {}
    bomb = patch.get("rawBomb")
    if bomb == "huge-header-len":
        return spatial_index.MAGIC + struct.pack("<I", 0x7FFFFFFF) + b"{}"
    if bomb == "huge-grid-channels":
        hdr = json.dumps(
            {
                "kind": "spatial-index",
                "version": 1,
                "grid": [512, 512],
                "channels": 8192,
                "bits": 2,
                "cardCount": len(spec["cardIds"]),
                "cardIds": spec["cardIds"],
                "bankSha256": bank_sha256,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        return spatial_index.MAGIC + struct.pack("<I", len(hdr)) + hdr + b"\x00" * 16

    grid_h, grid_w = spec["grid"]
    channels = int(spec["channels"])
    bits = int(spec["bits"])
    n_cards = len(spec["cardIds"])
    cells = np.zeros((n_cards, grid_h * grid_w, channels), dtype=np.float32)
    cells[:, :, 0] = 1.0
    sha_arg = ("0" * 64) if patch.get("wrongBankSha256") else (bank_sha256 if spec.get("bindBankSha256") else None)
    return spatial_index.encode_spatial(
        spec["cardIds"],
        cells,
        grid=(grid_h, grid_w),
        layer="patch_tokens",
        bits=bits,
        bank_sha256=sha_arg,
    )


def _materialize_case(case: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if "base" in case:
        base = copy.deepcopy(by_id[case["base"]])
        merged = {
            **base,
            **{k: v for k, v in case.items() if k not in ("base", "patch", "catalogPatch", "bankPatch", "spatialPatch", "duplicateBank")},
        }
        if "patch" in case:
            merged["manifest"].update(copy.deepcopy(case["patch"]))
        merged["catalogPatch"] = case.get("catalogPatch", {})
        merged["bankPatch"] = case.get("bankPatch", {})
        merged["spatialPatch"] = case.get("spatialPatch", {})
        merged["duplicateBank"] = case.get("duplicateBank", False)
    else:
        merged = copy.deepcopy(case)
        merged.setdefault("catalogPatch", {})
        merged.setdefault("bankPatch", {})
        merged.setdefault("spatialPatch", {})
        merged.setdefault("duplicateBank", False)

    manifest = merged["manifest"]
    cat_doc = copy.deepcopy(merged["catalog"])
    cat_patch = merged["catalogPatch"]
    if "overrideCardName" in cat_patch:
        cat_doc["cards"][0]["name"] = cat_patch["overrideCardName"]
    cat_bytes = json.dumps(cat_doc, separators=(",", ":")).encode("utf-8")
    cat_sha = hashlib.sha256(cat_bytes).hexdigest()

    bank_patch = merged["bankPatch"]
    bank_bytes = _build_bank_bytes(merged["bankSpec"], bank_patch)
    bank_sha = hashlib.sha256(bank_bytes).hexdigest()

    sp_bytes: bytes | None = None
    sp_sha: str | None = None
    if "spatialSpec" in merged:
        sp_patch = merged["spatialPatch"]
        sp_bytes = _build_spatial_bytes(merged["spatialSpec"], bank_sha, sp_patch)
        sp_sha = hashlib.sha256(sp_bytes).hexdigest()

    # Fill auto sha256/bytes
    cat_ref = manifest["catalog"]
    if cat_ref.get("sha256") == "<AUTO_CATALOG_SHA256>":
        cat_ref["sha256"] = ("f" * 64) if cat_patch.get("tamperSha256") else cat_sha
    if cat_ref.get("bytes") == -1:
        cat_ref["bytes"] = len(cat_bytes)
    if "overrideDeclaredBytes" in cat_patch:
        cat_ref["bytes"] = cat_patch["overrideDeclaredBytes"]
    if "overridePath" in cat_patch:
        cat_ref["path"] = cat_patch["overridePath"]
    if "overrideUrl" in cat_patch:
        cat_ref["url"] = cat_patch["overrideUrl"]

    bank_ref = manifest["banks"][0]
    if bank_ref.get("sha256") == "<AUTO_BANK_SHA256>":
        bank_ref["sha256"] = ("a" * 64) if bank_patch.get("tamperSha256") else bank_sha
    if bank_ref.get("bytes") == -1:
        bank_ref["bytes"] = len(bank_bytes)
    if "declaredBytesDelta" in bank_patch:
        bank_ref["bytes"] = len(bank_bytes) + int(bank_patch["declaredBytesDelta"])
    if "overrideDeclaredBytes" in bank_patch:
        bank_ref["bytes"] = bank_patch["overrideDeclaredBytes"]
    if "overridePath" in bank_patch:
        bank_ref["path"] = bank_patch["overridePath"]
    if "overrideUrl" in bank_patch:
        bank_ref["url"] = bank_patch["overrideUrl"]
    if "switchToUrl" in bank_patch:
        bank_ref.pop("path", None)
        bank_ref["url"] = bank_patch["switchToUrl"]
    if "overrideAcceptTau" in bank_patch:
        bank_ref["acceptTau"] = bank_patch["overrideAcceptTau"]

    if sp_bytes is not None and sp_sha is not None:
        if bank_ref.get("spatialSha256") == "<AUTO_SPATIAL_SHA256>":
            bank_ref["spatialSha256"] = sp_sha
        if bank_ref.get("spatialBytes") == -1:
            bank_ref["spatialBytes"] = len(sp_bytes)

    if merged["duplicateBank"]:
        manifest["banks"].append(copy.deepcopy(manifest["banks"][0]))

    return {
        "id": merged["id"],
        "expect": merged["expect"],
        "expectedMode": merged.get("expectedMode"),
        "expectedErrorCode": merged.get("expectedErrorCode"),
        "options": merged.get("options", {}),
        "manifest": manifest,
        "catalogBytes": cat_bytes,
        "bankBytes": bank_bytes,
        "spatialBytes": sp_bytes,
    }


def _load_cases() -> list[dict[str, Any]]:
    raw = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    cases = raw["cases"]
    by_id = {c["id"]: c for c in cases}
    return [_materialize_case(c, by_id) for c in cases]


ALL_CASES = _load_cases()


@pytest.mark.parametrize("case", ALL_CASES, ids=[c["id"] for c in ALL_CASES])
def test_pack_fixture_parity_suite(case: dict[str, Any]) -> None:
    opts = case["options"]
    val = validate_pack_manifest(
        case["manifest"],
        expected_pack_id=opts.get("expectedPackId"),
        reserved_pack_ids=opts.get("reservedPackIds"),
        model_profile=opts.get("modelProfile"),
    )
    all_issues = list(val.issues)

    if val.ok and val.manifest is not None:
        cat_issues, card_ids = validate_pack_catalog(case["catalogBytes"], val.manifest["catalog"])
        all_issues.extend(cat_issues)
        bank_ref = val.manifest["banks"][0]
        all_issues.extend(validate_pack_bank_bytes(case["bankBytes"], bank_ref, catalog_card_ids=card_ids))
        if case["spatialBytes"] is not None:
            all_issues.extend(validate_pack_spatial_bytes(case["spatialBytes"], bank_ref))

    if case["expect"] == "valid":
        assert all_issues == [], f"{case['id']} unexpectedly failed: {all_issues}"
        assert val.mode == case["expectedMode"]
        # Valid manifests must also pass packaged JSON Schema (both lightweight validator and jsonschema).
        schema = load_pack_schema()
        assert schema_errors(case["manifest"], schema, root_label="pack") == []
        jsonschema = pytest.importorskip("jsonschema")
        jsonschema.Draft202012Validator(schema).validate(case["manifest"])
    else:
        codes = [i.code for i in all_issues]
        assert case["expectedErrorCode"] in codes, (
            f"{case['id']}: expected error code {case['expectedErrorCode']!r}, got {codes} ({all_issues})"
        )


def test_pack_helpers_origins_matchers_and_accept_clamping() -> None:
    valid_remote = next(c for c in ALL_CASES if c["id"] == "valid-starforge-remote-japanese-pack")
    assert pack_origins(valid_remote["manifest"]) == (
        "https://cdn.example.com",
        "https://huggingface.co",
    )
    valid_local = next(c for c in ALL_CASES if c["id"] == "valid-toy-local-pack")
    assert pack_origins(valid_local["manifest"]) == ()

    matchers = valid_remote["manifest"]["streamMatchers"]
    # NFKC full-width + case-insensitive plain substring match (zero RegEx).
    assert match_stream_title(matchers, twitch_category="Ｓｔａｒｆｏｒｇｅ tcg") is True
    assert match_stream_title(matchers, youtube_title="Round 3: STARFORGE FINALS VOD") is True
    assert match_stream_title(matchers, youtube_title="Unrelated Chess Stream") is False

    assert clamp_pack_accept(0.01, -0.5) == (PACK_ACCEPT_TAU_MIN, PACK_ACCEPT_DELTA_MIN)
    assert clamp_pack_accept(1.5, 0.9) == (PACK_ACCEPT_TAU_MAX, PACK_ACCEPT_DELTA_MAX)

    # Also verify mDNS .local host rejection dynamically.
    from cardvision.pack.schema import validate_pack_https_url

    dot_local_issue = validate_pack_https_url("https://printer." + "local/bank.bin", path="banks[0].url")
    assert dot_local_issue is not None and dot_local_issue.code == "UNSAFE_URL"


def test_binary_parsers_reject_allocation_bombs_before_allocating() -> None:
    huge_bank = bank_binary.MAGIC + struct.pack("<I", bank_binary.MAX_BANK_HEADER_BYTES + 1) + b"{}"
    with pytest.raises(ValueError, match="header length"):
        bank_binary.decode(huge_bank)

    huge_spatial = spatial_index.MAGIC + struct.pack("<I", spatial_index.MAX_SPATIAL_HEADER_BYTES + 1) + b"{}"
    with pytest.raises(ValueError, match="header length"):
        spatial_index.decode_spatial(huge_spatial)


def test_gzip_bomb_stopped_mid_stream_against_decoded_cap() -> None:
    compressed = gzip.compress(b"A" * 200_000)

    class _FakeResp:
        def __init__(self, raw: bytes) -> None:
            self._bio = io.BytesIO(raw)
            self.headers = {"Content-Encoding": "gzip"}

        def read(self, n: int) -> bytes:
            return self._bio.read(n)

    with pytest.raises(Exception) as exc_info:
        _read_decoded_capped(_FakeResp(compressed), max_bytes=4096, path="bank", expected_bytes=None)
    assert exc_info.value.issue.code == "BYTE_CAP_EXCEEDED"


def test_remote_pack_verify_redirects_cors_and_downgrade_blocking() -> None:
    remote_case = next(c for c in ALL_CASES if c["id"] == "valid-starforge-remote-japanese-pack")
    manifest_bytes = json.dumps(remote_case["manifest"]).encode("utf-8")
    manifest_url = "https://huggingface.co/example/starforge/resolve/main/tabletopcv-pack.json"

    table: dict[str, tuple[str, bytes]] = {
        manifest_url: ("https://us.aws.cdn.hf.co/blobs/manifest.json", manifest_bytes),
        remote_case["manifest"]["catalog"]["url"]: (
            "https://cdn.example.com/packs/starforge/catalog.json",
            remote_case["catalogBytes"],
        ),
        remote_case["manifest"]["banks"][0]["url"]: (
            "https://us.aws.cdn.hf.co/blobs/bank.bin",
            remote_case["bankBytes"],
        ),
        remote_case["manifest"]["banks"][0]["spatialUrl"]: (
            "https://us.aws.cdn.hf.co/blobs/spatial.bin",
            remote_case["spatialBytes"],
        ),
    }

    def ok_fetcher(url: str, _max_bytes: int, _path: str) -> FetchedResource:
        final_url, body = table[url]
        return FetchedResource(url, final_url, 200, {"Access-Control-Allow-Origin": "*"}, body)

    rep_ok = verify_remote_pack(manifest_url, model_profile="universal-v0.20", fetcher=ok_fetcher)
    assert rep_ok.ok is True, rep_ok.issues
    assert rep_ok.pack_id == "starforge-jp-en"
    assert rep_ok.checked_profiles == ("universal-v0.20",)

    # Missing CORS wildcard must fail with CORS_MISSING.
    def no_cors_fetcher(url: str, _max_bytes: int, _path: str) -> FetchedResource:
        final_url, body = table[url]
        return FetchedResource(url, final_url, 200, {}, body)

    rep_cors = verify_remote_pack(manifest_url, fetcher=no_cors_fetcher)
    assert rep_cors.ok is False
    assert rep_cors.issues[0].code == "CORS_MISSING"

    # Echoed probe Origin (as Hugging Face returns on git-tracked JSON files) must pass.
    def echoed_origin_fetcher(url: str, _max_bytes: int, _path: str) -> FetchedResource:
        final_url, body = table[url]
        return FetchedResource(url, final_url, 200, {"Access-Control-Allow-Origin": CORS_PROBE_ORIGIN}, body)

    rep_echo = verify_remote_pack(manifest_url, model_profile="universal-v0.20", fetcher=echoed_origin_fetcher)
    assert rep_echo.ok is True, rep_echo.issues

    # Closed single-origin ACAO (e.g. https://huggingface.co without echoing probe) must fail.
    def closed_origin_fetcher(url: str, _max_bytes: int, _path: str) -> FetchedResource:
        final_url, body = table[url]
        return FetchedResource(url, final_url, 200, {"Access-Control-Allow-Origin": "https://huggingface.co"}, body)

    rep_closed = verify_remote_pack(manifest_url, fetcher=closed_origin_fetcher)
    assert rep_closed.ok is False
    assert rep_closed.issues[0].code == "CORS_MISSING"

    # Unsafe redirect target (to 127.0.0.1 or http:) must fail with UNSAFE_URL.
    def unsafe_redirect_fetcher(url: str, _max_bytes: int, _path: str) -> FetchedResource:
        _, body = table[url]
        return FetchedResource(url, "https://127.0.0.1/ssrf.bin", 200, {"Access-Control-Allow-Origin": "*"}, body)

    rep_ssrf = verify_remote_pack(manifest_url, fetcher=unsafe_redirect_fetcher)
    assert rep_ssrf.ok is False
    assert rep_ssrf.issues[0].code == "UNSAFE_URL"


def test_cli_pack_build_and_verify_roundtrip_local_and_hosted(tmp_path: Path, capsys) -> None:
    pytest.importorskip("cv2")
    pytest.importorskip("onnx")
    import test_browser_fixtures

    demo_dir = tmp_path / "demo"
    test_browser_fixtures.write_demo(demo_dir)
    capsys.readouterr()

    # 1. Local portable pack build from a release/ folder (never copies .onnx models!).
    local_out = tmp_path / "toy-pack-local"
    code = cli.main(
        [
            "pack",
            "build",
            "--release",
            str(demo_dir),
            "--out",
            str(local_out),
            "--twitch-category",
            "Toy Card Game",
            "--youtube-pattern",
            "Toy Game Showcase",
            "--json",
        ]
    )
    assert code == 0, capsys.readouterr()
    out_data = json.loads(capsys.readouterr().out)
    assert out_data["ok"] is True
    assert not any(p.suffix == ".onnx" for p in local_out.iterdir())
    assert (local_out / "tabletopcv-pack.json").is_file()

    # 2. Local pack verify succeeds.
    assert cli.main(["pack", "verify", str(local_out)]) == 0
    assert "OK:" in capsys.readouterr().out

    # 3. Tampering with catalog bytes fails local verify with BAD_SHA256 / BYTE_MISMATCH.
    cat_file = local_out / "catalog.json"
    cat_file.write_bytes(cat_file.read_bytes() + b" ")
    assert cli.main(["pack", "verify", str(local_out), "--json"]) == 1
    tampered = json.loads(capsys.readouterr().out)
    assert tampered["ok"] is False
    assert any(i["code"] == "BYTE_MISMATCH" for i in tampered["issues"])

    # 4. Hosted remote pack build with --base-url emits remote URLs, fails local-mode verify
    #    (zero network fallback!), and passes --manifest-only verify.
    hosted_out = tmp_path / "toy-pack-hosted"
    built = build_pack(
        demo_dir / "release",
        hosted_out,
        base_url="https://cdn.example.com/packs/toy/",
        homepage="https://example.com/toy",
    )
    assert built.manifest["catalog"]["url"] == "https://cdn.example.com/packs/toy/catalog.json"
    rep_local_refuses = verify_local_pack(hosted_out)
    assert rep_local_refuses.ok is False
    assert any(i.code == "MIXED_URL_PATH" for i in rep_local_refuses.issues)
    rep_manifest_only = verify_local_pack(hosted_out, manifest_only=True)
    assert rep_manifest_only.ok is True


def test_fetch_https_verified_sends_cors_probe_origin_and_checks_echo(monkeypatch, tmp_path: Path) -> None:
    import urllib.request

    seen_headers: list[dict[str, str]] = []

    class _FakeResp:
        def __init__(self, headers: dict[str, str], body: bytes) -> None:
            self.status = 200
            self.headers = headers
            self._bio = io.BytesIO(body)

        def read(self, n: int = -1) -> bytes:
            return self._bio.read(n)

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_exc: Any) -> None:
            return None

    def _install_opener(response_headers: dict[str, str], body: bytes = b"{}") -> None:
        class _FakeOpener:
            def open(self, req: urllib.request.Request, timeout: float = 30.0) -> _FakeResp:
                seen_headers.append({k.lower(): v for k, v in req.header_items()})
                return _FakeResp(response_headers, body)

        monkeypatch.setattr(urllib.request, "build_opener", lambda *_args, **_kw: _FakeOpener())

    url = "https://huggingface.co/example/demo/resolve/main/catalog.json"

    # 1. Server echoing our synthetic Origin passes.
    _install_opener({"Access-Control-Allow-Origin": CORS_PROBE_ORIGIN}, b'{"ok":true}')
    res = fetch_https_verified(url, max_bytes=1024, path="catalog")
    assert res.body == b'{"ok":true}'
    assert seen_headers[-1]["origin"] == CORS_PROBE_ORIGIN

    # 2. Server returning wildcard * passes.
    _install_opener({"Access-Control-Allow-Origin": "*"}, b"ok")
    assert fetch_https_verified(url, max_bytes=1024, path="catalog").body == b"ok"

    # 3. Server returning a closed origin (e.g. https://huggingface.co) fails with CORS_MISSING.
    _install_opener({"Access-Control-Allow-Origin": "https://huggingface.co"}, b"nope")
    with pytest.raises(_FetchFailure) as exc_closed:
        fetch_https_verified(url, max_bytes=1024, path="catalog")
    assert exc_closed.value.issue.code == "CORS_MISSING"

    # 4. Missing ACAO fails with CORS_MISSING.
    _install_opener({}, b"nope")
    with pytest.raises(_FetchFailure) as exc_missing:
        fetch_https_verified(url, max_bytes=1024, path="catalog")
    assert exc_missing.value.issue.code == "CORS_MISSING"

    # 5. Staged local remote manifest verifies against fetched remote assets.
    remote_case = next(c for c in ALL_CASES if c["id"] == "valid-starforge-remote-japanese-pack")
    staged_file = tmp_path / "tabletopcv-pack.json"
    staged_file.write_text(json.dumps(remote_case["manifest"]), encoding="utf-8")
    table = {
        remote_case["manifest"]["catalog"]["url"]: remote_case["catalogBytes"],
        remote_case["manifest"]["banks"][0]["url"]: remote_case["bankBytes"],
        remote_case["manifest"]["banks"][0]["spatialUrl"]: remote_case["spatialBytes"],
    }

    def _fetcher(u: str, _max_bytes: int, _path: str) -> FetchedResource:
        return FetchedResource(u, u, 200, {"Access-Control-Allow-Origin": CORS_PROBE_ORIGIN}, table[u])

    rep = verify_staged_remote_pack(staged_file, model_profile="universal-v0.20", fetcher=_fetcher)
    assert rep.ok is True, rep.issues
    assert rep.pack_id == "starforge-jp-en"

    # 6. 302 redirect hop forwards Origin probe and succeeds when final target returns ACAO: *.
    import urllib.error

    redirect_reqs: list[tuple[str, dict[str, str]]] = []

    class _RedirectOpener:
        def open(self, req: urllib.request.Request, timeout: float = 30.0) -> _FakeResp:
            redirect_reqs.append((req.full_url, {k.lower(): v for k, v in req.header_items()}))
            if req.full_url == url:
                raise urllib.error.HTTPError(
                    url,
                    302,
                    "Found",
                    {"Location": "https://cdn-lfs.hf.co/blobs/catalog.json"},  # type: ignore[arg-type]
                    None,
                )
            return _FakeResp({"Access-Control-Allow-Origin": "*"}, b'{"redirected":true}')

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_args, **_kw: _RedirectOpener())
    red_res = fetch_https_verified(url, max_bytes=1024, path="catalog")
    assert red_res.final_url == "https://cdn-lfs.hf.co/blobs/catalog.json"
    assert red_res.body == b'{"redirected":true}'
    assert len(redirect_reqs) == 2
    assert all(hdrs["origin"] == CORS_PROBE_ORIGIN for _, hdrs in redirect_reqs)

    # 7. Symlinked manifest or oversized manifest rejected before resolving/reading.
    sym = tmp_path / "sym-pack.json"
    sym.symlink_to(staged_file)
    rep_sym_local = verify_local_pack(sym)
    assert not rep_sym_local.ok and rep_sym_local.issues[0].code == "PATH_TRAVERSAL"
    rep_sym_staged = verify_staged_remote_pack(sym, fetcher=_fetcher)
    assert not rep_sym_staged.ok and rep_sym_staged.issues[0].code == "PATH_TRAVERSAL"

    huge = tmp_path / "huge-pack.json"
    huge.write_bytes(b" " * (260 * 1024))
    rep_huge = verify_staged_remote_pack(huge, fetcher=_fetcher)
    assert not rep_huge.ok and rep_huge.issues[0].code == "BYTE_CAP_EXCEEDED"

    # 8. CLI rejects --fetch-remote combined with --manifest-only.
    assert cli.main(["pack", "verify", str(staged_file), "--fetch-remote", "--manifest-only"]) == 2


def test_is_global_public_ip_blocks_private_loopback_metadata_multicast_and_mapped_ips() -> None:
    for public_ip in (
        "1.1.1.1",
        "93.184.216.34",
        "2606:4700:4700::1111",
        "::ffff:93.184.216.34",
        "64:ff9b::5db8:d822",
    ):
        assert _is_global_public_ip(public_ip) is True, public_ip

    for blocked_ip in (
        "",
        "not-an-ip",
        "0.0.0.0",
        "127.0.0.1",
        "127.255.255.254",
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",
        "100.64.0.1",
        "192.0.2.1",
        "198.18.0.1",
        "224.0.0.1",
        "240.0.0.1",
        "255.255.255.255",
        "::",
        "::1",
        "fe80::1",
        "fe80::1%en0",
        "fec0::1",
        "2606:4700:4700::1111%en0",
        "fc00::1",
        "fd12:3456::1",
        "ff02::1",
        "ff0e::1",
        "2001:db8::1",
        "::ffff:127.0.0.1",
        "::ffff:169.254.169.254",
        "::ffff:100.64.0.1",
        "::ffff:224.0.0.1",
        "64:ff9b::7f00:1",
        "64:ff9b::a9fe:a9fe",
        "64:ff9b::6440:1",
        "64:ff9b:1::1",
        "2002:7f00:1::1",
        "2002:0101:0101::1",
        "2001:0000:4136:e378:8000:63bf:3fff:fdd2",
    ):
        assert _is_global_public_ip(blocked_ip) is False, blocked_ip


def test_fetch_https_verified_pins_global_ips_blocks_rebinding_redirects_and_proxies(monkeypatch) -> None:
    import socket
    import ssl
    from cardvision.pack import verify as pack_verify

    # 1. Hostnames resolving to private/loopback/mixed/scoped IPs fail before any socket is created.
    socket_calls: list[Any] = []

    def _forbid_socket(*args: Any, **kwargs: Any) -> Any:
        socket_calls.append((args, kwargs))
        raise AssertionError("socket.socket must not be called for non-public DNS results")

    monkeypatch.setattr(socket, "socket", _forbid_socket)

    bad_resolutions: list[tuple[str, list[Any]]] = [
        ("127.0.0.1.nip.io", [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))]),
        ("meta.example.com", [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 443))]),
        ("sitelocal.example.com", [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fec0::1", 443, 0, 0))]),
        ("cgnat.example.com", [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("100.64.0.1", 443))]),
        (
            "mixed.example.com",
            [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443)),
            ],
        ),
        (
            "scoped.example.com",
            [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2606:4700:4700::1111", 443, 0, 5))],
        ),
    ]
    for hostname, infos in bad_resolutions:
        monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, _infos=infos, **_kw: _infos)
        with pytest.raises(_FetchFailure) as exc_info:
            fetch_https_verified(f"https://{hostname}/tabletopcv-pack.json", max_bytes=1024, path="manifest")
        assert exc_info.value.issue.code == "UNSAFE_URL", hostname
        rep = verify_remote_pack(f"https://{hostname}/tabletopcv-pack.json")
        assert rep.ok is False and rep.issues[0].code == "UNSAFE_URL", hostname
    assert socket_calls == []

    # Proxied tunnel attempt on _PinnedHTTPSConnection is rejected directly (even when DNS returns a public IP).
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_a, **_kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )
    tunneled = _PinnedHTTPSConnection("packs.example.com", 443, context=ssl.create_default_context(), verify_path="manifest")
    tunneled.set_tunnel("127.0.0.1.nip.io", 443)
    with pytest.raises(_FetchFailure) as exc_tunnel:
        tunneled.connect()
    assert exc_tunnel.value.issue.code == "UNSAFE_URL"
    assert "proxied HTTPS tunnels" in exc_tunnel.value.issue.message

    # 2. Single-lookup pinning defeats DNS rebinding, enforces SNI/hostname, ignores ambient HTTPS_PROXY,
    #    falls back across validated public IPs, and blocks redirects to private-IP hosts.
    class _FakeWrappedSocket:
        def __init__(self, raw_response: bytes) -> None:
            self._response = raw_response
            self.sent = bytearray()
            self.closed = False

        def sendall(self, data: bytes) -> None:
            self.sent.extend(data)

        def send(self, data: bytes) -> int:
            self.sent.extend(data)
            return len(data)

        def makefile(self, mode: str = "rb", *_args: Any, **_kwargs: Any) -> io.BytesIO:
            return io.BytesIO(self._response)

        def close(self) -> None:
            self.closed = True

    class _FakeRawSocket:
        def __init__(self, family: int, fail_addrs: set[str], connect_log: list[tuple[int, Any]], closed_log: list[str]) -> None:
            self.family = family
            self.timeout: float | None = None
            self.connected_to: Any = None
            self._fail_addrs = fail_addrs
            self._connect_log = connect_log
            self._closed_log = closed_log

        def settimeout(self, timeout: float | None) -> None:
            self.timeout = timeout

        def bind(self, _addr: Any) -> None:
            return None

        def connect(self, sockaddr: Any) -> None:
            self._connect_log.append((self.family, sockaddr))
            if str(sockaddr[0]) in self._fail_addrs:
                raise OSError(f"unreachable: {sockaddr[0]}")
            self.connected_to = sockaddr

        def close(self) -> None:
            self._closed_log.append(str(self.connected_to[0] if self.connected_to else self.family))

    dns_calls: list[tuple[str, int]] = []
    connect_log: list[tuple[int, Any]] = []
    closed_log: list[str] = []
    sni_hosts: list[str] = []
    sent_requests: list[bytes] = []
    responses_by_host: dict[str, bytes] = {
        "packs.example.com": (
            b"HTTP/1.1 200 OK\r\n"
            b"Access-Control-Allow-Origin: *\r\n"
            b"Content-Length: 11\r\n"
            b"\r\n"
            b'{"ok":true}'
        ),
        "redirect.example.com": (
            b"HTTP/1.1 302 Found\r\n"
            b"Location: https://127.0.0.1.nip.io/secret.json\r\n"
            b"Content-Length: 0\r\n"
            b"\r\n"
        ),
        "xn--bcher-kva.example": (
            b"HTTP/1.1 200 OK\r\n"
            b"Access-Control-Allow-Origin: *\r\n"
            b"Content-Length: 2\r\n"
            b"\r\n"
            b"{}"
        ),
        "xn--fsqu00a.xn--0zwm56d": (
            b"HTTP/1.1 200 OK\r\n"
            b"Access-Control-Allow-Origin: *\r\n"
            b"Content-Length: 2\r\n"
            b"\r\n"
            b"{}"
        ),
        "dot.example.com": (
            b"HTTP/1.1 200 OK\r\n"
            b"Access-Control-Allow-Origin: *\r\n"
            b"Content-Length: 11\r\n"
            b"\r\n"
            b'{"ok":true}'
        ),
    }
    fail_ips: set[str] = {"2606:4700:4700::1111"}
    rebind_count = 0

    def _fake_getaddrinfo(host: str, port: int, *_args: Any, **_kwargs: Any) -> list[Any]:
        nonlocal rebind_count
        dns_calls.append((host, int(port)))
        if host == "packs.example.com":
            rebind_count += 1
            if rebind_count == 1:
                return [
                    (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2606:4700:4700::1111", int(port), 0, 0)),
                    (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", int(port))),
                ]
            # Simulate DNS rebinding on any second lookup.
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", int(port)))]
        if host == "redirect.example.com":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", int(port)))]
        if host == "127.0.0.1.nip.io":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", int(port)))]
        if host == "xn--bcher-kva.example":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", int(port)))]
        if host == "xn--fsqu00a.xn--0zwm56d":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", int(port)))]
        if host == "dot.example.com":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", int(port)))]
        raise socket.gaierror(f"unknown host {host}")

    class _FakeSSLContext:
        verify_mode = ssl.CERT_REQUIRED
        check_hostname = True

        def __init__(self, *, fail_tls: bool = False) -> None:
            self._fail_tls = fail_tls

        def wrap_socket(self, sock: _FakeRawSocket, *, server_hostname: str) -> _FakeWrappedSocket:
            sni_hosts.append(server_hostname)
            if self._fail_tls:
                raise ssl.SSLError("certificate verify failed")
            wrapped = _FakeWrappedSocket(responses_by_host[server_hostname])
            sent_requests.append(wrapped.sent)
            return wrapped

    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8888")
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:8888")
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)
    monkeypatch.setattr(
        socket,
        "socket",
        lambda family, _type, _proto: _FakeRawSocket(family, fail_ips, connect_log, closed_log),
    )
    monkeypatch.setattr(pack_verify, "_ssl_context", lambda: _FakeSSLContext())

    # Single lookup + IPv6->IPv4 public fallback + pinned numeric IP connect + SNI = hostname + proxy ignored.
    ok_res = fetch_https_verified("https://packs.example.com/tabletopcv-pack.json", max_bytes=1024, path="manifest")
    assert ok_res.body == b'{"ok":true}'
    assert dns_calls == [("packs.example.com", 443)]
    assert connect_log == [
        (socket.AF_INET6, ("2606:4700:4700::1111", 443, 0, 0)),
        (socket.AF_INET, ("93.184.216.34", 443)),
    ]
    assert sni_hosts == ["packs.example.com"]
    assert len(closed_log) == 1  # Failed IPv6 socket was closed before IPv4 fallback.

    # Redirect hop to a DNS-to-private-IP host fails with UNSAFE_URL before creating a socket for hop 1.
    connect_before = len(connect_log)
    with pytest.raises(_FetchFailure) as exc_redir:
        fetch_https_verified("https://redirect.example.com/tabletopcv-pack.json", max_bytes=1024, path="manifest")
    assert exc_redir.value.issue.code == "UNSAFE_URL"
    assert len(connect_log) == connect_before + 1  # Connected only to redirect.example.com, never 127.0.0.1.

    # Raw Unicode IDNs and trailing ASCII/ideographic dots normalize to A-label for DNS, TLS SNI, and HTTP Host.
    idn_res = fetch_https_verified("https://bücher.example./pack.json", max_bytes=1024, path="manifest")
    assert idn_res.body == b"{}"
    assert dns_calls[-1] == ("xn--bcher-kva.example", 443)
    assert sni_hosts[-1] == "xn--bcher-kva.example"
    assert b"Host: xn--bcher-kva.example\r\n" in bytes(sent_requests[-1])

    cjk_res = fetch_https_verified("https://例子.测试\u3002/pack.json", max_bytes=1024, path="manifest")
    assert cjk_res.body == b"{}"
    assert dns_calls[-1] == ("xn--fsqu00a.xn--0zwm56d", 443)
    assert sni_hosts[-1] == "xn--fsqu00a.xn--0zwm56d"
    assert b"Host: xn--fsqu00a.xn--0zwm56d\r\n" in bytes(sent_requests[-1])

    dot_res = fetch_https_verified("https://dot.example.com\u3002/pack.json", max_bytes=1024, path="manifest")
    assert dot_res.body == b'{"ok":true}'
    assert dns_calls[-1] == ("dot.example.com", 443)
    assert sni_hosts[-1] == "dot.example.com"
    assert b"Host: dot.example.com\r\n" in bytes(sent_requests[-1])

    # Ideographic trailing dot on a raw loopback IP is rejected before DNS/connect.
    dns_before_ip_dot = len(dns_calls)
    with pytest.raises(_FetchFailure) as exc_ip_dot:
        fetch_https_verified("https://127.0.0.1\u3002/pack.json", max_bytes=1024, path="manifest")
    assert exc_ip_dot.value.issue.code == "UNSAFE_URL"
    assert len(dns_calls) == dns_before_ip_dot

    # TLS handshake error closes the raw TCP socket cleanly and surfaces FETCH_ERROR.
    closed_before = len(closed_log)
    monkeypatch.setattr(pack_verify, "_ssl_context", lambda: _FakeSSLContext(fail_tls=True))
    with pytest.raises(_FetchFailure) as exc_tls:
        fetch_https_verified("https://xn--bcher-kva.example/pack.json", max_bytes=1024, path="manifest")
    assert exc_tls.value.issue.code == "FETCH_ERROR"
    assert len(closed_log) == closed_before + 1


def test_pack_art_templates_resolution_origins_and_cli_providers(tmp_path: Path, capsys) -> None:
    # 1. All 4 real-world presets validate and resolve identically.
    assert (
        resolve_pack_card_art_url(PACK_ART_PROVIDERS["riftsight"], "OGN-001")
        == "https://assets.riftsight.gg/cards/OGN-001.webp"
    )
    assert (
        resolve_pack_card_art_url(
            PACK_ART_PROVIDERS["scryfall"],
            "ignored",
            {"scryfallId": "e8d3e4f1-1234-5678-9abc-def012345678"},
        )
        == "https://cards.scryfall.io/normal/front/e/8/e8d3e4f1-1234-5678-9abc-def012345678.jpg"
    )
    assert (
        resolve_pack_card_art_url(
            PACK_ART_PROVIDERS["tcgdex"],
            "swsh3-136",
            {"tcgdexPath": "swsh/swsh3/136"},
        )
        == "https://assets.tcgdex.net/en/swsh/swsh3/136/high.webp"
    )
    assert (
        resolve_pack_card_art_url(
            PACK_ART_PROVIDERS["lorcast"],
            "crd_abc123",
            {"lorcastId": "crd_abc123"},
        )
        == "https://cards.lorcast.io/card/digital/normal/crd_abc123.avif"
    )

    # 2. Missing IDs, short slices, non-template modes, traversal, and segment injection return None.
    assert resolve_pack_card_art_url({"mode": "namesOnly"}, "OGN-001") is None
    assert resolve_pack_card_art_url(PACK_ART_PROVIDERS["scryfall"], "x", {}) is None
    assert resolve_pack_card_art_url(PACK_ART_PROVIDERS["scryfall"], "x", {"scryfallId": "e"}) is None
    assert resolve_pack_card_art_url(PACK_ART_PROVIDERS["scryfall"], "x", {"scryfallId": "..abcdef"}) is None
    assert resolve_pack_card_art_url(PACK_ART_PROVIDERS["riftsight"], "../secret") is None
    assert resolve_pack_card_art_url(PACK_ART_PROVIDERS["riftsight"], "..") is None
    assert resolve_pack_card_art_url(PACK_ART_PROVIDERS["riftsight"], "a/b") is None
    assert resolve_pack_card_art_url(PACK_ART_PROVIDERS["tcgdex"], "x", {"tcgdexPath": "swsh/../136"}) is None
    assert resolve_pack_card_art_url(PACK_ART_PROVIDERS["tcgdex"], "x", {"tcgdexPath": "a/b/c/d/e/f/g"}) is None
    assert resolve_pack_card_art_url(PACK_ART_PROVIDERS["lorcast"], "x", {"lorcastId": "crd_a?x=1"}) is None

    # 3. pack_art_origin & sorted deduplicated pack_origins (even on local packs with template art).
    remote_scry = next(c for c in ALL_CASES if c["id"] == "valid-art-template-scryfall")
    assert pack_art_origin(remote_scry["manifest"]) == "https://cards.scryfall.io"
    assert pack_origins(remote_scry["manifest"]) == (
        "https://cards.scryfall.io",
        "https://cdn.example.com",
        "https://huggingface.co",
    )
    local_with_art = copy.deepcopy(next(c for c in ALL_CASES if c["id"] == "valid-toy-local-pack")["manifest"])
    local_with_art["art"] = dict(PACK_ART_PROVIDERS["riftsight"])
    assert pack_origins(local_with_art) == ("https://assets.riftsight.gg",)

    # 4. infer_model_profile recognizes v0.24.0/v0.20.0 hashes and 256/384-dim dinov2_224 universal recognizers.
    from cardvision import release_assets

    v024_rec_sha = next(a.sha256 for a in release_assets.ASSETS if a.name == release_assets.UNIVERSAL_RECOGNIZER_NAME)
    v020_rec_sha = next(a.sha256 for a in release_assets.V020_ASSETS if a.name == release_assets.UNIVERSAL_RECOGNIZER_NAME)
    assert infer_model_profile({"recognizer": {"sha256": v024_rec_sha}}) == "universal-v0.24"
    assert infer_model_profile({"recognizer": {"sha256": v020_rec_sha}}) == "universal-v0.20"
    assert infer_model_profile({"recognizer": {"preprocessing": "dinov2_224", "dim": 256}}) == "universal-v0.24"
    assert infer_model_profile({"recognizer": {"preprocessing": "dinov2_224", "dim": 384}}) == "universal-v0.24"
    assert infer_model_profile({"recognizer": {"preprocessing": "dinov2_224", "dim": 512, "version": "custom-512"}}) == "custom-512"

    # 5. CLI pack build --art-provider and --art-template + pack verify (local and remote mock).
    pytest.importorskip("cv2")
    pytest.importorskip("onnx")
    import test_browser_fixtures

    demo_dir = tmp_path / "demo"
    test_browser_fixtures.write_demo(demo_dir)
    capsys.readouterr()

    provider_out = tmp_path / "pack-scryfall"
    code = cli.main(
        [
            "pack",
            "build",
            "--release",
            str(demo_dir),
            "--out",
            str(provider_out),
            "--art-provider",
            "scryfall",
            "--json",
        ]
    )
    assert code == 0, capsys.readouterr()
    built_info = json.loads(capsys.readouterr().out)
    assert built_info["origins"] == ["https://cards.scryfall.io"]
    manifest = json.loads((provider_out / "tabletopcv-pack.json").read_text(encoding="utf-8"))
    assert manifest["art"] == PACK_ART_PROVIDERS["scryfall"]
    assert cli.main(["pack", "verify", str(provider_out)]) == 0
    assert "OK:" in capsys.readouterr().out

    # Custom template works; combining --art-provider and --art-template or missing attribution fails cleanly.
    custom_out = tmp_path / "pack-custom"
    built_custom = build_pack(
        demo_dir / "release",
        custom_out,
        art_template="https://images.example.org/cards/{cardId}.webp",
        art_attribution="Card art via Example",
        art_attribution_url="https://example.org",
    )
    assert built_custom.manifest["art"]["urlTemplate"] == "https://images.example.org/cards/{cardId}.webp"
    assert verify_local_pack(custom_out).ok is True

    with pytest.raises(Exception, match="cannot combine"):
        build_pack(
            demo_dir / "release",
            tmp_path / "bad-combo",
            art_provider="scryfall",
            art_template="https://images.example.org/{cardId}.webp",
        )
    with pytest.raises(Exception, match="attribution"):
        build_pack(
            demo_dir / "release",
            tmp_path / "missing-attr",
            art_template="https://images.example.org/{cardId}.webp",
        )

    # Remote pack verify succeeds cleanly when art.mode == "template" (never attempts to fetch urlTemplate).
    table = {
        "https://huggingface.co/example/scry/resolve/main/tabletopcv-pack.json": json.dumps(remote_scry["manifest"]).encode("utf-8"),
        remote_scry["manifest"]["catalog"]["url"]: remote_scry["catalogBytes"],
        remote_scry["manifest"]["banks"][0]["url"]: remote_scry["bankBytes"],
        remote_scry["manifest"]["banks"][0]["spatialUrl"]: remote_scry["spatialBytes"],
    }

    def _fetcher(u: str, _max: int, _path: str) -> FetchedResource:
        return FetchedResource(u, u, 200, {"Access-Control-Allow-Origin": "*"}, table[u])

    rep_remote = verify_remote_pack(
        "https://huggingface.co/example/scry/resolve/main/tabletopcv-pack.json",
        fetcher=_fetcher,
    )
    assert rep_remote.ok is True, rep_remote.issues
    assert rep_remote.origins == (
        "https://cards.scryfall.io",
        "https://cdn.example.com",
        "https://huggingface.co",
    )

    # 6. IDN punycode origin parity, allow_art_template=False gate, and trailing newline rejection.
    idn_case = next(c for c in ALL_CASES if c["id"] == "valid-art-template-idn-punycode")
    assert pack_art_origin(idn_case["manifest"]) == "https://xn--bcher-kva.example"
    assert (
        resolve_pack_card_art_url(idn_case["manifest"]["art"], "C-1")
        == "https://xn--bcher-kva.example/C-1.jpg"
        or resolve_pack_card_art_url(idn_case["manifest"]["art"], "C-1")
        == "https://bücher.example/C-1.jpg"
    )
    disallowed = validate_pack_manifest(remote_scry["manifest"], allow_art_template=False)
    assert disallowed.ok is False
    assert "UNSUPPORTED_ART_MODE" in disallowed.codes
    assert resolve_pack_card_art_url(PACK_ART_PROVIDERS["riftsight"], "OGN-001\n") is None
    assert resolve_pack_card_art_url(PACK_ART_PROVIDERS["tcgdex"], "x", {"tcgdexPath": "swsh/swsh3/136\n"}) is None
    assert resolve_pack_card_art_url(PACK_ART_PROVIDERS["scryfall"], "x", {"scryfallId": "e8d3e4f1\n"}) is None

