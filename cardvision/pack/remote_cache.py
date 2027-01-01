# SPDX-License-Identifier: Apache-2.0
"""Verified local cache for remote HTTPS TabletopCV Game Pack v1 manifests and assets."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit, urlunsplit

from cardvision.pack.build import PACK_MANIFEST_NAME
from cardvision.pack.schema import (
    PACK_MAX_BANK_BYTES,
    PACK_MAX_CATALOG_BYTES,
    PACK_MAX_MANIFEST_BYTES,
    PACK_MAX_SPATIAL_BYTES,
    PackError,
    PackIssue,
    select_pack_bank,
    validate_pack_bank_bytes,
    validate_pack_catalog,
    validate_pack_https_url,
    validate_pack_local_path,
    validate_pack_manifest,
    validate_pack_spatial_bytes,
)
from cardvision.pack.verify import (
    FetchFn,
    _FetchFailure,
    _make_remote_fetcher,
    verify_local_pack,
)

_CACHE_META_NAME = ".tabletopcv-cache.json"
_MAX_CACHE_META_BYTES = 16 * 1024
_RESERVED_CACHE_FILES = frozenset({PACK_MANIFEST_NAME, _CACHE_META_NAME})


def resolve_pack_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Resolve the local cache root for verified remote HTTPS packs."""
    if cache_dir is not None:
        if isinstance(cache_dir, str) and not cache_dir.strip():
            raise PackError(PackIssue("INVALID_SCHEMA", "cache_dir", "cache directory path must not be empty"))
        return Path(cache_dir).expanduser()
    env_dir = os.environ.get("TABLETOPCV_PACK_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        xdg_path = Path(xdg_cache).expanduser()
        if xdg_path.is_absolute():
            return xdg_path / "tabletopcv" / "packs"
    return Path.home() / ".cache" / "tabletopcv" / "packs"


def _canonicalize_manifest_url(manifest_url: str) -> str:
    err = validate_pack_https_url(manifest_url, path="manifest", forbid_onnx=True)
    if err is not None:
        raise PackError(err)
    parsed = urlsplit(manifest_url)
    host = (parsed.hostname or "").lower().rstrip(".")
    try:
        ascii_host = host.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise PackError(PackIssue("UNSAFE_URL", "manifest", f"invalid host encoding: {exc}")) from None
    port = parsed.port
    netloc = ascii_host if port is None or port == 443 else f"{ascii_host}:{port}"
    path = parsed.path or "/"
    return urlunsplit(("https", netloc, path, parsed.query, ""))


def _cache_entry_key(canonical_url: str) -> str:
    return hashlib.sha256(canonical_url.encode("utf-8")).hexdigest()


def _cache_satisfies_profile(entry_dir: Path, profile: str | None) -> bool:
    meta_path = entry_dir / _CACHE_META_NAME
    if meta_path.is_symlink():
        return False
    if not meta_path.exists():
        return True
    if not meta_path.is_file():
        return False
    try:
        st = meta_path.lstat()
        if st.st_size > _MAX_CACHE_META_BYTES:
            return False
        doc = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(doc, Mapping):
        return False
    selected = doc.get("selectedProfile")
    if selected is not None and not isinstance(selected, str):
        return False
    # If only a single profile subset was cached, a full-pack request (profile=None) must re-fetch.
    if selected is not None and profile is None:
        return False
    return True


def _warm_cache_valid(entry_dir: Path, profile: str | None) -> bool:
    if entry_dir.is_symlink() or not entry_dir.is_dir():
        return False
    if not (entry_dir / PACK_MANIFEST_NAME).is_file():
        return False
    if not _cache_satisfies_profile(entry_dir, profile):
        return False
    return verify_local_pack(entry_dir, model_profile=profile).ok


def _reserve_cache_file(
    filename: str,
    *,
    path: str,
    url: str,
    expected_sha256: str,
    expected_bytes: int,
    reserved: dict[str, tuple[str, str, int]],
) -> None:
    if filename in _RESERVED_CACHE_FILES:
        raise PackError(PackIssue("PATH_TRAVERSAL", path, f"filename {filename!r} collides with reserved cache metadata"))
    name_err = validate_pack_local_path(filename, path=path)
    if name_err is not None:
        raise PackError(name_err)
    existing = reserved.get(filename)
    if existing is not None and existing != (url, expected_sha256, expected_bytes):
        raise PackError(PackIssue("ASSET_MISMATCH", path, f"conflicting assets share filename {filename!r}"))
    reserved[filename] = (url, expected_sha256, expected_bytes)


def _resolve_relative_asset_url(final_manifest_url: str, rel_name: str, *, path: str) -> str:
    name_err = validate_pack_local_path(rel_name, path=path)
    if name_err is not None:
        raise PackError(name_err)
    resolved = urljoin(final_manifest_url, rel_name)
    url_err = validate_pack_https_url(resolved, path=path, forbid_onnx=True)
    if url_err is not None:
        raise PackError(url_err)
    return resolved


def _swap_dir_into_place(
    stage_dir: Path,
    entry_dir: Path,
    *,
    cache_root: Path,
    replace_existing: bool,
    profile: str | None,
) -> None:
    if entry_dir.is_symlink():
        raise PackError(PackIssue("PATH_TRAVERSAL", "cache", f"cache entry {entry_dir} must not be a symlink"))
    if entry_dir.exists() and not entry_dir.is_dir():
        raise PackError(PackIssue("INVALID_SCHEMA", "cache", f"cache entry is not a directory: {entry_dir}"))

    if not replace_existing:
        try:
            os.rename(stage_dir, entry_dir)
            return
        except OSError:
            if _warm_cache_valid(entry_dir, profile):
                return

    if entry_dir.is_symlink():
        raise PackError(PackIssue("PATH_TRAVERSAL", "cache", f"cache entry {entry_dir} must not be a symlink"))

    backup_dir = cache_root / f".old-{entry_dir.name[:12]}-{uuid.uuid4().hex}"
    moved_old = False
    try:
        if entry_dir.exists():
            try:
                os.rename(entry_dir, backup_dir)
                moved_old = True
            except FileNotFoundError:
                pass
        try:
            os.rename(stage_dir, entry_dir)
        except OSError as exc:
            if not replace_existing and _warm_cache_valid(entry_dir, profile):
                return
            if moved_old and backup_dir.exists() and not entry_dir.exists():
                try:
                    os.rename(backup_dir, entry_dir)
                    moved_old = False
                except OSError:
                    pass
            raise PackError(PackIssue("FETCH_ERROR", "cache", f"failed to commit cached pack: {exc}")) from None
    finally:
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def fetch_and_cache_remote_pack(
    manifest_url: str,
    *,
    cache_dir: str | Path | None = None,
    refresh: bool = False,
    profile: str | None = None,
    timeout: float = 30.0,
    fetcher: FetchFn | None = None,
) -> Path:
    """Fetch, SHA-256-verify, and atomically cache a remote HTTPS Game Pack v1 manifest.

    Returns the verified local ``tabletopcv-pack.json`` path inside the content-keyed cache
    directory. On warm cache hits (when ``refresh`` is ``False``), returns immediately with zero
    network requests after re-verifying every cached asset's SHA-256 on disk.
    """
    canonical_url = _canonicalize_manifest_url(manifest_url)
    cache_root = resolve_pack_cache_dir(cache_dir)
    if cache_root.exists() and not cache_root.is_dir():
        raise PackError(PackIssue("INVALID_SCHEMA", "cache_dir", f"cache path is not a directory: {cache_root}"))

    cache_key = _cache_entry_key(canonical_url)
    entry_dir = cache_root / cache_key
    if entry_dir.is_symlink():
        raise PackError(PackIssue("PATH_TRAVERSAL", "cache", f"cache entry {entry_dir} must not be a symlink"))

    if not refresh and _warm_cache_valid(entry_dir, profile):
        return entry_dir / PACK_MANIFEST_NAME

    # CLI/Python downloads do not need CORS headers, while keeping full redirect/TLS/cap hardening.
    fetch = _make_remote_fetcher(require_cors=False, timeout=timeout, fetcher=fetcher)
    try:
        manifest_res = fetch(canonical_url, PACK_MAX_MANIFEST_BYTES, "manifest", None)
    except _FetchFailure as fail:
        raise PackError(fail.issue) from None

    try:
        raw_doc = json.loads(manifest_res.body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PackError(PackIssue("INVALID_SCHEMA", "manifest", f"not valid UTF-8 JSON: {exc}")) from None

    val = validate_pack_manifest(raw_doc, model_profile=profile)
    if not val.ok or val.manifest is None or val.mode not in ("local", "remote"):
        raise PackError(val.issues or (PackIssue("INVALID_SCHEMA", "manifest", "invalid pack manifest"),))

    manifest = val.manifest
    source_mode = val.mode
    banks_to_cache = [select_pack_bank(manifest, profile)] if profile is not None else list(manifest["banks"])

    staged_files: dict[str, bytes] = {}
    reserved: dict[str, tuple[str, str, int]] = {}

    cat_src = dict(manifest["catalog"])
    cat_bytes_expected = int(cat_src["bytes"])
    cat_sha = str(cat_src["sha256"])
    if source_mode == "local":
        cat_fname = str(cat_src["path"])
        cat_url = _resolve_relative_asset_url(manifest_res.final_url, cat_fname, path="catalog.path")
    else:
        cat_fname = "catalog.json"
        cat_url = str(cat_src["url"])
    _reserve_cache_file(
        cat_fname,
        path="catalog",
        url=cat_url,
        expected_sha256=cat_sha,
        expected_bytes=cat_bytes_expected,
        reserved=reserved,
    )

    try:
        cat_res = fetch(cat_url, PACK_MAX_CATALOG_BYTES, "catalog", cat_bytes_expected)
    except _FetchFailure as fail:
        raise PackError(fail.issue) from None
    cat_issues, card_ids = validate_pack_catalog(cat_res.body, cat_src)
    if cat_issues:
        raise PackError(cat_issues)
    staged_files[cat_fname] = cat_res.body

    local_catalog = dict(cat_src)
    local_catalog.pop("url", None)
    local_catalog["path"] = cat_fname

    local_banks: list[dict[str, Any]] = []
    multi_bank = len(banks_to_cache) > 1
    for idx, raw_bank in enumerate(banks_to_cache):
        bank_ref = dict(raw_bank)
        bank_profile = str(bank_ref["modelProfile"])
        bank_bytes_expected = int(bank_ref["bytes"])
        bank_sha = str(bank_ref["sha256"])
        bank_path_label = f"banks[{bank_profile}]"

        if source_mode == "local":
            bank_fname = str(bank_ref["path"])
            bank_url = _resolve_relative_asset_url(
                manifest_res.final_url, bank_fname, path=f"{bank_path_label}.path"
            )
        else:
            bank_fname = f"bank-{idx}.bin" if multi_bank else "bank.bin"
            bank_url = str(bank_ref["url"])
        _reserve_cache_file(
            bank_fname,
            path=bank_path_label,
            url=bank_url,
            expected_sha256=bank_sha,
            expected_bytes=bank_bytes_expected,
            reserved=reserved,
        )

        if bank_fname not in staged_files:
            try:
                bank_res = fetch(bank_url, PACK_MAX_BANK_BYTES, bank_path_label, bank_bytes_expected)
            except _FetchFailure as fail:
                raise PackError(fail.issue) from None
            bank_issues = validate_pack_bank_bytes(bank_res.body, bank_ref, catalog_card_ids=card_ids)
            if bank_issues:
                raise PackError(bank_issues)
            staged_files[bank_fname] = bank_res.body

        local_bank = dict(bank_ref)
        local_bank.pop("url", None)
        local_bank["path"] = bank_fname

        has_spatial = "spatialPath" in bank_ref or "spatialUrl" in bank_ref
        if has_spatial:
            sp_bytes_expected = int(bank_ref["spatialBytes"])
            sp_sha = str(bank_ref["spatialSha256"])
            sp_path_label = f"{bank_path_label}.spatial"
            if source_mode == "local":
                sp_fname = str(bank_ref["spatialPath"])
                sp_url = _resolve_relative_asset_url(
                    manifest_res.final_url, sp_fname, path=f"{sp_path_label}.path"
                )
            else:
                sp_fname = f"spatial-{idx}.bin" if multi_bank else "spatial.bin"
                sp_url = str(bank_ref["spatialUrl"])
            _reserve_cache_file(
                sp_fname,
                path=sp_path_label,
                url=sp_url,
                expected_sha256=sp_sha,
                expected_bytes=sp_bytes_expected,
                reserved=reserved,
            )

            if sp_fname not in staged_files:
                try:
                    sp_res = fetch(sp_url, PACK_MAX_SPATIAL_BYTES, sp_path_label, sp_bytes_expected)
                except _FetchFailure as fail:
                    raise PackError(fail.issue) from None
                sp_issues = validate_pack_spatial_bytes(sp_res.body, bank_ref)
                if sp_issues:
                    raise PackError(sp_issues)
                staged_files[sp_fname] = sp_res.body

            local_bank.pop("spatialUrl", None)
            local_bank["spatialPath"] = sp_fname

        local_banks.append(local_bank)

    local_manifest = dict(manifest)
    local_manifest["catalog"] = local_catalog
    local_manifest["banks"] = local_banks
    local_manifest_bytes = (json.dumps(local_manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    if len(local_manifest_bytes) > PACK_MAX_MANIFEST_BYTES:
        raise PackError(
            PackIssue(
                "BYTE_CAP_EXCEEDED",
                "manifest",
                f"cached manifest is {len(local_manifest_bytes)} bytes, exceeding cap {PACK_MAX_MANIFEST_BYTES}",
            )
        )

    cache_meta_bytes = (
        json.dumps(
            {
                "canonicalUrl": canonical_url,
                "sourceMode": source_mode,
                "selectedProfile": profile,
            },
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")

    cache_root.mkdir(parents=True, exist_ok=True)
    if entry_dir.is_symlink():
        raise PackError(PackIssue("PATH_TRAVERSAL", "cache", f"cache entry {entry_dir} must not be a symlink"))

    stage_dir = Path(tempfile.mkdtemp(prefix=".tmp-", dir=str(cache_root)))
    try:
        for fname, data in staged_files.items():
            (stage_dir / fname).write_bytes(data)
        (stage_dir / PACK_MANIFEST_NAME).write_bytes(local_manifest_bytes)
        (stage_dir / _CACHE_META_NAME).write_bytes(cache_meta_bytes)

        staged_report = verify_local_pack(stage_dir, model_profile=profile)
        if not staged_report.ok:
            raise PackError(staged_report.issues)

        _swap_dir_into_place(
            stage_dir,
            entry_dir,
            cache_root=cache_root,
            replace_existing=refresh,
            profile=profile,
        )
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    return entry_dir / PACK_MANIFEST_NAME
