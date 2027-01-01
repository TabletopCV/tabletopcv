# SPDX-License-Identifier: Apache-2.0
"""Verified local cache for remote HTTPS TabletopCV Game Pack v1 manifests and assets."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
import threading
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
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
_RESERVED_CACHE_FILES = frozenset({PACK_MANIFEST_NAME.casefold(), _CACHE_META_NAME.casefold()})
_ENTRY_LOCKS_GUARD = threading.Lock()
_ENTRY_LOCKS: dict[str, threading.Lock] = {}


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


def _cache_entry_key(canonical_url: str, profile: str | None = None) -> str:
    return hashlib.sha256(f"{canonical_url}\0{profile or ''}".encode("utf-8")).hexdigest()


def _lstat_mode_if_exists(path: Path) -> int | None:
    try:
        return os.lstat(path).st_mode
    except FileNotFoundError:
        return None


def _inspect_cache_root(cache_root: Path) -> bool:
    """Return True if ``cache_root`` exists as a usable directory, False if absent."""
    try:
        l_st = os.lstat(cache_root)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise PackError(
            PackIssue("FETCH_ERROR", "cache_dir", f"cannot inspect cache directory {cache_root}: {exc}")
        ) from None
    if stat.S_ISLNK(l_st.st_mode):
        try:
            t_st = os.stat(cache_root)
        except OSError as exc:
            raise PackError(
                PackIssue("FETCH_ERROR", "cache_dir", f"cache directory {cache_root} is an unreadable symlink: {exc}")
            ) from None
        if not stat.S_ISDIR(t_st.st_mode):
            raise PackError(PackIssue("INVALID_SCHEMA", "cache_dir", f"cache path is not a directory: {cache_root}"))
        return True
    if not stat.S_ISDIR(l_st.st_mode):
        raise PackError(PackIssue("INVALID_SCHEMA", "cache_dir", f"cache path is not a directory: {cache_root}"))
    return True


def _check_entry_dir_safe(entry_dir: Path) -> int | None:
    try:
        mode = _lstat_mode_if_exists(entry_dir)
    except OSError as exc:
        raise PackError(PackIssue("FETCH_ERROR", "cache", f"cannot inspect cache entry {entry_dir}: {exc}")) from None
    if mode is None:
        return None
    if stat.S_ISLNK(mode):
        raise PackError(PackIssue("PATH_TRAVERSAL", "cache", f"cache entry {entry_dir} must not be a symlink"))
    if not stat.S_ISDIR(mode):
        raise PackError(PackIssue("INVALID_SCHEMA", "cache", f"cache entry is not a directory: {entry_dir}"))
    return mode


def _thread_lock_for(cache_root: Path, cache_key: str) -> threading.Lock:
    lock_id = f"{os.path.realpath(str(cache_root))}\0{cache_key}"
    with _ENTRY_LOCKS_GUARD:
        lock = _ENTRY_LOCKS.get(lock_id)
        if lock is None:
            lock = threading.Lock()
            _ENTRY_LOCKS[lock_id] = lock
        return lock


@contextmanager
def _entry_lock(cache_root: Path, cache_key: str) -> Iterator[None]:
    """Serialize in-process threads and separate processes touching one cache entry."""
    thread_lock = _thread_lock_for(cache_root, cache_key)
    lock_path = cache_root / f".{cache_key}.lock"
    with thread_lock:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        except OSError as exc:
            raise PackError(PackIssue("FETCH_ERROR", "cache_dir", f"cannot open cache lock {lock_path}: {exc}")) from None
        locked_flock = False
        locked_msvcrt = False
        try:
            if os.name == "nt":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"\0")
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                locked_msvcrt = True
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX)
                locked_flock = True
        except OSError as exc:
            os.close(fd)
            raise PackError(PackIssue("FETCH_ERROR", "cache_dir", f"cannot lock cache entry {lock_path}: {exc}")) from None
        try:
            yield
        finally:
            try:
                if locked_flock:
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_UN)
                elif locked_msvcrt:
                    import msvcrt

                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            os.close(fd)


def _cache_satisfies_meta(entry_dir: Path, profile: str | None, *, canonical_url: str) -> bool:
    meta_path = entry_dir / _CACHE_META_NAME
    try:
        st = os.lstat(meta_path)
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode) or st.st_size > _MAX_CACHE_META_BYTES:
        return False
    try:
        doc = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(doc, Mapping):
        return False
    if doc.get("canonicalUrl") != canonical_url:
        return False
    return doc.get("selectedProfile") == profile


def _warm_cache_valid(entry_dir: Path, profile: str | None, *, canonical_url: str) -> bool:
    try:
        mode = _lstat_mode_if_exists(entry_dir)
    except OSError:
        return False
    if mode is None or not stat.S_ISDIR(mode):
        return False
    manifest_path = entry_dir / PACK_MANIFEST_NAME
    try:
        manifest_mode = _lstat_mode_if_exists(manifest_path)
    except OSError:
        return False
    if manifest_mode is None or not stat.S_ISREG(manifest_mode):
        return False
    if not _cache_satisfies_meta(entry_dir, profile, canonical_url=canonical_url):
        return False
    return verify_local_pack(entry_dir, model_profile=profile).ok


def _reserve_cache_file(
    filename: str,
    *,
    path: str,
    url: str,
    expected_sha256: str,
    expected_bytes: int,
    reserved: dict[str, tuple[str, str, str, int]],
) -> None:
    if filename.endswith("."):
        raise PackError(PackIssue("PATH_TRAVERSAL", path, f"filename {filename!r} must not end with '.'"))
    folded = filename.casefold()
    if folded in _RESERVED_CACHE_FILES:
        raise PackError(PackIssue("PATH_TRAVERSAL", path, f"filename {filename!r} collides with reserved cache metadata"))
    name_err = validate_pack_local_path(filename, path=path)
    if name_err is not None:
        raise PackError(name_err)
    existing = reserved.get(folded)
    if existing is not None and existing != (filename, url, expected_sha256, expected_bytes):
        raise PackError(PackIssue("ASSET_MISMATCH", path, f"conflicting assets share filename {filename!r}"))
    reserved[folded] = (filename, url, expected_sha256, expected_bytes)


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
    canonical_url: str,
) -> None:
    backup_dir = cache_root / f".old-{entry_dir.name[:12]}-{uuid.uuid4().hex}"
    moved_old = False
    keep_backup = False
    try:
        mode = _check_entry_dir_safe(entry_dir)
        if mode is not None:
            if not replace_existing and _warm_cache_valid(entry_dir, profile, canonical_url=canonical_url):
                return
            os.rename(entry_dir, backup_dir)
            moved_old = True
        try:
            os.rename(stage_dir, entry_dir)
        except OSError as exc:
            if not replace_existing and _warm_cache_valid(entry_dir, profile, canonical_url=canonical_url):
                return
            if moved_old:
                try:
                    entry_now = _lstat_mode_if_exists(entry_dir)
                    backup_now = _lstat_mode_if_exists(backup_dir)
                except OSError:
                    entry_now = None
                    backup_now = None
                if entry_now is None and backup_now is not None:
                    try:
                        os.rename(backup_dir, entry_dir)
                        moved_old = False
                    except OSError:
                        keep_backup = True
                elif entry_now is None:
                    keep_backup = True
            raise PackError(PackIssue("FETCH_ERROR", "cache", f"failed to commit cached pack: {exc}")) from None
    finally:
        if moved_old and not keep_backup:
            try:
                entry_after = _lstat_mode_if_exists(entry_dir)
                backup_after = _lstat_mode_if_exists(backup_dir)
            except OSError:
                entry_after = None
                backup_after = None
            if entry_after is not None and stat.S_ISDIR(entry_after) and backup_after is not None:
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
    cache_root_exists = _inspect_cache_root(cache_root)

    cache_key = _cache_entry_key(canonical_url, profile)
    entry_dir = cache_root / cache_key
    if cache_root_exists:
        _check_entry_dir_safe(entry_dir)
        if not refresh:
            with _entry_lock(cache_root, cache_key):
                _check_entry_dir_safe(entry_dir)
                if _warm_cache_valid(entry_dir, profile, canonical_url=canonical_url):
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
    multi_bank = len(banks_to_cache) > 1

    # Validate and reserve every asset filename and URL before downloading any asset bytes.
    reserved: dict[str, tuple[str, str, str, int]] = {}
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

    bank_plans: list[dict[str, Any]] = []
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

        spatial_plan: tuple[str, str, int, str] | None = None
        if "spatialPath" in bank_ref or "spatialUrl" in bank_ref:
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
            spatial_plan = (sp_fname, sp_url, sp_bytes_expected, sp_path_label)

        bank_plans.append(
            {
                "bank_ref": bank_ref,
                "bank_fname": bank_fname,
                "bank_url": bank_url,
                "bank_bytes": bank_bytes_expected,
                "bank_label": bank_path_label,
                "spatial": spatial_plan,
            }
        )

    staged_files: dict[str, bytes] = {}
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
    for plan in bank_plans:
        bank_ref = plan["bank_ref"]
        bank_fname = plan["bank_fname"]
        if bank_fname not in staged_files:
            try:
                bank_res = fetch(plan["bank_url"], PACK_MAX_BANK_BYTES, plan["bank_label"], plan["bank_bytes"])
            except _FetchFailure as fail:
                raise PackError(fail.issue) from None
            bank_issues = validate_pack_bank_bytes(bank_res.body, bank_ref, catalog_card_ids=card_ids)
            if bank_issues:
                raise PackError(bank_issues)
            staged_files[bank_fname] = bank_res.body

        local_bank = dict(bank_ref)
        local_bank.pop("url", None)
        local_bank["path"] = bank_fname

        spatial_plan = plan["spatial"]
        if spatial_plan is not None:
            sp_fname, sp_url, sp_bytes_expected, sp_path_label = spatial_plan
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

    try:
        cache_root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise PackError(
            PackIssue("FETCH_ERROR", "cache_dir", f"cannot create cache directory {cache_root}: {exc}")
        ) from None
    _inspect_cache_root(cache_root)
    _check_entry_dir_safe(entry_dir)

    try:
        stage_dir = Path(tempfile.mkdtemp(prefix=".tmp-", dir=str(cache_root)))
    except OSError as exc:
        raise PackError(
            PackIssue("FETCH_ERROR", "cache_dir", f"cannot create staging directory in {cache_root}: {exc}")
        ) from None
    try:
        try:
            for fname, data in staged_files.items():
                (stage_dir / fname).write_bytes(data)
            (stage_dir / PACK_MANIFEST_NAME).write_bytes(local_manifest_bytes)
            (stage_dir / _CACHE_META_NAME).write_bytes(cache_meta_bytes)
        except OSError as exc:
            raise PackError(
                PackIssue("FETCH_ERROR", "cache_dir", f"cannot write cached pack files: {exc}")
            ) from None

        staged_report = verify_local_pack(stage_dir, model_profile=profile)
        if not staged_report.ok:
            raise PackError(staged_report.issues)

        with _entry_lock(cache_root, cache_key):
            _swap_dir_into_place(
                stage_dir,
                entry_dir,
                cache_root=cache_root,
                replace_existing=refresh,
                profile=profile,
                canonical_url=canonical_url,
            )
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    return entry_dir / PACK_MANIFEST_NAME
