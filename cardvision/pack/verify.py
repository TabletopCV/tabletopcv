# SPDX-License-Identifier: Apache-2.0
"""Local folder and live HTTPS verification for TabletopCV Game Pack v1 (``tabletopcv-pack.json``)."""

from __future__ import annotations

import http.client
import ipaddress
import json
import socket
import ssl
import urllib.error
import urllib.request
import zlib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit, urlunsplit

from cardvision.pack.build import PACK_MANIFEST_NAME
from cardvision.pack.schema import (
    PACK_MAX_BANK_BYTES,
    PACK_MAX_CATALOG_BYTES,
    PACK_MAX_MANIFEST_BYTES,
    PACK_MAX_SPATIAL_BYTES,
    PackErrorCode,
    PackIssue,
    pack_origins,
    select_pack_bank,
    validate_pack_bank_bytes,
    validate_pack_catalog,
    validate_pack_https_url,
    validate_pack_manifest,
    validate_pack_spatial_bytes,
)

MAX_HTTPS_REDIRECTS = 5
_STREAM_CHUNK_BYTES = 64 * 1024
CORS_PROBE_ORIGIN = "https://tabletopcv-cors-probe.invalid"


def _cors_header_allowed(headers: Mapping[str, str], probe_origin: str = CORS_PROBE_ORIGIN) -> tuple[bool, str]:
    """Return ``(ok, acao)`` where ``ok`` holds for ``*`` or an echoed probe ``Origin``."""
    acao = {k.lower(): v for k, v in headers.items()}.get("access-control-allow-origin", "").strip()
    return (acao == "*" or acao == probe_origin), acao


@dataclass(frozen=True)
class FetchedResource:
    """One verified remote fetch result (for live verify and offline mock tests)."""

    url: str
    final_url: str
    status: int
    headers: Mapping[str, str]
    body: bytes


FetchFn = Callable[[str, int, str], FetchedResource]


@dataclass(frozen=True)
class PackVerifyReport:
    """Outcome of ``verify_local_pack`` or ``verify_remote_pack``."""

    ok: bool
    target: str
    mode: str | None
    pack_id: str | None
    origins: tuple[str, ...]
    checked_profiles: tuple[str, ...]
    issues: tuple[PackIssue, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "target": self.target,
            "mode": self.mode,
            "packId": self.pack_id,
            "origins": list(self.origins),
            "checkedProfiles": list(self.checked_profiles),
            "issues": [i.to_json() for i in self.issues],
        }


class _FetchFailure(Exception):
    def __init__(self, issue: PackIssue) -> None:
        super().__init__(issue.message)
        self.issue = issue


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


_NAT64_WELL_KNOWN_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")


def _is_strictly_global_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
        and not getattr(ip, "is_site_local", False)
    )


def _is_global_public_ip(raw_ip: str) -> bool:
    """Return True only for globally routable public unicast IPv4/IPv6 addresses."""
    if not raw_ip or "%" in raw_ip:
        return False
    try:
        ip = ipaddress.ip_address(raw_ip)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return _is_strictly_global_ip(ip.ipv4_mapped)
        if ip in _NAT64_WELL_KNOWN_PREFIX:
            embedded = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
            return _is_strictly_global_ip(embedded)
        if ip.sixtofour is not None and not _is_strictly_global_ip(ip.sixtofour):
            return False
        if ip.teredo is not None:
            server, client = ip.teredo
            if not (_is_strictly_global_ip(server) and _is_strictly_global_ip(client)):
                return False
    return _is_strictly_global_ip(ip)


def _normalize_ascii_host(host: str, *, path: str) -> str:
    stripped = host.strip()
    if not stripped:
        raise _FetchFailure(PackIssue("UNSAFE_URL", path, "URL hostname is empty"))
    try:
        ascii_host = stripped.encode("idna").decode("ascii").rstrip(".").lower()
    except UnicodeError as exc:
        raise _FetchFailure(PackIssue("UNSAFE_URL", path, f"malformed hostname {host!r}: {exc}")) from None
    if not ascii_host:
        raise _FetchFailure(PackIssue("UNSAFE_URL", path, "URL hostname is empty"))
    return ascii_host


def _normalize_https_request_url(url: str, *, path: str, forbid_onnx: bool) -> str:
    """Normalize an HTTPS URL's host to ASCII A-label so HTTP Host, DNS, and TLS SNI stay identical."""
    err = validate_pack_https_url(url, path=path, forbid_onnx=forbid_onnx)
    if err is not None:
        raise _FetchFailure(err)
    parsed = urlsplit(url)
    if not parsed.hostname:
        raise _FetchFailure(PackIssue("UNSAFE_URL", path, "URL must include a hostname"))
    ascii_host = _normalize_ascii_host(parsed.hostname, path=path)
    port = parsed.port
    netloc = ascii_host if port is None else f"{ascii_host}:{port}"
    normalized = urlunsplit(("https", netloc, parsed.path, parsed.query, parsed.fragment))
    norm_err = validate_pack_https_url(normalized, path=path, forbid_onnx=forbid_onnx)
    if norm_err is not None:
        raise _FetchFailure(norm_err)
    return normalized


def _resolve_pinned_global_addrs(
    host: str,
    port: int,
    *,
    path: str,
) -> tuple[str, list[tuple[int, int, int, tuple[Any, ...]]]]:
    """Resolve ``host`` once and require every returned IP to be globally routable public unicast."""
    ascii_host = _normalize_ascii_host(host, path=path)
    try:
        infos = socket.getaddrinfo(ascii_host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise _FetchFailure(PackIssue("FETCH_ERROR", path, f"DNS resolution failed for {host!r}: {exc}")) from None
    except OSError as exc:
        raise _FetchFailure(PackIssue("FETCH_ERROR", path, f"DNS resolution error for {host!r}: {exc}")) from None

    if not infos:
        raise _FetchFailure(PackIssue("FETCH_ERROR", path, f"DNS resolution returned no addresses for {host!r}"))

    pinned: list[tuple[int, int, int, tuple[Any, ...]]] = []
    seen: set[tuple[int, tuple[Any, ...]]] = set()
    for family, socktype, proto, _canonname, sockaddr in infos:
        if family not in (socket.AF_INET, socket.AF_INET6) or not isinstance(sockaddr, tuple) or len(sockaddr) < 2:
            raise _FetchFailure(
                PackIssue("UNSAFE_URL", path, f"unsupported resolved address family {family} for {host!r}")
            )
        if family == socket.AF_INET6 and len(sockaddr) >= 4 and sockaddr[3] != 0:
            raise _FetchFailure(PackIssue("UNSAFE_URL", path, f"host {host!r} resolved to scoped IPv6 address"))
        ip_str = str(sockaddr[0])
        if not _is_global_public_ip(ip_str):
            raise _FetchFailure(
                PackIssue("UNSAFE_URL", path, f"host {host!r} resolved to non-public IP address {ip_str!r}")
            )
        dedupe_key = (family, sockaddr)
        if dedupe_key not in seen:
            seen.add(dedupe_key)
            pinned.append((family, socktype, proto, sockaddr))
    return ascii_host, pinned


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection that pins each connection to a single validated global-IP DNS lookup."""

    def __init__(
        self,
        host: str,
        port: int | None = None,
        *,
        context: ssl.SSLContext | None = None,
        verify_path: str = "manifest",
        **kwargs: Any,
    ) -> None:
        super().__init__(host, port=port, context=context, **kwargs)
        self._verify_path = verify_path

    def connect(self) -> None:
        if self._tunnel_host:
            raise _FetchFailure(PackIssue("UNSAFE_URL", self._verify_path, "proxied HTTPS tunnels are forbidden"))
        ascii_host, pinned_addrs = _resolve_pinned_global_addrs(self.host, self.port, path=self._verify_path)
        last_err: OSError | None = None
        raw_sock: socket.socket | None = None
        for family, socktype, proto, sockaddr in pinned_addrs:
            sock: socket.socket | None = None
            try:
                sock = socket.socket(family, socktype, proto)
                if self.timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                    sock.settimeout(self.timeout)
                if self.source_address:
                    sock.bind(self.source_address)
                sock.connect(sockaddr)
                raw_sock = sock
                break
            except OSError as exc:
                last_err = exc
                if sock is not None:
                    sock.close()
            except BaseException:
                if sock is not None:
                    sock.close()
                raise
        if raw_sock is None:
            if last_err is not None:
                raise last_err
            raise OSError(f"unable to connect to {ascii_host}:{self.port}")
        try:
            self.sock = self._context.wrap_socket(raw_sock, server_hostname=ascii_host)
        except BaseException:
            raw_sock.close()
            raise


class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    """HTTPSHandler that opens every hop through ``_PinnedHTTPSConnection``."""

    def __init__(self, *, context: ssl.SSLContext, path: str, debuglevel: int = 0) -> None:
        super().__init__(debuglevel=debuglevel, context=context)
        self._tls_context = context
        self._verify_path = path

    def https_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        return self.do_open(
            _PinnedHTTPSConnection,
            req,
            context=self._tls_context,
            verify_path=self._verify_path,
        )


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


def _read_decoded_capped(response: Any, *, max_bytes: int, path: str, expected_bytes: int | None) -> bytes:
    """Stream-read an HTTP response while counting decoded bytes against hard caps."""
    encoding = (response.headers.get("Content-Encoding") or "").strip().lower()
    decompressor = None
    if encoding == "gzip":
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
    elif encoding == "deflate":
        decompressor = zlib.decompressobj()
    elif encoding not in ("", "identity"):
        raise _FetchFailure(PackIssue("FETCH_ERROR", path, f"unsupported Content-Encoding {encoding!r}"))

    hard_limit = min(max_bytes, expected_bytes) if expected_bytes is not None else max_bytes
    chunks: list[bytes] = []
    total = 0

    def _fail_cap(size_now: int) -> None:
        code: PackErrorCode = "BYTE_CAP_EXCEEDED" if size_now > max_bytes else "BYTE_MISMATCH"
        raise _FetchFailure(PackIssue(code, path, f"streamed decoded size exceeded limit {hard_limit} bytes"))

    while True:
        raw = response.read(_STREAM_CHUNK_BYTES)
        if not raw:
            break
        if decompressor is None:
            total += len(raw)
            if total > hard_limit:
                _fail_cap(total)
            chunks.append(raw)
        else:
            remaining = hard_limit - total
            piece = decompressor.decompress(raw, remaining + 1)
            total += len(piece)
            if total > hard_limit or decompressor.unconsumed_tail:
                _fail_cap(max(total, hard_limit + 1))
            if piece:
                chunks.append(piece)

    if decompressor is not None:
        remaining = hard_limit - total
        tail = decompressor.flush(remaining + 1)
        total += len(tail)
        if total > hard_limit:
            _fail_cap(total)
        if tail:
            chunks.append(tail)
    return b"".join(chunks)


def fetch_https_verified(
    url: str,
    *,
    max_bytes: int,
    path: str,
    expected_bytes: int | None = None,
    require_cors: bool = True,
    forbid_onnx: bool = True,
    timeout: float = 30.0,
) -> FetchedResource:
    """Fetch an HTTPS URL, validating redirects, open CORS (``*`` or echoed probe Origin), and decoded caps."""
    current = _normalize_https_request_url(url, path=path, forbid_onnx=forbid_onnx)

    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _PinnedHTTPSHandler(context=_ssl_context(), path=path),
        _NoRedirectHandler(),
    )
    for hop in range(MAX_HTTPS_REDIRECTS + 1):
        req_headers = {
            "User-Agent": "tabletopcv-pack-verify/1",
            "Accept-Encoding": "gzip, identity",
        }
        if require_cors:
            req_headers["Origin"] = CORS_PROBE_ORIGIN
        req = urllib.request.Request(current, headers=req_headers)
        try:
            resp = opener.open(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308):
                location = exc.headers.get("Location")
                exc.close()
                if not location:
                    raise _FetchFailure(PackIssue("FETCH_ERROR", path, f"HTTP {exc.code} redirect without Location")) from None
                if hop >= MAX_HTTPS_REDIRECTS:
                    raise _FetchFailure(PackIssue("FETCH_ERROR", path, f"exceeded {MAX_HTTPS_REDIRECTS} redirects")) from None
                next_url = urljoin(current, location)
                try:
                    current = _normalize_https_request_url(next_url, path=path, forbid_onnx=forbid_onnx)
                except _FetchFailure as hop_fail:
                    raise _FetchFailure(
                        PackIssue(hop_fail.issue.code, path, f"unsafe redirect target {next_url!r}: {hop_fail.issue.message}")
                    ) from None
                continue
            code = exc.code
            exc.close()
            raise _FetchFailure(PackIssue("FETCH_ERROR", path, f"HTTP {code}")) from None
        except UnicodeEncodeError as exc:
            raise _FetchFailure(PackIssue("UNSAFE_URL", path, f"non-ASCII URL component: {exc}")) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise _FetchFailure(PackIssue("FETCH_ERROR", path, f"network error: {exc}")) from None

        with resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                raise _FetchFailure(PackIssue("FETCH_ERROR", path, f"HTTP {status}"))
            headers_lower = {k.lower(): v for k, v in resp.headers.items()}
            if require_cors:
                cors_ok, acao = _cors_header_allowed(headers_lower, CORS_PROBE_ORIGIN)
                if not cors_ok:
                    raise _FetchFailure(
                        PackIssue(
                            "CORS_MISSING",
                            path,
                            f"expected Access-Control-Allow-Origin: * or {CORS_PROBE_ORIGIN!r} (got {acao!r})",
                        )
                    )
            body = _read_decoded_capped(resp, max_bytes=max_bytes, path=path, expected_bytes=expected_bytes)
            return FetchedResource(
                url=url,
                final_url=current,
                status=status,
                headers=headers_lower,
                body=body,
            )

    raise _FetchFailure(PackIssue("FETCH_ERROR", path, f"exceeded {MAX_HTTPS_REDIRECTS} redirects"))


def _read_local_safe(folder: Path, filename: str, *, max_bytes: int, path: str) -> tuple[bytes | None, list[PackIssue]]:
    target = folder / filename
    if target.is_symlink():
        return None, [PackIssue("PATH_TRAVERSAL", path, f"{filename!r} is a symlink (forbidden in local packs)")]
    try:
        resolved = target.resolve()
        if resolved.parent != folder.resolve():
            return None, [PackIssue("PATH_TRAVERSAL", path, f"{filename!r} resolves outside pack folder")]
        if not resolved.is_file():
            return None, [PackIssue("ASSET_MISMATCH", path, f"missing file {filename!r}")]
        size = resolved.stat().st_size
        if size > max_bytes:
            return None, [PackIssue("BYTE_CAP_EXCEEDED", path, f"{filename!r} is {size} bytes, exceeding cap {max_bytes}")]
        return resolved.read_bytes(), []
    except OSError as exc:
        return None, [PackIssue("ASSET_MISMATCH", path, f"cannot read {filename!r}: {exc}")]


def _read_manifest_file_safe(
    target: Path,
    *,
    mode: str | None,
) -> tuple[Any | None, Path | None, PackVerifyReport | None]:
    """Safely read a local ``tabletopcv-pack.json`` before resolving symlinks or allocating large bodies."""
    def _fail(issue: PackIssue) -> tuple[None, None, PackVerifyReport]:
        return (
            None,
            None,
            PackVerifyReport(
                ok=False,
                target=str(target),
                mode=mode,
                pack_id=None,
                origins=(),
                checked_profiles=(),
                issues=(issue,),
            ),
        )

    if target.is_symlink():
        return _fail(PackIssue("PATH_TRAVERSAL", "manifest", "pack target must not be a symlink"))
    if target.is_dir():
        manifest_path = target / PACK_MANIFEST_NAME
        if manifest_path.is_symlink():
            return _fail(PackIssue("PATH_TRAVERSAL", "manifest", "manifest must not be a symlink"))
        folder = target.resolve()
        if manifest_path.exists() and manifest_path.resolve().parent != folder:
            return _fail(PackIssue("PATH_TRAVERSAL", "manifest", "manifest resolves outside pack folder"))
    else:
        manifest_path = target
        folder = target.resolve().parent
    if not manifest_path.is_file():
        return _fail(PackIssue("INVALID_SCHEMA", "manifest", f"manifest file not found: {manifest_path}"))
    try:
        st = manifest_path.lstat()
    except OSError as exc:
        return _fail(PackIssue("INVALID_SCHEMA", "manifest", f"cannot stat manifest: {exc}"))
    if st.st_size > PACK_MAX_MANIFEST_BYTES:
        return _fail(
            PackIssue(
                "BYTE_CAP_EXCEEDED",
                "manifest",
                f"manifest is {st.st_size} bytes, exceeding cap {PACK_MAX_MANIFEST_BYTES}",
            )
        )
    raw_bytes = manifest_path.read_bytes()
    if len(raw_bytes) > PACK_MAX_MANIFEST_BYTES:
        return _fail(
            PackIssue(
                "BYTE_CAP_EXCEEDED",
                "manifest",
                f"manifest is {len(raw_bytes)} bytes, exceeding cap {PACK_MAX_MANIFEST_BYTES}",
            )
        )
    try:
        raw_doc = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return _fail(PackIssue("INVALID_SCHEMA", "manifest", f"not valid UTF-8 JSON: {exc}"))
    return raw_doc, folder, None


def verify_local_pack(
    target: Path,
    *,
    expected_pack_id: str | None = None,
    reserved_pack_ids: Iterable[str] | None = None,
    model_profile: str | None = None,
    allow_opt_in_art: bool = False,
    manifest_only: bool = False,
) -> PackVerifyReport:
    """Verify a local pack folder or manifest file on disk with zero network fallback."""
    raw_doc, folder, err_report = _read_manifest_file_safe(target, mode=None)
    if err_report is not None or folder is None:
        return err_report  # type: ignore[return-value]

    res = validate_pack_manifest(
        raw_doc,
        expected_pack_id=expected_pack_id,
        reserved_pack_ids=reserved_pack_ids,
        expected_mode=(None if manifest_only else "local"),
        model_profile=model_profile,
        allow_opt_in_art=allow_opt_in_art,
    )
    if not res.ok or res.manifest is None:
        return PackVerifyReport(
            ok=False,
            target=str(target),
            mode=res.mode,
            pack_id=raw_doc.get("packId") if isinstance(raw_doc, Mapping) and isinstance(raw_doc.get("packId"), str) else None,
            origins=pack_origins(raw_doc) if isinstance(raw_doc, Mapping) else (),
            checked_profiles=(),
            issues=res.issues,
        )

    manifest = res.manifest
    origins = pack_origins(manifest)
    if manifest_only:
        return PackVerifyReport(
            ok=True,
            target=str(target),
            mode=res.mode,
            pack_id=manifest["packId"],
            origins=origins,
            checked_profiles=tuple(b["modelProfile"] for b in manifest["banks"]),
            issues=(),
        )

    issues: list[PackIssue] = []
    cat_ref = manifest["catalog"]
    cat_bytes, read_errs = _read_local_safe(folder, cat_ref["path"], max_bytes=PACK_MAX_CATALOG_BYTES, path="catalog")
    issues.extend(read_errs)
    card_ids: list[str] | None = None
    if cat_bytes is not None:
        cat_issues, card_ids = validate_pack_catalog(cat_bytes, cat_ref)
        issues.extend(cat_issues)

    banks_to_check = [select_pack_bank(manifest, model_profile)] if model_profile is not None else list(manifest["banks"])
    checked_profiles: list[str] = []
    for bank_ref in banks_to_check:
        profile = bank_ref["modelProfile"]
        checked_profiles.append(profile)
        bank_bytes, b_errs = _read_local_safe(folder, bank_ref["path"], max_bytes=PACK_MAX_BANK_BYTES, path=f"banks[{profile}]")
        issues.extend(b_errs)
        if bank_bytes is not None:
            issues.extend(validate_pack_bank_bytes(bank_bytes, bank_ref, catalog_card_ids=card_ids))
        if "spatialPath" in bank_ref:
            sp_bytes, s_errs = _read_local_safe(
                folder, bank_ref["spatialPath"], max_bytes=PACK_MAX_SPATIAL_BYTES, path=f"banks[{profile}].spatial"
            )
            issues.extend(s_errs)
            if sp_bytes is not None:
                issues.extend(validate_pack_spatial_bytes(sp_bytes, bank_ref))

    return PackVerifyReport(
        ok=len(issues) == 0,
        target=str(target),
        mode=res.mode,
        pack_id=manifest["packId"],
        origins=origins,
        checked_profiles=tuple(checked_profiles),
        issues=tuple(issues),
    )


def _make_remote_fetcher(
    *,
    require_cors: bool,
    timeout: float,
    fetcher: FetchFn | None,
) -> Callable[[str, int, str, int | None], FetchedResource]:
    def _fetch(url: str, max_bytes: int, path: str, expected_bytes: int | None = None) -> FetchedResource:
        if fetcher is not None:
            err = validate_pack_https_url(url, path=path)
            if err is not None:
                raise _FetchFailure(err)
            res = fetcher(url, max_bytes, path)
            final_err = validate_pack_https_url(res.final_url, path=path)
            if final_err is not None:
                raise _FetchFailure(final_err)
            if res.status != 200:
                raise _FetchFailure(PackIssue("FETCH_ERROR", path, f"HTTP {res.status}"))
            if require_cors:
                cors_ok, acao = _cors_header_allowed(res.headers, CORS_PROBE_ORIGIN)
                if not cors_ok:
                    raise _FetchFailure(
                        PackIssue(
                            "CORS_MISSING",
                            path,
                            f"expected Access-Control-Allow-Origin: * or {CORS_PROBE_ORIGIN!r} (got {acao!r})",
                        )
                    )
            if len(res.body) > max_bytes:
                raise _FetchFailure(PackIssue("BYTE_CAP_EXCEEDED", path, f"{len(res.body)} bytes exceeds hard cap {max_bytes}"))
            return res
        return fetch_https_verified(
            url,
            max_bytes=max_bytes,
            path=path,
            expected_bytes=expected_bytes,
            require_cors=require_cors,
            timeout=timeout,
        )

    return _fetch


def _verify_remote_doc(
    raw_doc: Any,
    *,
    target: str,
    fetch: Callable[[str, int, str, int | None], FetchedResource],
    expected_pack_id: str | None = None,
    reserved_pack_ids: Iterable[str] | None = None,
    model_profile: str | None = None,
    allow_opt_in_art: bool = False,
) -> PackVerifyReport:
    val = validate_pack_manifest(
        raw_doc,
        expected_pack_id=expected_pack_id,
        reserved_pack_ids=reserved_pack_ids,
        expected_mode="remote",
        model_profile=model_profile,
        allow_opt_in_art=allow_opt_in_art,
    )
    if not val.ok or val.manifest is None:
        return PackVerifyReport(
            ok=False,
            target=target,
            mode=val.mode,
            pack_id=raw_doc.get("packId") if isinstance(raw_doc, Mapping) and isinstance(raw_doc.get("packId"), str) else None,
            origins=pack_origins(raw_doc) if isinstance(raw_doc, Mapping) else (),
            checked_profiles=(),
            issues=val.issues,
        )

    manifest = val.manifest
    origins = pack_origins(manifest)
    issues: list[PackIssue] = []

    cat_ref = manifest["catalog"]
    card_ids: list[str] | None = None
    try:
        cat_res = fetch(cat_ref["url"], PACK_MAX_CATALOG_BYTES, "catalog", int(cat_ref["bytes"]))
        cat_issues, card_ids = validate_pack_catalog(cat_res.body, cat_ref)
        issues.extend(cat_issues)
    except _FetchFailure as fail:
        issues.append(fail.issue)

    banks_to_check = [select_pack_bank(manifest, model_profile)] if model_profile is not None else list(manifest["banks"])
    checked_profiles: list[str] = []
    for bank_ref in banks_to_check:
        profile = bank_ref["modelProfile"]
        checked_profiles.append(profile)
        try:
            bank_res = fetch(bank_ref["url"], PACK_MAX_BANK_BYTES, f"banks[{profile}]", int(bank_ref["bytes"]))
            issues.extend(validate_pack_bank_bytes(bank_res.body, bank_ref, catalog_card_ids=card_ids))
        except _FetchFailure as fail:
            issues.append(fail.issue)

        if "spatialUrl" in bank_ref:
            try:
                sp_res = fetch(
                    bank_ref["spatialUrl"],
                    PACK_MAX_SPATIAL_BYTES,
                    f"banks[{profile}].spatial",
                    int(bank_ref["spatialBytes"]),
                )
                issues.extend(validate_pack_spatial_bytes(sp_res.body, bank_ref))
            except _FetchFailure as fail:
                issues.append(fail.issue)

    return PackVerifyReport(
        ok=len(issues) == 0,
        target=target,
        mode="remote",
        pack_id=manifest["packId"],
        origins=origins,
        checked_profiles=tuple(checked_profiles),
        issues=tuple(issues),
    )


def verify_staged_remote_pack(
    target: Path,
    *,
    expected_pack_id: str | None = None,
    reserved_pack_ids: Iterable[str] | None = None,
    model_profile: str | None = None,
    allow_opt_in_art: bool = False,
    require_cors: bool = True,
    timeout: float = 30.0,
    fetcher: FetchFn | None = None,
) -> PackVerifyReport:
    """Verify a locally staged remote ``tabletopcv-pack.json`` by live-fetching its HTTPS assets."""
    raw_doc, _folder, err_report = _read_manifest_file_safe(target, mode="remote")
    if err_report is not None:
        return err_report
    fetch = _make_remote_fetcher(require_cors=require_cors, timeout=timeout, fetcher=fetcher)
    return _verify_remote_doc(
        raw_doc,
        target=str(target),
        fetch=fetch,
        expected_pack_id=expected_pack_id,
        reserved_pack_ids=reserved_pack_ids,
        model_profile=model_profile,
        allow_opt_in_art=allow_opt_in_art,
    )


def verify_remote_pack(
    manifest_url: str,
    *,
    expected_pack_id: str | None = None,
    reserved_pack_ids: Iterable[str] | None = None,
    model_profile: str | None = None,
    allow_opt_in_art: bool = False,
    require_cors: bool = True,
    timeout: float = 30.0,
    fetcher: FetchFn | None = None,
) -> PackVerifyReport:
    """Verify a live HTTPS Pack v1 URL (redirects, open CORS, decoded byte caps, SHA-256, headers)."""
    fetch = _make_remote_fetcher(require_cors=require_cors, timeout=timeout, fetcher=fetcher)

    try:
        manifest_res = fetch(manifest_url, PACK_MAX_MANIFEST_BYTES, "manifest", None)
    except _FetchFailure as fail:
        return PackVerifyReport(
            ok=False,
            target=manifest_url,
            mode="remote",
            pack_id=None,
            origins=(),
            checked_profiles=(),
            issues=(fail.issue,),
        )

    try:
        raw_doc = json.loads(manifest_res.body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return PackVerifyReport(
            ok=False,
            target=manifest_url,
            mode="remote",
            pack_id=None,
            origins=(),
            checked_profiles=(),
            issues=(PackIssue("INVALID_SCHEMA", "manifest", f"not valid UTF-8 JSON: {exc}"),),
        )

    return _verify_remote_doc(
        raw_doc,
        target=manifest_url,
        fetch=fetch,
        expected_pack_id=expected_pack_id,
        reserved_pack_ids=reserved_pack_ids,
        model_profile=model_profile,
        allow_opt_in_art=allow_opt_in_art,
    )
