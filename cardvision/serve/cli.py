# SPDX-License-Identifier: Apache-2.0
"""The ``tabletopcv serve`` subcommand: local HTTP and OpenAPI 3.1 card recognition API."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cardvision.serve.loader import ServeLoadError, load_registry, parse_pack_cache_dir
from cardvision.serve.server import DEFAULT_HOST, DEFAULT_PORT, create_server, validate_cors_origin

SUMMARY = "Run a local HTTP and OpenAPI 3.1 server for image and video card recognition."


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declare ``tabletopcv serve`` flags."""
    parser.add_argument(
        "--pack",
        action="append",
        default=[],
        metavar="[GAME=]PATH_OR_URL",
        help="local Game Pack v1 folder, tabletopcv-pack.json, or https://.../tabletopcv-pack.json URL (repeatable; optional GAME= prefix)",
    )
    parser.add_argument(
        "--pack-cache-dir",
        type=parse_pack_cache_dir,
        default=None,
        metavar="DIR",
        help="cache directory for verified remote HTTPS --pack downloads (default: $TABLETOPCV_PACK_CACHE_DIR, $XDG_CACHE_HOME/tabletopcv/packs, or ~/.cache/tabletopcv/packs)",
    )
    parser.add_argument(
        "--refresh-packs",
        action="store_true",
        help="re-download and re-verify remote HTTPS --pack URLs even when already cached",
    )
    parser.add_argument(
        "--release",
        action="append",
        default=[],
        metavar="[GAME=]PATH",
        help="local release folder or release.json to serve (repeatable; optional GAME= prefix)",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        metavar="DIR",
        help="shared weights folder holding universal detector and recognizer ONNX files (required with --pack)",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        metavar="HOST",
        help=f"bind address (default {DEFAULT_HOST}; pass 0.0.0.0 only when exposing on LAN or Docker)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        metavar="PORT",
        help=f"TCP listen port (default {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--cors-origin",
        default=None,
        metavar="ORIGIN",
        help="optional Access-Control-Allow-Origin header value for browser clients (e.g. http://localhost:3000)",
    )


def run(args: argparse.Namespace) -> int:
    """Load requested packs/releases and serve until interrupted."""
    if not (0 <= args.port <= 65535):
        print(f"tabletopcv serve: --port must be between 0 and 65535, got {args.port}", file=sys.stderr)
        return 1
    if args.cors_origin is not None:
        try:
            validate_cors_origin(args.cors_origin)
        except ValueError as exc:
            print(f"tabletopcv serve: invalid --cors-origin: {exc}", file=sys.stderr)
            return 1
    try:
        registry = load_registry(
            packs=args.pack,
            releases=args.release,
            weights_dir=args.weights,
            pack_cache_dir=args.pack_cache_dir,
            refresh_packs=bool(args.refresh_packs),
        )
    except ServeLoadError as exc:
        print(f"tabletopcv serve: failed\n  - {exc}", file=sys.stderr)
        return 1

    try:
        server, _app = create_server(
            registry,
            host=args.host,
            port=args.port,
            cors_origin=args.cors_origin,
        )
    except OSError as exc:
        print(f"tabletopcv serve: cannot bind {args.host}:{args.port}: {exc}", file=sys.stderr)
        return 1

    bound_host, bound_port = server.server_address[:2]
    games = ", ".join(registry.game_names)
    print(f"tabletopcv serve listening on http://{bound_host}:{bound_port} (games: {games})", flush=True)
    print(f"OpenAPI 3.1 schema: http://{bound_host}:{bound_port}/openapi.json", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
