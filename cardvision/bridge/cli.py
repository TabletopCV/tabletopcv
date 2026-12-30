# SPDX-License-Identifier: Apache-2.0
"""The ``tabletopcv bridge`` subcommand: live OBS broadcast kit and digital table daemon."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from cardvision.bridge.capture import CaptureLoop
from cardvision.bridge.server import DEFAULT_HOST, DEFAULT_PORT, create_bridge_server
from cardvision.bridge.state import (
    DEFAULT_FPS,
    MAX_ALLOWLIST_BOOST,
    BridgeConfig,
    BridgeState,
    clamp_fps,
    parse_decklist_file,
)
from cardvision.infer.events_cli import LAYOUT_CHOICES, MAX_CPU_THREADS, default_cpu_threads, parse_xywh_rect
from cardvision.infer.frames import VideoSupportMissing
from cardvision.pack.build import PACK_MANIFEST_NAME
from cardvision.recognize.recognizer import DEFAULT_ALLOWLIST_BOOST
from cardvision.serve.loader import ServeLoadError, load_registry, parse_game_target

SUMMARY = "Run a live broadcast bridge with SSE events, OBS /overlay, and /desk producer UI."
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declare ``tabletopcv bridge`` flags."""
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        metavar="DIR",
        help="shared weights folder holding universal detector and recognizer ONNX files (required with --pack)",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--pack",
        default=None,
        metavar="[GAME=]PATH",
        help="local Game Pack v1 folder or tabletopcv-pack.json to load",
    )
    source.add_argument(
        "--release",
        default=None,
        metavar="[GAME=]PATH",
        help="local release folder or release.json to load",
    )
    capture = parser.add_mutually_exclusive_group(required=False)
    capture.add_argument(
        "--camera",
        type=int,
        default=None,
        metavar="INDEX",
        help="optional OpenCV camera index for live tabletop capture (omit to drive via POST /v1/frame or browser cam)",
    )
    capture.add_argument(
        "--video",
        type=Path,
        default=None,
        metavar="FILE",
        help="optional video file for live playback capture (omit to drive via POST /v1/frame or browser cam)",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="loop --video playback continuously for OBS setup and testing",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_FPS,
        metavar="HZ",
        help=f"analysis cadence in frames per second, clamped to 0.25..10.0 (default {DEFAULT_FPS})",
    )
    parser.add_argument(
        "--decklist",
        type=Path,
        default=None,
        metavar="FILE",
        help="optional initial soft decklist prior file (one cardId or card name per line)",
    )
    parser.add_argument(
        "--allowlist-boost",
        type=float,
        default=DEFAULT_ALLOWLIST_BOOST,
        metavar="FLOAT",
        help=f"soft cosine boost applied to decklist prior cards (default {DEFAULT_ALLOWLIST_BOOST})",
    )
    parser.add_argument(
        "--layout",
        choices=LAYOUT_CHOICES,
        default="2p_tb",
        help="physical seat layout preset (default 2p_tb)",
    )
    parser.add_argument(
        "--table-roi",
        default=None,
        metavar="X,Y,W,H",
        help="optional normalized table ROI box in 0..1 X,Y,W,H coordinates (excludes cards outside the ROI)",
    )
    parser.add_argument(
        "--exclude-rect",
        action="append",
        default=None,
        metavar="X,Y,W,H",
        help="repeatable normalized exclusion box in 0..1 X,Y,W,H coordinates (e.g. facecam or HUD overlay)",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        metavar="HOST",
        help=f"bind address (default {DEFAULT_HOST}; pass 0.0.0.0 only on a trusted LAN for dual-PC OBS)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        metavar="PORT",
        help=f"TCP listen port (default {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--enforce-loopback-host",
        action="store_true",
        help="enforce the loopback Host allowlist even when bound to 0.0.0.0 (recommended inside Docker)",
    )
    parser.add_argument(
        "--no-track-gate",
        action="store_true",
        help="disable track-gated CPU skip and re-embed every detected face on every frame (all-4 reference mode)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        metavar="N",
        help=f"ONNX Runtime CPU intra-op thread count, 1..{MAX_CPU_THREADS} (default min(4, cpu_count))",
    )


def _read_pack_art_config(pack_spec: str) -> dict[str, Any] | None:
    _slug, target_path = parse_game_target(pack_spec)
    resolved = target_path.resolve()
    manifest_path = (resolved / PACK_MANIFEST_NAME) if resolved.is_dir() else resolved
    if not manifest_path.is_file():
        return None
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    art_cfg = doc.get("art")
    return dict(art_cfg) if isinstance(art_cfg, dict) else None


def run(args: argparse.Namespace) -> int:
    """Load the game, start optional live capture, and serve bridge API + UIs until interrupted."""
    if not (0 <= args.port <= 65535):
        print(f"tabletopcv bridge: --port must be between 0 and 65535, got {args.port}", file=sys.stderr)
        return 1
    if not math.isfinite(args.fps):
        print("tabletopcv bridge: --fps must be finite", file=sys.stderr)
        return 1
    fps = clamp_fps(args.fps)
    if (
        not math.isfinite(args.allowlist_boost)
        or args.allowlist_boost < 0.0
        or args.allowlist_boost > MAX_ALLOWLIST_BOOST
    ):
        print(
            f"tabletopcv bridge: --allowlist-boost must be between 0.0 and {MAX_ALLOWLIST_BOOST}",
            file=sys.stderr,
        )
        return 1
    if args.camera is not None and args.camera < 0:
        print(f"tabletopcv bridge: --camera must be >= 0, got {args.camera}", file=sys.stderr)
        return 1
    if args.loop and args.video is None:
        print("tabletopcv bridge: --loop requires --video", file=sys.stderr)
        return 1
    threads = default_cpu_threads() if args.threads is None else args.threads
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1 or threads > MAX_CPU_THREADS:
        print(
            f"tabletopcv bridge: --threads must be an integer between 1 and {MAX_CPU_THREADS}, got {args.threads}",
            file=sys.stderr,
        )
        return 1

    try:
        table_roi = (
            parse_xywh_rect(args.table_roi, field_name="--table-roi")
            if args.table_roi is not None
            else None
        )
        exclude_rects = tuple(
            parse_xywh_rect(item, field_name="--exclude-rect")
            for item in (args.exclude_rect or ())
        )
    except ValueError as exc:
        print(f"tabletopcv bridge: {exc}", file=sys.stderr)
        return 1

    try:
        registry = load_registry(
            packs=(args.pack,) if args.pack else (),
            releases=(args.release,) if args.release else (),
            weights_dir=args.weights,
            intra_op_threads=threads,
        )
    except ServeLoadError as exc:
        print(f"tabletopcv bridge: failed\n  - {exc}", file=sys.stderr)
        return 1

    slot = registry.resolve_game(None)
    art_cfg: dict[str, Any] | None = None
    if args.pack:
        try:
            art_cfg = _read_pack_art_config(args.pack)
        except Exception as exc:
            print(f"tabletopcv bridge: warning: could not read pack art metadata: {exc}", file=sys.stderr)

    deck_prior: list[str] = []
    if args.decklist is not None:
        try:
            deck_prior = parse_decklist_file(args.decklist, slot.catalog)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            print(f"tabletopcv bridge: failed to load --decklist {args.decklist}: {exc}", file=sys.stderr)
            return 1

    state = BridgeState(
        slot,
        art_cfg=art_cfg,
        config=BridgeConfig(
            fps=fps,
            allowlist_boost=float(args.allowlist_boost),
            layout=args.layout,
            table_roi=table_roi,
            track_gate=not bool(args.no_track_gate),
        ),
        deck_prior=deck_prior,
        exclude_rects=exclude_rects,
    )

    try:
        server, _app = create_bridge_server(
            state,
            host=args.host,
            port=args.port,
            enforce_loopback_host=True if args.enforce_loopback_host else None,
        )
    except OSError as exc:
        print(f"tabletopcv bridge: cannot bind {args.host}:{args.port}: {exc}", file=sys.stderr)
        return 1

    capture: CaptureLoop | None = None
    if args.camera is not None or args.video is not None:
        try:
            capture = CaptureLoop(
                state,
                camera_index=args.camera,
                video_path=args.video,
                loop_video=bool(args.loop),
                fps=fps,
            )
            capture.start()
        except (FileNotFoundError, RuntimeError, ValueError, VideoSupportMissing) as exc:
            server.server_close()
            print(f"tabletopcv bridge: capture failed: {exc}", file=sys.stderr)
            return 1

    bound_host, bound_port = server.server_address[:2]
    print(f"tabletopcv bridge listening on http://{bound_host}:{bound_port} (game: {slot.game}, fps: {fps:g})", flush=True)
    print(f"Producer Desk:  http://{bound_host}:{bound_port}/desk", flush=True)
    print(f"OBS Overlay:    http://{bound_host}:{bound_port}/overlay", flush=True)
    print(f"SSE Stream:     http://{bound_host}:{bound_port}/events", flush=True)
    print(f"V2 SSE Stream:  http://{bound_host}:{bound_port}/v2/events", flush=True)
    if args.host.strip().lower() not in _LOOPBACK_HOSTS:
        if args.enforce_loopback_host:
            print(
                f"Bound to {args.host} with loopback Host guard enabled (no auth enabled; publish only on 127.0.0.1).",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(
                f"Warning: bound to non-loopback address {args.host}; use only on a trusted LAN (no auth enabled).",
                file=sys.stderr,
                flush=True,
            )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if capture is not None:
            capture.stop()
        server.stop_event.set()
        state.shutdown_subscribers()
        server.server_close()
    return 0
