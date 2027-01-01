# SPDX-License-Identifier: Apache-2.0
"""The ``tabletopcv events`` subcommand: deterministic ``TableEventV2`` JSONL extraction from video."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from cardvision.bridge.state import (
    DEFAULT_FPS,
    MAX_ALLOWLIST_BOOST,
    MAX_FPS,
    MIN_FPS,
    parse_decklist_file,
)
from cardvision.core.constants import DETECTOR_HAND_CLASS
from cardvision.infer.board_graph import (
    BoardGraph,
    BoardGraphConfig,
)
from cardvision.infer.frames import VideoSupportMissing, read_video
from cardvision.infer.table_state import (
    NormalizedRect,
    TableEventV2,
    TableLayout,
    TableStateConfig,
    TableStateV2,
    events_to_jsonl,
    validate_normalized_rect,
)
from cardvision.infer.track_gate import TrackGate, TrackGateConfig, analyze_tracked_frame
from cardvision.recognize.recognizer import DEFAULT_ALLOWLIST_BOOST
from cardvision.serve.loader import ServeLoadError, load_registry, parse_pack_cache_dir

SUMMARY = "Extract deterministic TableEventV2 JSONL events from a video file."
LAYOUT_CHOICES: tuple[str, ...] = ("2p_lr", "2p_lr_upright", "2p_tb", "solo", "unset")
MAX_CPU_THREADS = 64


def default_cpu_threads() -> int:
    """Default ONNX Runtime intra-op CPU thread count for video event and bridge runs."""
    return max(1, min(4, os.cpu_count() or 2))


def parse_xywh_rect(raw: str, *, field_name: str) -> NormalizedRect:
    """Parse a normalized ``X,Y,W,H`` rectangle in ``[0, 1]`` into ``(x, y, w, h)``."""
    if not isinstance(raw, str):
        raise ValueError(f"{field_name} must be X,Y,W,H")
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError(f"{field_name} must be X,Y,W,H (normalized 0..1), got {raw!r}")
    try:
        vals = [float(p) for p in parts]
    except ValueError:
        raise ValueError(f"{field_name} coordinates must be numbers, got {raw!r}") from None
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{field_name} coordinates must be finite, got {raw!r}")
    x, y, w, h = (0.0 if v == 0.0 else v for v in vals)
    if not (0.0 <= x < 1.0 and 0.0 <= y < 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
        raise ValueError(
            f"{field_name} must satisfy 0 <= X,Y < 1 and 0 < W,H <= 1, got {raw!r}"
        )
    if (x + w) > 1.0001 or (y + h) > 1.0001:
        raise ValueError(
            f"{field_name} must satisfy X + W <= 1 and Y + H <= 1, got {raw!r}"
        )
    return validate_normalized_rect((x, y, w, h), field_name=field_name)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declare ``tabletopcv events`` flags."""
    parser.add_argument(
        "video",
        type=Path,
        metavar="VIDEO",
        help="path to the input video file",
    )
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
        metavar="[GAME=]PATH_OR_URL",
        help="local Game Pack v1 folder, tabletopcv-pack.json, or https://.../tabletopcv-pack.json URL",
    )
    source.add_argument(
        "--release",
        default=None,
        metavar="[GAME=]PATH",
        help="local release folder or release.json to load",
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
        "--layout",
        choices=LAYOUT_CHOICES,
        default="unset",
        help="physical seat layout preset (default unset)",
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
        "--fps",
        type=float,
        default=DEFAULT_FPS,
        metavar="HZ",
        help=f"analysis sampling rate in frames per second, {MIN_FPS:g}..{MAX_FPS:g} (default {DEFAULT_FPS})",
    )
    parser.add_argument(
        "--decklist",
        type=Path,
        default=None,
        metavar="FILE",
        help="optional soft decklist prior file (one cardId or card name per line)",
    )
    parser.add_argument(
        "--allowlist-boost",
        type=float,
        default=DEFAULT_ALLOWLIST_BOOST,
        metavar="FLOAT",
        help=f"soft cosine boost applied to decklist prior cards, 0.0..{MAX_ALLOWLIST_BOOST} (default {DEFAULT_ALLOWLIST_BOOST})",
    )
    parser.add_argument(
        "--include-backs",
        action="store_true",
        help="track face-down card backs in BoardGraph so face-to-back flips close instances promptly",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        metavar="FILE",
        help="write canonical TableEventV2 JSONL to FILE instead of stdout",
    )
    parser.add_argument(
        "--summary",
        default=None,
        metavar="FILE",
        help="write JSON run summary to FILE, or '-' for stderr",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        metavar="N",
        help="optional positive cap on the number of sampled frames to process",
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


def _clamp01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)


def _hand_rects(result: Any) -> list[NormalizedRect]:
    fw = float(max(1, result.frame_width))
    fh = float(max(1, result.frame_height))
    out: list[NormalizedRect] = []
    for card in result.cards:
        if card.cls == DETECTOR_HAND_CLASS:
            bx, by, bw, bh = card.box
            out.append(
                (
                    _clamp01(bx / fw),
                    _clamp01(by / fh),
                    _clamp01(bw / fw),
                    _clamp01(bh / fh),
                )
            )
    return out


def _write_summary(target: str, summary: dict[str, Any]) -> None:
    text = json.dumps(summary, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    if target == "-":
        sys.stderr.write(text)
        sys.stderr.flush()
        return
    _atomic_write_text(Path(target), text)


def run(args: argparse.Namespace) -> int:
    """Process a video into deterministic canonical ``TableEventV2`` JSONL."""
    if not math.isfinite(args.fps) or args.fps < MIN_FPS or args.fps > MAX_FPS:
        print(
            f"tabletopcv events: --fps must be a finite number between {MIN_FPS:g} and {MAX_FPS:g}, got {args.fps}",
            file=sys.stderr,
        )
        return 1
    if (
        not math.isfinite(args.allowlist_boost)
        or args.allowlist_boost < 0.0
        or args.allowlist_boost > MAX_ALLOWLIST_BOOST
    ):
        print(
            f"tabletopcv events: --allowlist-boost must be between 0.0 and {MAX_ALLOWLIST_BOOST}",
            file=sys.stderr,
        )
        return 1
    if args.max_frames is not None and args.max_frames < 1:
        print(f"tabletopcv events: --max-frames must be >= 1, got {args.max_frames}", file=sys.stderr)
        return 1
    threads = default_cpu_threads() if args.threads is None else args.threads
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1 or threads > MAX_CPU_THREADS:
        print(
            f"tabletopcv events: --threads must be an integer between 1 and {MAX_CPU_THREADS}, got {args.threads}",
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
        print(f"tabletopcv events: {exc}", file=sys.stderr)
        return 1

    video_path = Path(args.video)
    if not video_path.is_file():
        print(f"tabletopcv events: video file not found: {video_path}", file=sys.stderr)
        return 1

    try:
        registry = load_registry(
            packs=(args.pack,) if args.pack else (),
            releases=(args.release,) if args.release else (),
            weights_dir=args.weights,
            intra_op_threads=threads,
            pack_cache_dir=args.pack_cache_dir,
            refresh_packs=bool(args.refresh_packs),
        )
    except ServeLoadError as exc:
        print(f"tabletopcv events: failed\n  - {exc}", file=sys.stderr)
        return 1

    slot = registry.resolve_game(None)
    deck_prior: tuple[str, ...] | None = None
    if args.decklist is not None:
        try:
            loaded = parse_decklist_file(args.decklist, slot.catalog)
            deck_prior = tuple(loaded) if loaded else None
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            print(f"tabletopcv events: failed to load --decklist {args.decklist}: {exc}", file=sys.stderr)
            return 1

    rule = slot.pipeline.recognizer.rule
    board_cfg = BoardGraphConfig(
        tau_single=float(rule.tau),
        delta_single=float(rule.delta),
        tau_consensus=max(0.0, float(rule.tau) - 0.06),
        delta_consensus=float(rule.delta),
        min_consensus_obs=3,
        min_raw_sim_for_lock=max(0.0, min(float(rule.tau) - 0.08, 0.54)),
        include_backs=bool(args.include_backs),
        record_history=False,
    )
    board = BoardGraph(board_cfg)
    gate_enabled = not bool(args.no_track_gate)
    gate = TrackGate(TrackGateConfig(enabled=gate_enabled, all_looks=True))
    layout = TableLayout.preset(args.layout, table_roi=table_roi, exclude_rects=exclude_rects)
    state = TableStateV2(
        layout,
        config=TableStateConfig(session_id=f"events:{video_path.name}"),
    )
    ident_map = slot.catalog.identities()
    top_k = max(10, board_cfg.pool_top_k)
    every_sec = 1.0 / float(args.fps)

    all_events: list[TableEventV2] = []
    suspect_instances: set[str] = set()
    frames_processed = 0

    try:
        for frame in read_video(video_path, every=every_sec):
            live_views = board.live_track_views()
            with slot.lock:
                tracked = analyze_tracked_frame(
                    slot.pipeline,
                    frame.rgb,
                    t_sec=float(frame.t),
                    live_tracks=live_views,
                    board_config=board_cfg,
                    gate=gate,
                    name=frame.name,
                    source=video_path.name,
                    identities=ident_map,
                    allowlist=deck_prior,
                    allowlist_mode="boost",
                    allowlist_boost=float(args.allowlist_boost),
                    top_k=top_k,
                    exclude_rects=exclude_rects or None,
                    table_roi=table_roi,
                    include_backs_in_obs=True,
                    all_looks=True,
                )
            result = tracked.frame_result
            board_step = board.step(
                float(frame.t),
                tracked.observations,
                frame_rgb=frame.rgb,
                frame_size=(result.frame_width, result.frame_height),
            )
            gate.observe_step(
                board_step,
                tracked.observations,
                t_sec=float(frame.t),
                rgb=frame.rgb,
                recognized_indices=tracked.recognized_indices,
                frame_stats=tracked.stats,
            )
            table_step = state.step(
                board_step,
                frame_size=(result.frame_width, result.frame_height),
                hands=_hand_rects(result),
            )
            all_events.extend(table_step.events)
            for card_state in table_step.cards:
                if card_state.suspect_overlay:
                    suspect_instances.add(card_state.instance_id)
            frames_processed += 1
            if args.max_frames is not None and frames_processed >= args.max_frames:
                break
    except VideoSupportMissing as exc:
        print(f"tabletopcv events: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"tabletopcv events: failed to read {video_path}: {exc}", file=sys.stderr)
        return 1

    jsonl_text = events_to_jsonl(all_events)
    if args.out is not None:
        out_path = Path(args.out)
        try:
            _atomic_write_text(out_path, jsonl_text)
        except OSError as exc:
            print(f"tabletopcv events: failed to write {out_path}: {exc}", file=sys.stderr)
            return 1
    else:
        sys.stdout.write(jsonl_text)
        sys.stdout.flush()

    if args.summary is not None:
        suggestion = state.suggest_layout()
        unique_cards = len(
            {
                str(ev.payload["cardId"])
                for ev in all_events
                if ev.kind == "card.entered" and ev.payload.get("cardId")
            }
        )
        relinked_moves = sum(
            1 for ev in all_events if ev.kind == "card.moved" and ev.payload.get("relinked") is True
        )
        summary_doc: dict[str, Any] = {
            "video": video_path.name,
            "frames": frames_processed,
            "events": len(all_events),
            "uniqueCards": unique_cards,
            "relinkedMoves": relinked_moves,
            "layout": state.layout.layout,
            "tableRoi": [round(v, 4) for v in table_roi] if table_roi is not None else None,
            "excludeRects": [[round(v, 4) for v in r] for r in exclude_rects],
            "layoutSuggestion": suggestion.to_json() if suggestion is not None else None,
            "suspectOverlays": len(suspect_instances),
            "trackGate": gate.stats().to_deterministic_json(enabled=gate_enabled, all_looks=True),
        }
        try:
            _write_summary(args.summary, summary_doc)
        except OSError as exc:
            print(f"tabletopcv events: failed to write --summary {args.summary}: {exc}", file=sys.stderr)
            return 1

    return 0
