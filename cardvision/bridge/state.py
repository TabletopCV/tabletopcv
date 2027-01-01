# SPDX-License-Identifier: Apache-2.0
"""Thread-safe tabletop broadcast state machine and bounded SSE event hub (``BridgeEventV1``)."""

from __future__ import annotations

import math
import queue
import re
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from cardvision.bridge.art import art_origin, resolve_card_art, validate_art_url
from cardvision.core.catalog import Catalog
from cardvision.core.constants import DETECTOR_FACE_CLASS, DETECTOR_HAND_CLASS
from cardvision.detect.quad import fold_angle_deg
from cardvision.infer.board_graph import (
    BoardGraph,
    BoardGraphConfig,
    BoardObservation,
    observations_from_frame_result,
)
from cardvision.infer.pipeline import Card
from cardvision.infer.table_state import (
    DEFAULT_ANGLE_AGREE_DEG,
    DEFAULT_SETTLE_FRAMES,
    DEFAULT_TAP_FOLD_DEG,
    DEFAULT_UNTAP_FOLD_DEG,
    CardStateV2,
    PoseKind,
    TableLayout,
    TableStateConfig,
    TableStateV2,
    axis_pose_fold_deg,
    circular_diff_deg,
    circular_mean_deg,
    classify_folded_pose,
    fold_relative_deg,
    point_in_rect,
    suggest_layout,
    validate_normalized_rect,
    validate_table_layout,
    wrap_deg_180,
)
from cardvision.infer.track_gate import TrackGate, TrackGateConfig, TrackGateStats, analyze_tracked_frame
from cardvision.recognize.recognizer import DEFAULT_ALLOWLIST_BOOST
from cardvision.serve.loader import GameSlot
from cardvision.serve.server import _format_timestamp

EVENT_SCHEMA_VERSION = 1
DEFAULT_FPS = 2.0
MIN_FPS = 0.25
MAX_FPS = 10.0
MAX_ALLOWLIST_BOOST = 0.5
MAX_DECK_PRIOR_ITEMS = 512
MAX_DECK_PRIOR_ITEM_LENGTH = 128
MAX_EXCLUDE_RECTS = 16
MAX_SUPPRESSED_ITEMS = 500
MAX_CHAPTER_ENTRIES = 500
MAX_T_SEC = 1e8
MAX_SSE_SUBSCRIBERS = 64
MAX_V2_EVENT_HISTORY = 512
DEFAULT_SUBSCRIBER_QUEUE_SIZE = 64
DEFAULT_SPOTLIGHT_TTL_SEC = 8.0
DEFAULT_SPOTLIGHT_COOLDOWN_SEC = 4.0
_MAX_CARD_ID_LEN = 128
_MAX_NAME_LEN = 160
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]")


def _strip_qty_prefix(token: str) -> str:
    """Strip a leading decklist quantity prefix like ``3x ``, ``3 x ``, or ``4 `` in linear time."""
    parts = token.split(None, 2)
    if len(parts) >= 2:
        head = parts[0]
        has_x = head.endswith(("x", "X"))
        digits = head[:-1] if has_x else head
        if 1 <= len(digits) <= 3 and digits.isascii() and digits.isdigit():
            if not has_x and parts[1] in ("x", "X"):
                if len(parts) == 3:
                    tail = parts[2].strip()
                    if tail:
                        return tail
                return token
            rest = token[len(head) :].strip()
            if rest:
                return rest
    return token

NormalizedRect = tuple[float, float, float, float]


def clamp_fps(value: float) -> float:
    """Clamp live analysis cadence to ``[0.25, 10.0]`` frames per second."""
    if not math.isfinite(value):
        raise ValueError("fps must be finite")
    return max(MIN_FPS, min(MAX_FPS, float(value)))


def _clamp01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)


def _clean_label(value: Any, *, field_name: str, max_len: int) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    text = value.strip()
    if not text:
        raise ValueError(f"{field_name} must be non-empty")
    if len(text) > max_len:
        raise ValueError(f"{field_name} exceeds maximum length {max_len}")
    if _CONTROL_RE.search(text):
        raise ValueError(f"{field_name} contains forbidden control characters")
    return text


_UNSET: Any = object()


def _fold_angle_deg(quad: Any, look: int) -> float:
    return fold_angle_deg(quad, look)


def _build_bridge_layout(layout: str, table_roi: NormalizedRect | None) -> TableLayout:
    validated_layout = validate_table_layout(layout)
    if validated_layout == "4p_quadrants":
        raise ValueError("BridgeState layout must be one of ['2p_lr', '2p_lr_upright', '2p_tb', 'solo', 'unset']")
    roi = validate_normalized_rect(table_roi, field_name="tableRoi") if table_roi is not None else None
    return TableLayout.preset(validated_layout, table_roi=roi)


def _normalize_quad(
    quad: Any,
    box: tuple[float, float, float, float],
    fw: float,
    fh: float,
) -> list[list[float]]:
    if quad is not None:
        return [[round(_clamp01(float(x) / fw), 4), round(_clamp01(float(y) / fh), 4)] for x, y in quad]
    bx, by, bw, bh = box
    x0 = _clamp01(bx / fw)
    y0 = _clamp01(by / fh)
    x1 = _clamp01((bx + bw) / fw)
    y1 = _clamp01((by + bh) / fh)
    return [
        [round(x0, 4), round(y0, 4)],
        [round(x1, 4), round(y0, 4)],
        [round(x1, 4), round(y1, 4)],
        [round(x0, 4), round(y1, 4)],
    ]


def validate_exclude_rects(raw: Any) -> tuple[NormalizedRect, ...]:
    """Validate a sequence of normalized ``[x, y, w, h]`` exclusion regions."""
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise ValueError("excludeRects must be a list of [x, y, w, h] rectangles")
    if len(raw) > MAX_EXCLUDE_RECTS:
        raise ValueError(f"excludeRects supports at most {MAX_EXCLUDE_RECTS} rectangles")
    rects: list[NormalizedRect] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, (list, tuple)) or len(item) != 4:
            raise ValueError(f"excludeRects[{idx}] must be [x, y, w, h]")
        vals: list[float] = []
        for coord in item:
            if isinstance(coord, bool) or not isinstance(coord, (int, float)) or not math.isfinite(float(coord)):
                raise ValueError(f"excludeRects[{idx}] coordinates must be finite numbers")
            vals.append(float(coord))
        x, y, w, h = vals
        if not (0.0 <= x < 1.0 and 0.0 <= y < 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            raise ValueError(f"excludeRects[{idx}] must satisfy 0 <= x,y < 1 and 0 < w,h <= 1")
        rects.append((x, y, w if (x + w) <= 1.0 else (1.0 - x), h if (y + h) <= 1.0 else (1.0 - y)))
    return tuple(rects)


def parse_decklist_lines(lines: Sequence[str], catalog: Catalog | None = None) -> list[str]:
    """Parse decklist lines (card IDs or names, optional ``#`` comments and ``3x `` counts)."""
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Sequence):
        raise ValueError("deckPrior must be a list of strings")
    name_to_ids: dict[str, list[str]] = {}
    if catalog is not None:
        for card in catalog:
            name_to_ids.setdefault(card.name.strip().lower(), []).append(card.id)

    resolved: list[str] = []
    seen: set[str] = set()
    for raw_line in lines:
        if not isinstance(raw_line, str):
            raise ValueError("deckPrior entries must be strings")
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if len(line) > MAX_DECK_PRIOR_ITEM_LENGTH:
            raise ValueError(f"deckPrior entry exceeds maximum length {MAX_DECK_PRIOR_ITEM_LENGTH}")
        if _CONTROL_RE.search(line):
            raise ValueError("deckPrior entry contains forbidden control characters")

        token = line
        if catalog is not None and token not in catalog and token.lower() not in name_to_ids:
            token = _strip_qty_prefix(token)

        matched_ids: list[str]
        if catalog is not None and token in catalog:
            matched_ids = [token]
        elif catalog is not None and token.lower() in name_to_ids:
            matched_ids = [name_to_ids[token.lower()][0]]
        else:
            matched_ids = [token]

        for cid in matched_ids:
            if cid not in seen:
                seen.add(cid)
                resolved.append(cid)
        if len(resolved) > MAX_DECK_PRIOR_ITEMS:
            raise ValueError(f"deckPrior exceeds maximum of {MAX_DECK_PRIOR_ITEMS} unique cards")
    return resolved


def parse_decklist_file(path: str | Path, catalog: Catalog | None = None) -> list[str]:
    """Load and parse a UTF-8 decklist file (one cardId or card name per line)."""
    deck_path = Path(path)
    text = deck_path.read_text(encoding="utf-8")
    return parse_decklist_lines(text.splitlines(), catalog)


@dataclass(frozen=True)
class BridgeConfig:
    """Configuration knobs for ``BridgeState``."""

    fps: float = DEFAULT_FPS
    allowlist_boost: float = DEFAULT_ALLOWLIST_BOOST
    auto_spotlight: bool = False
    auto_spotlight_ttl_sec: float = DEFAULT_SPOTLIGHT_TTL_SEC
    auto_spotlight_cooldown_sec: float = DEFAULT_SPOTLIGHT_COOLDOWN_SEC
    empty_remove_sec: float = 2.0
    max_card_occluded_sec: float = 25.0
    max_hand_occluded_sec: float = 5.0
    discontinuity_forward_sec: float = 3600.0
    min_consensus_obs: int = 3
    max_subscribers: int = MAX_SSE_SUBSCRIBERS
    subscriber_queue_size: int = DEFAULT_SUBSCRIBER_QUEUE_SIZE
    layout: str = "2p_tb"
    table_roi: NormalizedRect | None = None
    track_gate: bool = True
    all_looks: bool = True
    track_gate_config: TrackGateConfig | None = None


@dataclass(frozen=True)
class BridgeEventV1:
    """Canonical ``BridgeEventV1`` envelope emitted over SSE and returned by state endpoints."""

    seq: int
    ts: float
    kind: str
    payload: dict[str, Any]
    schema_version: int = EVENT_SCHEMA_VERSION

    def to_json(self) -> dict[str, Any]:
        return {
            "schemaVersion": self.schema_version,
            "seq": self.seq,
            "ts": round(self.ts, 3),
            "kind": self.kind,
            "payload": self.payload,
        }


@dataclass
class ChapterAppearance:
    """Per-session first/last appearance record for one recognized card."""

    card_id: str
    name: str
    t_first_sec: float
    t_last_sec: float
    sightings: int = 1
    best_score: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "cardId": self.card_id,
            "name": self.name,
            "tFirstSec": round(self.t_first_sec, 3),
            "tLastSec": round(self.t_last_sec, 3),
            "sightings": self.sightings,
            "bestScore": round(self.best_score, 4),
        }


def format_bridge_chapters(appearances: Sequence[ChapterAppearance]) -> str:
    """Format session card appearances as strictly ascending YouTube chapter lines.

    Returns an empty string when there are no appearances. When appearances exist,
    the output always begins with a single ``0:00`` line (folding cards rounded to
    ``0:00`` into ``0:00 Match start, ...``) and merges cards sharing the same
    rounded second with ``, ``.
    """
    if not appearances:
        return ""
    buckets: dict[int, list[str]] = {}
    for app in sorted(appearances, key=lambda a: (a.t_first_sec, a.card_id)):
        sec = max(0, int(round(app.t_first_sec)))
        raw_label = (app.name or app.card_id).replace("\r", " ").replace("\n", " ").strip()
        label = raw_label or app.card_id
        bucket = buckets.setdefault(sec, [])
        if label not in bucket:
            bucket.append(label)

    lines: list[str] = []
    if 0 in buckets:
        lines.append(f"0:00 Match start, {', '.join(buckets.pop(0))}")
    else:
        lines.append("0:00 Match start")
    for sec in sorted(buckets):
        lines.append(f"{_format_timestamp(sec)} {', '.join(buckets[sec])}")
    return "\n".join(lines)


@dataclass
class _TrackMeta:
    card_id: str | None = None
    angle_deg: float = 0.0
    pose: PoseKind = "unknown"
    tapped: bool = False
    pose_initialized: bool = False
    pending_angles: list[float] = field(default_factory=list)
    pending_pose: PoseKind | None = None
    pending_pose_streak: int = 0
    first_seen_sec: float = 0.0
    last_seen_sec: float = 0.0
    score: float = 0.0
    entered_emitted: bool = False


@dataclass
class _ActiveSpotlight:
    card_id: str
    name: str
    external_ids: dict[str, str] | None
    art_url: str | None
    art_attribution: str | None
    art_attribution_url: str | None
    source: str
    set_at: float
    expires_at: float | None

    def to_json(self) -> dict[str, Any]:
        return {
            "cardId": self.card_id,
            "name": self.name,
            "externalIds": dict(self.external_ids) if self.external_ids else None,
            "artUrl": self.art_url,
            "artAttribution": self.art_attribution,
            "artAttributionUrl": self.art_attribution_url,
            "source": self.source,
            "setAt": round(self.set_at, 3),
            "expiresAt": round(self.expires_at, 3) if self.expires_at is not None else None,
        }


@dataclass
class _BridgeSubscriber:
    queue: queue.Queue[BridgeEventV1 | None] = field(default_factory=queue.Queue)


@dataclass
class _BridgeV2Subscriber:
    queue: queue.Queue[tuple[int, str, dict[str, Any]] | None] = field(default_factory=queue.Queue)


class BridgeState:
    """Thread-safe tabletop tracking, operator control, and SSE pub/sub engine."""

    def __init__(
        self,
        slot: GameSlot,
        *,
        art_cfg: Mapping[str, Any] | None = None,
        config: BridgeConfig | None = None,
        deck_prior: Sequence[str] = (),
        exclude_rects: Sequence[NormalizedRect] = (),
        capture_source: str = "http",
    ) -> None:
        self.slot = slot
        self.config = config or BridgeConfig()
        self.art_cfg: Mapping[str, Any] | None = dict(art_cfg) if art_cfg is not None else None
        self.allowed_art_origin: str | None = art_origin(self.art_cfg)
        self._fps = clamp_fps(self.config.fps)
        self._rule = slot.pipeline.recognizer.rule
        self._table_layout: TableLayout = _build_bridge_layout(self.config.layout, self.config.table_roi)
        self._capture_source = capture_source
        self._capture_running = False

        self._frame_lock = threading.Lock()
        self._lock = threading.Lock()
        self._seq = 0
        self._started_mono = time.monotonic()
        self._chapter_start_mono: float | None = None
        self._chapter_generation: int = 0
        self._chapter_entries: dict[str, ChapterAppearance] = {}
        self._last_t_sec: float | None = None
        self._frame_count = 0
        self._frame_width = 0
        self._frame_height = 0
        self._recent_frame_ts: list[float] = []

        self._deck_prior: list[str] = parse_decklist_lines(deck_prior, slot.catalog) if deck_prior else []
        self._allowlist_boost = max(0.0, min(MAX_ALLOWLIST_BOOST, float(self.config.allowlist_boost)))
        self._exclude_rects: tuple[NormalizedRect, ...] = validate_exclude_rects(list(exclude_rects))
        self._suppressed: set[str] = set()
        self._suppressed_instances: set[str] = set()
        self._auto_spotlight = bool(self.config.auto_spotlight)
        self._auto_spotlight_ttl_sec = max(1.0, float(self.config.auto_spotlight_ttl_sec))
        self._auto_spotlight_cooldown_sec = max(0.0, float(self.config.auto_spotlight_cooldown_sec))
        self._last_auto_spotlight_wall = -1e9
        self._spotlight: _ActiveSpotlight | None = None

        self._board_config = BoardGraphConfig(
            tau_single=float(self._rule.tau),
            delta_single=float(self._rule.delta),
            tau_consensus=max(0.0, float(self._rule.tau) - 0.06),
            delta_consensus=float(self._rule.delta),
            min_consensus_obs=max(1, int(self.config.min_consensus_obs)),
            min_raw_sim_for_lock=max(0.0, min(float(self._rule.tau) - 0.08, 0.54)),
            empty_remove_sec=float(self.config.empty_remove_sec),
            max_card_occluded_sec=float(self.config.max_card_occluded_sec),
            max_hand_occluded_sec=float(self.config.max_hand_occluded_sec),
            discontinuity_forward_sec=float(self.config.discontinuity_forward_sec),
            record_history=False,
        )
        self._board = BoardGraph(self._board_config)
        self._ident_map = slot.catalog.identities()
        gate_cfg = (
            self.config.track_gate_config
            if self.config.track_gate_config is not None
            else TrackGateConfig(
                enabled=bool(self.config.track_gate),
                all_looks=bool(self.config.all_looks),
            )
        )
        self._track_gate = TrackGate(gate_cfg)
        self._track_gate_stats: TrackGateStats = TrackGateStats()
        self._last_frame_ms: float = 0.0
        self._total_frame_ms: float = 0.0
        self._prior_generation: int = 0
        self._seen_prior_generation: int = 0
        self._table_state = TableStateV2(
            TableLayout.preset(
                self._table_layout.layout,
                table_roi=self._table_layout.table_roi,
                exclude_rects=self._exclude_rects,
            ),
            config=TableStateConfig(session_id=f"bridge:{slot.game}", emit_snapshots=False),
        )
        self._v2_seq = 0
        self._v2_history: deque[tuple[int, str, dict[str, Any]]] = deque(maxlen=MAX_V2_EVENT_HISTORY)
        self._v2_subscribers: list[_BridgeV2Subscriber] = []
        self._v2_last_t_ms = 0
        self._v2_last_frame = 0
        self._v2_hands: list[NormalizedRect] = []
        self._track_meta: dict[str, _TrackMeta] = {}
        self._cards: list[dict[str, Any]] = []
        self._hands: list[dict[str, Any]] = []
        self._subscribers: list[_BridgeSubscriber] = []

    @property
    def fps(self) -> float:
        with self._lock:
            return self._fps

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers) + len(self._v2_subscribers)

    def set_capture_status(self, *, source: str | None = None, running: bool | None = None) -> None:
        with self._lock:
            if source is not None:
                self._capture_source = source
            if running is not None:
                self._capture_running = bool(running)

    def subscribe(self) -> queue.Queue[BridgeEventV1 | None]:
        """Register a bounded SSE subscriber queue; raises ``RuntimeError`` when at cap."""
        with self._lock:
            if len(self._subscribers) + len(self._v2_subscribers) >= self.config.max_subscribers:
                raise RuntimeError("maximum SSE subscriber count reached")
            sub = _BridgeSubscriber(queue=queue.Queue(maxsize=max(4, self.config.subscriber_queue_size)))
            self._subscribers.append(sub)
            return sub.queue

    def unsubscribe(self, sub_queue: queue.Queue[BridgeEventV1 | None]) -> None:
        with self._lock:
            self._subscribers = [s for s in self._subscribers if s.queue is not sub_queue]

    def subscribe_v2(
        self,
        last_event_id: int | None = None,
    ) -> tuple[
        queue.Queue[tuple[int, str, dict[str, Any]] | None],
        list[tuple[int, str, dict[str, Any]]],
    ]:
        """Register a bounded V2 SSE subscriber queue with ``Last-Event-ID`` replay or snapshot."""
        with self._lock:
            if len(self._subscribers) + len(self._v2_subscribers) >= self.config.max_subscribers:
                raise RuntimeError("maximum SSE subscriber count reached")
            sub = _BridgeV2Subscriber(queue=queue.Queue(maxsize=max(4, self.config.subscriber_queue_size)))
            initial: list[tuple[int, str, dict[str, Any]]]
            if last_event_id is None or last_event_id < 0:
                initial = [self._v2_snapshot_envelope_locked()]
            elif not self._v2_history:
                initial = [] if last_event_id == self._v2_seq else [self._v2_snapshot_envelope_locked()]
            else:
                oldest_seq = self._v2_history[0][0]
                newest_seq = self._v2_history[-1][0]
                if last_event_id == newest_seq:
                    initial = []
                elif (oldest_seq - 1) <= last_event_id < newest_seq:
                    initial = [item for item in self._v2_history if item[0] > last_event_id]
                else:
                    initial = [self._v2_snapshot_envelope_locked()]
            self._v2_subscribers.append(sub)
            return sub.queue, initial

    def unsubscribe_v2(self, sub_queue: queue.Queue[tuple[int, str, dict[str, Any]] | None]) -> None:
        with self._lock:
            self._v2_subscribers = [s for s in self._v2_subscribers if s.queue is not sub_queue]

    def shutdown_subscribers(self) -> None:
        """Unblock all waiting V1 and V2 SSE subscriber loops during server shutdown."""
        with self._lock:
            subs = list(self._subscribers)
            v2_subs = list(self._v2_subscribers)
            self._subscribers.clear()
            self._v2_subscribers.clear()
        for sub in subs:
            while True:
                try:
                    sub.queue.put_nowait(None)
                    break
                except queue.Full:
                    try:
                        sub.queue.get_nowait()
                    except queue.Empty:
                        break
        for v2_sub in v2_subs:
            while True:
                try:
                    v2_sub.queue.put_nowait(None)
                    break
                except queue.Full:
                    try:
                        v2_sub.queue.get_nowait()
                    except queue.Empty:
                        break

    def _next_event_locked(self, kind: str, payload: dict[str, Any], now_wall: float | None = None) -> BridgeEventV1:
        self._seq += 1
        return BridgeEventV1(
            seq=self._seq,
            ts=time.time() if now_wall is None else now_wall,
            kind=kind,
            payload=payload,
        )

    def _publish_events_locked(self, events: Sequence[BridgeEventV1]) -> None:
        if not events:
            return
        for ev in events:
            for sub in self._subscribers:
                try:
                    sub.queue.put_nowait(ev)
                except queue.Full:
                    try:
                        sub.queue.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        sub.queue.put_nowait(ev)
                    except queue.Full:
                        pass

    def _external_ids_of(self, card_id: str) -> dict[str, str] | None:
        if card_id not in self.slot.catalog:
            return None
        ext = self.slot.catalog.card(card_id).external_ids
        return dict(ext) if ext else None

    def _art_fields(
        self,
        card_id: str,
        external_ids: Mapping[str, str] | None,
    ) -> tuple[str | None, str | None, str | None]:
        return resolve_card_art(self.art_cfg, card_id, external_ids)

    def _expire_spotlight_locked(self, now_wall: float) -> BridgeEventV1 | None:
        if self._spotlight is None or self._spotlight.expires_at is None:
            return None
        if now_wall < self._spotlight.expires_at:
            return None
        self._spotlight = None
        return self._next_event_locked("card.spotlight", {"spotlight": None}, now_wall)

    def _is_card_suppressed_locked(self, card_id: str, instance_id: str | None) -> bool:
        return (card_id in self._suppressed) or (
            instance_id is not None and instance_id in self._suppressed_instances
        )

    def _refresh_card_suppression_locked(self) -> None:
        for card in self._cards:
            inst_id = card.get("instanceId")
            card["suppressed"] = self._is_card_suppressed_locked(
                str(card["cardId"]),
                str(inst_id) if inst_id is not None else None,
            )

    def _v2_card_visible_locked(self, card: CardStateV2) -> bool:
        nx, ny = card.center
        for ex in self._exclude_rects:
            if point_in_rect(nx, ny, ex):
                return False
        if self._table_layout.table_roi is not None and not point_in_rect(nx, ny, self._table_layout.table_roi):
            return False
        return True

    def _layout_suggestion_locked(self) -> dict[str, Any] | None:
        visible = [c for c in self._table_state.cards if self._v2_card_visible_locked(c)]
        suggestion = (
            self._table_state.suggest_layout()
            if len(visible) == len(self._table_state.cards)
            else suggest_layout(
                visible,
                hands=self._v2_hands,
                center_band_frac=self._table_layout.center_band_frac,
            )
        )
        return suggestion.to_json() if suggestion is not None else None

    def _v2_cards_json_locked(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for card in self._table_state.cards:
            if not self._v2_card_visible_locked(card):
                continue
            item = card.to_json()
            ext_ids = self._external_ids_of(card.card_id)
            art_url, art_attr, art_attr_url = self._art_fields(card.card_id, ext_ids)
            item["suppressed"] = self._is_card_suppressed_locked(card.card_id, card.instance_id)
            item["externalIds"] = ext_ids
            item["artUrl"] = art_url
            item["artAttribution"] = art_attr
            item["artAttributionUrl"] = art_attr_url
            out.append(item)
        return out

    def _v2_snapshot_payload_locked(self) -> dict[str, Any]:
        cards = self._v2_cards_json_locked()
        t_ms = int(self._v2_last_t_ms)
        return {
            "game": self.slot.game,
            "displayName": self.slot.display_name,
            "layout": self._table_state.layout.to_json(),
            "tableRoi": (
                [round(v, 4) for v in self._table_state.layout.table_roi]
                if self._table_state.layout.table_roi is not None
                else None
            ),
            "excludeRects": [[round(v, 4) for v in r] for r in self._exclude_rects],
            "cards": cards,
            "hands": [[round(v, 4) for v in h] for h in self._v2_hands],
            "layoutSuggestion": self._layout_suggestion_locked(),
            "suspectOverlays": [c["instanceId"] for c in cards if c["suspectOverlay"]],
            "suppressedCardIds": sorted(self._suppressed),
            "suppressedInstanceIds": sorted(self._suppressed_instances),
            "tMs": t_ms,
            "tSec": round(t_ms / 1000.0, 3),
        }

    def _v2_snapshot_envelope_locked(
        self,
        *,
        seq: int | None = None,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, str, dict[str, Any]]:
        resolved_seq = self._v2_seq if seq is None else seq
        t_ms = int(self._v2_last_t_ms)
        envelope = {
            "schemaVersion": 2,
            "sessionId": self._table_state.config.session_id,
            "epoch": self._table_state.epoch,
            "seq": resolved_seq,
            "frame": self._v2_last_frame,
            "tMs": t_ms,
            "tSec": round(t_ms / 1000.0, 3),
            "kind": "table.snapshot",
            "payload": self._v2_snapshot_payload_locked() if payload is None else payload,
        }
        return (resolved_seq, "table.snapshot", envelope)

    def _publish_v2_event_locked(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        epoch: int | None = None,
        frame: int | None = None,
        t_ms: int | None = None,
    ) -> tuple[int, str, dict[str, Any]]:
        self._v2_seq += 1
        resolved_t_ms = int(self._v2_last_t_ms if t_ms is None else t_ms)
        envelope = {
            "schemaVersion": 2,
            "sessionId": self._table_state.config.session_id,
            "epoch": self._table_state.epoch if epoch is None else int(epoch),
            "seq": self._v2_seq,
            "frame": self._v2_last_frame if frame is None else int(frame),
            "tMs": resolved_t_ms,
            "tSec": round(resolved_t_ms / 1000.0, 3),
            "kind": kind,
            "payload": payload,
        }
        record = (self._v2_seq, kind, envelope)
        self._v2_history.append(record)
        for sub in self._v2_subscribers:
            try:
                sub.queue.put_nowait(record)
            except queue.Full:
                try:
                    sub.queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    sub.queue.put_nowait(record)
                except queue.Full:
                    pass
        return record

    def _publish_v2_snapshot_locked(self) -> tuple[int, str, dict[str, Any]]:
        return self._publish_v2_event_locked("table.snapshot", self._v2_snapshot_payload_locked())

    def v2_snapshot_event(self) -> dict[str, Any]:
        """Return the current V2 ``table.snapshot`` envelope without consuming a published ``seq``."""
        with self._lock:
            return self._v2_snapshot_envelope_locked()[2]

    def _snapshot_payload_locked(self) -> dict[str, Any]:
        measured_fps = self._fps
        if len(self._recent_frame_ts) >= 2:
            span = self._recent_frame_ts[-1] - self._recent_frame_ts[0]
            if span > 0.05:
                measured_fps = round((len(self._recent_frame_ts) - 1) / span, 2)
        return {
            "game": self.slot.game,
            "displayName": self.slot.display_name,
            "captureSource": self._capture_source,
            "frameCount": self._frame_count,
            "frameWidth": self._frame_width,
            "frameHeight": self._frame_height,
            "fps": measured_fps,
            "targetFps": self._fps,
            "tSec": round(self._last_t_sec or 0.0, 3),
            "cards": [dict(c) for c in self._cards],
            "hands": [dict(h) for h in self._hands],
            "spotlight": self._spotlight.to_json() if self._spotlight is not None else None,
            "autoSpotlight": self._auto_spotlight,
            "autoSpotlightTtlSec": self._auto_spotlight_ttl_sec,
            "autoSpotlightCooldownSec": self._auto_spotlight_cooldown_sec,
            "deckPrior": list(self._deck_prior),
            "allowlistBoost": self._allowlist_boost,
            "suppressed": sorted(self._suppressed),
            "suppressedInstances": sorted(self._suppressed_instances),
            "excludeRects": [[round(v, 4) for v in r] for r in self._exclude_rects],
            "layout": self._table_layout.layout,
            "tableRoi": [round(v, 4) for v in self._table_layout.table_roi] if self._table_layout.table_roi is not None else None,
            "layoutSuggestion": self._layout_suggestion_locked(),
        }

    def check_expirations(self) -> list[BridgeEventV1]:
        """Expire a timed spotlight if its TTL has elapsed and broadcast the clear event."""
        now_wall = time.time()
        with self._lock:
            ev = self._expire_spotlight_locked(now_wall)
            if ev is None:
                return []
            snap_ev = self._next_event_locked("table.snapshot", self._snapshot_payload_locked(), now_wall)
            events = [ev, snap_ev]
            self._publish_events_locked(events)
        return events

    def snapshot_event(self) -> BridgeEventV1:
        """Return the current ``table.snapshot`` ``BridgeEventV1`` (expiring stale spotlight first)."""
        now_wall = time.time()
        with self._lock:
            exp_ev = self._expire_spotlight_locked(now_wall)
            snap_ev = self._next_event_locked("table.snapshot", self._snapshot_payload_locked(), now_wall)
            if exp_ev is not None:
                self._publish_events_locked([exp_ev, snap_ev])
        return snap_ev

    def health(self) -> dict[str, Any]:
        with self._lock:
            mean_ms = round(self._total_frame_ms / self._frame_count, 2) if self._frame_count > 0 else 0.0
            tg = self._track_gate_stats.to_deterministic_json(
                enabled=self._track_gate.config.enabled,
                all_looks=self._track_gate.config.all_looks,
            )
            tg["lastFrameMs"] = round(self._last_frame_ms, 2)
            tg["meanFrameMs"] = mean_ms
            return {
                "status": "ok",
                "game": self.slot.game,
                "displayName": self.slot.display_name,
                "captureSource": self._capture_source,
                "captureRunning": self._capture_running,
                "subscribers": len(self._subscribers) + len(self._v2_subscribers),
                "frameCount": self._frame_count,
                "fps": self._fps,
                "artOrigin": self.allowed_art_origin,
                "trackGate": tg,
            }

    def _build_observation(self, card: Card) -> BoardObservation:
        return observations_from_frame_result(
            SimpleNamespace(cards=(card,)),
            identities=self._ident_map,
        )[0]

    def process_frame(
        self,
        rgb: np.ndarray,
        *,
        t_sec: float | None = None,
        source: str | None = None,
    ) -> BridgeEventV1:
        """Analyze one RGB frame, update tabletop tracks, broadcast SSE events, and return snapshot."""
        if t_sec is not None:
            if isinstance(t_sec, bool) or not isinstance(t_sec, (int, float)) or not math.isfinite(float(t_sec)):
                raise ValueError("tSec must be a finite number")
            if float(t_sec) < 0.0 or float(t_sec) > MAX_T_SEC:
                raise ValueError(f"tSec must be between 0 and {MAX_T_SEC:g}")
        with self._frame_lock:
            frame_started_mono = time.monotonic()
            with self._lock:
                if t_sec is not None:
                    resolved_t = float(t_sec)
                    chapter_t = resolved_t
                else:
                    elapsed = max(0.0, frame_started_mono - self._started_mono)
                    resolved_t = elapsed if self._last_t_sec is None else max(elapsed, self._last_t_sec + 0.05)
                    if self._chapter_start_mono is None:
                        self._chapter_start_mono = frame_started_mono
                    chapter_t = max(0.0, frame_started_mono - self._chapter_start_mono)
                chapter_gen = self._chapter_generation
                deck_prior = tuple(self._deck_prior) if self._deck_prior else None
                allowlist_boost = self._allowlist_boost
                exclude_rects = self._exclude_rects or None
                table_roi = self._table_layout.table_roi
                frame_source = source or self._capture_source
                live_views = self._board.live_track_views()
                prior_gen = self._prior_generation

            if prior_gen != self._seen_prior_generation:
                self._track_gate.invalidate_unlocked()
                self._seen_prior_generation = prior_gen

            with self.slot.lock:
                tracked = analyze_tracked_frame(
                    self.slot.pipeline,
                    rgb,
                    t_sec=resolved_t,
                    live_tracks=live_views,
                    board_config=self._board_config,
                    gate=self._track_gate,
                    name="bridge-frame",
                    source=frame_source,
                    identities=self._ident_map,
                    allowlist=deck_prior,
                    allowlist_mode="boost",
                    allowlist_boost=allowlist_boost,
                    top_k=10,
                    exclude_rects=exclude_rects,
                    table_roi=table_roi,
                    include_backs_in_obs=False,
                    all_looks=bool(self._track_gate.config.all_looks),
                )

            result = tracked.frame_result
            now_wall = time.time()
            now_mono = time.monotonic()
            frame_elapsed_ms = (now_mono - frame_started_mono) * 1000.0
            observations = list(tracked.observations)
            card_by_idx = {c.index: c for c in result.cards}
            fw = float(max(1, result.frame_width))
            fh = float(max(1, result.frame_height))

            hands_out: list[dict[str, Any]] = []
            hands_rects: list[NormalizedRect] = []
            for c in result.cards:
                if c.cls == DETECTOR_HAND_CLASS:
                    bx, by, bw, bh = c.box
                    nbox: NormalizedRect = (
                        round(_clamp01(bx / fw), 4),
                        round(_clamp01(by / fh), 4),
                        round(_clamp01(bw / fw), 4),
                        round(_clamp01(bh / fh), 4),
                    )
                    hands_rects.append(nbox)
                    hands_out.append(
                        {
                            "box": list(nbox),
                            "quad": _normalize_quad(c.quad, c.box, fw, fh),
                            "score": round(float(c.score), 4),
                        }
                    )

            events: list[BridgeEventV1] = []
            with self._lock:
                exp_ev = self._expire_spotlight_locked(now_wall)
                if exp_ev is not None:
                    events.append(exp_ev)

                step = self._board.step(
                    resolved_t,
                    observations,
                    frame_rgb=rgb,
                    frame_size=(result.frame_width, result.frame_height),
                )
                self._track_gate.observe_step(
                    step,
                    observations,
                    t_sec=resolved_t,
                    rgb=rgb,
                    recognized_indices=tracked.recognized_indices,
                    frame_stats=tracked.stats,
                )
                self._track_gate_stats = self._track_gate.stats()
                self._last_frame_ms = frame_elapsed_ms
                self._total_frame_ms += frame_elapsed_ms
                table_step = self._table_state.step(
                    step,
                    frame_size=(result.frame_width, result.frame_height),
                    hands=hands_rects,
                    emit_snapshot=False,
                )
                self._v2_last_t_ms = int(table_step.t_ms)
                self._v2_last_frame = int(table_step.frame)
                self._v2_hands = list(hands_rects)
                v2_by_tid = {c.track_id: c for c in table_step.cards}

                self._last_t_sec = resolved_t
                self._frame_count += 1
                self._frame_width = int(result.frame_width)
                self._frame_height = int(result.frame_height)
                if source is not None:
                    self._capture_source = source
                self._recent_frame_ts.append(now_mono)
                if len(self._recent_frame_ts) > 20:
                    self._recent_frame_ts = self._recent_frame_ts[-20:]

                if step.discontinuity:
                    self._track_meta.clear()
                    self._suppressed_instances.clear()

                table_layout = self._table_layout
                active_exclude_rects = self._exclude_rects
                admitted_tracks = []
                for s in step.tracks:
                    use_settled = s.state in ("OCCLUDED_BY", "MISSING", "MOVING")
                    ref_quad = s.settled_quad if (use_settled and s.settled_quad is not None) else s.quad
                    if ref_quad is not None:
                        nx = 0.25 * sum(float(p[0]) for p in ref_quad) / fw
                        ny = 0.25 * sum(float(p[1]) for p in ref_quad) / fh
                    else:
                        ref_box = s.settled_box if (use_settled and s.settled_box[2] > 0.0 and s.settled_box[3] > 0.0) else s.box
                        nx = (ref_box[0] + 0.5 * ref_box[2]) / fw
                        ny = (ref_box[1] + 0.5 * ref_box[3]) / fh
                    if any(point_in_rect(nx, ny, ex) for ex in active_exclude_rects):
                        continue
                    if table_layout.table_roi is not None and not point_in_rect(nx, ny, table_layout.table_roi):
                        continue
                    admitted_tracks.append(s)

                active_track_ids = {s.track_id for s in admitted_tracks}
                # Emit card.left for previously entered tracks that were removed or left table_roi.
                for tid in list(self._track_meta):
                    if tid in active_track_ids:
                        continue
                    meta = self._track_meta.pop(tid)
                    if meta.entered_emitted and meta.card_id is not None:
                        events.append(
                            self._next_event_locked(
                                "card.left",
                                {"trackId": tid, "cardId": meta.card_id, "tSec": round(resolved_t, 3)},
                                now_wall,
                            )
                        )

                cards_out: list[dict[str, Any]] = []
                newly_entered_for_spotlight: list[dict[str, Any]] = []
                chapter_hits: list[tuple[str, str, float]] = []

                for snap in admitted_tracks:
                    meta = self._track_meta.get(snap.track_id)
                    if meta is None:
                        meta = _TrackMeta(first_seen_sec=resolved_t, last_seen_sec=resolved_t)
                        self._track_meta[snap.track_id] = meta

                    obs_card = card_by_idx.get(snap.det_index) if snap.det_index is not None else None
                    if obs_card is not None:
                        meta.last_seen_sec = resolved_t
                        if obs_card.recognition is not None:
                            meta.score = float(obs_card.recognition.similarity)

                    if snap.locked_card_id is not None:
                        if meta.entered_emitted and meta.card_id is not None and meta.card_id != snap.locked_card_id:
                            events.append(
                                self._next_event_locked(
                                    "card.left",
                                    {"trackId": snap.track_id, "cardId": meta.card_id, "tSec": round(resolved_t, 3)},
                                    now_wall,
                                )
                            )
                            meta.entered_emitted = False
                            meta.first_seen_sec = resolved_t
                            meta.score = (
                                float(obs_card.recognition.similarity)
                                if (obs_card is not None and obs_card.recognition is not None)
                                else 0.0
                            )
                            meta.pose_initialized = False
                            meta.angle_deg = 0.0
                            meta.pose = "unknown"
                            meta.tapped = False
                            meta.pending_angles.clear()
                            meta.pending_pose = None
                            meta.pending_pose_streak = 0
                        meta.card_id = snap.locked_card_id

                    # Freeze committed angle/pose/tapped during motion, occlusion, missing frames,
                    # or mismatched recognition observations.
                    clean_settled = (
                        snap.state == "VISIBLE"
                        and snap.confirmed
                        and snap.locked_card_id is not None
                        and snap.observed_look is not None
                        and snap.observed_matches_lock
                    )
                    if not clean_settled:
                        meta.pending_angles.clear()
                        meta.pending_pose = None
                        meta.pending_pose_streak = 0
                    else:
                        assert snap.observed_look is not None
                        raw_angle = _fold_angle_deg(snap.settled_quad, snap.observed_look)
                        sbox = snap.settled_box if (snap.settled_box[2] > 0.0 and snap.settled_box[3] > 0.0) else snap.box
                        scx_norm = _clamp01((sbox[0] + 0.5 * sbox[2]) / fw)
                        scy_norm = _clamp01((sbox[1] + 0.5 * sbox[3]) / fh)
                        seat_spec = table_layout.seat_for(scx_norm, scy_norm)
                        if table_layout.layout == "unset":
                            cand_pose: PoseKind = "unknown"
                        elif seat_spec is not None:
                            raw_rel = wrap_deg_180(raw_angle - seat_spec.upright_deg)
                            cand_pose = classify_folded_pose(
                                fold_relative_deg(raw_rel),
                                meta.pose,
                                tap_thresh=DEFAULT_TAP_FOLD_DEG,
                                untap_thresh=DEFAULT_UNTAP_FOLD_DEG,
                            )
                        else:
                            axis = "horizontal" if table_layout.layout == "2p_lr" else "vertical"
                            cand_pose = classify_folded_pose(
                                axis_pose_fold_deg(raw_angle, axis),
                                meta.pose,
                                tap_thresh=DEFAULT_TAP_FOLD_DEG,
                                untap_thresh=DEFAULT_UNTAP_FOLD_DEG,
                            )

                        if not meta.pose_initialized:
                            meta.angle_deg = raw_angle
                            meta.pose = cand_pose
                            meta.tapped = cand_pose == "sideways" and seat_spec is not None
                            meta.pose_initialized = True
                            meta.pending_angles = [raw_angle]
                            meta.pending_pose = cand_pose
                            meta.pending_pose_streak = 1
                        else:
                            if meta.pending_angles and circular_diff_deg(raw_angle, circular_mean_deg(meta.pending_angles)) <= DEFAULT_ANGLE_AGREE_DEG:
                                meta.pending_angles.append(raw_angle)
                            else:
                                meta.pending_angles = [raw_angle]
                            if len(meta.pending_angles) > DEFAULT_SETTLE_FRAMES:
                                meta.pending_angles = meta.pending_angles[-DEFAULT_SETTLE_FRAMES:]
                            if cand_pose == meta.pending_pose:
                                meta.pending_pose_streak += 1
                            else:
                                meta.pending_pose = cand_pose
                                meta.pending_pose_streak = 1
                            if len(meta.pending_angles) >= DEFAULT_SETTLE_FRAMES:
                                mean_deg = round(wrap_deg_180(circular_mean_deg(meta.pending_angles)), 2)
                                if mean_deg <= -180.0:
                                    mean_deg = 180.0
                                meta.angle_deg = 0.0 if mean_deg == 0.0 else mean_deg
                                if meta.pending_pose_streak >= DEFAULT_SETTLE_FRAMES and meta.pending_pose is not None:
                                    meta.pose = meta.pending_pose
                                    meta.tapped = meta.pose == "sideways" and seat_spec is not None

                    if snap.locked_card_id is None:
                        continue

                    ext_ids = self._external_ids_of(snap.locked_card_id)
                    art_url, art_attr, art_attr_url = self._art_fields(snap.locked_card_id, ext_ids)
                    bx, by, bw, bh = snap.box
                    nbox = [
                        round(_clamp01(bx / fw), 4),
                        round(_clamp01(by / fh), 4),
                        round(_clamp01(bw / fw), 4),
                        round(_clamp01(bh / fh), 4),
                    ]
                    nquad = _normalize_quad(snap.quad, snap.box, fw, fh)
                    ncenter = [
                        round(_clamp01((bx + 0.5 * bw) / fw), 4),
                        round(_clamp01((by + 0.5 * bh) / fh), 4),
                    ]
                    score = round(float(max(snap.lock_confidence, meta.score)), 4)
                    v2_card = v2_by_tid.get(snap.track_id)
                    inst_id = v2_card.instance_id if v2_card is not None else None
                    suspect_overlay = bool(v2_card.suspect_overlay) if v2_card is not None else False
                    card_entry: dict[str, Any] = {
                        "trackId": snap.track_id,
                        "instanceId": inst_id,
                        "cardId": snap.locked_card_id,
                        "name": snap.locked_name or snap.locked_card_id,
                        "state": snap.state,
                        "box": nbox,
                        "quad": nquad,
                        "center": ncenter,
                        "pixelBox": [round(float(bx), 2), round(float(by), 2), round(float(bw), 2), round(float(bh), 2)],
                        "angleDeg": meta.angle_deg,
                        "tapped": meta.tapped,
                        "held": snap.state in ("OCCLUDED_BY", "MISSING", "MOVING"),
                        "suspectOverlay": suspect_overlay,
                        "score": score,
                        "suppressed": self._is_card_suppressed_locked(snap.locked_card_id, inst_id),
                        "firstSeenSec": round(meta.first_seen_sec, 3),
                        "lastSeenSec": round(meta.last_seen_sec, 3),
                        "externalIds": ext_ids,
                        "artUrl": art_url,
                        "artAttribution": art_attr,
                        "artAttributionUrl": art_attr_url,
                    }
                    cards_out.append(card_entry)
                    if not card_entry["held"] and obs_card is not None:
                        chapter_hits.append(
                            (str(card_entry["cardId"]), str(card_entry["name"]), float(card_entry["score"]))
                        )

                    if not meta.entered_emitted:
                        meta.entered_emitted = True
                        events.append(self._next_event_locked("card.entered", dict(card_entry), now_wall))
                        newly_entered_for_spotlight.append(card_entry)

                cards_out.sort(key=lambda c: (-c["firstSeenSec"], -c["score"], c["cardId"]))
                self._cards = cards_out
                self._hands = hands_out

                if self._chapter_generation == chapter_gen:
                    seen_chapter_ids: set[str] = set()
                    for cid, cname, cscore in chapter_hits:
                        existing = self._chapter_entries.get(cid)
                        if existing is None:
                            if len(self._chapter_entries) >= MAX_CHAPTER_ENTRIES:
                                continue
                            self._chapter_entries[cid] = ChapterAppearance(
                                card_id=cid,
                                name=cname,
                                t_first_sec=chapter_t,
                                t_last_sec=chapter_t,
                                sightings=1,
                                best_score=cscore,
                            )
                            seen_chapter_ids.add(cid)
                        else:
                            if chapter_t < existing.t_first_sec:
                                existing.t_first_sec = chapter_t
                            if chapter_t > existing.t_last_sec:
                                existing.t_last_sec = chapter_t
                            if cscore > existing.best_score:
                                existing.best_score = cscore
                            if cname and existing.name == existing.card_id and cname != cid:
                                existing.name = cname
                            if cid not in seen_chapter_ids:
                                existing.sightings += 1
                                seen_chapter_ids.add(cid)

                if self._auto_spotlight and newly_entered_for_spotlight:
                    eligible = [
                        c
                        for c in newly_entered_for_spotlight
                        if not c["suppressed"] and c["score"] >= float(self._rule.tau)
                    ]
                    if eligible and (now_wall - self._last_auto_spotlight_wall) >= self._auto_spotlight_cooldown_sec:
                        pick = max(eligible, key=lambda c: c["score"])
                        self._spotlight = _ActiveSpotlight(
                            card_id=pick["cardId"],
                            name=pick["name"],
                            external_ids=pick["externalIds"],
                            art_url=pick["artUrl"],
                            art_attribution=pick["artAttribution"],
                            art_attribution_url=pick["artAttributionUrl"],
                            source="auto",
                            set_at=now_wall,
                            expires_at=now_wall + self._auto_spotlight_ttl_sec,
                        )
                        self._last_auto_spotlight_wall = now_wall
                        events.append(
                            self._next_event_locked("card.spotlight", {"spotlight": self._spotlight.to_json()}, now_wall)
                        )

                snap_ev = self._next_event_locked("table.snapshot", self._snapshot_payload_locked(), now_wall)
                events.append(snap_ev)
                self._publish_events_locked(events)

                for v2_ev in table_step.events:
                    if (
                        v2_ev.kind == "card.left"
                        and step.discontinuity
                        and v2_ev.payload.get("reason") == "discontinuity"
                    ):
                        continue
                    v2_payload = dict(v2_ev.payload)
                    if v2_ev.kind == "card.entered" and "cardId" in v2_payload:
                        cid = str(v2_payload["cardId"])
                        iid = str(v2_payload["instanceId"]) if v2_payload.get("instanceId") is not None else None
                        ext_ids = self._external_ids_of(cid)
                        art_url, art_attr, art_attr_url = self._art_fields(cid, ext_ids)
                        v2_payload["suppressed"] = self._is_card_suppressed_locked(cid, iid)
                        v2_payload["externalIds"] = ext_ids
                        v2_payload["artUrl"] = art_url
                        v2_payload["artAttribution"] = art_attr
                        v2_payload["artAttributionUrl"] = art_attr_url
                    elif v2_ev.kind != "card.left" and "cardId" in v2_payload and "instanceId" in v2_payload:
                        v2_payload["suppressed"] = self._is_card_suppressed_locked(
                            str(v2_payload["cardId"]),
                            str(v2_payload["instanceId"]),
                        )
                    self._publish_v2_event_locked(
                        v2_ev.kind,
                        v2_payload,
                        epoch=v2_ev.epoch,
                        frame=v2_ev.frame,
                        t_ms=v2_ev.t_ms,
                    )

            return snap_ev

    def reset_tracking(self, *, reason: str = "reset") -> tuple[BridgeEventV1, dict[str, Any]]:
        """Clear live tracks across V1/V2 and emit an explicit V2 ``table.reset`` (no mass ``card.left``)."""
        with self._frame_lock:
            now_wall = time.time()
            with self._lock:
                t_sec = self._last_t_sec
                self._board.reset()
                self._track_gate.reset()
                self._track_gate_stats = self._track_gate.stats()
                self._track_meta.clear()
                self._cards = []
                self._hands = []
                self._v2_hands = []
                self._last_t_sec = None
                self._suppressed_instances.clear()
                reset_events = self._table_state.reset(t_sec=t_sec, reason=reason)
                reset_ev = next((ev for ev in reset_events if ev.kind == "table.reset"), None)
                if reset_ev is not None:
                    self._v2_last_t_ms = int(reset_ev.t_ms)
                    self._v2_last_frame = int(reset_ev.frame)
                    self._publish_v2_event_locked(
                        reset_ev.kind,
                        dict(reset_ev.payload),
                        epoch=reset_ev.epoch,
                        frame=reset_ev.frame,
                        t_ms=reset_ev.t_ms,
                    )
                v2_snap = self._publish_v2_snapshot_locked()[2]
                v1_snap = self._next_event_locked("table.snapshot", self._snapshot_payload_locked(), now_wall)
                self._publish_events_locked([v1_snap])
        return v1_snap, v2_snap

    def chapters_payload(self) -> dict[str, Any]:
        """Return session chapter appearances and YouTube chapter text, excluding suppressed cards."""
        with self._lock:
            visible = [
                entry
                for cid, entry in self._chapter_entries.items()
                if cid not in self._suppressed
            ]
            visible.sort(key=lambda a: (a.t_first_sec, a.card_id))
            return {
                "schemaVersion": EVENT_SCHEMA_VERSION,
                "game": self.slot.game,
                "count": len(visible),
                "chaptersText": format_bridge_chapters(visible),
                "appearances": [entry.to_json() for entry in visible],
            }

    def reset_chapters(self) -> dict[str, Any]:
        """Clear recorded session chapters and reset the live chapter elapsed clock."""
        with self._lock:
            self._chapter_generation += 1
            self._chapter_entries.clear()
            self._chapter_start_mono = None
            return {
                "schemaVersion": EVENT_SCHEMA_VERSION,
                "reset": True,
                "count": 0,
                "chaptersText": "",
                "appearances": [],
            }

    def spotlight(
        self,
        card_id: str,
        *,
        name: str | None = None,
        art_url: str | None = None,
        ttl_sec: float | None = None,
    ) -> BridgeEventV1:
        """Pin a card on air in ``/overlay`` with optional ``ttl_sec``."""
        clean_id = _clean_label(card_id, field_name="cardId", max_len=_MAX_CARD_ID_LEN)
        clean_name = _clean_label(name, field_name="name", max_len=_MAX_NAME_LEN) if name is not None else None
        if ttl_sec is not None:
            if isinstance(ttl_sec, bool) or not isinstance(ttl_sec, (int, float)) or not math.isfinite(float(ttl_sec)):
                raise ValueError("ttlSec must be a finite number or null")
            if float(ttl_sec) <= 0.0 or float(ttl_sec) > 3600.0:
                raise ValueError("ttlSec must be between 0 (exclusive) and 3600 seconds")

        ext_ids = self._external_ids_of(clean_id)
        resolved_art_url, art_attr, art_attr_url = self._art_fields(clean_id, ext_ids)
        if art_url is not None:
            resolved_art_url = validate_art_url(art_url, self.allowed_art_origin)
            art_attr = None
            art_attr_url = None

        now_wall = time.time()
        with self._lock:
            tracked_match = next((c for c in self._cards if c["cardId"] == clean_id), None)
            if clean_name is None:
                if clean_id in self.slot.catalog:
                    clean_name = self.slot.catalog.card(clean_id).name
                elif tracked_match is not None:
                    clean_name = str(tracked_match["name"])
                else:
                    clean_name = clean_id
            if ext_ids is None and tracked_match is not None and tracked_match.get("externalIds"):
                ext_ids = dict(tracked_match["externalIds"])
            if resolved_art_url is None and tracked_match is not None and art_url is None:
                resolved_art_url = tracked_match.get("artUrl")
                art_attr = tracked_match.get("artAttribution")
                art_attr_url = tracked_match.get("artAttributionUrl")

            self._spotlight = _ActiveSpotlight(
                card_id=clean_id,
                name=clean_name,
                external_ids=ext_ids,
                art_url=resolved_art_url,
                art_attribution=art_attr,
                art_attribution_url=art_attr_url,
                source="operator",
                set_at=now_wall,
                expires_at=(now_wall + float(ttl_sec)) if ttl_sec is not None else None,
            )
            spot_ev = self._next_event_locked("card.spotlight", {"spotlight": self._spotlight.to_json()}, now_wall)
            snap_ev = self._next_event_locked("table.snapshot", self._snapshot_payload_locked(), now_wall)
            self._publish_events_locked([spot_ev, snap_ev])
        return snap_ev

    def clear_spotlight(self) -> BridgeEventV1:
        """Clear the active spotlight on ``/overlay``."""
        now_wall = time.time()
        with self._lock:
            self._spotlight = None
            spot_ev = self._next_event_locked("card.spotlight", {"spotlight": None}, now_wall)
            snap_ev = self._next_event_locked("table.snapshot", self._snapshot_payload_locked(), now_wall)
            self._publish_events_locked([spot_ev, snap_ev])
        return snap_ev

    def set_suppressed(self, card_id: str, suppressed: bool) -> BridgeEventV1:
        """Suppress or unsuppress a card from auto-spotlight."""
        clean_id = _clean_label(card_id, field_name="cardId", max_len=_MAX_CARD_ID_LEN)
        if not isinstance(suppressed, bool):
            raise ValueError("suppressed must be a boolean")
        now_wall = time.time()
        with self._lock:
            if suppressed:
                if clean_id not in self._suppressed and len(self._suppressed) >= MAX_SUPPRESSED_ITEMS:
                    raise ValueError(f"suppressed list exceeds maximum of {MAX_SUPPRESSED_ITEMS} cards")
                self._suppressed.add(clean_id)
            else:
                self._suppressed.discard(clean_id)
            self._refresh_card_suppression_locked()
            op_ev = self._next_event_locked(
                "operator.updated",
                {
                    "cardId": clean_id,
                    "suppressed": suppressed,
                    "suppressedList": sorted(self._suppressed),
                    "suppressedInstances": sorted(self._suppressed_instances),
                },
                now_wall,
            )
            snap_ev = self._next_event_locked("table.snapshot", self._snapshot_payload_locked(), now_wall)
            self._publish_events_locked([op_ev, snap_ev])
            self._publish_v2_snapshot_locked()
        return snap_ev

    def set_instance_suppressed(self, instance_id: str, suppressed: bool) -> BridgeEventV1:
        """Suppress or restore a single tabletop ``instanceId`` without hiding other copies."""
        clean_inst = _clean_label(instance_id, field_name="instanceId", max_len=_MAX_CARD_ID_LEN)
        if not isinstance(suppressed, bool):
            raise ValueError("suppressed must be a boolean")
        now_wall = time.time()
        with self._lock:
            if suppressed:
                if (
                    clean_inst not in self._suppressed_instances
                    and len(self._suppressed_instances) >= MAX_SUPPRESSED_ITEMS
                ):
                    raise ValueError(f"suppressed instance list exceeds maximum of {MAX_SUPPRESSED_ITEMS} items")
                self._suppressed_instances.add(clean_inst)
            else:
                self._suppressed_instances.discard(clean_inst)
            self._refresh_card_suppression_locked()
            op_ev = self._next_event_locked(
                "operator.updated",
                {
                    "instanceId": clean_inst,
                    "suppressed": suppressed,
                    "suppressedList": sorted(self._suppressed),
                    "suppressedInstances": sorted(self._suppressed_instances),
                },
                now_wall,
            )
            snap_ev = self._next_event_locked("table.snapshot", self._snapshot_payload_locked(), now_wall)
            self._publish_events_locked([op_ev, snap_ev])
            self._publish_v2_snapshot_locked()
        return snap_ev

    def set_track_suppressed(self, track_id: str | int, suppressed: bool) -> BridgeEventV1:
        """Suppress or restore the live instance matching ``trackId`` (accepts ``"T<id>"``, lowercase, or an integer)."""
        if isinstance(track_id, bool) or not isinstance(track_id, (str, int)):
            raise ValueError("trackId must be a string or integer")
        if not isinstance(suppressed, bool):
            raise ValueError("suppressed must be a boolean")
        if isinstance(track_id, int):
            if track_id < 0:
                raise ValueError("trackId must be non-negative")
            candidates_lower = {str(track_id), f"t{track_id}"}
        else:
            raw = track_id.strip().lower()
            if not raw:
                raise ValueError("trackId must be non-empty")
            candidates_lower = {raw}
        with self._lock:
            matched_inst: str | None = None
            for card in self._table_state.cards:
                if card.track_id.lower() in candidates_lower:
                    matched_inst = card.instance_id
                    break
            if matched_inst is None:
                for v1_card in self._cards:
                    if str(v1_card.get("trackId", "")).lower() in candidates_lower and v1_card.get("instanceId"):
                        matched_inst = str(v1_card["instanceId"])
                        break
        if matched_inst is None:
            raise ValueError(f"no live instance found for trackId {track_id!r}")
        return self.set_instance_suppressed(matched_inst, suppressed)

    def suppress(self, card_id: str) -> BridgeEventV1:
        return self.set_suppressed(card_id, True)

    def unsuppress(self, card_id: str) -> BridgeEventV1:
        return self.set_suppressed(card_id, False)

    def set_auto_spotlight(
        self,
        enabled: bool,
        *,
        ttl_sec: float | None = None,
        cooldown_sec: float | None = None,
    ) -> BridgeEventV1:
        return self.update_config(
            auto_spotlight=enabled,
            auto_spotlight_ttl_sec=ttl_sec,
            auto_spotlight_cooldown_sec=cooldown_sec,
        )

    def set_decklist(self, card_ids: Sequence[str], boost: float | None = None) -> BridgeEventV1:
        return self.update_config(deck_prior=card_ids, allowlist_boost=boost)

    def set_exclude_rects(self, rects: Sequence[NormalizedRect]) -> BridgeEventV1:
        return self.update_config(exclude_rects=rects)

    def update_config(
        self,
        *,
        auto_spotlight: bool | None = None,
        auto_spotlight_ttl_sec: float | None = None,
        auto_spotlight_cooldown_sec: float | None = None,
        deck_prior: Sequence[str] | None = None,
        allowlist_boost: float | None = None,
        exclude_rects: Sequence[NormalizedRect] | None = None,
        layout: str | None = None,
        table_roi: Any = _UNSET,
    ) -> BridgeEventV1:
        """Atomically validate and apply operator configuration updates."""
        parsed_deck: list[str] | None = None
        if deck_prior is not None:
            if not isinstance(deck_prior, (list, tuple)):
                raise ValueError("deckPrior must be a list of strings")
            parsed_deck = parse_decklist_lines(deck_prior, self.slot.catalog)
        parsed_rects: tuple[NormalizedRect, ...] | None = None
        if exclude_rects is not None:
            if not isinstance(exclude_rects, (list, tuple)):
                raise ValueError("excludeRects must be a list of [x, y, w, h] rectangles")
            parsed_rects = validate_exclude_rects(exclude_rects)
        parsed_layout_name: str | None = None
        if layout is not None:
            parsed_layout_name = validate_table_layout(layout)
            if parsed_layout_name == "4p_quadrants":
                raise ValueError("BridgeState layout must be one of ['2p_lr', '2p_lr_upright', '2p_tb', 'solo', 'unset']")
        parsed_table_roi: NormalizedRect | None | object = _UNSET
        if table_roi is not _UNSET:
            parsed_table_roi = (
                None if table_roi is None else validate_normalized_rect(table_roi, field_name="tableRoi")
            )
        if auto_spotlight is not None and not isinstance(auto_spotlight, bool):
            raise ValueError("autoSpotlight must be a boolean")
        if allowlist_boost is not None:
            if (
                isinstance(allowlist_boost, bool)
                or not isinstance(allowlist_boost, (int, float))
                or not math.isfinite(float(allowlist_boost))
            ):
                raise ValueError("allowlistBoost must be a finite number")
            if float(allowlist_boost) < 0.0 or float(allowlist_boost) > MAX_ALLOWLIST_BOOST:
                raise ValueError(f"allowlistBoost must be between 0.0 and {MAX_ALLOWLIST_BOOST}")
        if auto_spotlight_ttl_sec is not None:
            if (
                isinstance(auto_spotlight_ttl_sec, bool)
                or not isinstance(auto_spotlight_ttl_sec, (int, float))
                or not math.isfinite(float(auto_spotlight_ttl_sec))
            ):
                raise ValueError("autoSpotlightTtlSec must be a finite number")
            if float(auto_spotlight_ttl_sec) < 1.0 or float(auto_spotlight_ttl_sec) > 3600.0:
                raise ValueError("autoSpotlightTtlSec must be between 1.0 and 3600.0")
        if auto_spotlight_cooldown_sec is not None:
            if (
                isinstance(auto_spotlight_cooldown_sec, bool)
                or not isinstance(auto_spotlight_cooldown_sec, (int, float))
                or not math.isfinite(float(auto_spotlight_cooldown_sec))
            ):
                raise ValueError("autoSpotlightCooldownSec must be a finite number")
            if float(auto_spotlight_cooldown_sec) < 0.0 or float(auto_spotlight_cooldown_sec) > 600.0:
                raise ValueError("autoSpotlightCooldownSec must be between 0.0 and 600.0")

        now_wall = time.time()
        with self._lock:
            changed: dict[str, Any] = {}
            if auto_spotlight is not None:
                self._auto_spotlight = auto_spotlight
                changed["autoSpotlight"] = self._auto_spotlight
            if auto_spotlight_ttl_sec is not None:
                self._auto_spotlight_ttl_sec = float(auto_spotlight_ttl_sec)
                changed["autoSpotlightTtlSec"] = self._auto_spotlight_ttl_sec
            if auto_spotlight_cooldown_sec is not None:
                self._auto_spotlight_cooldown_sec = float(auto_spotlight_cooldown_sec)
                changed["autoSpotlightCooldownSec"] = self._auto_spotlight_cooldown_sec
            if parsed_deck is not None:
                self._deck_prior = parsed_deck
                changed["deckPrior"] = list(self._deck_prior)
                self._prior_generation += 1
            if allowlist_boost is not None:
                self._allowlist_boost = float(allowlist_boost)
                changed["allowlistBoost"] = self._allowlist_boost
                self._prior_generation += 1
            if parsed_rects is not None:
                self._exclude_rects = parsed_rects
                changed["excludeRects"] = [[round(v, 4) for v in r] for r in self._exclude_rects]
            extra_events: list[BridgeEventV1] = []
            if parsed_rects is not None or parsed_layout_name is not None or parsed_table_roi is not _UNSET:
                next_layout = parsed_layout_name if parsed_layout_name is not None else self._table_layout.layout
                next_roi = self._table_layout.table_roi if parsed_table_roi is _UNSET else parsed_table_roi
                self._table_layout = _build_bridge_layout(next_layout, next_roi)  # type: ignore[arg-type]
                if parsed_layout_name is not None:
                    changed["layout"] = self._table_layout.layout
                if parsed_table_roi is not _UNSET:
                    changed["tableRoi"] = (
                        [round(v, 4) for v in self._table_layout.table_roi]
                        if self._table_layout.table_roi is not None
                        else None
                    )
                retained_cards: list[dict[str, Any]] = []
                for card in self._cards:
                    tid = str(card["trackId"])
                    nquad = card.get("quad")
                    if nquad:
                        nx = 0.25 * sum(float(p[0]) for p in nquad)
                        ny = 0.25 * sum(float(p[1]) for p in nquad)
                    else:
                        nbox = card["box"]
                        nx = float(nbox[0]) + 0.5 * float(nbox[2])
                        ny = float(nbox[1]) + 0.5 * float(nbox[3])
                    excluded_by_rect = any(point_in_rect(nx, ny, ex) for ex in self._exclude_rects)
                    outside_roi = (
                        self._table_layout.table_roi is not None
                        and not point_in_rect(nx, ny, self._table_layout.table_roi)
                    )
                    if excluded_by_rect or outside_roi:
                        meta = self._track_meta.pop(tid, None)
                        if meta is not None and meta.entered_emitted and meta.card_id is not None:
                            extra_events.append(
                                self._next_event_locked(
                                    "card.left",
                                    {
                                        "trackId": tid,
                                        "cardId": meta.card_id,
                                        "tSec": round(self._last_t_sec or 0.0, 3),
                                    },
                                    now_wall,
                                )
                            )
                        continue
                    ang = float(card.get("angleDeg", 0.0))
                    seat_spec = self._table_layout.seat_for(nx, ny)
                    if self._table_layout.layout == "unset":
                        new_pose: PoseKind = "unknown"
                        new_tapped = False
                    elif seat_spec is not None:
                        raw_rel = wrap_deg_180(ang - seat_spec.upright_deg)
                        new_pose = classify_folded_pose(
                            fold_relative_deg(raw_rel),
                            "unknown",
                            tap_thresh=DEFAULT_TAP_FOLD_DEG,
                            untap_thresh=DEFAULT_UNTAP_FOLD_DEG,
                        )
                        new_tapped = new_pose == "sideways"
                    else:
                        axis = "horizontal" if self._table_layout.layout == "2p_lr" else "vertical"
                        new_pose = classify_folded_pose(
                            axis_pose_fold_deg(ang, axis),
                            "unknown",
                            tap_thresh=DEFAULT_TAP_FOLD_DEG,
                            untap_thresh=DEFAULT_UNTAP_FOLD_DEG,
                        )
                        new_tapped = False
                    card["tapped"] = new_tapped
                    retained_cards.append(card)
                    meta = self._track_meta.get(tid)
                    if meta is not None:
                        meta.angle_deg = ang
                        meta.pose = new_pose
                        meta.tapped = new_tapped
                        meta.pose_initialized = True
                        meta.pending_angles = [ang]
                        meta.pending_pose = new_pose
                        meta.pending_pose_streak = 1
                self._cards = retained_cards
                if self._table_layout.table_roi is not None or self._exclude_rects:
                    active_retained = {str(c["trackId"]) for c in retained_cards}
                    for tid in list(self._track_meta):
                        if tid in active_retained:
                            continue
                        meta = self._track_meta[tid]
                        if not meta.entered_emitted:
                            continue
                        self._track_meta.pop(tid, None)
                        if meta.card_id is not None:
                            extra_events.append(
                                self._next_event_locked(
                                    "card.left",
                                    {
                                        "trackId": tid,
                                        "cardId": meta.card_id,
                                        "tSec": round(self._last_t_sec or 0.0, 3),
                                    },
                                    now_wall,
                                )
                            )

            op_ev = self._next_event_locked("operator.updated", changed, now_wall)
            snap_ev = self._next_event_locked("table.snapshot", self._snapshot_payload_locked(), now_wall)
            self._publish_events_locked([op_ev, *extra_events, snap_ev])
            if parsed_rects is not None or parsed_layout_name is not None or parsed_table_roi is not _UNSET:
                v2_layout = TableLayout.preset(
                    self._table_layout.layout,
                    table_roi=self._table_layout.table_roi,
                    exclude_rects=self._exclude_rects,
                )
                layout_ev = self._table_state.set_layout(v2_layout, t_sec=self._last_t_sec)
                self._publish_v2_event_locked(
                    layout_ev.kind,
                    dict(layout_ev.payload),
                    epoch=layout_ev.epoch,
                    frame=layout_ev.frame,
                    t_ms=layout_ev.t_ms,
                )
                self._publish_v2_snapshot_locked()
        return snap_ev
