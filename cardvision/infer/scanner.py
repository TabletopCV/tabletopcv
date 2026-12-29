# SPDX-License-Identifier: Apache-2.0
"""Debounced card-appearance scanner and video-scan primitive (Python parity with ``browser/src/scanner.ts``).

Shared by live broadcast tools and offline VOD indexing: combines an 8x6 Tile-Max MAD static-frame
gate (with optional ``exclude_rects`` overlay/facecam masking), a 16x16 luma crop-diff cache,
optional candidate-set ``allowlist`` / ``top_k``, and temporal confirmation/disappearance debouncing
into clean ``CardAppearance`` interval records.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cardvision.infer.board_graph import (
    BoardGraph,
    BoardGraphConfig,
    BoardStepResult,
    TrackSnapshot,
    observations_from_frame_result,
)
from cardvision.infer.pipeline import FrameResult, Pipeline
from cardvision.recognize.recognizer import DEFAULT_ALLOWLIST_BOOST

NormalizedRect = tuple[float, float, float, float]  # (x, y, width, height) in [0, 1]

TILE_COLS = 8
TILE_ROWS = 6
SAMPLES_PER_AXIS = 4
DEFAULT_TILE_MAD_THRESHOLD = 3.0
DEFAULT_CROP_DIFF_THRESHOLD = 4.0
DEFAULT_CROP_MATCH_IOU = 0.75
DISCONTINUITY_BACK_SEC = 0.25
DISCONTINUITY_FORWARD_SEC = 5.0
_SEEN_TRACK_STATES = frozenset({"VISIBLE", "OCCLUDED_BY", "MISSING", "MOVING"})


def _pipeline_identity_map(pipeline: Pipeline) -> dict[str, str] | None:
    rec = getattr(pipeline, "recognizer", None)
    ids = getattr(rec, "ids", None)
    keys = getattr(rec, "_identity_keys", None)
    if ids is not None and keys is not None and len(ids) == len(keys):
        return {str(cid): str(ikey) for cid, ikey in zip(ids, keys)}
    return None


def _normalize_box(box: tuple[float, float, float, float], fw: float, fh: float) -> NormalizedRect:
    bx, by, bw, bh = box
    return (
        _clamp01(bx / fw),
        _clamp01(by / fh),
        _clamp01(bw / fw),
        _clamp01(bh / fh),
    )


def _track_is_seen(snap: TrackSnapshot) -> bool:
    if not snap.confirmed or snap.locked_card_id is None:
        return False
    if snap.state not in _SEEN_TRACK_STATES:
        return False
    if snap.state == "MISSING" and "PENDING_CLEAR" in snap.occlusion_reasons:
        return False
    return True


def _track_rank(snap: TrackSnapshot) -> tuple[float, int, int]:
    return (
        float(snap.lock_confidence),
        1 if snap.provenance == "observed" else 0,
        1 if snap.state == "VISIBLE" else 0,
    )


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else float(v))


def _tile_signature(rgb: np.ndarray) -> np.ndarray:
    """8x6 grid x 4x4 BT.601 luma samples -> shape (48, 16) uint8."""
    h, w = rgb.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((TILE_ROWS * TILE_COLS, SAMPLES_PER_AXIS * SAMPLES_PER_AXIS), dtype=np.uint8)
    gx = TILE_COLS * SAMPLES_PER_AXIS
    gy = TILE_ROWS * SAMPLES_PER_AXIS
    ys = np.minimum(h - 1, ((np.arange(gy) + 0.5) * h / gy).astype(np.int64))
    xs = np.minimum(w - 1, ((np.arange(gx) + 0.5) * w / gx).astype(np.int64))
    sampled = rgb[np.ix_(ys, xs)]  # (gy, gx, 3)
    luma = ((77 * sampled[..., 0].astype(np.uint16)
             + 150 * sampled[..., 1].astype(np.uint16)
             + 29 * sampled[..., 2].astype(np.uint16)) >> 8).astype(np.uint8)
    # Reshape (TILE_ROWS, 4, TILE_COLS, 4) -> (48, 16)
    return luma.reshape(TILE_ROWS, SAMPLES_PER_AXIS, TILE_COLS, SAMPLES_PER_AXIS).transpose(0, 2, 1, 3).reshape(
        TILE_ROWS * TILE_COLS, SAMPLES_PER_AXIS * SAMPLES_PER_AXIS
    )


def _excluded_tile_mask(exclude_rects: Sequence[NormalizedRect]) -> np.ndarray | None:
    if not exclude_rects:
        return None
    mask = np.zeros(TILE_ROWS * TILE_COLS, dtype=bool)
    tw, th = 1.0 / TILE_COLS, 1.0 / TILE_ROWS
    tarea = tw * th
    for ty in range(TILE_ROWS):
        y0, y1 = ty * th, (ty + 1) * th
        for tx in range(TILE_COLS):
            x0, x1 = tx * tw, (tx + 1) * tw
            for rx, ry, rw, rh in exclude_rects:
                ix0, iy0 = max(x0, rx), max(y0, ry)
                ix1, iy1 = min(x1, rx + rw), min(y1, ry + rh)
                if ix1 > ix0 and iy1 > iy0 and ((ix1 - ix0) * (iy1 - iy0)) / tarea >= 0.5:
                    mask[ty * TILE_COLS + tx] = True
                    break
    return mask


def max_tile_mad(sig_a: np.ndarray, sig_b: np.ndarray, exclude_mask: np.ndarray | None = None) -> float:
    """Largest per-tile luma MAD across non-excluded tiles of two 8x6 signatures."""
    if sig_a.shape != sig_b.shape:
        return float("inf")
    diffs = np.abs(sig_a.astype(np.int16) - sig_b.astype(np.int16)).mean(axis=1)
    if exclude_mask is not None:
        diffs = diffs[~exclude_mask]
        if len(diffs) == 0:
            return 0.0
    return float(diffs.max())


@dataclass(frozen=True)
class AppearanceBox:
    """One timestamped normalized box sample inside a card appearance."""

    t_sec: float
    box: NormalizedRect
    score: float

    def to_json(self) -> dict[str, Any]:
        return {
            "tSec": round(self.t_sec, 3),
            "box": [round(v, 4) for v in self.box],
            "score": round(self.score, 6),
        }


@dataclass
class CardAppearance:
    """One debounced appearance interval of a confirmed card."""

    card_id: str
    name: str | None
    t_first_sec: float
    t_last_sec: float
    sightings: int
    best_score: float
    box: NormalizedRect
    boxes: list[AppearanceBox] = field(default_factory=list)
    active: bool = True

    def copy(self) -> CardAppearance:
        return CardAppearance(
            card_id=self.card_id,
            name=self.name,
            t_first_sec=self.t_first_sec,
            t_last_sec=self.t_last_sec,
            sightings=self.sightings,
            best_score=self.best_score,
            box=self.box,
            boxes=list(self.boxes),
            active=self.active,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "cardId": self.card_id,
            "name": self.name,
            "tFirstSec": round(self.t_first_sec, 3),
            "tLastSec": round(self.t_last_sec, 3),
            "sightings": self.sightings,
            "bestScore": round(self.best_score, 6),
            "box": [round(v, 4) for v in self.box],
            "boxes": [b.to_json() for b in self.boxes],
            "active": self.active,
        }


@dataclass(frozen=True)
class AppearanceEvent:
    kind: str  # "appear" | "update" | "disappear"
    appearance: CardAppearance


@dataclass(frozen=True)
class ScannerOptions:
    allowlist: Collection[str] | None = None
    expand_identity_groups: bool = True
    allowlist_mode: str = "filter"
    allowlist_boost: float = DEFAULT_ALLOWLIST_BOOST
    top_k: int | None = None
    exclude_rects: tuple[NormalizedRect, ...] = ()
    exclude_overlap: float = 0.5
    confirm_frames: int = 2
    confirm_window_sec: float = 3.0
    disappear_after_sec: float = 4.0
    cooldown_sec: float = 0.0
    tile_mad_threshold: float = DEFAULT_TILE_MAD_THRESHOLD
    max_boxes_per_appearance: int = 16
    discontinuity_forward_sec: float = DISCONTINUITY_FORWARD_SEC
    on_event: Callable[[AppearanceEvent], None] | None = None
    use_board_graph: bool = False
    board_graph_config: BoardGraphConfig | None = None
    board_graph: BoardGraph | None = None


@dataclass(frozen=True)
class ScanStep:
    result: FrameResult | None
    static_skipped: bool
    events: tuple[AppearanceEvent, ...]
    active: tuple[CardAppearance, ...]
    suggestions: tuple[CardAppearance, ...]
    board_step: BoardStepResult | None = None


def _append_bounded_box(boxes: list[AppearanceBox], entry: AppearanceBox, limit: int) -> None:
    cap = max(3, limit)
    boxes.append(entry)
    if len(boxes) <= cap:
        return
    best_idx = max(range(len(boxes)), key=lambda i: boxes[i].score)
    remove_idx = 2 if best_idx == 1 else 1
    boxes.pop(remove_idx)


class CardAppearanceScanner:
    """Stateful debounced card-appearance scanner for live streams and VOD indexing."""

    def __init__(self, pipeline: Pipeline, options: ScannerOptions | None = None) -> None:
        opts = options or ScannerOptions()
        self.pipeline = pipeline
        self._allowlist: tuple[str, ...] | None = tuple(opts.allowlist) if opts.allowlist is not None else None
        self._expand_identity_groups = opts.expand_identity_groups
        self._allowlist_mode = opts.allowlist_mode
        self._allowlist_boost = opts.allowlist_boost
        self._top_k = opts.top_k
        self._exclude_rects: tuple[NormalizedRect, ...] = tuple(opts.exclude_rects)
        self._exclude_overlap = opts.exclude_overlap
        self._confirm_frames = max(1, int(opts.confirm_frames))
        self._confirm_window_sec = max(0.0, float(opts.confirm_window_sec))
        self._disappear_after_sec = max(0.0, float(opts.disappear_after_sec))
        self._cooldown_sec = max(0.0, float(opts.cooldown_sec))
        self._tile_mad_threshold = float(opts.tile_mad_threshold)
        self._max_boxes = max(3, int(opts.max_boxes_per_appearance))
        self._discontinuity_forward_sec = float(opts.discontinuity_forward_sec)
        self._on_event = opts.on_event
        self._use_board_graph = bool(opts.use_board_graph or opts.board_graph is not None)
        self._board_identity_map = _pipeline_identity_map(pipeline) if self._use_board_graph else None
        self._board_graph: BoardGraph | None = None
        self._board_has_unlocked = False
        self._scanner_owns_board_prior = False
        self._saved_board_prior: tuple[frozenset[str], float, float] | None = None
        if opts.board_graph is not None:
            self._board_graph = opts.board_graph
        elif opts.use_board_graph:
            base_cfg = opts.board_graph_config if opts.board_graph_config is not None else BoardGraphConfig()
            # Scanner owns discontinuity detection (including backward seek -0.25s) and resets
            # BoardGraph explicitly, so disable BoardGraph's internal forward-jump trigger to
            # avoid false resets after long static-skipped spans.
            cfg = dataclasses.replace(base_cfg, discontinuity_forward_sec=math.inf)
            self._board_graph = BoardGraph(cfg)
        if self._board_graph is not None and self._delegates_boost_to_board():
            self._sync_board_decklist_prior()

        self._last_sig: np.ndarray | None = None
        self._last_shape: tuple[int, int] | None = None
        self._last_t: float | None = None
        self._has_analyzed = False
        self._config_dirty = False
        self._active: dict[str, tuple[CardAppearance, float, bool]] = {}
        self._pending: dict[str, list[tuple[float, str | None, float, NormalizedRect]]] = {}
        self._suppressed_until: dict[str, float] = {}
        self._all: list[CardAppearance] = []

    def _delegates_boost_to_board(self) -> bool:
        return (
            self._board_graph is not None
            and self._allowlist is not None
            and self._allowlist_mode == "boost"
            and self._expand_identity_groups
        )

    def _sync_board_decklist_prior(self) -> None:
        if self._board_graph is None:
            return
        if self._delegates_boost_to_board():
            assert self._allowlist is not None
            if not self._scanner_owns_board_prior:
                self._saved_board_prior = self._board_graph.decklist_prior()
                self._scanner_owns_board_prior = True
            ident_map = self._board_identity_map
            mapped = (
                frozenset(ident_map.get(cid, cid) for cid in self._allowlist)
                if ident_map
                else frozenset(self._allowlist)
            )
            self._board_graph.set_decklist_prior(mapped, boost=self._allowlist_boost, offlist_penalty=0.0)
        elif self._scanner_owns_board_prior:
            if self._saved_board_prior is not None:
                ids, boost, penalty = self._saved_board_prior
                self._board_graph.set_decklist_prior(ids or None, boost=boost, offlist_penalty=penalty)
            else:
                self._board_graph.set_decklist_prior(None)
            self._saved_board_prior = None
            self._scanner_owns_board_prior = False

    def set_allowlist(
        self,
        allowlist: Collection[str] | None,
        *,
        expand_identity_groups: bool | None = None,
        allowlist_mode: str | None = None,
        allowlist_boost: float | None = None,
    ) -> None:
        self._allowlist = tuple(allowlist) if allowlist is not None else None
        if expand_identity_groups is not None:
            self._expand_identity_groups = expand_identity_groups
        if allowlist_mode is not None:
            self._allowlist_mode = allowlist_mode
        if allowlist_boost is not None:
            self._allowlist_boost = allowlist_boost
        self._sync_board_decklist_prior()
        self._config_dirty = True

    def set_exclude_rects(self, rects: Sequence[NormalizedRect]) -> None:
        self._exclude_rects = tuple(rects)
        self._config_dirty = True

    def suppress(self, card_id: str, duration_sec: float | None = None, now_sec: float | None = None) -> None:
        dur = self._cooldown_sec if duration_sec is None else duration_sec
        base = (self._last_t or 0.0) if now_sec is None else now_sec
        self._suppressed_until[card_id] = (base + dur) if dur > 0 else float("inf")

    def clear_suppression(self, card_id: str | None = None) -> None:
        if card_id is None:
            self._suppressed_until.clear()
        else:
            self._suppressed_until.pop(card_id, None)

    def reset_card(self, card_id: str) -> None:
        existing = self._active.pop(card_id, None)
        if existing is not None:
            existing[0].active = False
        self._pending.pop(card_id, None)
        self._suppressed_until.pop(card_id, None)

    def active(self) -> tuple[CardAppearance, ...]:
        return tuple(app.copy() for app, _, _ in self._active.values())

    def suggestions(self, max_count: int | None = None, now_sec: float | None = None) -> tuple[CardAppearance, ...]:
        t = (self._last_t or 0.0) if now_sec is None else now_sec
        out: list[CardAppearance] = []
        for card_id, (app, _, _) in self._active.items():
            until = self._suppressed_until.get(card_id)
            if until is not None:
                if t < until:
                    continue
                self._suppressed_until.pop(card_id, None)
            out.append(app.copy())
        out.sort(key=lambda a: (-a.t_first_sec, -a.best_score, a.card_id))
        if max_count is not None:
            out = out[: max(0, max_count)]
        return tuple(out)

    def appearances(self) -> tuple[CardAppearance, ...]:
        return tuple(
            a.copy() for a in sorted(self._all, key=lambda a: (a.t_first_sec, a.card_id))
        )

    def finish(self) -> tuple[CardAppearance, ...]:
        events: list[AppearanceEvent] = []
        self._close_all_active(events)
        return self.appearances()

    def reset(self) -> None:
        self._active.clear()
        self._pending.clear()
        self._suppressed_until.clear()
        self._all.clear()
        self._last_sig = None
        self._last_shape = None
        self._last_t = None
        self._has_analyzed = False
        self._config_dirty = False
        self._board_has_unlocked = False
        if self._board_graph is not None:
            self._board_graph.reset()

    def push(self, rgb: np.ndarray, t_sec: float, *, name: str = "", source: str = "") -> ScanStep:
        events: list[AppearanceEvent] = []
        discontinuity = False
        if self._last_t is not None:
            delta = t_sec - self._last_t
            if delta < -DISCONTINUITY_BACK_SEC or delta > self._discontinuity_forward_sec:
                discontinuity = True
                self._close_all_active(events)
                self._pending.clear()
                self._last_sig = None
                self._last_shape = None
                self._has_analyzed = False
                self._board_has_unlocked = False
                if self._board_graph is not None:
                    self._board_graph.reset()
        self._last_t = t_sec

        has_pending = bool(self._pending)
        has_missed_active = any(not seen_last for _, _, seen_last in self._active.values())
        sig: np.ndarray | None = None
        shape = (int(rgb.shape[0]), int(rgb.shape[1]))
        if self._tile_mad_threshold > 0 and not self._config_dirty:
            sig = _tile_signature(rgb)
            if (
                self._has_analyzed
                and self._last_sig is not None
                and self._last_shape == shape
                and not has_pending
                and not has_missed_active
                and not self._board_has_unlocked
            ):
                mad = max_tile_mad(self._last_sig, sig, _excluded_tile_mask(self._exclude_rects))
                if mad < self._tile_mad_threshold:
                    for cid, (app, _, _) in list(self._active.items()):
                        app.t_last_sec = t_sec
                        self._active[cid] = (app, t_sec, True)
                    if self._board_graph is not None:
                        self._board_graph.advance_clock(t_sec)
                    return ScanStep(
                        result=None,
                        static_skipped=True,
                        events=tuple(events),
                        active=self.active(),
                        suggestions=self.suggestions(now_sec=t_sec),
                        board_step=None,
                    )

        delegate_boost_to_board = (
            self._board_graph is not None
            and self._allowlist is not None
            and self._allowlist_mode == "boost"
            and self._expand_identity_groups
        )
        eff_allowlist = None if delegate_boost_to_board else self._allowlist
        eff_top_k = (
            max(self._top_k or 0, self._board_graph.config.pool_top_k)
            if self._board_graph is not None
            else self._top_k
        )
        result = self.pipeline.analyze(
            rgb,
            name=name,
            source=source,
            t=t_sec,
            allowlist=eff_allowlist,
            expand_identity_groups=self._expand_identity_groups,
            allowlist_mode=self._allowlist_mode,
            allowlist_boost=self._allowlist_boost,
            top_k=eff_top_k,
            exclude_rects=self._exclude_rects or None,
            exclude_overlap=self._exclude_overlap,
        )
        if self._tile_mad_threshold > 0:
            self._last_sig = _tile_signature(rgb) if sig is None else sig
            self._last_shape = shape
        self._has_analyzed = True
        self._config_dirty = False

        fw, fh = float(result.frame_width), float(result.frame_height)
        board_step: BoardStepResult | None = None
        seen: dict[str, tuple[str | None, float, NormalizedRect]] = {}
        if self._board_graph is not None:
            obs = observations_from_frame_result(result, identities=self._board_identity_map)
            board_step = self._board_graph.step(t_sec, obs, frame_rgb=rgb, check_discontinuity=False)
            if discontinuity and not board_step.discontinuity:
                board_step = dataclasses.replace(board_step, discontinuity=True)
            self._board_has_unlocked = any(
                snap.cls == 0 and snap.locked_identity is None for snap in board_step.tracks
            )
            best_rank: dict[str, tuple[float, int, int]] = {}
            for snap in board_step.tracks:
                if not _track_is_seen(snap):
                    continue
                card_id = snap.locked_card_id
                assert card_id is not None
                rank = _track_rank(snap)
                prev_rank = best_rank.get(card_id)
                if prev_rank is not None and prev_rank >= rank:
                    continue
                best_rank[card_id] = rank
                seen[card_id] = (snap.locked_name, float(snap.lock_confidence), _normalize_box(snap.box, fw, fh))
        else:
            for card in result.faces:
                rec = card.recognition
                if rec is None or not rec.accepted or rec.card_id is None:
                    continue
                prev = seen.get(rec.card_id)
                if prev is not None and prev[1] >= rec.similarity:
                    continue
                seen[rec.card_id] = (rec.name, rec.similarity, _normalize_box(card.box, fw, fh))

        for card_id, (cname, score, nbox) in seen.items():
            if card_id in self._active:
                app, _, _ = self._active[card_id]
                app.t_last_sec = t_sec
                app.sightings += 1
                if score > app.best_score:
                    app.best_score = score
                app.box = nbox
                _append_bounded_box(app.boxes, AppearanceBox(t_sec, nbox, score), self._max_boxes)
                self._active[card_id] = (app, t_sec, True)
                self._emit(events, "update", app)
                continue

            min_time = t_sec - self._confirm_window_sec
            fresh = [s for s in self._pending.get(card_id, []) if s[0] >= min_time]
            fresh.append((t_sec, cname, score, nbox))
            if len(fresh) >= self._confirm_frames:
                self._pending.pop(card_id, None)
                best_score = max(s[2] for s in fresh)
                boxes: list[AppearanceBox] = []
                for ts, _, sc, bx in fresh:
                    _append_bounded_box(boxes, AppearanceBox(ts, bx, sc), self._max_boxes)
                app = CardAppearance(
                    card_id=card_id,
                    name=cname,
                    t_first_sec=fresh[0][0],
                    t_last_sec=t_sec,
                    sightings=len(fresh),
                    best_score=best_score,
                    box=nbox,
                    boxes=boxes,
                    active=True,
                )
                self._active[card_id] = (app, t_sec, True)
                self._all.append(app)
                self._emit(events, "appear", app)
            else:
                self._pending[card_id] = fresh

        for card_id, (app, last_non_static, _seen_last) in list(self._active.items()):
            if card_id in seen:
                continue
            self._active[card_id] = (app, last_non_static, False)
            if t_sec - last_non_static >= self._disappear_after_sec:
                app.active = False
                self._active.pop(card_id, None)
                self._emit(events, "disappear", app)

        min_pending = t_sec - self._confirm_window_sec
        for card_id, plist in list(self._pending.items()):
            if card_id in seen:
                continue
            kept = [s for s in plist if s[0] >= min_pending]
            if kept:
                self._pending[card_id] = kept
            else:
                self._pending.pop(card_id, None)

        return ScanStep(
            result=result,
            static_skipped=False,
            events=tuple(events),
            active=self.active(),
            suggestions=self.suggestions(now_sec=t_sec),
            board_step=board_step,
        )

    def _close_all_active(self, events: list[AppearanceEvent]) -> None:
        for card_id, (app, _, _) in list(self._active.items()):
            app.active = False
            self._active.pop(card_id, None)
            self._emit(events, "disappear", app)

    def _emit(self, events: list[AppearanceEvent], kind: str, app: CardAppearance) -> None:
        ev = AppearanceEvent(kind=kind, appearance=app.copy())
        events.append(ev)
        if self._on_event is not None:
            self._on_event(ev)


def scan_video(
    pipeline: Pipeline,
    frames: Iterable[tuple[np.ndarray, float]],
    options: ScannerOptions | None = None,
) -> tuple[CardAppearance, ...]:
    """Scan an iterable of ``(rgb_frame, t_sec)`` pairs and return debounced ``CardAppearance`` records."""
    scanner = CardAppearanceScanner(pipeline, options)
    for rgb, t_sec in frames:
        scanner.push(rgb, t_sec)
    return scanner.finish()
