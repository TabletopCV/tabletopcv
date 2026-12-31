# SPDX-License-Identifier: Apache-2.0
"""Track-gated recognition scheduler for live CPU viability.

Splits per-frame detection from DINOv2 recognition so unchanged stationary locked tracks
(and occluded or persistently-unrecognized stationary detections whose pixels have not changed)
skip redundant re-embedding while preserving unconditional ``all4`` recognition whenever an
embed does run, geometric orientation resolution via ``preferred_look_for_angle`` (never
caching raw integer ``look`` across frames), immediate re-embedding on movement/rotation/patch
change/challenger streaks, and deterministic staggered ``all4`` heartbeats.
"""

from __future__ import annotations

import inspect
import math
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from cardvision.core.constants import DETECTOR_FACE_CLASS, DETECTOR_HAND_CLASS
from cardvision.detect.quad import (
    Quad,
    card_up_angle_deg,
    fold_angle_deg,
    preferred_look_for_angle,
    quad_axis_angle_deg,
    quad_iou,
    quad_tilt_deg,
)
from cardvision.infer.board_graph import (
    LIGHT_HAND_MAX_COVER,
    BoardCandidate,
    BoardGraph,
    BoardGraphConfig,
    BoardObservation,
    BoardStepResult,
    TrackGateView,
    _box_motion_luma,
    _cover_frac,
    _LumaImage,
    _rgb_to_luma,
    box_center,
    box_iou,
    observations_from_frame_result,
    solve_gated_assignment,
)
from cardvision.infer.pipeline import Card, DetectedFrame, FrameResult
from cardvision.infer.table_state import NormalizedRect
from cardvision.recognize.recognizer import DEFAULT_ALLOWLIST_BOOST

_PATCH_GRID = 8
_PATCH_INSET_FRAC = 0.10
_FLAT_STD_THRESH = 5.0
_ASSIGN_INF = 1e6


def _axis_diff_mod180(q1: Quad, q2: Quad) -> float:
    da = abs(quad_axis_angle_deg(q1) - quad_axis_angle_deg(q2)) % 180.0
    return float(min(da, 180.0 - da))


def _geom_overlap(
    box_a: tuple[float, float, float, float],
    quad_a: Quad | None,
    box_b: tuple[float, float, float, float],
    quad_b: Quad | None,
) -> float:
    if quad_a is not None and quad_b is not None:
        return quad_iou(quad_a, quad_b)
    return box_iou(box_a, box_b)


def _within_board_assoc_radius(tr: TrackGateView, card: Card) -> bool:
    """Return True when ``card`` overlaps ``tr`` or lies within BoardGraph's max association radius."""
    if _geom_overlap(tr.settled_box, tr.settled_quad, card.box, card.quad) >= 0.15:
        return True
    ocx, ocy = box_center(card.box)
    for ref_box in (tr.box, tr.settled_box):
        if ref_box[2] <= 0.0 or ref_box[3] <= 0.0:
            continue
        tcx, tcy = box_center(ref_box)
        short_s = max(20.0, min(ref_box[2], ref_box[3]))
        if (math.hypot(ocx - tcx, ocy - tcy) / short_s) <= 1.6:
            return True
    return False


def _aspect_rel_diff(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ar_a = box_a[2] / max(1.0, box_a[3])
    ar_b = box_b[2] / max(1.0, box_b[3])
    return abs(ar_b - ar_a) / max(1e-6, ar_a)


def _extract_patch_8x8(rgb: np.ndarray | None, box: tuple[float, float, float, float]) -> np.ndarray | None:
    """Compute an anti-aliased ``8x8`` area-averaged RGB patch inside the inner 80% of ``box``.

    Area averaging eliminates high-frequency sub-pixel jitter aliasing (giving median MAD ~4-5 and
    NCC ~0.98-0.99 on stationary 1080p/720p cards) while preserving strong sensitivity to card
    replacements, 180-degree flips, and hand/card occlusions.
    """
    if rgb is None or rgb.ndim < 2:
        return None
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    if h <= 0 or w <= 0:
        return None
    bx, by, bw, bh = box
    if bw <= 0.0 or bh <= 0.0:
        return None
    mx = _PATCH_INSET_FRAC * bw
    my = _PATCH_INSET_FRAC * bh
    x0 = max(0, min(w - 1, int(math.floor(bx + mx))))
    y0 = max(0, min(h - 1, int(math.floor(by + my))))
    x1 = max(x0 + 1, min(w, int(math.ceil(bx + bw - mx))))
    y1 = max(y0 + 1, min(h, int(math.ceil(by + bh - my))))
    crop = np.asarray(rgb[y0:y1, x0:x1], dtype=np.float32)
    ch, cw = crop.shape[:2]
    if ch < 1 or cw < 1:
        return None
    is_rgb = crop.ndim == 3
    if ch >= _PATCH_GRID:
        r_edges = (np.arange(_PATCH_GRID + 1) * ch) // _PATCH_GRID
        r_counts = np.maximum(1, np.diff(r_edges)).astype(np.float32)
        r_sum = np.add.reduceat(crop, r_edges[:-1], axis=0)
        row_pooled = r_sum / (r_counts[:, None, None] if is_rgb else r_counts[:, None])
    else:
        ys = (np.arange(_PATCH_GRID) * ch) // _PATCH_GRID
        row_pooled = crop[ys]
    if cw >= _PATCH_GRID:
        c_edges = (np.arange(_PATCH_GRID + 1) * cw) // _PATCH_GRID
        c_counts = np.maximum(1, np.diff(c_edges)).astype(np.float32)
        c_sum = np.add.reduceat(row_pooled, c_edges[:-1], axis=1)
        pooled = c_sum / (c_counts[None, :, None] if is_rgb else c_counts[None, :])
    else:
        xs = (np.arange(_PATCH_GRID) * cw) // _PATCH_GRID
        pooled = row_pooled[:, xs]
    return np.ascontiguousarray(pooled, dtype=np.float32)


def _patch_metrics(cur: np.ndarray | None, ref: np.ndarray | None) -> tuple[float, float]:
    """Return ``(mad, ncc)`` comparing two ``8x8`` area-averaged patches.

    When both patches are low-texture (std < 5), returns ``ncc = 1.0`` so ``mad`` governs;
    when only one is low-texture (texture appeared/disappeared), returns ``ncc = 0.0`` to force
    re-embedding.
    """
    if cur is None or ref is None or cur.shape != ref.shape or cur.size == 0:
        return 255.0, 0.0
    mad = float(np.abs(cur - ref).mean())
    a = cur.reshape(-1)
    b = ref.reshape(-1)
    a_c = a - float(a.mean())
    b_c = b - float(b.mean())
    std_a = math.sqrt(float(np.dot(a_c, a_c)) / a.size)
    std_b = math.sqrt(float(np.dot(b_c, b_c)) / b.size)
    if std_a < _FLAT_STD_THRESH and std_b < _FLAT_STD_THRESH:
        return mad, 1.0
    if std_a < _FLAT_STD_THRESH or std_b < _FLAT_STD_THRESH:
        return mad, 0.0
    denom = float(np.linalg.norm(a_c) * np.linalg.norm(b_c))
    if denom <= 1e-8:
        return mad, 0.0
    ncc = float(np.dot(a_c, b_c) / denom)
    return mad, ncc


def _strictly_outside_rect(
    box: tuple[float, float, float, float],
    fw: int,
    fh: int,
    rect: NormalizedRect,
) -> bool:
    """Return True iff ``box`` has zero intersection with normalized ``rect``."""
    if fw <= 0 or fh <= 0:
        return False
    rx0 = rect[0] * fw
    ry0 = rect[1] * fh
    rx1 = (rect[0] + rect[2]) * fw
    ry1 = (rect[1] + rect[3]) * fh
    bx0, by0, bw, bh = box
    return (bx0 + bw) < rx0 or bx0 > rx1 or (by0 + bh) < ry0 or by0 > ry1


@dataclass(frozen=True)
class TrackGateConfig:
    """Configuration knobs for ``TrackGate``."""

    enabled: bool = True
    all_looks: bool = True
    match_min_iou: float = 0.75
    unmatched_overlap_iou: float = 0.30
    min_quad_iou: float = 0.90
    max_axis_diff_deg: float = 15.0
    max_aspect_rel_diff: float = 0.12
    max_patch_mad: float = 14.0
    min_patch_ncc: float = 0.92
    reemerge_min_quad_iou: float = 0.92
    reemerge_max_axis_diff_deg: float = 10.0
    reemerge_max_patch_mad: float = 12.0
    reemerge_min_patch_ncc: float = 0.94
    heartbeat_sec: float = 8.0
    hard_heartbeat_sec: float = 20.0
    max_heartbeats_per_frame: int = 1
    min_embeds_before_unlocked_cooldown: int = 4
    min_embeds_before_occluded_cooldown: int = 3
    unlocked_retry_sec: float = 10.0
    skip_occluded_without_spatial: bool = True
    skip_outside_table_roi: bool = True

    def __post_init__(self) -> None:
        for fname in (
            "match_min_iou",
            "unmatched_overlap_iou",
            "min_quad_iou",
            "max_axis_diff_deg",
            "max_aspect_rel_diff",
            "max_patch_mad",
            "min_patch_ncc",
            "reemerge_min_quad_iou",
            "reemerge_max_axis_diff_deg",
            "reemerge_max_patch_mad",
            "reemerge_min_patch_ncc",
            "heartbeat_sec",
            "hard_heartbeat_sec",
            "unlocked_retry_sec",
        ):
            val = getattr(self, fname)
            if isinstance(val, bool) or not math.isfinite(float(val)):
                raise ValueError(f"{fname} must be finite, got {val!r}")
        if not (0.0 < self.match_min_iou <= 1.0):
            raise ValueError("match_min_iou must be in (0, 1]")
        if not (0.0 < self.unmatched_overlap_iou <= 1.0):
            raise ValueError("unmatched_overlap_iou must be in (0, 1]")
        if not (self.match_min_iou <= self.min_quad_iou <= 1.0):
            raise ValueError("min_quad_iou must be in [match_min_iou, 1]")
        if not (self.min_quad_iou <= self.reemerge_min_quad_iou <= 1.0):
            raise ValueError("reemerge_min_quad_iou must be in [min_quad_iou, 1]")
        if not (0.0 < self.max_axis_diff_deg <= 90.0):
            raise ValueError("max_axis_diff_deg must be in (0, 90]")
        if not (0.0 < self.reemerge_max_axis_diff_deg <= self.max_axis_diff_deg):
            raise ValueError("reemerge_max_axis_diff_deg must be in (0, max_axis_diff_deg]")
        if not (0.0 < self.max_aspect_rel_diff <= 1.0):
            raise ValueError("max_aspect_rel_diff must be in (0, 1]")
        if self.max_patch_mad < 0.0 or self.reemerge_max_patch_mad < 0.0:
            raise ValueError("patch MAD thresholds must be >= 0")
        if not (-1.0 <= self.min_patch_ncc <= 1.0 and -1.0 <= self.reemerge_min_patch_ncc <= 1.0):
            raise ValueError("patch NCC thresholds must be in [-1, 1]")
        if self.heartbeat_sec <= 0.0 or self.hard_heartbeat_sec < self.heartbeat_sec:
            raise ValueError("must satisfy 0 < heartbeat_sec <= hard_heartbeat_sec")
        if self.max_heartbeats_per_frame < 0:
            raise ValueError("max_heartbeats_per_frame must be >= 0")
        if self.min_embeds_before_unlocked_cooldown < 1 or self.min_embeds_before_occluded_cooldown < 1:
            raise ValueError("min_embeds_before_*_cooldown must be >= 1")
        if self.unlocked_retry_sec <= 0.0:
            raise ValueError("unlocked_retry_sec must be > 0")


@dataclass(frozen=True)
class TrackGateFrameStats:
    """Deterministic per-frame counts plus optional timing breakdown."""

    faces_detected: int = 0
    faces_embedded: int = 0
    faces_skipped_locked: int = 0
    faces_skipped_occluded: int = 0
    faces_skipped_unlocked: int = 0
    faces_skipped_roi: int = 0
    heartbeats_run: int = 0
    detect_ms: float = 0.0
    gate_ms: float = 0.0
    recognize_ms: float = 0.0

    @property
    def faces_skipped(self) -> int:
        return (
            self.faces_skipped_locked
            + self.faces_skipped_occluded
            + self.faces_skipped_unlocked
            + self.faces_skipped_roi
        )


@dataclass(frozen=True)
class TrackGateStats:
    """Cumulative deterministic counters across a run."""

    frames: int = 0
    faces_detected: int = 0
    faces_embedded: int = 0
    faces_skipped_locked: int = 0
    faces_skipped_occluded: int = 0
    faces_skipped_unlocked: int = 0
    faces_skipped_roi: int = 0
    heartbeats_run: int = 0

    @property
    def faces_skipped(self) -> int:
        return (
            self.faces_skipped_locked
            + self.faces_skipped_occluded
            + self.faces_skipped_unlocked
            + self.faces_skipped_roi
        )

    @property
    def skip_rate(self) -> float:
        return (self.faces_skipped / self.faces_detected) if self.faces_detected > 0 else 0.0

    def to_deterministic_json(self, *, enabled: bool, all_looks: bool) -> dict[str, Any]:
        """Serialize strictly deterministic integer/ratio counters (zero wall-clock fields)."""
        return {
            "enabled": enabled,
            "allLooks": all_looks,
            "facesDetected": self.faces_detected,
            "facesEmbedded": self.faces_embedded,
            "facesSkipped": self.faces_skipped,
            "facesSkippedLocked": self.faces_skipped_locked,
            "facesSkippedOccluded": self.faces_skipped_occluded,
            "facesSkippedUnlocked": self.faces_skipped_unlocked,
            "facesSkippedRoi": self.faces_skipped_roi,
            "heartbeatsRun": self.heartbeats_run,
            "skipRate": round(self.skip_rate, 4),
        }


@dataclass(frozen=True)
class GateDecision:
    """Per-frame output of ``TrackGate.select_for_recognition``."""

    recognize_indices: tuple[int, ...]
    carried_observations: Mapping[int, BoardObservation]
    stats: TrackGateFrameStats


@dataclass
class _TrackAnchor:
    track_id: str
    locked_identity: str
    box: tuple[float, float, float, float]
    quad: Quad | None
    angle_deg: float
    look_fallback: int
    patch: np.ndarray | None
    last_embed_t: float
    top_candidates: tuple[BoardCandidate, ...]
    top1_sim: float
    margin: float
    raw_accepted: bool
    embedding: np.ndarray | None
    used_spatial_escalation: bool
    from_visible: bool = True


@dataclass
class _UnlockedTracker:
    count: int
    box: tuple[float, float, float, float]
    quad: Quad | None
    patch: np.ndarray | None
    last_embed_t: float
    was_occluded: bool
    last_settled_obs_count: int = 0
    had_progress_signal: bool = False
    progress_streak: int = 0


@dataclass(frozen=True)
class TrackedFrameStep:
    """Combined detect -> track-gate -> recognize output ready for ``BoardGraph.step``."""

    frame_result: FrameResult
    observations: tuple[BoardObservation, ...]
    recognized_indices: frozenset[int]
    stats: TrackGateFrameStats


def _unrecognized_obs(card: Card) -> BoardObservation:
    return BoardObservation(
        det_index=int(card.index),
        box=tuple(float(v) for v in card.box),  # type: ignore[arg-type]
        det_score=float(card.score),
        cls=int(card.cls),
        quad=card.quad,
        tilt_deg=quad_tilt_deg(card.quad) if card.quad is not None else None,
    )


class TrackGate:
    """Deterministic pre-recognition gate paired with a ``BoardGraph`` instance."""

    def __init__(self, config: TrackGateConfig | None = None) -> None:
        self.config = config or TrackGateConfig()
        self._anchors: dict[str, _TrackAnchor] = {}
        self._unlocked: dict[str, _UnlockedTracker] = {}
        self._pre_step_settled_obs: dict[str, int] = {}
        self._prev_luma: _LumaImage | None = None
        self._last_t: float | None = None
        self._last_has_spatial: bool = False
        self._last_tau_consensus: float = BoardGraphConfig().tau_consensus
        self._frames = 0
        self._faces_detected = 0
        self._faces_embedded = 0
        self._faces_skipped_locked = 0
        self._faces_skipped_occluded = 0
        self._faces_skipped_unlocked = 0
        self._faces_skipped_roi = 0
        self._heartbeats_run = 0

    def reset(self) -> None:
        """Clear cached anchors, unlocked trackers, and luma history while keeping cumulative stats."""
        self._anchors.clear()
        self._unlocked.clear()
        self._pre_step_settled_obs.clear()
        self._prev_luma = None
        self._last_t = None

    def invalidate_unlocked(self) -> None:
        """Drop unlocked-cooldown entries (e.g. after decklist prior or boost config updates)."""
        self._unlocked.clear()
        self._pre_step_settled_obs.clear()

    def stats(self) -> TrackGateStats:
        """Return cumulative deterministic skip statistics."""
        return TrackGateStats(
            frames=self._frames,
            faces_detected=self._faces_detected,
            faces_embedded=self._faces_embedded,
            faces_skipped_locked=self._faces_skipped_locked,
            faces_skipped_occluded=self._faces_skipped_occluded,
            faces_skipped_unlocked=self._faces_skipped_unlocked,
            faces_skipped_roi=self._faces_skipped_roi,
            heartbeats_run=self._heartbeats_run,
        )

    def _geometry_matches(
        self,
        ref_box: tuple[float, float, float, float],
        ref_quad: Quad | None,
        cur_box: tuple[float, float, float, float],
        cur_quad: Quad | None,
        *,
        min_iou: float,
        max_axis_deg: float,
    ) -> bool:
        ov = _geom_overlap(ref_box, ref_quad, cur_box, cur_quad)
        if ov < min_iou:
            return False
        if ref_quad is not None and cur_quad is not None:
            return _axis_diff_mod180(ref_quad, cur_quad) <= max_axis_deg
        return _aspect_rel_diff(ref_box, cur_box) <= self.config.max_aspect_rel_diff

    def _resolve_carried_look(
        self,
        anchor: _TrackAnchor,
        cur_quad: Quad | None,
        *,
        max_err_deg: float,
    ) -> int | None:
        if cur_quad is not None:
            look_idx, err = preferred_look_for_angle(cur_quad, anchor.angle_deg)
            if err > max_err_deg:
                return None
            return look_idx
        return anchor.look_fallback

    def _carried_locked_obs(
        self,
        card: Card,
        anchor: _TrackAnchor,
        resolved_look: int,
    ) -> BoardObservation:
        return BoardObservation(
            det_index=int(card.index),
            box=tuple(float(v) for v in card.box),  # type: ignore[arg-type]
            det_score=float(card.score),
            cls=DETECTOR_FACE_CLASS,
            quad=card.quad,
            tilt_deg=quad_tilt_deg(card.quad) if card.quad is not None else None,
            orientation=resolved_look,
            top_candidates=anchor.top_candidates,
            top1_sim=anchor.top1_sim,
            margin=anchor.margin,
            raw_accepted=anchor.raw_accepted,
            embedding=anchor.embedding,
            used_spatial_escalation=anchor.used_spatial_escalation,
        )

    def select_for_recognition(
        self,
        detected: DetectedFrame,
        *,
        t_sec: float,
        rgb: np.ndarray | None,
        live_tracks: Sequence[TrackGateView],
        board_config: BoardGraphConfig,
        table_roi: NormalizedRect | None = None,
        has_spatial: bool = False,
    ) -> GateDecision:
        """Choose which face detection indices in ``detected`` require DINOv2 recognition."""
        started = time.perf_counter()
        self._last_has_spatial = bool(has_spatial)
        self._last_tau_consensus = float(board_config.tau_consensus)
        face_cards = [c for c in detected.cards if c.cls == DETECTOR_FACE_CLASS]
        n_faces = len(face_cards)
        if not self.config.enabled or n_faces == 0:
            rec_ids = tuple(c.index for c in face_cards)
            gate_ms = round((time.perf_counter() - started) * 1000, 2)
            return GateDecision(
                recognize_indices=rec_ids,
                carried_observations={},
                stats=TrackGateFrameStats(
                    faces_detected=n_faces,
                    faces_embedded=n_faces,
                    detect_ms=detected.detect_ms,
                    gate_ms=gate_ms,
                ),
            )

        # On discontinuity (seek backward or forward jump), clear state and embed every face.
        discontinuity = self._last_t is not None and (
            t_sec < self._last_t or (t_sec - self._last_t) > board_config.discontinuity_forward_sec
        )
        if discontinuity:
            self._anchors.clear()
            self._unlocked.clear()
            self._pre_step_settled_obs.clear()
            self._prev_luma = None
            rec_ids = tuple(c.index for c in face_cards)
            gate_ms = round((time.perf_counter() - started) * 1000, 2)
            return GateDecision(
                recognize_indices=rec_ids,
                carried_observations={},
                stats=TrackGateFrameStats(
                    faces_detected=n_faces,
                    faces_embedded=n_faces,
                    detect_ms=detected.detect_ms,
                    gate_ms=gate_ms,
                ),
            )

        cur_luma = _rgb_to_luma(rgb) if rgb is not None else None
        hands = [(c.box, c.quad) for c in detected.cards if c.cls == DETECTOR_HAND_CLASS]
        non_hand_cards = [c for c in detected.cards if c.cls != DETECTOR_HAND_CLASS]
        face_tracks = [tr for tr in live_tracks if tr.cls == DETECTOR_FACE_CLASS]

        # 1. Exact 1-to-1 gated Hungarian match between live face tracks and current face detections.
        det_to_track: dict[int, tuple[TrackGateView, float]] = {}
        matched_det_indices: set[int] = set()
        if face_tracks and face_cards:
            max_cost = 1.0 - self.config.match_min_iou
            cost = [[_ASSIGN_INF] * len(face_cards) for _ in range(len(face_tracks))]
            for ti, tr in enumerate(face_tracks):
                for di, card in enumerate(face_cards):
                    ov = _geom_overlap(tr.box, tr.quad, card.box, card.quad)
                    if ov >= self.config.match_min_iou:
                        cost[ti][di] = 1.0 - ov
            for ti, di in solve_gated_assignment(cost, max_cost):
                card = face_cards[di]
                det_to_track[card.index] = (face_tracks[ti], 1.0 - cost[ti][di])
                matched_det_indices.add(card.index)

        unmatched_faces = [c for c in face_cards if c.index not in matched_det_indices]

        # 2. Evaluate each face detection for skip eligibility and collect overdue heartbeats.
        # Map det_index -> (category, carried_obs)
        self._pre_step_settled_obs.clear()
        skip_map: dict[int, tuple[str, BoardObservation]] = {}
        overdue_heartbeats: list[tuple[float, int, int]] = []  # (last_embed_t, num_id, det_index)
        hard_heartbeats: list[tuple[float, int, int]] = []     # (last_embed_t, num_id, det_index)

        for card in face_cards:
            didx = card.index
            if (
                self.config.skip_outside_table_roi
                and table_roi is not None
                and _strictly_outside_rect(card.box, detected.frame_width, detected.frame_height, table_roi)
            ):
                skip_map[didx] = ("roi", _unrecognized_obs(card))
                continue

            hcov = max((_cover_frac(card.box, hb, card.quad, hq) for hb, hq in hands), default=0.0)
            ccov = 0.0
            for other in non_hand_cards:
                if other.index == didx:
                    continue
                cov = _cover_frac(card.box, other.box, card.quad, other.quad)
                if cov > ccov:
                    ccov = cov

            is_hand_covered = hcov >= board_config.hand_cover_thresh
            is_heavy_hand = hcov >= LIGHT_HAND_MAX_COVER
            is_heavy_overlap = ccov >= board_config.partial_occ_thresh
            is_light_hand = is_hand_covered and not is_heavy_hand and not is_heavy_overlap
            motion = _box_motion_luma(card.box, self._prev_luma, cur_luma)
            is_high_motion = motion >= board_config.motion_hand_thresh

            match = det_to_track.get(didx)
            if match is None:
                # Heavy hand cover (or hand + heavy card overlap) never updates belief or fires
                # Z-Stack separation. Keep embeddings for light corner hand holds and for
                # high-motion detections within a confirmed track's association radius.
                if is_heavy_hand or (is_hand_covered and is_heavy_overlap):
                    skip_map[didx] = ("occluded", _unrecognized_obs(card))
                elif is_high_motion and not is_light_hand and not any(
                    tr.confirmed and _within_board_assoc_radius(tr, card)
                    for tr in face_tracks
                ):
                    skip_map[didx] = ("occluded", _unrecognized_obs(card))
                continue

            tr, _ov_prev = match

            # Never skip if an unmatched face detection overlaps this track (possible new card landing on top).
            if unmatched_faces and any(
                _geom_overlap(tr.settled_box, tr.settled_quad, uf.box, uf.quad) >= self.config.unmatched_overlap_iou
                for uf in unmatched_faces
            ):
                continue

            cur_patch = _extract_patch_8x8(rgb, card.box) if rgb is not None else None
            # On the first clean re-settle frame of a MOVING track (before settle_frames_needed),
            # BoardGraph keeps locked tracks in MOVING without updating belief, while unlocked
            # tracks update belief once motion stops.
            first_moving_resettle = (
                tr.state == "MOVING"
                and (tr.settled_streak + 1) < board_config.settle_frames_needed
            )

            # Case A: Locked track with zero challenger streak.
            if tr.confirmed and tr.locked_identity is not None and tr.challenger_streak == 0:
                anchor = self._anchors.get(tr.track_id)
                if anchor is not None and anchor.locked_identity != tr.locked_identity:
                    anchor = None

                if is_hand_covered:
                    if is_heavy_hand:
                        if anchor is not None and anchor.from_visible:
                            resolved_look = self._resolve_carried_look(anchor, card.quad, max_err_deg=90.0)
                            if resolved_look is None:
                                resolved_look = anchor.look_fallback
                            skip_map[didx] = ("occluded", self._carried_locked_obs(card, anchor, resolved_look))
                        else:
                            skip_map[didx] = ("occluded", _unrecognized_obs(card))
                    elif (
                        anchor is not None
                        and anchor.from_visible
                        and rgb is not None
                        and self._geometry_matches(
                            anchor.box,
                            anchor.quad,
                            card.box,
                            card.quad,
                            min_iou=self.config.min_quad_iou,
                            max_axis_deg=self.config.max_axis_diff_deg,
                        )
                    ):
                        # Under light corner hand cover (< 40%), only carry forward when live RGB
                        # still matches the anchor; if pixels diverged (e.g. a new card landed on
                        # top while fingers still brush a corner), re-embed for Z-Stack Gate.
                        mad, ncc = _patch_metrics(cur_patch, anchor.patch)
                        if mad <= self.config.max_patch_mad and ncc >= self.config.min_patch_ncc:
                            resolved_look = self._resolve_carried_look(anchor, card.quad, max_err_deg=90.0)
                            if resolved_look is None:
                                resolved_look = anchor.look_fallback
                            skip_map[didx] = ("occluded", self._carried_locked_obs(card, anchor, resolved_look))
                    continue

                if anchor is None:
                    # Locked track without an anchor (e.g. locked while occluded): still skip if it
                    # stays stationary under heavy overlap (BoardGraph ignores belief on occluded locked tracks).
                    if (
                        is_heavy_overlap
                        and tr.state == "OCCLUDED_BY"
                        and rgb is not None
                        and not is_high_motion
                        and self._geometry_matches(
                            tr.box,
                            tr.quad,
                            card.box,
                            card.quad,
                            min_iou=self.config.min_quad_iou,
                            max_axis_deg=self.config.max_axis_diff_deg,
                        )
                    ):
                        skip_map[didx] = ("occluded", _unrecognized_obs(card))
                    continue

                if is_high_motion:
                    # High luma change without hand cover may be an instantaneous Z-Stack burial or swap;
                    # re-embed unless the area-averaged patch still proves the exact same card.
                    if (
                        anchor.from_visible
                        and rgb is not None
                        and self._geometry_matches(
                            anchor.box,
                            anchor.quad,
                            card.box,
                            card.quad,
                            min_iou=self.config.reemerge_min_quad_iou,
                            max_axis_deg=self.config.reemerge_max_axis_diff_deg,
                        )
                    ):
                        mad, ncc = _patch_metrics(cur_patch, anchor.patch)
                        if mad <= self.config.reemerge_max_patch_mad and ncc >= self.config.reemerge_min_patch_ncc:
                            resolved_look = self._resolve_carried_look(
                                anchor,
                                card.quad,
                                max_err_deg=self.config.reemerge_max_axis_diff_deg,
                            )
                            if resolved_look is not None:
                                skip_map[didx] = ("occluded", self._carried_locked_obs(card, anchor, resolved_look))
                    continue

                if first_moving_resettle:
                    if (
                        anchor.from_visible
                        and rgb is not None
                        and self._geometry_matches(
                            anchor.box,
                            anchor.quad,
                            card.box,
                            card.quad,
                            min_iou=self.config.reemerge_min_quad_iou,
                            max_axis_deg=self.config.reemerge_max_axis_diff_deg,
                        )
                    ):
                        mad, ncc = _patch_metrics(cur_patch, anchor.patch)
                        if mad <= self.config.reemerge_max_patch_mad and ncc >= self.config.reemerge_min_patch_ncc:
                            resolved_look = self._resolve_carried_look(
                                anchor,
                                card.quad,
                                max_err_deg=self.config.reemerge_max_axis_diff_deg,
                            )
                            if resolved_look is not None:
                                skip_map[didx] = ("occluded", self._carried_locked_obs(card, anchor, resolved_look))
                    continue

                age = max(0.0, t_sec - anchor.last_embed_t)
                ref_prev_box = tr.settled_box if (tr.settled_box[2] > 0.0 and tr.settled_box[3] > 0.0) else tr.box
                ref_prev_quad = tr.settled_quad if tr.settled_quad is not None else tr.quad

                if anchor.from_visible and tr.state == "VISIBLE" and not is_heavy_overlap and rgb is not None:
                    geom_ok = self._geometry_matches(
                        ref_prev_box,
                        ref_prev_quad,
                        card.box,
                        card.quad,
                        min_iou=self.config.min_quad_iou,
                        max_axis_deg=self.config.max_axis_diff_deg,
                    ) and self._geometry_matches(
                        anchor.box,
                        anchor.quad,
                        card.box,
                        card.quad,
                        min_iou=self.config.min_quad_iou,
                        max_axis_deg=self.config.max_axis_diff_deg,
                    )
                    if not geom_ok:
                        continue
                    mad, ncc = _patch_metrics(cur_patch, anchor.patch)
                    if mad > self.config.max_patch_mad or ncc < self.config.min_patch_ncc:
                        continue
                    resolved_look = self._resolve_carried_look(
                        anchor,
                        card.quad,
                        max_err_deg=self.config.max_axis_diff_deg,
                    )
                    if resolved_look is None:
                        continue
                    skip_map[didx] = ("locked", self._carried_locked_obs(card, anchor, resolved_look))
                    if age >= self.config.hard_heartbeat_sec:
                        hard_heartbeats.append((anchor.last_embed_t, tr.num_id, didx))
                    elif age >= self.config.heartbeat_sec:
                        overdue_heartbeats.append((anchor.last_embed_t, tr.num_id, didx))
                    continue

                # Re-emerging from OCCLUDED_BY or a passing-shadow MOVING spike: only skip when
                # live area-averaged RGB patch and tight quad geometry prove the card is untouched.
                if (
                    anchor.from_visible
                    and tr.state in ("OCCLUDED_BY", "MOVING")
                    and not is_heavy_overlap
                    and rgb is not None
                ):
                    geom_ok = self._geometry_matches(
                        anchor.box,
                        anchor.quad,
                        card.box,
                        card.quad,
                        min_iou=self.config.reemerge_min_quad_iou,
                        max_axis_deg=self.config.reemerge_max_axis_diff_deg,
                    )
                    if geom_ok:
                        mad, ncc = _patch_metrics(cur_patch, anchor.patch)
                        if mad <= self.config.reemerge_max_patch_mad and ncc >= self.config.reemerge_min_patch_ncc:
                            resolved_look = self._resolve_carried_look(
                                anchor,
                                card.quad,
                                max_err_deg=self.config.reemerge_max_axis_diff_deg,
                            )
                            if resolved_look is not None:
                                skip_map[didx] = ("locked", self._carried_locked_obs(card, anchor, resolved_look))
                                if age >= self.config.hard_heartbeat_sec:
                                    hard_heartbeats.append((anchor.last_embed_t, tr.num_id, didx))
                                elif age >= self.config.heartbeat_sec:
                                    overdue_heartbeats.append((anchor.last_embed_t, tr.num_id, didx))
                                continue

                # Currently heavy-overlapped locked track: BoardGraph skips belief update on
                # heavy-overlapped locked tracks; require a visible-born anchor and unchanged RGB
                # patch so occluded-born anchors never leak and Z-Stack replacement never skips.
                if anchor.from_visible and is_heavy_overlap and rgb is not None:
                    geom_ok = self._geometry_matches(
                        ref_prev_box,
                        ref_prev_quad,
                        card.box,
                        card.quad,
                        min_iou=self.config.min_quad_iou,
                        max_axis_deg=self.config.max_axis_diff_deg,
                    ) and self._geometry_matches(
                        anchor.box,
                        anchor.quad,
                        card.box,
                        card.quad,
                        min_iou=self.config.min_quad_iou,
                        max_axis_deg=self.config.max_axis_diff_deg,
                    )
                    mad, ncc = _patch_metrics(cur_patch, anchor.patch)
                    patch_ok = mad <= self.config.max_patch_mad and ncc >= self.config.min_patch_ncc
                    if geom_ok and patch_ok:
                        resolved_look = self._resolve_carried_look(
                            anchor,
                            card.quad,
                            max_err_deg=self.config.max_axis_diff_deg,
                        )
                        if resolved_look is not None:
                            skip_map[didx] = ("occluded", self._carried_locked_obs(card, anchor, resolved_look))
                            if tr.state == "VISIBLE":
                                if age >= self.config.hard_heartbeat_sec:
                                    hard_heartbeats.append((anchor.last_embed_t, tr.num_id, didx))
                                elif age >= self.config.heartbeat_sec:
                                    overdue_heartbeats.append((anchor.last_embed_t, tr.num_id, didx))
                            continue
                continue

            # Case B: Unlocked track.
            if not tr.confirmed:
                self._pre_step_settled_obs[tr.track_id] = int(tr.settled_obs_count)
                if is_high_motion and not is_light_hand:
                    skip_map[didx] = ("occluded", _unrecognized_obs(card))
                    continue
                is_occ = is_hand_covered or is_heavy_overlap
                if (
                    is_hand_covered
                    and not is_light_hand
                    and not has_spatial
                    and self.config.skip_occluded_without_spatial
                ):
                    skip_map[didx] = ("occluded", _unrecognized_obs(card))
                    continue
                ue = self._unlocked.get(tr.track_id)
                min_tries = max(
                    self.config.min_embeds_before_occluded_cooldown
                    if is_occ
                    else self.config.min_embeds_before_unlocked_cooldown,
                    board_config.min_consensus_obs,
                )
                progress_cap = (min_tries + 3) if is_occ else max(min_tries + 6, 12)
                made_belief_progress = (
                    ue is not None
                    and ue.had_progress_signal
                    and tr.settled_obs_count > ue.last_settled_obs_count
                    and ue.progress_streak < progress_cap
                )
                if (
                    ue is not None
                    and rgb is not None
                    and not made_belief_progress
                    and ue.count >= min_tries
                    and ue.was_occluded == is_occ
                    and (t_sec - ue.last_embed_t) < self.config.unlocked_retry_sec
                    and self._geometry_matches(
                        tr.box,
                        tr.quad,
                        card.box,
                        card.quad,
                        min_iou=self.config.min_quad_iou,
                        max_axis_deg=self.config.max_axis_diff_deg,
                    )
                    and self._geometry_matches(
                        ue.box,
                        ue.quad,
                        card.box,
                        card.quad,
                        min_iou=self.config.min_quad_iou,
                        max_axis_deg=self.config.max_axis_diff_deg,
                    )
                ):
                    mad, ncc = _patch_metrics(cur_patch, ue.patch)
                    if mad > self.config.max_patch_mad or ncc < self.config.min_patch_ncc:
                        continue
                    skip_map[didx] = ("unlocked", _unrecognized_obs(card))

        # 3. Staggered round-robin heartbeat: cap per-frame heartbeat load so steady-state frames
        # never suffer multi-card spikes (when max_heartbeats_per_frame > 0, hard-overdue tracks
        # still fire up to hb_cap per frame even on busy frames; soft-overdue tracks run when
        # non-heartbeat embeds <= 1; setting max_heartbeats_per_frame=0 disables heartbeats).
        heartbeats_scheduled = 0
        non_hb_embeds = sum(1 for c in face_cards if c.index not in skip_map)
        hb_cap = max(0, self.config.max_heartbeats_per_frame)
        if hb_cap > 0 and hard_heartbeats:
            hard_heartbeats.sort(key=lambda item: (item[0], item[1]))
            for _, _, pick_idx in hard_heartbeats[:hb_cap]:
                if pick_idx in skip_map:
                    skip_map.pop(pick_idx)
                    heartbeats_scheduled += 1
        remaining_hb = hb_cap - heartbeats_scheduled
        if overdue_heartbeats and remaining_hb > 0 and non_hb_embeds <= 1:
            overdue_heartbeats.sort(key=lambda item: (item[0], item[1]))
            for _, _, pick_idx in overdue_heartbeats[:remaining_hb]:
                if pick_idx in skip_map:
                    skip_map.pop(pick_idx)
                    heartbeats_scheduled += 1

        recognize_indices = tuple(c.index for c in face_cards if c.index not in skip_map)
        carried_obs = {didx: obs for didx, (_, obs) in skip_map.items()}
        skipped_locked = sum(1 for cat, _ in skip_map.values() if cat == "locked")
        skipped_occ = sum(1 for cat, _ in skip_map.values() if cat == "occluded")
        skipped_unlk = sum(1 for cat, _ in skip_map.values() if cat == "unlocked")
        skipped_roi = sum(1 for cat, _ in skip_map.values() if cat == "roi")
        gate_ms = round((time.perf_counter() - started) * 1000, 2)

        return GateDecision(
            recognize_indices=recognize_indices,
            carried_observations=carried_obs,
            stats=TrackGateFrameStats(
                faces_detected=n_faces,
                faces_embedded=len(recognize_indices),
                faces_skipped_locked=skipped_locked,
                faces_skipped_occluded=skipped_occ,
                faces_skipped_unlocked=skipped_unlk,
                faces_skipped_roi=skipped_roi,
                heartbeats_run=heartbeats_scheduled,
                detect_ms=detected.detect_ms,
                gate_ms=gate_ms,
            ),
        )

    def observe_step(
        self,
        board_step: BoardStepResult,
        observations: Sequence[BoardObservation],
        *,
        t_sec: float,
        rgb: np.ndarray | None,
        recognized_indices: Collection[int],
        frame_stats: TrackGateFrameStats | None = None,
    ) -> None:
        """Update track anchors, unlocked trackers, luma history, and cumulative stats after ``BoardGraph.step``."""
        if board_step.discontinuity:
            self._anchors.clear()
            self._unlocked.clear()
            self._pre_step_settled_obs.clear()

        rec_set = set(recognized_indices)
        obs_by_idx = {o.det_index: o for o in observations}
        live_ids: set[str] = set()

        for snap in board_step.tracks:
            if snap.cls != DETECTOR_FACE_CLASS:
                continue
            live_ids.add(snap.track_id)
            if snap.det_index is None or snap.det_index not in rec_set:
                continue
            obs = obs_by_idx.get(snap.det_index)
            if obs is None:
                continue

            if snap.confirmed and snap.locked_identity is not None:
                if (
                    snap.state in ("VISIBLE", "OCCLUDED_BY")
                    and snap.observed_matches_lock
                    and snap.observed_look is not None
                    and obs.top_candidates
                ):
                    is_vis = snap.state == "VISIBLE"
                    ref_box = (
                        snap.settled_box
                        if (is_vis and snap.settled_box[2] > 0.0 and snap.settled_box[3] > 0.0)
                        else snap.box
                    )
                    ref_quad = (snap.settled_quad if (is_vis and snap.settled_quad is not None) else snap.quad)
                    angle_deg = (
                        card_up_angle_deg(ref_quad, snap.observed_look)
                        if ref_quad is not None
                        else fold_angle_deg(None, snap.observed_look)
                    )
                    existing_anc = self._anchors.get(snap.track_id)
                    # Do not downgrade a clean VISIBLE anchor to an occluded anchor on the same identity,
                    # but still refresh its observation fields and timestamp so stale pre-demotion
                    # scores cannot falsely re-promote the track or trigger heartbeat storms.
                    if is_vis or existing_anc is None or existing_anc.locked_identity != snap.locked_identity:
                        self._anchors[snap.track_id] = _TrackAnchor(
                            track_id=snap.track_id,
                            locked_identity=snap.locked_identity,
                            box=ref_box,
                            quad=ref_quad,
                            angle_deg=angle_deg,
                            look_fallback=int(snap.observed_look),
                            patch=_extract_patch_8x8(rgb, ref_box) if rgb is not None else None,
                            last_embed_t=t_sec,
                            top_candidates=obs.top_candidates,
                            top1_sim=float(obs.top1_sim),
                            margin=float(obs.margin),
                            raw_accepted=bool(obs.raw_accepted),
                            embedding=obs.embedding,
                            used_spatial_escalation=bool(obs.used_spatial_escalation),
                            from_visible=is_vis,
                        )
                    else:
                        self._anchors[snap.track_id] = replace(
                            existing_anc,
                            last_embed_t=t_sec,
                            top_candidates=obs.top_candidates,
                            top1_sim=float(obs.top1_sim),
                            margin=float(obs.margin),
                            raw_accepted=bool(obs.raw_accepted),
                            used_spatial_escalation=bool(obs.used_spatial_escalation),
                        )
                    self._unlocked.pop(snap.track_id, None)
                elif not snap.observed_matches_lock:
                    # Drop stale anchor so challenger observations get consecutive fresh embeds.
                    self._anchors.pop(snap.track_id, None)
            else:
                self._anchors.pop(snap.track_id, None)
                is_occ = snap.state == "OCCLUDED_BY" or "HAND" in snap.occlusion_reasons
                effective_has_spatial = self._last_has_spatial or bool(obs.used_spatial_escalation)
                had_progress_signal = bool(
                    obs.raw_accepted
                    or (
                        is_occ
                        and effective_has_spatial
                        and obs.used_spatial_escalation
                        and obs.top1_sim >= self._last_tau_consensus
                    )
                )
                last_settled_obs_count = self._pre_step_settled_obs.get(snap.track_id, 0)
                cur_patch = _extract_patch_8x8(rgb, snap.box) if rgb is not None else None
                prev_ue = self._unlocked.get(snap.track_id)
                same_spot = (
                    prev_ue is not None
                    and prev_ue.was_occluded == is_occ
                    and self._geometry_matches(
                        prev_ue.box,
                        prev_ue.quad,
                        snap.box,
                        snap.quad,
                        min_iou=self.config.min_quad_iou,
                        max_axis_deg=self.config.max_axis_diff_deg,
                    )
                )
                if same_spot and rgb is not None:
                    mad, ncc = _patch_metrics(cur_patch, prev_ue.patch)  # type: ignore[union-attr]
                    same_spot = mad <= self.config.max_patch_mad and ncc >= self.config.min_patch_ncc
                if same_spot and prev_ue is not None:
                    self._unlocked[snap.track_id] = _UnlockedTracker(
                        count=prev_ue.count + 1,
                        box=prev_ue.box,
                        quad=prev_ue.quad,
                        patch=prev_ue.patch,
                        last_embed_t=t_sec,
                        was_occluded=is_occ,
                        last_settled_obs_count=last_settled_obs_count,
                        had_progress_signal=had_progress_signal,
                        progress_streak=(prev_ue.progress_streak + 1) if had_progress_signal else 0,
                    )
                else:
                    self._unlocked[snap.track_id] = _UnlockedTracker(
                        count=1,
                        box=snap.box,
                        quad=snap.quad,
                        patch=cur_patch,
                        last_embed_t=t_sec,
                        was_occluded=is_occ,
                        last_settled_obs_count=last_settled_obs_count,
                        had_progress_signal=had_progress_signal,
                        progress_streak=1 if had_progress_signal else 0,
                    )

        for tid in list(self._anchors):
            if tid not in live_ids:
                self._anchors.pop(tid, None)
        for tid in list(self._unlocked):
            if tid not in live_ids:
                self._unlocked.pop(tid, None)
        for tid in list(self._pre_step_settled_obs):
            if tid not in live_ids:
                self._pre_step_settled_obs.pop(tid, None)

        self._prev_luma = _rgb_to_luma(rgb) if rgb is not None else None
        self._last_t = t_sec
        if frame_stats is not None:
            self._frames += 1
            self._faces_detected += frame_stats.faces_detected
            self._faces_embedded += frame_stats.faces_embedded
            self._faces_skipped_locked += frame_stats.faces_skipped_locked
            self._faces_skipped_occluded += frame_stats.faces_skipped_occluded
            self._faces_skipped_unlocked += frame_stats.faces_skipped_unlocked
            self._faces_skipped_roi += frame_stats.faces_skipped_roi
            self._heartbeats_run += frame_stats.heartbeats_run


def _supports_keyword(fn: Any, keyword: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == keyword:
            return True
    return False


def analyze_tracked_frame(
    pipeline: Any,
    rgb: np.ndarray,
    *,
    t_sec: float,
    live_tracks: Sequence[TrackGateView],
    board_config: BoardGraphConfig,
    gate: TrackGate | None = None,
    name: str = "",
    source: str = "",
    identities: Mapping[str, str] | None = None,
    allowlist: Collection[str] | None = None,
    allowlist_mode: str = "boost",
    allowlist_boost: float = DEFAULT_ALLOWLIST_BOOST,
    top_k: int = 10,
    exclude_rects: Sequence[NormalizedRect] | None = None,
    table_roi: NormalizedRect | None = None,
    include_backs_in_obs: bool = True,
    all_looks: bool = True,
) -> TrackedFrameStep:
    """Run detect -> optional track gate -> recognize and assemble ``BoardObservation`` entries.

    Supports both split-capable ``Pipeline`` instances (skipping cropping and DINOv2 embedding on
    stationary tracks) and lightweight test fakes implementing only ``analyze(...)``.
    """
    can_split = (
        gate is not None
        and gate.config.enabled
        and callable(getattr(pipeline, "detect_frame", None))
        and callable(getattr(pipeline, "recognize_detections", None))
    )
    rec_obj = getattr(pipeline, "recognizer", None)
    has_spatial = (
        getattr(rec_obj, "spatial", None) is not None
        or getattr(rec_obj, "geometric", None) is not None
    )
    effective_all_looks = bool(all_looks) and (gate.config.all_looks if gate is not None else True)

    if can_split:
        assert gate is not None
        detected = pipeline.detect_frame(
            rgb,
            name=name,
            source=source,
            t=t_sec,
            exclude_rects=exclude_rects,
        )
        decision = gate.select_for_recognition(
            detected,
            t_sec=t_sec,
            rgb=rgb,
            live_tracks=live_tracks,
            board_config=board_config,
            table_roi=table_roi,
            has_spatial=has_spatial,
        )
        rec_t0 = time.perf_counter()
        result = pipeline.recognize_detections(
            detected,
            indices=decision.recognize_indices,
            allowlist=allowlist,
            allowlist_mode=allowlist_mode,
            allowlist_boost=allowlist_boost,
            top_k=top_k,
            all_looks=effective_all_looks,
        )
        rec_ms = round((time.perf_counter() - rec_t0) * 1000, 2)
        base_obs = observations_from_frame_result(result, identities=identities)
        carried = decision.carried_observations
        observations: list[BoardObservation] = []
        for obs in base_obs:
            if not include_backs_in_obs and obs.cls not in (DETECTOR_FACE_CLASS, DETECTOR_HAND_CLASS):
                continue
            if obs.det_index in carried:
                observations.append(carried[obs.det_index])
            else:
                observations.append(obs)
        fstats = TrackGateFrameStats(
            faces_detected=decision.stats.faces_detected,
            faces_embedded=decision.stats.faces_embedded,
            faces_skipped_locked=decision.stats.faces_skipped_locked,
            faces_skipped_occluded=decision.stats.faces_skipped_occluded,
            faces_skipped_unlocked=decision.stats.faces_skipped_unlocked,
            faces_skipped_roi=decision.stats.faces_skipped_roi,
            heartbeats_run=decision.stats.heartbeats_run,
            detect_ms=decision.stats.detect_ms,
            gate_ms=decision.stats.gate_ms,
            recognize_ms=rec_ms,
        )
        return TrackedFrameStep(
            frame_result=result,
            observations=tuple(observations),
            recognized_indices=frozenset(decision.recognize_indices),
            stats=fstats,
        )

    # Ungated path (or fake pipeline implementing only analyze()).
    analyze_kwargs: dict[str, Any] = {
        "name": name,
        "source": source,
        "t": t_sec,
        "allowlist": allowlist,
        "allowlist_mode": allowlist_mode,
        "allowlist_boost": allowlist_boost,
        "top_k": top_k,
        "exclude_rects": exclude_rects,
    }
    if effective_all_looks and _supports_keyword(pipeline.analyze, "all_looks"):
        analyze_kwargs["all_looks"] = True
    t0 = time.perf_counter()
    result = pipeline.analyze(rgb, **analyze_kwargs)
    total_ms = round((time.perf_counter() - t0) * 1000, 2)
    all_obs = observations_from_frame_result(result, identities=identities)
    observations = [
        o
        for o in all_obs
        if include_backs_in_obs or o.cls in (DETECTOR_FACE_CLASS, DETECTOR_HAND_CLASS)
    ]
    rec_indices = frozenset(c.index for c in result.cards if c.cls == DETECTOR_FACE_CLASS)
    n_faces = len(rec_indices)
    return TrackedFrameStep(
        frame_result=result,
        observations=tuple(observations),
        recognized_indices=rec_indices,
        stats=TrackGateFrameStats(
            faces_detected=n_faces,
            faces_embedded=n_faces,
            recognize_ms=total_ms,
        ),
    )
