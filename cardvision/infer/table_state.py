# SPDX-License-Identifier: Apache-2.0
"""Pure causal Level 2 tabletop state reducer (``TableStateV2``).

Transforms per-frame ``BoardGraph`` snapshots into deterministic, settled, per-seat
``TableEventV2`` events and ``CardStateV2`` projections with optional unambiguous
cross-track re-linking and geometric hand/discard transition context, without wall-clock
calls or hidden-card inference.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from cardvision.detect.quad import Quad, canonicalize_quad, fold_angle_deg, polygon_area, quad_cover_frac
from cardvision.infer.board_graph import BoardStepResult, BoardTrackState, TrackSnapshot

TABLE_EVENT_SCHEMA_VERSION = 2
DEFAULT_TAP_FOLD_DEG = 55.0
DEFAULT_UNTAP_FOLD_DEG = 35.0
DEFAULT_ANGLE_AGREE_DEG = 10.0
DEFAULT_SETTLE_FRAMES = 2
DEFAULT_MOVE_DIST_SHORT_EDGES = 0.60
DEFAULT_MOVE_AGREE_SHORT_EDGES = 0.25
DEFAULT_CENTER_BAND_FRAC = 0.10
DEFAULT_HUD_BORDER_FRAC = 0.18
DEFAULT_HUD_BORDER_AREA_MULT = 2.6
DEFAULT_HUD_GLOBAL_AREA_MULT = 3.5
DEFAULT_HUD_MIN_TRACKS = 4
DEFAULT_REID_MAX_AGE_SEC = 6.0
DEFAULT_REID_MAX_RETIRED = 128
DEFAULT_HAND_PROXIMITY_MARGIN = 0.06
DEFAULT_HAND_PROXIMITY_WINDOW_SEC = 2.0
DEFAULT_DISCARD_SPOT_RADIUS_SHORT_EDGES = 0.75
DEFAULT_DISCARD_MIN_REPLACEMENTS = 2
DEFAULT_DISCARD_CONFIRM_WINDOW_SEC = 90.0
DEFAULT_DISCARD_STALE_SEC = 300.0
_REID_ELIGIBLE_REASONS: frozenset[str] = frozenset({"clear", "timeout"})
_REID_DISAMBIG_RATIO = 0.5
_REID_DISAMBIG_MIN_MARGIN_NORM = 0.05
_MAX_DISCARD_SPOTS = 32
_MAX_DISCARD_SPOT_CARDS = 32

LayoutKind = Literal["2p_lr", "2p_lr_upright", "2p_tb", "solo", "4p_quadrants", "unset"]
PoseKind = Literal["parallel", "sideways", "unknown"]
TableEventKind = Literal[
    "table.layout",
    "table.reset",
    "table.snapshot",
    "card.entered",
    "card.identified",
    "card.turned",
    "card.moved",
    "card.left",
]
NormalizedRect = tuple[float, float, float, float]  # (x, y, w, h) in [0, 1]

_VALID_LAYOUTS: frozenset[str] = frozenset({"2p_lr", "2p_lr_upright", "2p_tb", "solo", "4p_quadrants", "unset"})


def wrap_deg_180(deg: float) -> float:
    """Wrap ``deg`` into ``(-180, 180]``, normalizing ``-180`` to ``180`` and ``-0.0`` to ``0.0``."""
    val = ((float(deg) + 180.0) % 360.0) - 180.0
    if val <= -180.0:
        return 180.0
    return 0.0 if val == 0.0 else float(val)


def _round_norm_deg(deg: float) -> float:
    val = round(wrap_deg_180(deg), 2)
    if val <= -180.0:
        return 180.0
    return 0.0 if val == 0.0 else float(val)


def circular_mean_deg(angles: Sequence[float]) -> float:
    """Circular mean of angles in degrees, returned in ``(-180, 180]``."""
    if not angles:
        raise ValueError("angles must be non-empty")
    sx = sum(math.cos(math.radians(float(a))) for a in angles)
    sy = sum(math.sin(math.radians(float(a))) for a in angles)
    if math.hypot(sx, sy) < 1e-12:
        return wrap_deg_180(angles[-1])
    return wrap_deg_180(math.degrees(math.atan2(sy, sx)))


def circular_diff_deg(a: float, b: float) -> float:
    """Shortest unsigned angular distance in ``[0, 180]`` degrees."""
    return abs(wrap_deg_180(float(a) - float(b)))


def fold_relative_deg(rel_deg: float) -> float:
    """Fold a signed seat-relative angle into ``[0, 90]`` degrees (0 = parallel, 90 = sideways)."""
    abs_rel = abs(wrap_deg_180(rel_deg))
    return min(abs_rel, 180.0 - abs_rel)


def axis_pose_fold_deg(angle_deg: float, axis: Literal["horizontal", "vertical"]) -> float:
    """Fold an absolute card angle into ``[0, 90]`` relative to a table axis."""
    base = 90.0 if axis == "horizontal" else 0.0
    return fold_relative_deg(float(angle_deg) - base)


def classify_folded_pose(
    fold_deg: float,
    prev_pose: PoseKind,
    *,
    tap_thresh: float = DEFAULT_TAP_FOLD_DEG,
    untap_thresh: float = DEFAULT_UNTAP_FOLD_DEG,
) -> PoseKind:
    """Classify a folded angle in ``[0, 90]`` with deadband hysteresis."""
    if fold_deg >= tap_thresh:
        return "sideways"
    if fold_deg <= untap_thresh:
        return "parallel"
    return prev_pose


def validate_table_layout(layout: str) -> LayoutKind:
    """Validate a layout identifier string."""
    if not isinstance(layout, str) or layout not in _VALID_LAYOUTS:
        raise ValueError(f"layout must be one of {sorted(_VALID_LAYOUTS)}, got {layout!r}")
    return layout  # type: ignore[return-value]


def validate_normalized_rect(raw: Sequence[float], *, field_name: str = "rect") -> NormalizedRect:
    """Validate a normalized ``(x, y, w, h)`` rectangle inside ``[0, 1]``."""
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError(f"{field_name} must be [x, y, w, h]")
    vals: list[float] = []
    for coord in raw:
        if isinstance(coord, bool) or not isinstance(coord, (int, float)) or not math.isfinite(float(coord)):
            raise ValueError(f"{field_name} coordinates must be finite numbers")
        vals.append(float(coord))
    x, y, w, h = vals
    if not (0.0 <= x < 1.0 and 0.0 <= y < 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
        raise ValueError(f"{field_name} must satisfy 0 <= x,y < 1 and 0 < w,h <= 1")
    cw = w if (x + w) <= 1.0 else (1.0 - x)
    ch = h if (y + h) <= 1.0 else (1.0 - y)
    return (x, y, cw, ch)


def point_in_rect(nx: float, ny: float, rect: NormalizedRect) -> bool:
    """Return True iff normalized ``(nx, ny)`` lies inside or on ``rect``."""
    rx, ry, rw, rh = rect
    return rx <= nx <= (rx + rw) and ry <= ny <= (ry + rh)


def _rect_cover_frac(
    quad: Quad | None,
    box: tuple[float, float, float, float],
    rect: NormalizedRect,
    fw: float,
    fh: float,
) -> float:
    rx0 = rect[0] * fw
    ry0 = rect[1] * fh
    rx1 = (rect[0] + rect[2]) * fw
    ry1 = (rect[1] + rect[3]) * fh
    if quad is not None:
        rect_quad: Quad = ((rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1))
        return quad_cover_frac(quad, rect_quad)
    bx0, by0, bw, bh = box
    area = bw * bh
    if area <= 1e-6:
        return 0.0
    ix0 = max(bx0, rx0)
    iy0 = max(by0, ry0)
    ix1 = min(bx0 + bw, rx1)
    iy1 = min(by0 + bh, ry1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    return float(max(0.0, min(1.0, inter / area)))


def _quad_area_norm(
    quad: Quad | None,
    box: tuple[float, float, float, float],
    fw: float,
    fh: float,
) -> float:
    frame_area = max(1e-9, fw * fh)
    if quad is not None:
        return float(polygon_area(quad) / frame_area)
    return float(max(0.0, box[2] * box[3]) / frame_area)


def _quad_short_edge_px(quad: Quad | None, box: tuple[float, float, float, float]) -> float:
    if quad is not None:
        canon = canonicalize_quad(quad, is_card=True)
        edge_top = math.hypot(canon[1][0] - canon[0][0], canon[1][1] - canon[0][1])
        edge_bot = math.hypot(canon[3][0] - canon[2][0], canon[3][1] - canon[2][1])
        short = 0.5 * (edge_top + edge_bot)
        if short > 1e-6:
            return float(short)
    return float(max(1e-6, min(box[2], box[3])))


def _center_px(box: tuple[float, float, float, float], quad: Quad | None) -> tuple[float, float]:
    if quad is not None:
        return (
            0.25 * sum(float(p[0]) for p in quad),
            0.25 * sum(float(p[1]) for p in quad),
        )
    return (float(box[0]) + 0.5 * float(box[2]), float(box[1]) + 0.5 * float(box[3]))


def _clamp01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)


def _pixel_dist_short(
    center_a: tuple[float, float],
    center_b: tuple[float, float],
    fw: float,
    fh: float,
    short_px: float,
) -> float:
    dx = (center_a[0] - center_b[0]) * fw
    dy = (center_a[1] - center_b[1]) * fh
    return math.hypot(dx, dy) / max(1e-6, short_px)


def _box_near_any_hand(
    box: NormalizedRect,
    hands: Sequence[NormalizedRect],
    margin: float,
) -> bool:
    if not hands:
        return False
    bx0, by0, bw, bh = box
    if bw <= 0.0 or bh <= 0.0:
        return False
    bx1 = bx0 + bw
    by1 = by0 + bh
    for hx0, hy0, hw, hh in hands:
        if hw <= 0.0 or hh <= 0.0:
            continue
        if (
            bx0 <= (hx0 + hw + margin)
            and bx1 >= (hx0 - margin)
            and by0 <= (hy0 + hh + margin)
            and by1 >= (hy0 - margin)
        ):
            return True
    return False


def _instance_sort_key(instance_id: str) -> int:
    return int(instance_id.split(":", 1)[1])


@dataclass(frozen=True)
class SeatSpec:
    """One player seat region and its upright card orientation in frame coordinates."""

    seat_id: str
    upright_deg: float
    rect: NormalizedRect

    def __post_init__(self) -> None:
        if not self.seat_id:
            raise ValueError("seat_id must be non-empty")
        if isinstance(self.upright_deg, bool) or not math.isfinite(float(self.upright_deg)):
            raise ValueError(f"seat[{self.seat_id}].upright_deg must be finite")
        object.__setattr__(self, "upright_deg", wrap_deg_180(self.upright_deg))
        object.__setattr__(self, "rect", validate_normalized_rect(self.rect, field_name=f"seat[{self.seat_id}].rect"))

    def to_json(self) -> dict[str, Any]:
        return {
            "seatId": self.seat_id,
            "uprightDeg": round(self.upright_deg, 2),
            "rect": [round(v, 4) for v in self.rect],
        }


@dataclass(frozen=True)
class TableLayout:
    """Operator-supplied (or unset) physical table geometry and seat mapping."""

    layout: LayoutKind = "unset"
    table_roi: NormalizedRect | None = None
    exclude_rects: tuple[NormalizedRect, ...] = ()
    seats: tuple[SeatSpec, ...] = ()
    min_roi_area_frac: float = 0.0
    center_band_frac: float = DEFAULT_CENTER_BAND_FRAC

    def __post_init__(self) -> None:
        validate_table_layout(self.layout)
        if self.table_roi is not None:
            object.__setattr__(self, "table_roi", validate_normalized_rect(self.table_roi, field_name="table_roi"))
        validated_excl = tuple(
            validate_normalized_rect(r, field_name=f"exclude_rects[{i}]")
            for i, r in enumerate(self.exclude_rects)
        )
        object.__setattr__(self, "exclude_rects", validated_excl)
        if not (0.0 <= self.min_roi_area_frac <= 1.0):
            raise ValueError(f"min_roi_area_frac must be in [0, 1], got {self.min_roi_area_frac}")
        if not (0.0 <= self.center_band_frac < 0.8):
            raise ValueError(f"center_band_frac must be in [0, 0.8), got {self.center_band_frac}")

    @classmethod
    def preset(
        cls,
        layout: LayoutKind,
        *,
        table_roi: NormalizedRect | None = None,
        exclude_rects: Sequence[NormalizedRect] = (),
        center_band_frac: float = DEFAULT_CENTER_BAND_FRAC,
        solo_upright_deg: float = 0.0,
        min_roi_area_frac: float = 0.0,
    ) -> TableLayout:
        """Build a standard ``2p_lr``, ``2p_lr_upright``, ``2p_tb``, ``solo``, or ``unset`` layout over ``table_roi``."""
        validate_table_layout(layout)
        if not (0.0 <= center_band_frac < 0.8):
            raise ValueError(f"center_band_frac must be in [0, 0.8), got {center_band_frac}")
        roi = validate_normalized_rect(table_roi, field_name="table_roi") if table_roi is not None else None
        rx, ry, rw, rh = roi if roi is not None else (0.0, 0.0, 1.0, 1.0)
        half_band = 0.5 * center_band_frac
        if layout == "2p_lr":
            side_w = rw * (0.5 - half_band)
            seats: tuple[SeatSpec, ...] = (
                SeatSpec("A", 90.0, (rx, ry, side_w, rh)),
                SeatSpec("B", -90.0, (rx + rw * (0.5 + half_band), ry, side_w, rh)),
            )
        elif layout == "2p_lr_upright":
            side_w = rw * (0.5 - half_band)
            seats = (
                SeatSpec("A", 0.0, (rx, ry, side_w, rh)),
                SeatSpec("B", 0.0, (rx + rw * (0.5 + half_band), ry, side_w, rh)),
            )
        elif layout == "2p_tb":
            side_h = rh * (0.5 - half_band)
            seats = (
                SeatSpec("A", 180.0, (rx, ry, rw, side_h)),
                SeatSpec("B", 0.0, (rx, ry + rh * (0.5 + half_band), rw, side_h)),
            )
        elif layout == "solo":
            seats = (SeatSpec("A", solo_upright_deg, (rx, ry, rw, rh)),)
        elif layout == "unset":
            seats = ()
        else:
            raise ValueError(f"preset() does not define default seats for layout {layout!r}; pass seats explicitly")
        return cls(
            layout=layout,
            table_roi=roi,
            exclude_rects=tuple(exclude_rects),
            seats=seats,
            min_roi_area_frac=min_roi_area_frac,
            center_band_frac=center_band_frac,
        )

    def seat_for(self, nx: float, ny: float) -> SeatSpec | None:
        """Return the seat containing normalized ``(nx, ny)``, or ``None`` if unassigned."""
        for seat in self.seats:
            if point_in_rect(nx, ny, seat.rect):
                return seat
        return None

    def to_json(self) -> dict[str, Any]:
        return {
            "layout": self.layout,
            "tableRoi": [round(v, 4) for v in self.table_roi] if self.table_roi is not None else None,
            "excludeRects": [[round(v, 4) for v in r] for r in self.exclude_rects],
            "minRoiAreaFrac": round(self.min_roi_area_frac, 4),
            "centerBandFrac": round(self.center_band_frac, 4),
            "seats": [s.to_json() for s in self.seats],
        }


@dataclass(frozen=True)
class LayoutSuggestion:
    """Read-only layout suggestion computed from settled non-HUD tracks."""

    layout: Literal["2p_lr", "2p_tb"]
    overall_purity: float
    side_a_purity: float
    side_b_purity: float
    side_a_voters: int
    side_b_voters: int
    competing_purity: float
    margin_pp: float
    hand_border_cue: Literal["2p_lr", "2p_tb", "mixed"] | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "layout": self.layout,
            "overallPurity": round(self.overall_purity, 4),
            "sideAPurity": round(self.side_a_purity, 4),
            "sideBPurity": round(self.side_b_purity, 4),
            "sideAVoters": self.side_a_voters,
            "sideBVoters": self.side_b_voters,
            "competingPurity": round(self.competing_purity, 4),
            "marginPp": round(self.margin_pp, 2),
            "handBorderCue": self.hand_border_cue,
        }


@dataclass(frozen=True)
class TableStateConfig:
    """Tunable parameters for ``TableStateV2``."""

    session_id: str = "session-1"
    tap_fold_deg: float = DEFAULT_TAP_FOLD_DEG
    untap_fold_deg: float = DEFAULT_UNTAP_FOLD_DEG
    angle_agree_deg: float = DEFAULT_ANGLE_AGREE_DEG
    settle_frames_needed: int = DEFAULT_SETTLE_FRAMES
    move_dist_short_edges: float = DEFAULT_MOVE_DIST_SHORT_EDGES
    move_agree_short_edges: float = DEFAULT_MOVE_AGREE_SHORT_EDGES
    hud_border_frac: float = DEFAULT_HUD_BORDER_FRAC
    hud_border_area_mult: float = DEFAULT_HUD_BORDER_AREA_MULT
    hud_global_area_mult: float = DEFAULT_HUD_GLOBAL_AREA_MULT
    hud_min_tracks: int = DEFAULT_HUD_MIN_TRACKS
    reid_enabled: bool = True
    reid_max_age_sec: float = DEFAULT_REID_MAX_AGE_SEC
    reid_max_retired: int = DEFAULT_REID_MAX_RETIRED
    hand_proximity_margin: float = DEFAULT_HAND_PROXIMITY_MARGIN
    hand_proximity_window_sec: float = DEFAULT_HAND_PROXIMITY_WINDOW_SEC
    discard_spot_radius_short_edges: float = DEFAULT_DISCARD_SPOT_RADIUS_SHORT_EDGES
    discard_min_replacements: int = DEFAULT_DISCARD_MIN_REPLACEMENTS
    discard_confirm_window_sec: float = DEFAULT_DISCARD_CONFIRM_WINDOW_SEC
    discard_stale_sec: float = DEFAULT_DISCARD_STALE_SEC
    emit_snapshots: bool = True

    def __post_init__(self) -> None:
        if not self.session_id:
            raise ValueError("session_id must be non-empty")
        for fname in (
            "tap_fold_deg",
            "untap_fold_deg",
            "angle_agree_deg",
            "move_dist_short_edges",
            "move_agree_short_edges",
            "hud_border_frac",
            "hud_border_area_mult",
            "hud_global_area_mult",
            "reid_max_age_sec",
            "hand_proximity_margin",
            "hand_proximity_window_sec",
            "discard_spot_radius_short_edges",
            "discard_confirm_window_sec",
            "discard_stale_sec",
        ):
            val = getattr(self, fname)
            if isinstance(val, bool) or not math.isfinite(float(val)):
                raise ValueError(f"{fname} must be finite, got {val!r}")
        if not isinstance(self.reid_enabled, bool):
            raise ValueError(f"reid_enabled must be a bool, got {self.reid_enabled!r}")
        if not (0.0 <= self.untap_fold_deg < self.tap_fold_deg <= 90.0):
            raise ValueError("must satisfy 0 <= untap_fold_deg < tap_fold_deg <= 90")
        if self.settle_frames_needed < 2:
            raise ValueError(f"settle_frames_needed must be >= 2, got {self.settle_frames_needed}")
        if self.angle_agree_deg <= 0.0:
            raise ValueError(f"angle_agree_deg must be > 0, got {self.angle_agree_deg}")
        if self.move_dist_short_edges <= 0.0:
            raise ValueError(f"move_dist_short_edges must be > 0, got {self.move_dist_short_edges}")
        if self.move_agree_short_edges <= 0.0:
            raise ValueError(f"move_agree_short_edges must be > 0, got {self.move_agree_short_edges}")
        if not (0.0 <= self.hud_border_frac < 0.5):
            raise ValueError(f"hud_border_frac must be in [0, 0.5), got {self.hud_border_frac}")
        if self.hud_border_area_mult <= 1.0 or self.hud_global_area_mult <= 1.0:
            raise ValueError("HUD area multipliers must be > 1.0")
        if self.hud_min_tracks < 1:
            raise ValueError(f"hud_min_tracks must be >= 1, got {self.hud_min_tracks}")
        if self.reid_max_age_sec < 0.0:
            raise ValueError(f"reid_max_age_sec must be >= 0, got {self.reid_max_age_sec}")
        if (
            isinstance(self.reid_max_retired, bool)
            or not isinstance(self.reid_max_retired, int)
            or self.reid_max_retired < 0
        ):
            raise ValueError(f"reid_max_retired must be an int >= 0, got {self.reid_max_retired!r}")
        if not (0.0 <= self.hand_proximity_margin <= 0.5):
            raise ValueError(f"hand_proximity_margin must be in [0, 0.5], got {self.hand_proximity_margin}")
        if self.hand_proximity_window_sec < 0.0:
            raise ValueError(f"hand_proximity_window_sec must be >= 0, got {self.hand_proximity_window_sec}")
        if self.discard_spot_radius_short_edges <= 0.0:
            raise ValueError(
                f"discard_spot_radius_short_edges must be > 0, got {self.discard_spot_radius_short_edges}"
            )
        if (
            isinstance(self.discard_min_replacements, bool)
            or not isinstance(self.discard_min_replacements, int)
            or self.discard_min_replacements < 2
        ):
            raise ValueError(f"discard_min_replacements must be an int >= 2, got {self.discard_min_replacements!r}")
        if self.discard_confirm_window_sec <= 0.0:
            raise ValueError(
                f"discard_confirm_window_sec must be > 0, got {self.discard_confirm_window_sec}"
            )
        if self.discard_stale_sec <= 0.0:
            raise ValueError(f"discard_stale_sec must be > 0, got {self.discard_stale_sec}")


@dataclass(frozen=True)
class CardStateV2:
    """Deterministic per-instance tabletop state projection emitted by ``TableStateV2``."""

    instance_id: str
    track_id: str
    card_id: str
    name: str
    identity: str
    board_state: BoardTrackState
    center: tuple[float, float]
    box: NormalizedRect
    quad: tuple[tuple[float, float], ...] | None
    angle_deg: float | None
    relative_angle_deg: float | None
    pose: PoseKind
    tapped: bool | None
    seat: str | None
    settled: bool
    held: bool
    suspect_overlay: bool
    confidence: float
    entered_t_ms: int
    last_seen_t_ms: int

    def to_json(self) -> dict[str, Any]:
        return {
            "instanceId": self.instance_id,
            "trackId": self.track_id,
            "cardId": self.card_id,
            "name": self.name,
            "identity": self.identity,
            "boardState": self.board_state,
            "center": [round(self.center[0], 4), round(self.center[1], 4)],
            "box": [round(v, 4) for v in self.box],
            "quad": (
                [[round(p[0], 4), round(p[1], 4)] for p in self.quad]
                if self.quad is not None
                else None
            ),
            "angleDeg": round(self.angle_deg, 2) if self.angle_deg is not None else None,
            "relativeAngleDeg": round(self.relative_angle_deg, 2) if self.relative_angle_deg is not None else None,
            "pose": self.pose,
            "tapped": self.tapped,
            "seat": self.seat,
            "settled": self.settled,
            "held": self.held,
            "suspectOverlay": self.suspect_overlay,
            "confidence": round(self.confidence, 4),
            "enteredTMs": self.entered_t_ms,
            "lastSeenTMs": self.last_seen_t_ms,
        }


@dataclass(frozen=True)
class TableEventV2:
    """Version-2 deterministic tabletop event envelope (media-clock ``t_ms``, zero wall clock)."""

    session_id: str
    epoch: int
    seq: int
    frame: int
    t_ms: int
    kind: TableEventKind
    payload: dict[str, Any]
    schema_version: int = TABLE_EVENT_SCHEMA_VERSION

    def to_json(self) -> dict[str, Any]:
        return {
            "schemaVersion": self.schema_version,
            "sessionId": self.session_id,
            "epoch": self.epoch,
            "seq": self.seq,
            "frame": self.frame,
            "tMs": self.t_ms,
            "kind": self.kind,
            "payload": self.payload,
        }

    def to_jsonl(self) -> str:
        return json.dumps(self.to_json(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def events_to_jsonl(events: Sequence[TableEventV2]) -> str:
    """Serialize a sequence of ``TableEventV2`` records as canonical sorted-key JSONL."""
    if not events:
        return ""
    return "\n".join(ev.to_jsonl() for ev in events) + "\n"


@dataclass(frozen=True)
class TableStepResult:
    """Output of a single causal ``TableStateV2.step`` call."""

    frame: int
    t_ms: int
    epoch: int
    layout: TableLayout
    cards: tuple[CardStateV2, ...]
    events: tuple[TableEventV2, ...]
    hands: tuple[NormalizedRect, ...] = ()


def _hand_border_cue(
    hands: Sequence[NormalizedRect | Sequence[Sequence[float]]],
    edge_band: float = 0.08,
) -> Literal["2p_lr", "2p_tb", "mixed"] | None:
    lr_votes = 0
    tb_votes = 0
    for h in hands:
        if len(h) != 4:
            continue
        first = h[0]
        if isinstance(first, (list, tuple)):
            xs = [float(p[0]) for p in h]  # type: ignore[index]
            ys = [float(p[1]) for p in h]  # type: ignore[index]
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
        else:
            x0, y0, hw, hh = (float(v) for v in h)  # type: ignore[arg-type]
            x1, y1 = x0 + hw, y0 + hh
        touches_lr = x0 <= edge_band or x1 >= (1.0 - edge_band)
        touches_tb = y0 <= edge_band or y1 >= (1.0 - edge_band)
        if touches_lr and not touches_tb:
            lr_votes += 1
        elif touches_tb and not touches_lr:
            tb_votes += 1
    if lr_votes == 0 and tb_votes == 0:
        return None
    if lr_votes > tb_votes:
        return "2p_lr"
    if tb_votes > lr_votes:
        return "2p_tb"
    return "mixed"


def suggest_layout(
    tracks: Sequence[CardStateV2],
    hands: Sequence[NormalizedRect | Sequence[Sequence[float]]] = (),
    *,
    center_band_frac: float = DEFAULT_CENTER_BAND_FRAC,
    angle_tol_deg: float = 35.0,
    min_voters_per_side: int = 3,
    min_overall_purity: float = 0.85,
    min_side_purity: float = 0.75,
    min_lead_pp: float = 20.0,
) -> LayoutSuggestion | None:
    """Suggest ``2p_lr`` or ``2p_tb`` when settled non-HUD voters meet strict purity margins.

    Suggestion-only: callers decide whether to apply the result. Returns ``None`` on
    low-voter, rested-heavy, or ambiguous boards.
    """
    unique: dict[str, CardStateV2] = {}
    for tr in tracks:
        if not tr.settled or tr.angle_deg is None or tr.suspect_overlay:
            continue
        unique.setdefault(tr.instance_id, tr)
    voters = list(unique.values())
    if not voters:
        return None

    half_band = 0.5 * center_band_frac
    left = [t for t in voters if t.center[0] < (0.5 - half_band)]
    right = [t for t in voters if t.center[0] > (0.5 + half_band)]
    top = [t for t in voters if t.center[1] < (0.5 - half_band)]
    bottom = [t for t in voters if t.center[1] > (0.5 + half_band)]

    l_ok = sum(1 for t in left if circular_diff_deg(t.angle_deg or 0.0, 90.0) <= angle_tol_deg)
    r_ok = sum(1 for t in right if circular_diff_deg(t.angle_deg or 0.0, -90.0) <= angle_tol_deg)
    t_ok = sum(1 for t in top if circular_diff_deg(t.angle_deg or 0.0, 180.0) <= angle_tol_deg)
    b_ok = sum(1 for t in bottom if circular_diff_deg(t.angle_deg or 0.0, 0.0) <= angle_tol_deg)

    lr_total = len(left) + len(right)
    tb_total = len(top) + len(bottom)
    lr_overall = (l_ok + r_ok) / lr_total if lr_total > 0 else 0.0
    tb_overall = (t_ok + b_ok) / tb_total if tb_total > 0 else 0.0

    hand_cue = _hand_border_cue(hands)
    candidates: list[LayoutSuggestion] = []

    if len(left) >= min_voters_per_side and len(right) >= min_voters_per_side:
        lp = l_ok / len(left)
        rp = r_ok / len(right)
        lead_pp = (lr_overall - tb_overall) * 100.0
        if lr_overall >= min_overall_purity and lp >= min_side_purity and rp >= min_side_purity and lead_pp >= min_lead_pp:
            candidates.append(
                LayoutSuggestion(
                    layout="2p_lr",
                    overall_purity=lr_overall,
                    side_a_purity=lp,
                    side_b_purity=rp,
                    side_a_voters=len(left),
                    side_b_voters=len(right),
                    competing_purity=tb_overall,
                    margin_pp=lead_pp,
                    hand_border_cue=hand_cue,
                )
            )

    if len(top) >= min_voters_per_side and len(bottom) >= min_voters_per_side:
        tp = t_ok / len(top)
        bp = b_ok / len(bottom)
        lead_pp = (tb_overall - lr_overall) * 100.0
        if tb_overall >= min_overall_purity and tp >= min_side_purity and bp >= min_side_purity and lead_pp >= min_lead_pp:
            candidates.append(
                LayoutSuggestion(
                    layout="2p_tb",
                    overall_purity=tb_overall,
                    side_a_purity=tp,
                    side_b_purity=bp,
                    side_a_voters=len(top),
                    side_b_voters=len(bottom),
                    competing_purity=lr_overall,
                    margin_pp=lead_pp,
                    hand_border_cue=hand_cue,
                )
            )

    if len(candidates) != 1:
        return None
    return candidates[0]


@dataclass
class _InstanceState:
    instance_id: str
    track_id: str
    card_id: str
    name: str
    identity: str
    entered_t_ms: int
    last_seen_t_ms: int
    entered_emitted: bool = False
    angle_deg: float | None = None
    relative_angle_deg: float | None = None
    pose: PoseKind = "unknown"
    tapped: bool | None = None
    seat: str | None = None
    settled: bool = False
    held: bool = False
    suspect_overlay: bool = False
    pending_angles: list[float] = field(default_factory=list)
    pending_pose: PoseKind | None = None
    pending_pose_streak: int = 0
    anchor_center_px: tuple[float, float] | None = None
    anchor_center_norm: tuple[float, float] | None = None
    anchor_short_edge_px: float = 0.0
    anchor_seat: str | None = None
    pending_move_centers_px: list[tuple[float, float]] = field(default_factory=list)
    last_short_edge_px: float = 0.0
    last_hand_near_t_ms: int | None = None
    last_card_state: CardStateV2 | None = None


@dataclass(frozen=True)
class _RetiredTrackRecord:
    instance_id: str
    track_id: str
    card_id: str
    seat: str | None
    box: NormalizedRect
    center: tuple[float, float]
    short_edge_px: float
    removed_at_ms: int


@dataclass
class _DiscardSpot:
    center: tuple[float, float]
    short_px: float
    card_ids: set[str]
    confirmed: bool
    last_t_ms: int


class TableStateV2:
    """Deterministic causal reducer producing ``TableEventV2`` from ``BoardStepResult``.

    Cross-track re-ID runs once when a newly confirmed track first enters, matching
    unambiguously against eligible retired records within ``reid_max_age_sec``.
    """

    def __init__(
        self,
        layout: TableLayout | None = None,
        *,
        config: TableStateConfig | None = None,
    ) -> None:
        self.config = config or TableStateConfig()
        self._layout: TableLayout = layout if layout is not None else TableLayout.preset("unset")
        self._epoch = 1
        self._seq = 0
        self._next_instance_num = 0
        self._frame_count = 0
        self._last_t_ms = 0
        self._layout_emitted = False
        self._instances: dict[str, _InstanceState] = {}
        self._retired: list[_RetiredTrackRecord] = []
        self._discard_spots: list[_DiscardSpot] = []
        self._current_cards: tuple[CardStateV2, ...] = ()
        self._recent_hands: tuple[NormalizedRect, ...] = ()

    @property
    def layout(self) -> TableLayout:
        return self._layout

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def seq(self) -> int:
        return self._seq

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def cards(self) -> tuple[CardStateV2, ...]:
        return self._current_cards

    def _emit(self, kind: TableEventKind, payload: dict[str, Any], *, frame: int, t_ms: int) -> TableEventV2:
        self._seq += 1
        return TableEventV2(
            session_id=self.config.session_id,
            epoch=self._epoch,
            seq=self._seq,
            frame=frame,
            t_ms=t_ms,
            kind=kind,
            payload=payload,
        )

    def _alloc_instance_id(self) -> str:
        self._next_instance_num += 1
        return f"{self._epoch}:{self._next_instance_num}"

    def _admit_track(self, snap: TrackSnapshot, fw: float, fh: float) -> bool:
        use_settled = snap.state in ("OCCLUDED_BY", "MISSING", "MOVING")
        ref_box = snap.settled_box if (use_settled and snap.settled_box[2] > 0.0 and snap.settled_box[3] > 0.0) else snap.box
        ref_quad = snap.settled_quad if (use_settled and snap.settled_quad is not None) else snap.quad
        cx_px, cy_px = _center_px(ref_box, ref_quad)
        nx = cx_px / fw
        ny = cy_px / fh
        for ex in self._layout.exclude_rects:
            if point_in_rect(nx, ny, ex):
                return False
        if self._layout.table_roi is None:
            return True
        if not point_in_rect(nx, ny, self._layout.table_roi):
            return False
        if self._layout.min_roi_area_frac > 0.0:
            cov = _rect_cover_frac(ref_quad, ref_box, self._layout.table_roi, fw, fh)
            if cov < self._layout.min_roi_area_frac:
                return False
        return True

    def _compute_overlay_flags(
        self,
        admitted: Sequence[TrackSnapshot],
        fw: float,
        fh: float,
    ) -> dict[str, bool]:
        if self._layout.table_roi is not None or len(admitted) < self.config.hud_min_tracks:
            return {s.track_id: False for s in admitted}
        areas: list[float] = []
        per_track: list[tuple[str, float, float, float]] = []
        for s in admitted:
            ref_box = s.settled_box if (s.settled_box[2] > 0.0 and s.settled_box[3] > 0.0) else s.box
            ref_quad = s.settled_quad if s.settled_quad is not None else s.quad
            area = _quad_area_norm(ref_quad, ref_box, fw, fh)
            cx_px, cy_px = _center_px(ref_box, ref_quad)
            areas.append(area)
            per_track.append((s.track_id, area, cx_px / fw, cy_px / fh))
        areas.sort()
        mid = len(areas) // 2
        median_area = areas[mid] if (len(areas) % 2 == 1) else 0.5 * (areas[mid - 1] + areas[mid])
        if median_area <= 1e-9:
            return {s.track_id: False for s in admitted}
        bf = self.config.hud_border_frac
        flags: dict[str, bool] = {}
        for tid, area, nx, ny in per_track:
            in_border = nx < bf or nx > (1.0 - bf) or ny < bf or ny > (1.0 - bf)
            flags[tid] = (
                (area > self.config.hud_border_area_mult * median_area and in_border)
                or (area > self.config.hud_global_area_mult * median_area)
            )
        return flags

    def _reset_pose_for_layout_change(self) -> None:
        for inst in self._instances.values():
            inst.relative_angle_deg = None
            inst.pose = "unknown"
            inst.tapped = None
            inst.seat = None
            inst.settled = False
            inst.pending_angles.clear()
            inst.pending_pose = None
            inst.pending_pose_streak = 0
            inst.anchor_seat = None
            inst.pending_move_centers_px.clear()

    def _card_in_layout(self, card: CardStateV2) -> bool:
        nx, ny = card.center
        for ex in self._layout.exclude_rects:
            if point_in_rect(nx, ny, ex):
                return False
        if self._layout.table_roi is not None and not point_in_rect(nx, ny, self._layout.table_roi):
            return False
        return True

    def _refresh_current_cards_for_layout(self) -> None:
        refreshed: list[CardStateV2] = []
        for inst in self._instances.values():
            last = inst.last_card_state
            if last is None:
                continue
            reset_card = dataclasses.replace(
                last,
                relative_angle_deg=None,
                pose="unknown",
                tapped=None,
                seat=None,
                settled=False,
            )
            inst.last_card_state = reset_card
            if self._card_in_layout(reset_card):
                refreshed.append(reset_card)
        refreshed.sort(key=lambda c: _instance_sort_key(c.instance_id))
        self._current_cards = tuple(refreshed)

    def _prune_retired(self, t_ms: int) -> None:
        max_age_ms = int(round(self.config.reid_max_age_sec * 1000.0))
        if not self.config.reid_enabled or max_age_ms <= 0 or self.config.reid_max_retired <= 0:
            self._retired.clear()
            return
        self._retired = [
            rec for rec in self._retired if 0 <= (t_ms - rec.removed_at_ms) <= max_age_ms
        ]
        if len(self._retired) > self.config.reid_max_retired:
            self._retired.sort(key=lambda r: (r.removed_at_ms, _instance_sort_key(r.instance_id)))
            self._retired = self._retired[-self.config.reid_max_retired :]

    def _prune_discard_spots(self, t_ms: int) -> None:
        confirm_window_ms = int(round(self.config.discard_confirm_window_sec * 1000.0))
        stale_ms = int(round(self.config.discard_stale_sec * 1000.0))
        kept: list[_DiscardSpot] = []
        for spot in self._discard_spots:
            age_ms = t_ms - spot.last_t_ms
            limit_ms = stale_ms if spot.confirmed else confirm_window_ms
            if 0 <= age_ms <= limit_ms:
                kept.append(spot)
        self._discard_spots = kept

    def _record_discard_replacement(
        self,
        card_id: str,
        center: tuple[float, float],
        short_px: float,
        fw: float,
        fh: float,
        t_ms: int,
    ) -> bool:
        best_spot: _DiscardSpot | None = None
        best_dist = float("inf")
        for spot in self._discard_spots:
            ref_short = 0.5 * (spot.short_px + short_px)
            dist = _pixel_dist_short(center, spot.center, fw, fh, ref_short)
            if dist <= self.config.discard_spot_radius_short_edges and dist < best_dist:
                best_dist = dist
                best_spot = spot
        if best_spot is not None:
            if len(best_spot.card_ids) < _MAX_DISCARD_SPOT_CARDS:
                best_spot.card_ids.add(card_id)
            best_spot.last_t_ms = t_ms
            if len(best_spot.card_ids) >= self.config.discard_min_replacements:
                best_spot.confirmed = True
            return best_spot.confirmed
        spot = _DiscardSpot(
            center=center,
            short_px=short_px,
            card_ids={card_id},
            confirmed=False,
            last_t_ms=t_ms,
        )
        if len(self._discard_spots) >= _MAX_DISCARD_SPOTS:
            evict_idx = min(
                range(len(self._discard_spots)),
                key=lambda i: (1 if self._discard_spots[i].confirmed else 0, self._discard_spots[i].last_t_ms),
            )
            self._discard_spots.pop(evict_idx)
        self._discard_spots.append(spot)
        return False

    def _is_discard_spot(
        self,
        center: tuple[float, float],
        short_px: float,
        fw: float,
        fh: float,
    ) -> bool:
        for spot in self._discard_spots:
            if not spot.confirmed:
                continue
            ref_short = 0.5 * (spot.short_px + short_px)
            if _pixel_dist_short(center, spot.center, fw, fh, ref_short) <= self.config.discard_spot_radius_short_edges:
                return True
        return False

    def _match_relinks(
        self,
        new_snaps: Sequence[TrackSnapshot],
        fw: float,
        fh: float,
        t_ms: int,
    ) -> dict[str, _RetiredTrackRecord]:
        if not self.config.reid_enabled or not new_snaps or not self._retired:
            return {}
        live_instance_ids = {inst.instance_id for inst in self._instances.values()}
        retired_by_cid: dict[str, list[_RetiredTrackRecord]] = {}
        for rec in self._retired:
            if rec.instance_id in live_instance_ids:
                continue
            retired_by_cid.setdefault(rec.card_id, []).append(rec)

        proposed: dict[str, _RetiredTrackRecord] = {}
        claim_counts: dict[str, int] = {}
        for snap in new_snaps:
            assert snap.locked_card_id is not None
            cands = retired_by_cid.get(snap.locked_card_id)
            if not cands:
                continue
            if len(cands) == 1:
                pick = cands[0]
            else:
                cx_px, cy_px = _center_px(snap.box, snap.quad)
                to_center = (_clamp01(cx_px / fw), _clamp01(cy_px / fh))
                ranked = sorted(
                    (
                        (
                            math.hypot(to_center[0] - r.center[0], to_center[1] - r.center[1]),
                            t_ms - r.removed_at_ms,
                            _instance_sort_key(r.instance_id),
                            r,
                        )
                        for r in cands
                    ),
                    key=lambda item: (item[0], item[1], item[2]),
                )
                d_best, _, _, best_rec = ranked[0]
                d_second = ranked[1][0]
                if not (
                    d_best <= d_second * _REID_DISAMBIG_RATIO
                    and (d_second - d_best) >= _REID_DISAMBIG_MIN_MARGIN_NORM
                ):
                    continue
                pick = best_rec
            proposed[snap.track_id] = pick
            claim_counts[pick.instance_id] = claim_counts.get(pick.instance_id, 0) + 1

        matched = {tid: rec for tid, rec in proposed.items() if claim_counts.get(rec.instance_id, 0) == 1}
        if matched:
            consumed_ids = {rec.instance_id for rec in matched.values()}
            self._retired = [rec for rec in self._retired if rec.instance_id not in consumed_ids]
        return matched

    def set_layout(self, layout: TableLayout, *, t_sec: float | None = None) -> TableEventV2:
        """Update the active table layout; increments ``epoch`` when the layout changes."""
        t_ms = self._last_t_ms if t_sec is None else int(round(float(t_sec) * 1000.0))
        if layout != self._layout:
            self._epoch += 1
            self._layout = layout
            self._retired.clear()
            self._discard_spots.clear()
            self._reset_pose_for_layout_change()
            self._refresh_current_cards_for_layout()
        self._layout_emitted = True
        return self._emit(
            "table.layout",
            {"layout": self._layout.to_json()},
            frame=self._frame_count,
            t_ms=t_ms,
        )

    def reset(self, *, t_sec: float | None = None, reason: str = "reset") -> tuple[TableEventV2, ...]:
        """Retire all active instances, advance ``epoch`` (never resetting counters), and emit ``table.reset``."""
        t_ms = self._last_t_ms if t_sec is None else int(round(float(t_sec) * 1000.0))
        events: list[TableEventV2] = []
        entered_insts = sorted(
            (inst for inst in self._instances.values() if inst.entered_emitted),
            key=lambda i: _instance_sort_key(i.instance_id),
        )
        for inst in entered_insts:
            events.append(
                self._emit(
                    "card.left",
                    {
                        "instanceId": inst.instance_id,
                        "trackId": inst.track_id,
                        "cardId": inst.card_id,
                        "name": inst.name,
                        "reason": reason,
                    },
                    frame=self._frame_count,
                    t_ms=t_ms,
                )
            )
        self._instances.clear()
        self._retired.clear()
        self._discard_spots.clear()
        self._recent_hands = ()
        self._current_cards = ()
        self._epoch += 1
        events.append(
            self._emit(
                "table.reset",
                {"reason": reason, "newEpoch": self._epoch},
                frame=self._frame_count,
                t_ms=t_ms,
            )
        )
        return tuple(events)

    def suggest_layout(
        self,
        *,
        hands: Sequence[NormalizedRect | Sequence[Sequence[float]]] = (),
    ) -> LayoutSuggestion | None:
        """Return a read-only layout suggestion from current settled non-HUD cards."""
        return suggest_layout(
            self._current_cards,
            hands=hands if hands else self._recent_hands,
            center_band_frac=self._layout.center_band_frac,
        )

    def _clear_pending(self, inst: _InstanceState) -> None:
        inst.pending_angles.clear()
        inst.pending_pose = None
        inst.pending_pose_streak = 0
        inst.pending_move_centers_px.clear()

    def _card_state_from_snap(
        self,
        inst: _InstanceState,
        snap: TrackSnapshot,
        fw: float,
        fh: float,
    ) -> CardStateV2:
        bx, by, bw, bh = snap.box
        nbox: NormalizedRect = (
            _clamp01(bx / fw),
            _clamp01(by / fh),
            _clamp01(bw / fw),
            _clamp01(bh / fh),
        )
        nquad = (
            tuple((_clamp01(float(x) / fw), _clamp01(float(y) / fh)) for x, y in snap.quad)
            if snap.quad is not None
            else None
        )
        cx_px, cy_px = _center_px(snap.box, snap.quad)
        center = (_clamp01(cx_px / fw), _clamp01(cy_px / fh))
        return CardStateV2(
            instance_id=inst.instance_id,
            track_id=inst.track_id,
            card_id=inst.card_id,
            name=inst.name,
            identity=inst.identity,
            board_state=snap.state,
            center=center,
            box=nbox,
            quad=nquad,
            angle_deg=inst.angle_deg,
            relative_angle_deg=inst.relative_angle_deg,
            pose=inst.pose,
            tapped=inst.tapped,
            seat=inst.seat,
            settled=inst.settled,
            held=inst.held,
            suspect_overlay=inst.suspect_overlay,
            confidence=float(snap.lock_confidence),
            entered_t_ms=inst.entered_t_ms,
            last_seen_t_ms=inst.last_seen_t_ms,
        )

    def step(
        self,
        board_step: BoardStepResult,
        *,
        frame_size: tuple[int, int],
        hands: Sequence[NormalizedRect] = (),
        emit_snapshot: bool | None = None,
    ) -> TableStepResult:
        """Advance the causal state machine by one ``BoardStepResult`` frame."""
        fw = float(max(1, int(frame_size[0])))
        fh = float(max(1, int(frame_size[1])))
        frame = int(board_step.frame_index)
        t_ms = int(round(float(board_step.t_sec) * 1000.0))
        self._last_t_ms = t_ms
        self._frame_count = frame + 1
        self._recent_hands = tuple(hands)
        want_snap = self.config.emit_snapshots if emit_snapshot is None else bool(emit_snapshot)

        # Deterministic category buckets, each sorted by numeric instance_id suffix before emission.
        prelude_events: list[TableEventV2] = []
        left_bucket: list[tuple[int, dict[str, Any]]] = []
        ident_bucket: list[tuple[int, dict[str, Any]]] = []
        entered_bucket: list[tuple[int, dict[str, Any]]] = []
        moved_bucket: list[tuple[int, dict[str, Any]]] = []
        turned_bucket: list[tuple[int, dict[str, Any]]] = []

        if board_step.discontinuity:
            entered_insts = sorted(
                (inst for inst in self._instances.values() if inst.entered_emitted),
                key=lambda i: _instance_sort_key(i.instance_id),
            )
            for inst in entered_insts:
                prelude_events.append(
                    self._emit(
                        "card.left",
                        {
                            "instanceId": inst.instance_id,
                            "trackId": inst.track_id,
                            "cardId": inst.card_id,
                            "name": inst.name,
                            "reason": "discontinuity",
                        },
                        frame=frame,
                        t_ms=t_ms,
                    )
                )
            self._instances.clear()
            self._retired.clear()
            self._discard_spots.clear()
            self._epoch += 1
            prelude_events.append(
                self._emit(
                    "table.reset",
                    {"reason": "discontinuity", "newEpoch": self._epoch},
                    frame=frame,
                    t_ms=t_ms,
                )
            )

        if not self._layout_emitted:
            self._layout_emitted = True
            prelude_events.append(
                self._emit(
                    "table.layout",
                    {"layout": self._layout.to_json()},
                    frame=frame,
                    t_ms=t_ms,
                )
            )

        removed_reasons = {r.track_id: r.reason for r in board_step.removed_tracks}
        admitted_snaps: list[TrackSnapshot] = [s for s in board_step.tracks if self._admit_track(s, fw, fh)]
        admitted_by_tid = {s.track_id: s for s in admitted_snaps}
        confirmed_snaps: list[TrackSnapshot] = [
            s for s in admitted_snaps if s.confirmed and s.locked_card_id is not None
        ]
        confirmed_by_tid = {s.track_id: s for s in confirmed_snaps}
        all_by_tid = {s.track_id: s for s in board_step.tracks}
        overlay_flags = self._compute_overlay_flags(admitted_snaps, fw, fh)

        # Prune expired retired records and stale discard spots before processing departures/arrivals.
        self._prune_retired(t_ms)
        self._prune_discard_spots(t_ms)
        hand_margin = self.config.hand_proximity_margin
        hand_window_ms = int(round(self.config.hand_proximity_window_sec * 1000.0))
        max_age_ms = int(round(self.config.reid_max_age_sec * 1000.0))
        reid_pool_active = (
            self.config.reid_enabled and max_age_ms > 0 and self.config.reid_max_retired > 0
        )

        # Departures (removed by BoardGraph, flipped face-down/unconfirmed, or excluded by ROI).
        departing_tids = sorted(
            (tid for tid in self._instances if tid not in confirmed_by_tid),
            key=lambda tid: _instance_sort_key(self._instances[tid].instance_id),
        )
        for tid in departing_tids:
            inst = self._instances.pop(tid)
            if inst.entered_emitted:
                if tid in removed_reasons:
                    reason = removed_reasons[tid]
                elif tid in admitted_by_tid:
                    reason = "face_hidden"
                elif tid in all_by_tid:
                    reason = "roi_excluded"
                else:
                    reason = "clear"
                last_state = inst.last_card_state
                depart_payload: dict[str, Any] = {
                    "instanceId": inst.instance_id,
                    "trackId": inst.track_id,
                    "cardId": inst.card_id,
                    "name": inst.name,
                    "reason": reason,
                }
                if reason == "replaced" and last_state is not None:
                    short_px = inst.last_short_edge_px if inst.last_short_edge_px > 0.0 else (
                        inst.anchor_short_edge_px
                        if inst.anchor_short_edge_px > 0.0
                        else max(1e-6, min(last_state.box[2] * fw, last_state.box[3] * fh))
                    )
                    if self._record_discard_replacement(
                        inst.card_id, last_state.center, short_px, fw, fh, t_ms
                    ):
                        depart_payload["transition"] = "board_to_discard"
                elif reason in _REID_ELIGIBLE_REASONS and last_state is not None:
                    hand_near_dep = _box_near_any_hand(last_state.box, hands, hand_margin) or (
                        inst.last_hand_near_t_ms is not None
                        and 0 <= (t_ms - inst.last_hand_near_t_ms) <= hand_window_ms
                    )
                    if hand_near_dep:
                        depart_payload["transition"] = "hand_pickup"
                    if reid_pool_active:
                        short_px = inst.last_short_edge_px if inst.last_short_edge_px > 0.0 else (
                            inst.anchor_short_edge_px
                            if inst.anchor_short_edge_px > 0.0
                            else max(1e-6, min(last_state.box[2] * fw, last_state.box[3] * fh))
                        )
                        dep_seat = inst.seat
                        if dep_seat is None:
                            seat_spec = self._layout.seat_for(last_state.center[0], last_state.center[1])
                            dep_seat = seat_spec.seat_id if seat_spec is not None else None
                        self._retired.append(
                            _RetiredTrackRecord(
                                instance_id=inst.instance_id,
                                track_id=inst.track_id,
                                card_id=inst.card_id,
                                seat=dep_seat,
                                box=last_state.box,
                                center=last_state.center,
                                short_edge_px=short_px,
                                removed_at_ms=t_ms,
                            )
                        )
                        if len(self._retired) > self.config.reid_max_retired:
                            self._retired.sort(
                                key=lambda r: (r.removed_at_ms, _instance_sort_key(r.instance_id))
                            )
                            self._retired = self._retired[-self.config.reid_max_retired :]
                left_bucket.append((_instance_sort_key(inst.instance_id), depart_payload))

        # Match newly arrived confirmed tracks unambiguously against the retired pool.
        new_snaps = [s for s in confirmed_snaps if s.track_id not in self._instances]
        relink_matches = self._match_relinks(new_snaps, fw, fh, t_ms)

        settle_n = self.config.settle_frames_needed
        cards_list: list[CardStateV2] = []

        for snap in confirmed_snaps:
            ident = snap.locked_identity or snap.locked_card_id
            name = snap.locked_name or snap.locked_card_id
            is_new = False
            relink_rec: _RetiredTrackRecord | None = None
            inst = self._instances.get(snap.track_id)
            if inst is None:
                relink_rec = relink_matches.get(snap.track_id)
                inst = _InstanceState(
                    instance_id=self._alloc_instance_id(),
                    track_id=snap.track_id,
                    card_id=snap.locked_card_id,
                    name=name,
                    identity=ident,
                    entered_t_ms=t_ms,
                    last_seen_t_ms=t_ms,
                )
                self._instances[snap.track_id] = inst
                is_new = True
            else:
                if inst.card_id != snap.locked_card_id or inst.identity != ident:
                    prev_card_id = inst.card_id
                    prev_name = inst.name
                    prev_ident = inst.identity
                    inst.card_id = snap.locked_card_id
                    inst.name = name
                    inst.identity = ident
                    self._clear_pending(inst)
                    ident_bucket.append(
                        (
                            _instance_sort_key(inst.instance_id),
                            {
                                "instanceId": inst.instance_id,
                                "trackId": inst.track_id,
                                "fromCardId": prev_card_id,
                                "fromName": prev_name,
                                "fromIdentity": prev_ident,
                                "toCardId": inst.card_id,
                                "toName": inst.name,
                                "toIdentity": inst.identity,
                                "cardId": inst.card_id,
                                "name": inst.name,
                                "identity": inst.identity,
                                "confidence": round(float(snap.lock_confidence), 4),
                            },
                        )
                    )
                if snap.state in ("VISIBLE", "MOVING"):
                    inst.last_seen_t_ms = t_ms

            inst.suspect_overlay = overlay_flags.get(snap.track_id, False)

            clean_settled = (
                snap.state == "VISIBLE"
                and snap.confirmed
                and snap.locked_card_id is not None
                and snap.settled_quad is not None
                and snap.observed_look is not None
                and snap.observed_matches_lock
            )

            if not clean_settled:
                # Strictly freeze committed angle, relative angle, pose, tapped, seat, and move anchor.
                inst.settled = False
                inst.held = snap.state in ("MOVING", "OCCLUDED_BY", "MISSING") or not snap.observed_matches_lock
                self._clear_pending(inst)
            else:
                assert snap.settled_quad is not None and snap.observed_look is not None
                inst.held = False
                raw_angle = fold_angle_deg(snap.settled_quad, snap.observed_look)
                scx_px, scy_px = _center_px(snap.settled_box, snap.settled_quad)
                scx_norm = _clamp01(scx_px / fw)
                scy_norm = _clamp01(scy_px / fh)
                cur_short_px = _quad_short_edge_px(snap.settled_quad, snap.settled_box)
                seat_spec = self._layout.seat_for(scx_norm, scy_norm)
                cur_seat_id = seat_spec.seat_id if seat_spec is not None else None

                # Pending angle consensus within angle_agree_deg (circular mean).
                if inst.pending_angles:
                    pend_mean = circular_mean_deg(inst.pending_angles)
                    if circular_diff_deg(raw_angle, pend_mean) <= self.config.angle_agree_deg:
                        inst.pending_angles.append(raw_angle)
                    else:
                        inst.pending_angles = [raw_angle]
                else:
                    inst.pending_angles = [raw_angle]
                if len(inst.pending_angles) > settle_n:
                    inst.pending_angles = inst.pending_angles[-settle_n:]

                # Candidate folded pose with deadband hysteresis.
                if self._layout.layout == "unset":
                    cand_pose: PoseKind = "unknown"
                elif seat_spec is not None:
                    raw_rel = wrap_deg_180(raw_angle - seat_spec.upright_deg)
                    cand_pose = classify_folded_pose(
                        fold_relative_deg(raw_rel),
                        inst.pose,
                        tap_thresh=self.config.tap_fold_deg,
                        untap_thresh=self.config.untap_fold_deg,
                    )
                else:
                    axis: Literal["horizontal", "vertical"] = (
                        "horizontal" if self._layout.layout == "2p_lr" else "vertical"
                    )
                    cand_pose = classify_folded_pose(
                        axis_pose_fold_deg(raw_angle, axis),
                        inst.pose,
                        tap_thresh=self.config.tap_fold_deg,
                        untap_thresh=self.config.untap_fold_deg,
                    )

                if cand_pose == inst.pending_pose:
                    inst.pending_pose_streak += 1
                else:
                    inst.pending_pose = cand_pose
                    inst.pending_pose_streak = 1

                # Initialize move anchor on the first clean settled frame.
                ready_to_move = False
                if inst.anchor_center_px is None:
                    inst.anchor_center_px = (scx_px, scy_px)
                    inst.anchor_center_norm = (scx_norm, scy_norm)
                    inst.anchor_short_edge_px = cur_short_px
                    inst.anchor_seat = cur_seat_id
                    inst.pending_move_centers_px.clear()
                else:
                    anc_cx, anc_cy = inst.anchor_center_px
                    dist_short = math.hypot(scx_px - anc_cx, scy_px - anc_cy) / max(1e-6, inst.anchor_short_edge_px)
                    if dist_short >= self.config.move_dist_short_edges:
                        if inst.pending_move_centers_px:
                            pmx = sum(p[0] for p in inst.pending_move_centers_px) / len(inst.pending_move_centers_px)
                            pmy = sum(p[1] for p in inst.pending_move_centers_px) / len(inst.pending_move_centers_px)
                            if (
                                math.hypot(scx_px - pmx, scy_px - pmy) / max(1e-6, cur_short_px)
                                <= self.config.move_agree_short_edges
                            ):
                                inst.pending_move_centers_px.append((scx_px, scy_px))
                            else:
                                inst.pending_move_centers_px = [(scx_px, scy_px)]
                        else:
                            inst.pending_move_centers_px = [(scx_px, scy_px)]
                        if len(inst.pending_move_centers_px) > settle_n:
                            inst.pending_move_centers_px = inst.pending_move_centers_px[-settle_n:]
                        ready_to_move = len(inst.pending_move_centers_px) >= settle_n
                    else:
                        inst.pending_move_centers_px.clear()

                # Commit angle, move, and pose once settle_frames_needed consecutive clean frames agree
                # so card.moved.toSeat always matches the same frame's committed CardStateV2.seat.
                if len(inst.pending_angles) >= settle_n:
                    committed_angle = _round_norm_deg(circular_mean_deg(inst.pending_angles))
                    inst.angle_deg = committed_angle
                    inst.seat = cur_seat_id
                    inst.settled = True
                    if ready_to_move and inst.anchor_center_px is not None:
                        anc_cx, anc_cy = inst.anchor_center_px
                        mean_x = sum(p[0] for p in inst.pending_move_centers_px) / len(inst.pending_move_centers_px)
                        mean_y = sum(p[1] for p in inst.pending_move_centers_px) / len(inst.pending_move_centers_px)
                        mean_norm = (_clamp01(mean_x / fw), _clamp01(mean_y / fh))
                        final_dist = math.hypot(mean_x - anc_cx, mean_y - anc_cy) / max(
                            1e-6, inst.anchor_short_edge_px
                        )
                        from_seat = inst.anchor_seat
                        from_center = inst.anchor_center_norm or mean_norm
                        moved_seat = self._layout.seat_for(mean_norm[0], mean_norm[1])
                        to_seat = moved_seat.seat_id if moved_seat is not None else None
                        inst.seat = to_seat
                        move_payload: dict[str, Any] = {
                            "instanceId": inst.instance_id,
                            "trackId": inst.track_id,
                            "cardId": inst.card_id,
                            "name": inst.name,
                            "fromCenter": [round(from_center[0], 4), round(from_center[1], 4)],
                            "toCenter": [round(mean_norm[0], 4), round(mean_norm[1], 4)],
                            "fromSeat": from_seat,
                            "toSeat": to_seat,
                            "distShortEdges": round(final_dist, 3),
                            "transition": (
                                "board_to_discard"
                                if self._is_discard_spot(mean_norm, cur_short_px, fw, fh)
                                else "board_to_board"
                            ),
                        }
                        moved_bucket.append((_instance_sort_key(inst.instance_id), move_payload))
                        inst.anchor_center_px = (mean_x, mean_y)
                        inst.anchor_center_norm = mean_norm
                        inst.anchor_short_edge_px = cur_short_px
                        inst.anchor_seat = to_seat
                        inst.pending_move_centers_px.clear()
                    if inst.pending_pose_streak >= settle_n and inst.pending_pose is not None:
                        prev_pose = inst.pose
                        prev_tapped = inst.tapped
                        inst.pose = inst.pending_pose
                        if self._layout.layout == "unset":
                            inst.relative_angle_deg = None
                            inst.tapped = None
                        elif seat_spec is not None:
                            inst.relative_angle_deg = _round_norm_deg(
                                wrap_deg_180(committed_angle - seat_spec.upright_deg)
                            )
                            inst.tapped = (inst.pose == "sideways") if inst.pose != "unknown" else None
                        else:
                            inst.relative_angle_deg = None
                            inst.tapped = None
                        if prev_pose != "unknown" and inst.pose != "unknown" and inst.pose != prev_pose:
                            turned_bucket.append(
                                (
                                    _instance_sort_key(inst.instance_id),
                                    {
                                        "instanceId": inst.instance_id,
                                        "trackId": inst.track_id,
                                        "cardId": inst.card_id,
                                        "name": inst.name,
                                        "seat": inst.seat,
                                        "fromPose": prev_pose,
                                        "toPose": inst.pose,
                                        "fromTapped": prev_tapped,
                                        "toTapped": inst.tapped,
                                        "angleDeg": inst.angle_deg,
                                        "relativeAngleDeg": inst.relative_angle_deg,
                                    },
                                )
                            )
                    elif self._layout.layout == "unset" or seat_spec is None:
                        inst.relative_angle_deg = None
                        inst.tapped = None
                else:
                    inst.settled = False

            card_state = self._card_state_from_snap(inst, snap, fw, fh)
            inst.last_short_edge_px = _quad_short_edge_px(snap.quad, snap.box)
            hand_near_now = _box_near_any_hand(card_state.box, hands, hand_margin)
            if hand_near_now or ("HAND" in snap.occluded_by):
                inst.last_hand_near_t_ms = t_ms
            inst.last_card_state = card_state
            cards_list.append(card_state)

            if is_new or not inst.entered_emitted:
                inst.entered_emitted = True
                entered_payload = card_state.to_json()
                on_discard_spot = self._is_discard_spot(
                    card_state.center, inst.last_short_edge_px, fw, fh
                )
                if relink_rec is not None:
                    gap_ms = max(0, t_ms - relink_rec.removed_at_ms)
                    dist_short = _pixel_dist_short(
                        card_state.center, relink_rec.center, fw, fh, relink_rec.short_edge_px
                    )
                    # Relink card.moved.toSeat uses the instantaneous geometric seat because
                    # card.entered is emitted before angle/seat settling completes.
                    to_seat_spec = self._layout.seat_for(card_state.center[0], card_state.center[1])
                    to_seat = to_seat_spec.seat_id if to_seat_spec is not None else None
                    from_discard_spot = self._is_discard_spot(
                        relink_rec.center, relink_rec.short_edge_px, fw, fh
                    )
                    relink_transition: str | None
                    if dist_short < self.config.move_dist_short_edges:
                        relink_transition = None
                    elif on_discard_spot and not from_discard_spot:
                        relink_transition = "board_to_discard"
                    else:
                        relink_transition = "board_to_board"
                    entered_payload["relinked"] = True
                    entered_payload["fromTrackId"] = relink_rec.track_id
                    entered_payload["previousInstanceId"] = relink_rec.instance_id
                    entered_payload["gapMs"] = gap_ms
                    if relink_transition is not None:
                        entered_payload["transition"] = relink_transition
                    relink_move_payload: dict[str, Any] = {
                        "instanceId": inst.instance_id,
                        "trackId": inst.track_id,
                        "cardId": inst.card_id,
                        "name": inst.name,
                        "fromCenter": [round(relink_rec.center[0], 4), round(relink_rec.center[1], 4)],
                        "toCenter": [round(card_state.center[0], 4), round(card_state.center[1], 4)],
                        "fromSeat": relink_rec.seat,
                        "toSeat": to_seat,
                        "distShortEdges": round(dist_short, 3),
                        "relinked": True,
                        "fromTrackId": relink_rec.track_id,
                        "previousInstanceId": relink_rec.instance_id,
                        "gapMs": gap_ms,
                    }
                    if relink_transition is not None:
                        relink_move_payload["transition"] = relink_transition
                    moved_bucket.append((_instance_sort_key(inst.instance_id), relink_move_payload))
                elif hand_near_now and not on_discard_spot:
                    entered_payload["transition"] = "hand_to_board"
                entered_bucket.append((_instance_sort_key(inst.instance_id), entered_payload))

        cards_list.sort(key=lambda c: _instance_sort_key(c.instance_id))
        self._current_cards = tuple(cards_list)

        events: list[TableEventV2] = list(prelude_events)
        for kind, bucket in (
            ("card.left", left_bucket),
            ("card.identified", ident_bucket),
            ("card.entered", entered_bucket),
            ("card.moved", moved_bucket),
            ("card.turned", turned_bucket),
        ):
            bucket.sort(key=lambda item: item[0])
            for _, payload in bucket:
                events.append(self._emit(kind, payload, frame=frame, t_ms=t_ms))

        if want_snap:
            events.append(
                self._emit(
                    "table.snapshot",
                    {
                        "layout": self._layout.to_json(),
                        "cards": [c.to_json() for c in cards_list],
                        "hands": [[round(v, 4) for v in h] for h in hands],
                    },
                    frame=frame,
                    t_ms=t_ms,
                )
            )

        return TableStepResult(
            frame=frame,
            t_ms=t_ms,
            epoch=self._epoch,
            layout=self._layout,
            cards=self._current_cards,
            events=tuple(events),
            hands=tuple(hands),
        )
