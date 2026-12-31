# SPDX-License-Identifier: Apache-2.0
"""Native 4-corner quad detector training for YOLOX-S (960x544) & YOLOX-Nano (640x384).

Supports 3 classes (``face``, ``back``, ``hand``) with:
  - an 8-channel scale-invariant corner branch (``head.quad_preds``) decoded in-graph to
    letterbox canvas pixels (``13 + C`` columns: ``cx, cy, w, h, x0..y3, obj, cls_*``);
  - permutation-invariant Smooth-L1 corner loss (unconditional 4-way 0/90/180/270 deg when
    ``four_way_corners=True`` and ``square_aspect_thresh=0.0`` by default; values in ``(0, 1]``
    gate 4-way matching to hands and near-square cards, keeping 2-way 0/180 deg for rectangular
    cards), global ``/ num_fg`` quad
    normalization (with optional per-FPN-level balancing across strides 8, 16, 32), convexity
    hinge loss, and optional enclosing-AABB GIoU auxiliary loss (disabled by default at 0.0 to
    prevent argmin/argmax corner pinning and parallelogram/keystone shear on rotation-ambiguous
    strata);
  - ignore-region objectness masking (unlabeled real cards on hand-bootstrap frames are never
    penalized while positive hands receive full supervision) and per-image ``hand_supervised``
    class-loss masking;
  - 3D projective homography, anisotropic aspect jitter (covering Standard 63x88 mm and
    Japanese 59x86 mm TCG aspect ratios), photometric gamma/blur/JPEG, and 4-tile Mosaic;
  - arbitrary weighted multi-stream TOML/JSON recipes (multi-TCG real + composite + hand +
    negative streams) so one config can train a universal cross-game quad detector.

PyTorch, OpenCV, and YOLOX are imported lazily only when training or building the model so
config parsing, geometry, and CLI help work in the base install without PyTorch.
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import time
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cardvision.detect.quad import QUAD_CLASS_NAMES
from cardvision.train_detector.model import CACHE_ENV, PRETRAINED_SHA256 as NANO_PRETRAINED_SHA256

QUAD_NUM_CLASSES = len(QUAD_CLASS_NAMES)
QUAD_RECORD_FORMAT = "cardvision-train-detector-quad"
QUAD_RECORD_VERSION = 1
S_PRETRAINED_SHA256 = "f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30"

QUAD_ARCHS: dict[str, dict[str, Any]] = {
    "yolox-s": {
        "exp_name": "yolox-s",
        "input_w": 960,
        "input_h": 544,
        "url": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth",
        "ckpt_name": "yolox_s.pth",
        "expected_bytes": 72_089_125,
        "sha256": S_PRETRAINED_SHA256,
    },
    "yolox-nano": {
        "exp_name": "yolox-nano",
        "input_w": 640,
        "input_h": 384,
        "url": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth",
        "ckpt_name": "yolox_nano.pth",
        "expected_bytes": 7_694_953,
        "sha256": NANO_PRETRAINED_SHA256,
    },
}


# --------------------------------------------------------------------------- config
@dataclass(frozen=True)
class QuadStreamSpec:
    """One weighted training stream in a quad detector recipe."""

    name: str
    jsonl: str
    weight: float = 1.0
    root: str | None = None
    hand_supervised: bool = True
    has_cards: bool = True
    allow_empty_ignores: bool = False


@dataclass(frozen=True)
class QuadAugment:
    """Virtual-camera 3D homography, scale/aspect jitter, glare/blur/HSV, and Mosaic settings."""

    mosaic_prob: float = 0.45
    tilt_prob: float = 0.55
    max_tilt_deg: float = 45.0
    scale_range: tuple[float, float] = (0.48, 1.60)
    aspect_jitter_prob: float = 0.45
    aspect_range: tuple[float, float] = (0.88, 1.14)
    perspective_prob: float = 0.50
    max_pitch_deg: float = 55.0
    focal_range: tuple[float, float] = (0.85, 1.55)
    min_proj_denom: float = 0.25
    perspective_x: float = 3.0e-4
    perspective_y: float = 4.0e-4
    flip_prob: float = 0.50
    hsv_prob: float = 0.45
    glare_prob: float = 0.25
    motion_blur_prob: float = 0.12
    downscale_prob: float = 0.15
    gamma_prob: float = 0.30
    gamma_range: tuple[float, float] = (0.68, 1.48)
    blur_prob: float = 0.18
    jpeg_prob: float = 0.25
    no_augment_share: float = 0.10
    final_aug_intensity: float = 0.65
    max_targets: int = 120

    def __post_init__(self) -> None:
        _require_float(self.final_aug_intensity, "augment.final_aug_intensity", lo=0.0, hi=1.0)


@dataclass(frozen=True)
class QuadOptimizer:
    """SGD/AdamW learning rate, schedule, and EMA settings."""

    name: str = "adamw"
    lr: float = 4.0e-4
    momentum: float = 0.9
    weight_decay: float = 1.0e-4
    warmup_steps: int = 120
    final_lr_ratio: float = 0.05
    ema_decay: float = 0.999
    grad_clip: float = 10.0


@dataclass(frozen=True)
class QuadTrainConfig:
    """Validated recipe for ``cardvision train-detector --quad``."""

    arch: str = "yolox-s"
    input_w: int = 960
    input_h: int = 544
    num_classes: int = QUAD_NUM_CLASSES
    seed: int = 2026
    steps: int = 3500
    batch_size: int = 16
    workers: int = 4
    init: str | None = None
    quad_loss_weight: float = 8.0
    # Disabled by default: min/max enclosing-AABB GIoU routes outward gradients solely
    # through two argmin/argmax corners on rotation-ambiguous strata, producing
    # parallelogram/keystone shear. Keep configurable for explicit ablations.
    quad_giou_weight: float = 0.0
    quad_convex_weight: float = 4.0
    # Keep global / num_fg normalization by default to match loss_iou/loss_obj under SimOTA
    # and avoid sparse-stride instability; per_level_quad_loss=True remains for explicit ablations.
    per_level_quad_loss: bool = False
    stride_quad_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)
    four_way_corners: bool = True
    # 0.0 enables unconditional 4-way (0/90/180/270 deg) corner symmetry when
    # four_way_corners=True so vertical and horizontal/tapped cards map smoothly without
    # 90-degree corner permutation collapse; values in (0, 1] gate 4-way matching to hands
    # and near-square cards.
    square_aspect_thresh: float = 0.0
    head_lr_mult: float = 1.0
    ignore_overlap: float = 0.5
    checkpoint_every: int = 500
    val_jsonl: str | None = None
    val_root: str | None = None
    streams: tuple[QuadStreamSpec, ...] = ()
    augment: QuadAugment = field(default_factory=QuadAugment)
    optimizer: QuadOptimizer = field(default_factory=QuadOptimizer)

    def __post_init__(self) -> None:
        _require_float(self.quad_loss_weight, "quad_loss_weight", lo=0.0)
        _require_float(self.quad_giou_weight, "quad_giou_weight", lo=0.0)
        _require_float(self.quad_convex_weight, "quad_convex_weight", lo=0.0)
        _require_bool(self.per_level_quad_loss, "per_level_quad_loss")
        object.__setattr__(
            self,
            "stride_quad_weights",
            _require_stride_weights(self.stride_quad_weights, "stride_quad_weights"),
        )
        _require_bool(self.four_way_corners, "four_way_corners")
        _require_float(
            self.square_aspect_thresh,
            "square_aspect_thresh",
            lo=0.0,
            hi=1.0,
            lo_inclusive=True,
            hi_inclusive=True,
        )
        _require_float(self.head_lr_mult, "head_lr_mult", lo=0.0, lo_inclusive=False)
        _require_float(self.ignore_overlap, "ignore_overlap", lo=0.0, hi=1.0)

    @property
    def no_augment_from(self) -> int:
        return max(0, int(round(self.steps * (1.0 - self.augment.no_augment_share))))

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _require_bool(val: Any, name: str) -> bool:
    if isinstance(val, bool):
        return val
    raise ValueError(f"{name} must be a boolean, got {val!r}")


def _require_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    lo_inclusive: bool = True,
    hi_inclusive: bool = True,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    too_low = lo is not None and (out < lo if lo_inclusive else out <= lo)
    too_high = hi is not None and (out > hi if hi_inclusive else out >= hi)
    if too_low or too_high:
        if lo is not None and hi is not None:
            lb = "[" if lo_inclusive else "("
            rb = "]" if hi_inclusive else ")"
            raise ValueError(f"{name} must be in {lb}{lo}, {hi}{rb}, got {out!r}")
        if lo is not None:
            op = ">=" if lo_inclusive else ">"
            raise ValueError(f"{name} must be {op} {lo}, got {out!r}")
        op = "<=" if hi_inclusive else "<"
        raise ValueError(f"{name} must be {op} {hi}, got {out!r}")
    return out


def _require_stride_weights(val: Any, name: str = "stride_quad_weights") -> tuple[float, float, float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{name} must be a sequence of 3 finite non-negative numbers, got {val!r}")
    weights = tuple(_require_float(v, f"{name}[{i}]", lo=0.0, lo_inclusive=True) for i, v in enumerate(val))
    if sum(weights) <= 0.0:
        raise ValueError(f"{name} must have positive sum, got {weights!r}")
    return (weights[0], weights[1], weights[2])


def _read_toml_or_json(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        raw = json.loads(text)
    else:
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib  # type: ignore[no-redef]
        raw = tomllib.loads(text)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: quad training config must be a table/object")
    return raw


def parse_quad_config(raw: Mapping[str, Any], *, base_dir: Path | None = None) -> QuadTrainConfig:
    """Parse and validate a quad training config mapping."""
    arch = str(raw.get("arch", "yolox-s"))
    if arch not in QUAD_ARCHS:
        raise ValueError(f"unsupported quad arch {arch!r}; expected one of {sorted(QUAD_ARCHS)}")
    arch_info = QUAD_ARCHS[arch]
    input_w = int(raw.get("input_w", arch_info["input_w"]))
    input_h = int(raw.get("input_h", arch_info["input_h"]))
    if input_w < 64 or input_h < 64 or input_w % 32 != 0 or input_h % 32 != 0:
        raise ValueError(f"input_w ({input_w}) and input_h ({input_h}) must be positive multiples of 32")
    num_classes = int(raw.get("num_classes", QUAD_NUM_CLASSES))
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")
    steps = int(raw.get("steps", 3500))
    batch_size = int(raw.get("batch_size", 16))
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive integers")

    def _resolve(p: str | None) -> str | None:
        if p is None or base_dir is None:
            return p
        path = Path(p)
        return str(path if path.is_absolute() else (base_dir / path))

    raw_streams = raw.get("streams", [])
    streams: list[QuadStreamSpec] = []
    if isinstance(raw_streams, Mapping):
        items = [{"name": k, **v} for k, v in raw_streams.items()]
    elif isinstance(raw_streams, list):
        items = list(raw_streams)
    else:
        raise ValueError("streams must be a list or mapping of stream specifications")
    seen_stream_names: set[str] = set()
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"streams[{idx}] must be an object")
        jsonl = item.get("jsonl")
        if not isinstance(jsonl, str) or not jsonl:
            raise ValueError(f"streams[{idx}] requires a non-empty 'jsonl' path")
        weight = float(item.get("weight", 1.0))
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError(f"streams[{idx}].weight must be positive, got {weight!r}")
        sname = str(item.get("name", f"stream_{idx}"))
        if sname in seen_stream_names:
            raise ValueError(f"duplicate stream name {sname!r}")
        seen_stream_names.add(sname)
        streams.append(
            QuadStreamSpec(
                name=sname,
                jsonl=_resolve(jsonl) or jsonl,
                weight=weight,
                root=_resolve(item.get("root")) if item.get("root") is not None else None,
                hand_supervised=_require_bool(item.get("hand_supervised", True), f"streams[{idx}].hand_supervised"),
                has_cards=_require_bool(item.get("has_cards", True), f"streams[{idx}].has_cards"),
                allow_empty_ignores=_require_bool(
                    item.get("allow_empty_ignores", False), f"streams[{idx}].allow_empty_ignores"
                ),
            )
        )
    if not streams:
        raise ValueError("quad detector config requires at least one entry in 'streams'")

    aug_raw = raw.get("augment") or {}
    if not isinstance(aug_raw, Mapping):
        raise ValueError("augment must be a mapping")
    sc_rng = aug_raw.get("scale_range") or (0.48, 1.60)
    asp_rng = aug_raw.get("aspect_range") or (0.88, 1.14)
    foc_rng = aug_raw.get("focal_range") or (0.85, 1.55)
    gam_rng = aug_raw.get("gamma_range") or (0.68, 1.48)
    aug = QuadAugment(
        mosaic_prob=float(aug_raw.get("mosaic_prob", 0.45)),
        tilt_prob=float(aug_raw.get("tilt_prob", 0.55)),
        max_tilt_deg=float(aug_raw.get("max_tilt_deg", 45.0)),
        scale_range=(float(sc_rng[0]), float(sc_rng[1])),
        aspect_jitter_prob=float(aug_raw.get("aspect_jitter_prob", 0.45)),
        aspect_range=(float(asp_rng[0]), float(asp_rng[1])),
        perspective_prob=float(aug_raw.get("perspective_prob", 0.50)),
        max_pitch_deg=float(aug_raw.get("max_pitch_deg", 55.0)),
        focal_range=(float(foc_rng[0]), float(foc_rng[1])),
        min_proj_denom=float(aug_raw.get("min_proj_denom", 0.25)),
        perspective_x=float(aug_raw.get("perspective_x", 3.0e-4)),
        perspective_y=float(aug_raw.get("perspective_y", 4.0e-4)),
        flip_prob=float(aug_raw.get("flip_prob", 0.50)),
        hsv_prob=float(aug_raw.get("hsv_prob", 0.45)),
        glare_prob=float(aug_raw.get("glare_prob", 0.25)),
        motion_blur_prob=float(aug_raw.get("motion_blur_prob", 0.12)),
        downscale_prob=float(aug_raw.get("downscale_prob", 0.15)),
        gamma_prob=float(aug_raw.get("gamma_prob", 0.30)),
        gamma_range=(float(gam_rng[0]), float(gam_rng[1])),
        blur_prob=float(aug_raw.get("blur_prob", 0.18)),
        jpeg_prob=float(aug_raw.get("jpeg_prob", 0.25)),
        no_augment_share=float(aug_raw.get("no_augment_share", 0.10)),
        final_aug_intensity=_require_float(
            aug_raw.get("final_aug_intensity", 0.65), "augment.final_aug_intensity", lo=0.0, hi=1.0
        ),
        max_targets=int(aug_raw.get("max_targets", 120)),
    )
    if aug.scale_range[0] <= 0.0 or aug.scale_range[0] > aug.scale_range[1]:
        raise ValueError(f"augment.scale_range must be 0 < lo <= hi, got {aug.scale_range}")
    if aug.min_proj_denom <= 0.0 or aug.min_proj_denom >= 1.0:
        raise ValueError(f"augment.min_proj_denom must be in (0, 1), got {aug.min_proj_denom}")
    if not (0.0 <= aug.max_pitch_deg < 80.0):
        raise ValueError(f"augment.max_pitch_deg must be in [0, 80), got {aug.max_pitch_deg}")

    opt_raw = raw.get("optimizer") or {}
    if not isinstance(opt_raw, Mapping):
        raise ValueError("optimizer must be a mapping")
    opt_name = str(opt_raw.get("name", "adamw")).lower()
    if opt_name not in ("adamw", "sgd"):
        raise ValueError(f"optimizer.name must be 'adamw' or 'sgd', got {opt_name!r}")
    opt = QuadOptimizer(
        name=opt_name,
        lr=float(opt_raw.get("lr", 4.0e-4)),
        momentum=float(opt_raw.get("momentum", 0.9)),
        weight_decay=float(opt_raw.get("weight_decay", 1.0e-4)),
        warmup_steps=int(opt_raw.get("warmup_steps", 120)),
        final_lr_ratio=float(opt_raw.get("final_lr_ratio", 0.05)),
        ema_decay=float(opt_raw.get("ema_decay", 0.999)),
        grad_clip=float(opt_raw.get("grad_clip", 10.0)),
    )

    init_raw = raw.get("init")
    init_val = None if init_raw is None else (
        str(init_raw) if str(init_raw) == "random" else _resolve(str(init_raw))
    )

    val_jsonl_raw = raw.get("val_jsonl")
    val_root_raw = raw.get("val_root")
    return QuadTrainConfig(
        arch=arch,
        input_w=input_w,
        input_h=input_h,
        num_classes=num_classes,
        seed=int(raw.get("seed", 2026)),
        steps=steps,
        batch_size=batch_size,
        workers=int(raw.get("workers", 4)),
        init=init_val,
        quad_loss_weight=_require_float(raw.get("quad_loss_weight", 8.0), "quad_loss_weight", lo=0.0),
        quad_giou_weight=_require_float(raw.get("quad_giou_weight", 0.0), "quad_giou_weight", lo=0.0),
        quad_convex_weight=_require_float(raw.get("quad_convex_weight", 4.0), "quad_convex_weight", lo=0.0),
        per_level_quad_loss=_require_bool(raw.get("per_level_quad_loss", False), "per_level_quad_loss"),
        stride_quad_weights=_require_stride_weights(
            raw.get("stride_quad_weights", (1.0, 1.0, 1.0)), "stride_quad_weights"
        ),
        four_way_corners=_require_bool(raw.get("four_way_corners", True), "four_way_corners"),
        square_aspect_thresh=_require_float(
            raw.get("square_aspect_thresh", 0.0),
            "square_aspect_thresh",
            lo=0.0,
            hi=1.0,
            lo_inclusive=True,
            hi_inclusive=True,
        ),
        head_lr_mult=_require_float(raw.get("head_lr_mult", 1.0), "head_lr_mult", lo=0.0, lo_inclusive=False),
        ignore_overlap=_require_float(raw.get("ignore_overlap", 0.5), "ignore_overlap", lo=0.0, hi=1.0),
        checkpoint_every=max(0, int(raw.get("checkpoint_every", 500))),
        val_jsonl=_resolve(str(val_jsonl_raw)) if val_jsonl_raw else None,
        val_root=_resolve(str(val_root_raw)) if val_root_raw else None,
        streams=tuple(streams),
        augment=aug,
        optimizer=opt,
    )


def load_quad_config(path: str | Path) -> QuadTrainConfig:
    """Load and validate a TOML or JSON quad detector recipe from ``path``."""
    p = Path(path)
    return parse_quad_config(_read_toml_or_json(p), base_dir=p.parent)


# --------------------------------------------------------------------------- geometry & augmentation
def canonicalize_quad_np(pts: np.ndarray, *, is_card: bool = True) -> tuple[np.ndarray, float]:
    """Clockwise winding + short-edge-first canonicalization returning ``(quad_4x2, short/long ratio)``."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2).copy()
    x, y = pts[:, 0], pts[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if area2 < 0.0:
        pts = pts[::-1].copy()
    e01 = float(np.hypot(*(pts[1] - pts[0])))
    e12 = float(np.hypot(*(pts[2] - pts[1])))
    e23 = float(np.hypot(*(pts[3] - pts[2])))
    e30 = float(np.hypot(*(pts[0] - pts[3])))
    m02 = 0.5 * (e01 + e23)
    m13 = 0.5 * (e12 + e30)
    if is_card and m13 < m02:
        pts = np.roll(pts, -1, axis=0)
        s_len, l_len = m13, m02
    else:
        s_len, l_len = min(m02, m13), max(m02, m13)
    return pts, s_len / max(1e-6, l_len)


def quad_aspect_ratio_np(pts: np.ndarray) -> float:
    """Return ``short_side / long_side`` in ``[0, 1]`` from opposite-edge mean lengths."""
    p = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    edge01 = float(np.hypot(*(p[1] - p[0])))
    edge12 = float(np.hypot(*(p[2] - p[1])))
    edge23 = float(np.hypot(*(p[3] - p[2])))
    edge30 = float(np.hypot(*(p[0] - p[3])))
    m02 = 0.5 * (edge01 + edge23)
    m13 = 0.5 * (edge12 + edge30)
    return min(m02, m13) / max(1e-6, max(m02, m13))


def uses_four_way_symmetry(
    ratio_sl: float,
    *,
    is_card: bool = True,
    four_way_corners: bool = True,
    square_aspect_thresh: float = 0.0,
) -> bool:
    """Return True iff 4-way (0/90/180/270 deg) corner symmetry applies to a target quad.

    Hands have no canonical short/long edge and always use 4-way symmetry. For cards, when
    ``four_way_corners`` is enabled and ``square_aspect_thresh == 0.0`` (default), 4-way symmetry
    applies unconditionally so vertical and horizontal/tapped cards map smoothly without
    90-degree corner permutation collapse. Values in ``(0, 1]`` restrict 4-way symmetry to
    near-square cards (``short_side / long_side >= square_aspect_thresh``), keeping 2-way
    (0/180) symmetry for rectangular cards.
    """
    thresh = _require_float(
        square_aspect_thresh, "square_aspect_thresh", lo=0.0, hi=1.0, lo_inclusive=True, hi_inclusive=True
    )
    if not is_card:
        return True
    if not four_way_corners:
        return False
    if thresh <= 0.0:
        return True
    return float(ratio_sl) >= thresh


def fpn_level_ranges(
    input_w: int,
    input_h: int,
    strides: tuple[int, ...] = (8, 16, 32),
) -> tuple[tuple[int, int], ...]:
    """Return exact ``(start, end)`` flattened anchor index ranges for each FPN stride level."""
    if input_w < 1 or input_h < 1 or not strides:
        raise ValueError(f"invalid input size ({input_w}x{input_h}) or empty strides {strides!r}")
    ranges: list[tuple[int, int]] = []
    offset = 0
    for stride in strides:
        s = int(stride)
        if s < 1 or input_w % s != 0 or input_h % s != 0:
            raise ValueError(f"input size ({input_w}x{input_h}) must be divisible by positive stride {stride!r}")
        count = (input_w // s) * (input_h // s)
        ranges.append((offset, offset + count))
        offset += count
    return tuple(ranges)


def reduce_quad_loss_np(
    per_anchor_losses: np.ndarray,
    anchor_level_ids: np.ndarray,
    *,
    num_levels: int = 3,
    per_level: bool = False,
    stride_weights: tuple[float, ...] = (1.0, 1.0, 1.0),
) -> float:
    """Reduce per-anchor quad losses with optional per-FPN-level balancing (pure NumPy mirror).

    When ``per_level`` is True, each FPN level with at least one positive anchor and positive
    weight contributes ``stride_weights[level] * mean_level_loss``, divided by the sum of active
    level weights. Levels with zero positives are skipped cleanly with no NaN or division by zero.
    """
    losses = np.asarray(per_anchor_losses, dtype=np.float64).reshape(-1)
    levels = np.asarray(anchor_level_ids, dtype=np.int64).reshape(-1)
    if losses.shape != levels.shape:
        raise ValueError(f"per_anchor_losses shape {losses.shape} does not match anchor_level_ids shape {levels.shape}")
    if num_levels < 1:
        raise ValueError(f"num_levels must be >= 1, got {num_levels}")
    if len(stride_weights) < num_levels:
        raise ValueError(f"stride_weights length {len(stride_weights)} is smaller than num_levels {num_levels}")
    if losses.size == 0:
        return 0.0
    if int(levels.min()) < 0 or int(levels.max()) >= num_levels:
        raise ValueError(f"anchor_level_ids out of range [0, {num_levels})")
    weights = tuple(_require_float(w, f"stride_weights[{i}]", lo=0.0) for i, w in enumerate(stride_weights[:num_levels]))
    if per_level:
        weighted_sum = 0.0
        weight_total = 0.0
        for lvl in range(num_levels):
            w_lvl = weights[lvl]
            if w_lvl <= 0.0:
                continue
            mask = levels == lvl
            if np.any(mask):
                weighted_sum += w_lvl * float(losses[mask].mean())
                weight_total += w_lvl
        return (weighted_sum / weight_total) if weight_total > 0.0 else 0.0
    w_vec = np.asarray(weights, dtype=np.float64)[levels]
    return float((losses * w_vec).sum()) / float(max(losses.size, 1))


def split_quad_param_groups(
    named_params: Iterable[tuple[str, Any]],
    *,
    head_lr_mult: float = 1.0,
    base_lr: float | None = None,
    head_prefix: str = "head.",
) -> list[dict[str, Any]]:
    """Split named parameters into backbone (1x LR) and detector head (``head_lr_mult``x LR) groups.

    Only trainable parameters (``requires_grad`` truthy when present) are included, and empty
    groups are omitted. Each returned dict carries ``name`` and ``lr_mult`` so the scheduler
    preserves multiplier ratios across every step.
    """
    mult = _require_float(head_lr_mult, "head_lr_mult", lo=0.0, lo_inclusive=False)
    lr_val = None if base_lr is None else _require_float(base_lr, "base_lr", lo=0.0)
    backbone_params: list[Any] = []
    head_params: list[Any] = []
    for name, param in named_params:
        if not getattr(param, "requires_grad", True):
            continue
        if name.startswith(head_prefix):
            head_params.append(param)
        else:
            backbone_params.append(param)
    groups: list[dict[str, Any]] = []
    for gname, params, g_mult in (("backbone", backbone_params, 1.0), ("head", head_params, mult)):
        if not params:
            continue
        entry: dict[str, Any] = {"name": gname, "params": params, "lr_mult": g_mult}
        if lr_val is not None:
            entry["lr"] = lr_val * g_mult
        groups.append(entry)
    return groups


def apply_param_group_lrs(param_groups: Iterable[dict[str, Any]], base_lr: float) -> list[float]:
    """Update every optimizer param group's ``lr`` while preserving its ``lr_mult`` ratio."""
    lr_val = _require_float(base_lr, "base_lr", lo=0.0)
    applied: list[float] = []
    for pg in param_groups:
        new_lr = lr_val * float(pg.get("lr_mult", 1.0))
        pg["lr"] = new_lr
        applied.append(new_lr)
    return applied


def _is_convex_quad_np(pts: np.ndarray, *, min_area: float = 16.0) -> bool:
    """Return True iff 4 points form a strictly convex non-degenerate polygon."""
    p = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    if not np.all(np.isfinite(p)):
        return False
    crosses = []
    for i in range(4):
        e1 = p[(i + 1) % 4] - p[i]
        e2 = p[(i + 2) % 4] - p[(i + 1) % 4]
        crosses.append(float(e1[0] * e2[1] - e1[1] * e2[0]))
    if not (all(c > 1e-3 for c in crosses) or all(c < -1e-3 for c in crosses)):
        return False
    x, y = p[:, 0], p[:, 1]
    area = 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))
    return area >= min_area


def _homography_denoms(pts: np.ndarray, h_mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    ones = np.ones((arr.shape[0], 1), dtype=np.float64)
    hom = np.concatenate([arr, ones], axis=1) @ np.asarray(h_mat, dtype=np.float64).T
    return hom[:, 2]


def build_projective_matrix(
    w: int,
    h: int,
    out_w: int,
    out_h: int,
    rng: random.Random,
    aug: QuadAugment = QuadAugment(),
    *,
    intensity: float = 1.0,
) -> np.ndarray:
    """3x3 virtual-camera homography: coupled 3D pitch foreshortening + keystone + roll/scale/flip.

    Enforces a strict cheirality guard (``w >= aug.min_proj_denom`` on all four source corners)
    so steep camera pitches up to ``aug.max_pitch_deg`` never project corners behind the camera.
    """
    base_scale = min(out_h / h, out_w / w)
    t_src = np.array([[1, 0, -w * 0.5], [0, 1, -h * 0.5], [0, 0, 1]], dtype=np.float64)
    src_corners = np.array([[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]], dtype=np.float64)

    if rng.random() < aug.tilt_prob * intensity:
        angle = rng.choice([0.0, 90.0, 180.0, 270.0]) + rng.uniform(-aug.max_tilt_deg, aug.max_tilt_deg)
    else:
        angle = rng.uniform(-18.0, 18.0)

    lo_s = 1.0 - (1.0 - aug.scale_range[0]) * intensity
    hi_s = 1.0 + (aug.scale_range[1] - 1.0) * intensity
    scale = base_scale * rng.uniform(min(lo_s, hi_s), max(lo_s, hi_s))
    if rng.random() < aug.aspect_jitter_prob * intensity:
        lo_a = 1.0 - (1.0 - aug.aspect_range[0]) * intensity
        hi_a = 1.0 + (aug.aspect_range[1] - 1.0) * intensity
        aspect_x = rng.uniform(min(lo_a, hi_a), max(lo_a, hi_a))
    else:
        aspect_x = 1.0
    sx = scale * math.sqrt(aspect_x)
    sy = scale / math.sqrt(aspect_x)
    flip_x = -1.0 if rng.random() < aug.flip_prob else 1.0
    tx = rng.uniform(-0.10, 0.10) * out_w * intensity
    ty = rng.uniform(-0.10, 0.10) * out_h * intensity

    rad = math.radians(angle)
    ca, sa = math.cos(rad), math.sin(rad)
    rot = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]], dtype=np.float64)
    scl = np.array([[flip_x * sx, 0, 0], [0, sy, 0], [0, 0, 1]], dtype=np.float64)
    t_dst = np.array([[1, 0, out_w * 0.5 + tx], [0, 1, out_h * 0.5 + ty], [0, 0, 1]], dtype=np.float64)
    base_affine = rot @ scl @ t_src

    use_persp = aug.max_pitch_deg > 0.0 and rng.random() < aug.perspective_prob * intensity
    if use_persp:
        max_pitch = max(4.0, aug.max_pitch_deg * max(0.35, intensity))
        for attempt in range(12):
            decay = 1.0 if attempt < 6 else (0.75 if attempt < 9 else 0.5)
            pitch = math.radians(rng.uniform(6.0, max_pitch * decay))
            az = rng.uniform(0.0, 2.0 * math.pi)
            focal = rng.uniform(aug.focal_range[0], aug.focal_range[1]) * float(max(out_w, out_h))
            cp, sp = math.cos(pitch), math.sin(pitch)
            cz, sz = math.cos(az), math.sin(az)
            # R = Rz(-az) @ Rx(pitch) @ Rz(az) tilts the planar table around centered axis (cz, sz, 0)
            r00 = cz * cz + sz * sz * cp
            r01 = cz * sz * (1.0 - cp)
            r10 = r01
            r11 = sz * sz + cz * cz * cp
            r20 = -sz * sp
            r21 = cz * sp
            h_cam = np.array(
                [
                    [r00, r01, 0.0],
                    [r10, r11, 0.0],
                    [r20 / focal, r21 / focal, 1.0],
                ],
                dtype=np.float64,
            )
            h_full = t_dst @ h_cam @ base_affine
            denoms = _homography_denoms(src_corners, h_full)
            if float(denoms.min()) >= aug.min_proj_denom and float(denoms.max()) <= 4.0:
                return h_full.astype(np.float32)

    return (t_dst @ base_affine).astype(np.float32)


def transform_points_homography(
    pts: np.ndarray,
    h_mat: np.ndarray,
    *,
    min_denom: float = 0.25,
) -> np.ndarray:
    """Apply a ``(3, 3)`` projective homography to ``(N, 2)`` points with cheirality guard.

    Points whose projective denominator falls below ``min_denom`` (behind or near the vanishing
    line) are returned as ``NaN`` so callers never ingest inverted giant quads.
    """
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    ones = np.ones((arr.shape[0], 1), dtype=np.float64)
    hom = np.concatenate([arr, ones], axis=1) @ np.asarray(h_mat, dtype=np.float64).T
    w = hom[:, 2:3]
    valid = np.isfinite(w) & (w >= float(min_denom))
    safe_w = np.where(valid, w, 1.0)
    out = np.where(valid, hom[:, :2] / safe_w, np.nan)
    return out.astype(np.float32)


def random_photometric(
    img_bgr: np.ndarray,
    rng: random.Random,
    aug: QuadAugment = QuadAugment(),
    *,
    intensity: float = 1.0,
) -> np.ndarray:
    """Photometric exposure, HSV, specular foil glare, motion/Gaussian blur, downscale, and JPEG jitter."""
    import cv2

    out = img_bgr.astype(np.float32)
    alpha = rng.uniform(1.0 - 0.32 * intensity, 1.0 + 0.30 * intensity)
    beta = rng.uniform(-22.0 * intensity, 22.0 * intensity)
    gains = np.array([rng.uniform(1.0 - 0.12 * intensity, 1.0 + 0.12 * intensity) for _ in range(3)], dtype=np.float32)
    out = np.clip(out * alpha * gains + beta, 0, 255)
    if rng.random() < aug.gamma_prob * intensity:
        gamma = rng.uniform(aug.gamma_range[0], aug.gamma_range[1])
        out = np.clip(((out / 255.0) ** gamma) * 255.0, 0, 255)
    out_u8 = out.astype(np.uint8)
    if rng.random() < aug.hsv_prob * intensity:
        hsv = cv2.cvtColor(out_u8, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + rng.uniform(-12.0, 12.0) * intensity) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(0.72, 1.32), 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * rng.uniform(0.80, 1.20), 0, 255)
        out_u8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < aug.glare_prob * intensity:
        # Synthetic overhead lamp / foil sleeve glare band
        gh, gw = out_u8.shape[:2]
        yy, xx = np.mgrid[0:gh:4, 0:gw:4].astype(np.float32)
        ang = rng.uniform(0.0, math.pi)
        cx = rng.uniform(0.1, 0.9) * gw
        cy = rng.uniform(0.1, 0.9) * gh
        dist = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang)
        sigma = rng.uniform(0.03, 0.12) * max(gw, gh)
        strength = rng.uniform(35.0, 115.0) * intensity
        band = np.exp(-0.5 * (dist / max(4.0, sigma)) ** 2) * strength
        band_full = cv2.resize(band, (gw, gh), interpolation=cv2.INTER_LINEAR)[:, :, None]
        out_u8 = np.clip(out_u8.astype(np.float32) + band_full, 0, 255).astype(np.uint8)
    if rng.random() < aug.motion_blur_prob * intensity:
        k = rng.choice([5, 7, 9])
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / k
        rot_k = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), rng.uniform(0.0, 180.0), 1.0)
        kernel = cv2.warpAffine(kernel, rot_k, (k, k))
        ksum = float(kernel.sum())
        if ksum > 1e-6:
            out_u8 = cv2.filter2D(out_u8, -1, kernel / ksum)
    elif rng.random() < aug.blur_prob * intensity:
        k = rng.choice([3, 5])
        out_u8 = cv2.GaussianBlur(out_u8, (k, k), 0)
    if rng.random() < aug.downscale_prob * intensity:
        dh, dw = out_u8.shape[:2]
        ds = rng.uniform(0.55, 0.80)
        small = cv2.resize(out_u8, (max(32, int(dw * ds)), max(32, int(dh * ds))), interpolation=cv2.INTER_AREA)
        out_u8 = cv2.resize(small, (dw, dh), interpolation=cv2.INTER_LINEAR)
    if rng.random() < aug.jpeg_prob * intensity:
        q = rng.randint(42, 88)
        ok, enc = cv2.imencode(".jpg", out_u8, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                out_u8 = dec
    return out_u8


def fetch_quad_pretrained(arch: str, *, download: bool = False) -> Path:
    """Return cached COCO-pretrained YOLOX checkpoint path for ``arch`` (downloads only if ``download=True``)."""
    if arch not in QUAD_ARCHS:
        raise ValueError(f"unsupported quad arch {arch!r}")
    info = QUAD_ARCHS[arch]
    cache_root = Path(os.environ.get(CACHE_ENV, Path.home() / ".cache" / "cardvision"))
    dest = cache_root / info["ckpt_name"]
    if not dest.is_file():
        if not download:
            raise FileNotFoundError(
                f"{dest}: pretrained {arch} weights not found (pass --download-pretrained to fetch from {info['url']})"
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        urllib.request.urlretrieve(info["url"], tmp)
        os.replace(tmp, dest)
    expected_bytes = info.get("expected_bytes")
    if expected_bytes is not None and dest.stat().st_size != int(expected_bytes):
        raise ValueError(f"{dest}: size is {dest.stat().st_size} bytes, expected {expected_bytes}")
    expected_sha = info.get("sha256")
    if expected_sha is not None:
        from cardvision.train_detector.sources import file_sha256

        actual = file_sha256(dest)
        if actual != expected_sha:
            raise ValueError(f"{dest}: SHA-256 is {actual}, expected {expected_sha}")
    return dest


# --------------------------------------------------------------------------- PyTorch model & head
def _giou_loss_xyxy(pred: Any, target: Any) -> Any:
    import torch

    ix0 = torch.maximum(pred[:, 0], target[:, 0])
    iy0 = torch.maximum(pred[:, 1], target[:, 1])
    ix1 = torch.minimum(pred[:, 2], target[:, 2])
    iy1 = torch.minimum(pred[:, 3], target[:, 3])
    inter = (ix1 - ix0).clamp(min=0) * (iy1 - iy0).clamp(min=0)
    pa = (pred[:, 2] - pred[:, 0]).clamp(min=0) * (pred[:, 3] - pred[:, 1]).clamp(min=0)
    ta = (target[:, 2] - target[:, 0]).clamp(min=0) * (target[:, 3] - target[:, 1]).clamp(min=0)
    union = (pa + ta - inter).clamp(min=1e-6)
    iou = inter / union
    cx0 = torch.minimum(pred[:, 0], target[:, 0])
    cy0 = torch.minimum(pred[:, 1], target[:, 1])
    cx1 = torch.maximum(pred[:, 2], target[:, 2])
    cy1 = torch.maximum(pred[:, 3], target[:, 3])
    c_area = ((cx1 - cx0).clamp(min=0) * (cy1 - cy0).clamp(min=0)).clamp(min=1e-6)
    return 1.0 - (iou - (c_area - union) / c_area)


def _ignore_anchor_mask_xyxy(
    ignore_boxes: Any,
    anchor_cx: Any,
    anchor_cy: Any,
    predicted: Any,
    overlap: float = 0.5,
) -> Any:
    import torch

    if ignore_boxes.numel() == 0:
        return torch.zeros_like(anchor_cx, dtype=torch.bool)
    ix0 = ignore_boxes[:, 0][None]
    iy0 = ignore_boxes[:, 1][None]
    ix1 = ignore_boxes[:, 2][None]
    iy1 = ignore_boxes[:, 3][None]
    inside = (
        (anchor_cx[:, None] >= ix0)
        & (anchor_cx[:, None] <= ix1)
        & (anchor_cy[:, None] >= iy0)
        & (anchor_cy[:, None] <= iy1)
    ).any(1)
    px0 = (predicted[:, 0] - predicted[:, 2] / 2)[:, None]
    py0 = (predicted[:, 1] - predicted[:, 3] / 2)[:, None]
    px1 = (predicted[:, 0] + predicted[:, 2] / 2)[:, None]
    py1 = (predicted[:, 1] + predicted[:, 3] / 2)[:, None]
    sw = (torch.minimum(px1, ix1) - torch.maximum(px0, ix0)).clamp(min=0)
    sh = (torch.minimum(py1, iy1) - torch.maximum(py0, iy0)).clamp(min=0)
    area = ((px1 - px0).clamp(min=0) * (py1 - py0).clamp(min=0)).clamp(min=1e-6)
    return inside | ((sw * sh) / area >= overlap).any(1)


def compute_quad_corner_loss(
    pred_quads: Any,
    target_quads: Any,
    diag: Any,
    is_square_or_hand: Any = None,
    *,
    four_way_all: bool = False,
) -> Any:
    """Permutation-invariant Smooth-L1 corner loss normalized by GT box diagonal.

    With ``four_way_all=True`` (the default training path when ``four_way_corners=True`` and
    ``square_aspect_thresh=0.0``), 4-way (0/90/180/270 deg) cyclic invariance applies to every
    anchor unconditionally. With ``four_way_all=False``, anchors marked true in
    ``is_square_or_hand`` use 4-way invariance while remaining rectangular cards use 2-way
    (0/180 deg) invariance (used when ``four_way_corners=False`` or aspect gating is enabled
    via ``square_aspect_thresh > 0.0``). Inference re-canonicalizes quads via
    ``canonicalize_quad``. Returns per-anchor loss vector of shape ``(N,)``.
    """
    import torch
    import torch.nn.functional as F

    p_norm = pred_quads / diag
    g0 = target_quads / diag
    g180 = torch.cat([g0[:, 4:8], g0[:, 0:4]], dim=1)
    l0 = F.smooth_l1_loss(p_norm, g0, beta=0.05, reduction="none").mean(dim=1)
    l180 = F.smooth_l1_loss(p_norm, g180, beta=0.05, reduction="none").mean(dim=1)
    best = torch.minimum(l0, l180)
    use_four = four_way_all or (is_square_or_hand is not None and bool(is_square_or_hand.any()))
    if use_four:
        g90 = torch.cat([g0[:, 2:8], g0[:, 0:2]], dim=1)
        g270 = torch.cat([g0[:, 6:8], g0[:, 0:6]], dim=1)
        l90 = F.smooth_l1_loss(p_norm, g90, beta=0.05, reduction="none").mean(dim=1)
        l270 = F.smooth_l1_loss(p_norm, g270, beta=0.05, reduction="none").mean(dim=1)
        best4 = torch.minimum(best, torch.minimum(l90, l270))
        best = best4 if four_way_all else torch.where(is_square_or_hand, best4, best)
    return best


def compute_quad_convexity_loss(pred_quads: Any, diag: Any, *, margin: float = 0.01) -> Any:
    """Hinge penalty enforcing strictly convex clockwise predicted quads (eliminates bowties).

    In image coordinates (x right, y down), a strictly convex CW quad ``(p0, p1, p2, p3)`` has
    strictly positive consecutive edge cross-products ``(p_{i+1} - p_i) x (p_{i+2} - p_{i+1}) > 0``.
    Normalized by ``diag^2`` so the penalty is scale-invariant. Returns shape ``(N,)``.
    """
    import torch
    import torch.nn.functional as F

    p = pred_quads.view(-1, 4, 2)
    e = torch.roll(p, shifts=-1, dims=1) - p
    e_next = torch.roll(e, shifts=-1, dims=1)
    cross = e[:, :, 0] * e_next[:, :, 1] - e[:, :, 1] * e_next[:, :, 0]
    norm = (diag.view(-1, 1) ** 2).clamp(min=1.0)
    return F.relu(margin - cross / norm).mean(dim=1)


def build_yolox_quad(
    arch: str = "yolox-s",
    num_classes: int = QUAD_NUM_CLASSES,
    *,
    pretrained_path: Path | None = None,
    quad_loss_weight: float = 8.0,
    quad_giou_weight: float = 0.0,
    quad_convex_weight: float = 4.0,
    per_level_quad_loss: bool = False,
    stride_quad_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    four_way_corners: bool = True,
    square_aspect_thresh: float = 0.0,
    ignore_overlap: float = 0.5,
    trust_checkpoint: bool = False,
) -> Any:
    """Construct YOLOX-S or YOLOX-Nano with a 4-corner ``QuadIgnoreHead``."""
    if arch not in QUAD_ARCHS:
        raise ValueError(f"unsupported quad arch {arch!r}; expected one of {sorted(QUAD_ARCHS)}")
    quad_loss_weight = _require_float(quad_loss_weight, "quad_loss_weight", lo=0.0)
    quad_giou_weight = _require_float(quad_giou_weight, "quad_giou_weight", lo=0.0)
    quad_convex_weight = _require_float(quad_convex_weight, "quad_convex_weight", lo=0.0)
    per_level_quad_loss = _require_bool(per_level_quad_loss, "per_level_quad_loss")
    stride_quad_weights = _require_stride_weights(stride_quad_weights, "stride_quad_weights")
    four_way_corners = _require_bool(four_way_corners, "four_way_corners")
    square_aspect_thresh = _require_float(
        square_aspect_thresh, "square_aspect_thresh", lo=0.0, hi=1.0, lo_inclusive=True, hi_inclusive=True
    )
    ignore_overlap = _require_float(ignore_overlap, "ignore_overlap", lo=0.0, hi=1.0)
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from cardvision.export.detector import YOLOX_INSTALL, YoloxMissing

    try:
        from yolox.exp import get_exp
        from yolox.models.yolo_head import YOLOXHead
    except ImportError as error:
        raise YoloxMissing(
            f"the quad detector is built with the YOLOX package ({error}). "
            f"Install the train extra first, then: {YOLOX_INSTALL}"
        ) from None

    class QuadIgnoreHead(YOLOXHead):
        def __init__(self, base: YOLOXHead) -> None:
            nn.Module.__init__(self)
            self.__dict__.update(base.__dict__)
            self._modules.update(base._modules)
            self._parameters.update(base._parameters)
            self._buffers.update(base._buffers)
            in_ch = base.reg_preds[0].in_channels
            self.quad_preds = nn.ModuleList(
                [nn.Conv2d(in_ch, 8, kernel_size=1, stride=1, padding=0) for _ in base.reg_preds]
            )
            init_bias = torch.tensor([-0.55, -0.78, 0.55, -0.78, 0.55, 0.78, -0.55, 0.78], dtype=torch.float32)
            for layer in self.quad_preds:
                nn.init.normal_(layer.weight, mean=0.0, std=0.01)
                with torch.no_grad():
                    layer.bias.copy_(init_bias)
            self.ignore_boxes: list[torch.Tensor] | None = None
            self.hand_supervised: list[bool] | None = None
            self.quad_loss_weight: float = quad_loss_weight
            self.quad_giou_weight: float = quad_giou_weight
            self.quad_convex_weight: float = quad_convex_weight
            self.per_level_quad_loss: bool = per_level_quad_loss
            self.stride_quad_weights: tuple[float, float, float] = stride_quad_weights
            self.four_way_corners: bool = four_way_corners
            self.square_aspect_thresh: float = square_aspect_thresh
            self.ignore_overlap: float = ignore_overlap
            self.last_loss_components: dict[str, float] = {}

        def _reduce_quad_loss(
            self,
            per_anchor: torch.Tensor,
            fg_level_ids: torch.Tensor,
            num_fg_denom: float,
        ) -> torch.Tensor:
            if per_anchor.numel() == 0:
                return per_anchor.new_tensor(0.0)
            num_levels = len(self.strides)
            weights = self.stride_quad_weights
            if self.per_level_quad_loss:
                weighted_sum = per_anchor.new_tensor(0.0)
                weight_total = 0.0
                for lvl in range(num_levels):
                    w_lvl = float(weights[lvl]) if lvl < len(weights) else 1.0
                    if w_lvl <= 0.0:
                        continue
                    mask = fg_level_ids == lvl
                    if bool(mask.any()):
                        weighted_sum = weighted_sum + w_lvl * per_anchor[mask].mean()
                        weight_total += w_lvl
                if weight_total <= 0.0:
                    return per_anchor.new_tensor(0.0)
                return weighted_sum / weight_total
            if num_levels == len(weights) and any(float(w) != 1.0 for w in weights):
                w_vec = per_anchor.new_tensor([float(w) for w in weights])[fg_level_ids]
                return (per_anchor * w_vec).sum() / num_fg_denom
            return per_anchor.sum() / num_fg_denom

        @staticmethod
        def _decode_level_fp32(
            reg_output: torch.Tensor,
            stride: float,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            """Single shared clamped fp32 decode used identically in training and inference."""
            _, _, hsize, wsize = reg_output.shape
            yv, xv = torch.meshgrid(
                [
                    torch.arange(hsize, device=reg_output.device),
                    torch.arange(wsize, device=reg_output.device),
                ],
                indexing="ij",
            )
            grid_xy = torch.stack((xv, yv), 2).reshape(1, -1, 2).to(dtype=torch.float32)
            reg_f = reg_output.float().flatten(2).permute(0, 2, 1)
            cxcy = (reg_f[..., :2] + grid_xy) * float(stride)
            wh = torch.exp(reg_f[..., 2:4].clamp(-10.0, 10.0)) * float(stride)
            return cxcy, wh, grid_xy[..., 0], grid_xy[..., 1]

        def forward(self, xin, labels=None, imgs=None):
            outputs = []
            origin_preds = []
            quad_raw_list = []
            x_shifts = []
            y_shifts = []
            expanded_strides = []

            for k, (cls_conv, reg_conv, stride_this_level, x) in enumerate(
                zip(self.cls_convs, self.reg_convs, self.strides, xin)
            ):
                x = self.stems[k](x)
                cls_feat = cls_conv(x)
                cls_output = self.cls_preds[k](cls_feat)

                reg_feat = reg_conv(x)
                reg_output = self.reg_preds[k](reg_feat)
                obj_output = self.obj_preds[k](reg_feat)
                quad_raw = self.quad_preds[k](reg_feat)

                cxcy, wh, gx, gy = self._decode_level_fp32(reg_output, float(stride_this_level))
                if self.training:
                    obj_f = obj_output.float().flatten(2).permute(0, 2, 1)
                    cls_f = cls_output.float().flatten(2).permute(0, 2, 1)
                    output = torch.cat([cxcy, wh, obj_f, cls_f], dim=-1)
                    x_shifts.append(gx)
                    y_shifts.append(gy)
                    expanded_strides.append(
                        torch.full((1, gx.shape[1]), float(stride_this_level), device=gx.device, dtype=torch.float32)
                    )
                    if self.use_l1:
                        reg_o = reg_output.float().flatten(2).permute(0, 2, 1)
                        origin_preds.append(reg_o.clone())
                    quad_raw_list.append(quad_raw.float().flatten(2).permute(0, 2, 1))
                    outputs.append(output)
                else:
                    half_diag = 0.5 * torch.sqrt(wh[..., 0:1] ** 2 + wh[..., 1:2] ** 2 + 1e-4)
                    q_flat = quad_raw.float().flatten(2).permute(0, 2, 1)
                    quad_px = cxcy.repeat(1, 1, 4) + q_flat * half_diag
                    obj_sig = obj_output.float().sigmoid().flatten(2).permute(0, 2, 1)
                    cls_sig = cls_output.float().sigmoid().flatten(2).permute(0, 2, 1)
                    outputs.append(torch.cat([cxcy, wh, quad_px, obj_sig, cls_sig], dim=-1).to(dtype=reg_output.dtype))

            if self.training:
                quad_raw_all = torch.cat(quad_raw_list, dim=1).float()
                out_cat = torch.cat(outputs, 1).float()
                orig_f32 = [o.float() for o in origin_preds] if self.use_l1 else origin_preds
                dev_type = "cuda" if xin[0].is_cuda else "cpu"
                with torch.amp.autocast(dev_type, enabled=False):
                    return self.get_quad_losses(
                        imgs, x_shifts, y_shifts, expanded_strides, labels.float(),
                        out_cat, orig_f32, quad_raw_all, dtype=torch.float32,
                    )
            return torch.cat(outputs, dim=1)

        def get_quad_losses(
            self, imgs, x_shifts, y_shifts, expanded_strides, labels, outputs, origin_preds, quad_raw_all, dtype
        ):
            bbox_preds = outputs[:, :, :4]
            obj_preds = outputs[:, :, 4:5]
            cls_preds = outputs[:, :, 5:]
            cxcy = bbox_preds[:, :, :2]
            wh = bbox_preds[:, :, 2:4].clamp(min=1e-3)
            half_diag = 0.5 * torch.sqrt(wh[:, :, 0:1] ** 2 + wh[:, :, 1:2] ** 2 + 1e-4)
            quad_preds_px = cxcy.repeat(1, 1, 4) + quad_raw_all * half_diag

            nlabel = (labels[:, :, 1:5].sum(dim=2) > 0).sum(dim=1)
            has_per_target_hsup = labels.shape[2] >= 15
            total_num_anchors = outputs.shape[1]
            level_ids_list = [
                torch.full((s.shape[1],), lvl, device=outputs.device, dtype=torch.int64)
                for lvl, s in enumerate(expanded_strides)
            ]
            x_shifts = torch.cat(x_shifts, 1)
            y_shifts = torch.cat(y_shifts, 1)
            expanded_strides = torch.cat(expanded_strides, 1)
            level_ids = torch.cat(level_ids_list, 0)
            if self.use_l1:
                origin_preds = torch.cat(origin_preds, 1)
            anchor_cx = (x_shifts[0] + 0.5) * expanded_strides[0]
            anchor_cy = (y_shifts[0] + 0.5) * expanded_strides[0]

            cls_targets, reg_targets, l1_targets, obj_targets, fg_masks, obj_weights = [], [], [], [], [], []
            cls_hand_masks, quad_targets_list, quad_is_hand_list, quad_diag_list = [], [], [], []
            num_fg = 0.0

            for batch_idx in range(outputs.shape[0]):
                num_gt = int(nlabel[batch_idx])
                img_h_sup = True if self.hand_supervised is None else bool(self.hand_supervised[batch_idx])
                if num_gt == 0:
                    cls_target = outputs.new_zeros((0, self.num_classes))
                    reg_target = outputs.new_zeros((0, 4))
                    l1_target = outputs.new_zeros((0, 4))
                    obj_target = outputs.new_zeros((total_num_anchors, 1))
                    fg_mask = outputs.new_zeros(total_num_anchors).bool()
                    quad_target = outputs.new_zeros((0, 8))
                    quad_is_hand = outputs.new_zeros((0,), dtype=torch.bool)
                    quad_diag = outputs.new_ones((0, 1))
                    cls_hm = outputs.new_ones((0, self.num_classes))
                else:
                    gt_bboxes = labels[batch_idx, :num_gt, 1:5]
                    gt_classes = labels[batch_idx, :num_gt, 0]
                    gt_quads = labels[batch_idx, :num_gt, 5:13]
                    gt_hsup = (
                        labels[batch_idx, :num_gt, 14] > 0.5
                        if has_per_target_hsup
                        else torch.full((num_gt,), img_h_sup, device=labels.device, dtype=torch.bool)
                    )
                    (
                        gt_matched_classes,
                        fg_mask,
                        pred_ious_this_matching,
                        matched_gt_inds,
                        num_fg_img,
                    ) = self.get_assignments(
                        batch_idx, num_gt, gt_bboxes, gt_classes, bbox_preds[batch_idx],
                        expanded_strides, x_shifts, y_shifts, cls_preds, obj_preds,
                    )
                    num_fg += num_fg_img
                    cls_target = (
                        F.one_hot(gt_matched_classes.to(torch.int64), self.num_classes)
                        * pred_ious_this_matching.unsqueeze(-1)
                    )
                    obj_target = fg_mask.unsqueeze(-1)
                    reg_target = gt_bboxes[matched_gt_inds]
                    quad_target = gt_quads[matched_gt_inds]
                    quad_is_hand = (
                        gt_matched_classes.to(torch.int64) == 2
                        if self.num_classes > 2
                        else outputs.new_zeros((int(fg_mask.sum()),), dtype=torch.bool)
                    )
                    quad_diag = torch.sqrt(reg_target[:, 2:3] ** 2 + reg_target[:, 3:4] ** 2).clamp(min=16.0)
                    cls_hm = outputs.new_ones((int(fg_mask.sum()), self.num_classes))
                    if self.num_classes > 2:
                        matched_hsup = gt_hsup[matched_gt_inds]
                        # Mask hand channel ONLY on non-hand targets from hand_supervised=False tiles;
                        # positive cls==2 hand targets ALWAYS keep full cls_hand supervision.
                        mask_h = (~matched_hsup) & (~quad_is_hand)
                        cls_hm[mask_h, 2] = 0.0
                    if self.use_l1:
                        l1_target = self.get_l1_target(
                            outputs.new_zeros((int(num_fg_img), 4)),
                            reg_target,
                            expanded_strides[0][fg_mask],
                            x_shifts=x_shifts[0][fg_mask],
                            y_shifts=y_shifts[0][fg_mask],
                        )

                obj_w = outputs.new_ones((total_num_anchors, 1))
                if self.ignore_boxes is not None:
                    ign = self.ignore_boxes[batch_idx]
                    if ign.numel() > 0:
                        ign_mask = _ignore_anchor_mask_xyxy(
                            ign, anchor_cx, anchor_cy, bbox_preds[batch_idx].detach(), self.ignore_overlap
                        )
                        obj_w[ign_mask & (~fg_mask)] = 0.0

                cls_targets.append(cls_target)
                cls_hand_masks.append(cls_hm)
                reg_targets.append(reg_target)
                obj_targets.append(obj_target.to(dtype))
                obj_weights.append(obj_w.to(dtype))
                fg_masks.append(fg_mask)
                quad_targets_list.append(quad_target)
                quad_is_hand_list.append(quad_is_hand)
                quad_diag_list.append(quad_diag)
                if self.use_l1:
                    l1_targets.append(l1_target)

            cls_targets_t = torch.cat(cls_targets, 0)
            cls_hm_t = torch.cat(cls_hand_masks, 0)
            reg_targets_t = torch.cat(reg_targets, 0)
            obj_targets_t = torch.cat(obj_targets, 0)
            obj_weights_t = torch.cat(obj_weights, 0)
            fg_masks_t = torch.cat(fg_masks, 0)
            fg_level_ids = level_ids.repeat(outputs.shape[0])[fg_masks_t]
            quad_targets_t = torch.cat(quad_targets_list, 0)
            quad_is_hand_t = torch.cat(quad_is_hand_list, 0)
            quad_diag_t = torch.cat(quad_diag_list, 0)
            if self.use_l1:
                l1_targets_t = torch.cat(l1_targets, 0)

            num_fg_denom = max(num_fg, 1.0)
            loss_iou = self.iou_loss(bbox_preds.view(-1, 4)[fg_masks_t], reg_targets_t).sum() / num_fg_denom
            loss_obj = (self.bcewithlog_loss(obj_preds.view(-1, 1), obj_targets_t) * obj_weights_t).sum() / num_fg_denom
            loss_cls = (
                self.bcewithlog_loss(cls_preds.view(-1, self.num_classes)[fg_masks_t], cls_targets_t) * cls_hm_t
            ).sum() / num_fg_denom
            loss_l1 = (
                self.l1_loss(origin_preds.view(-1, 4)[fg_masks_t], l1_targets_t).sum() / num_fg_denom
                if self.use_l1
                else outputs.new_tensor(0.0)
            )

            pred_q = quad_preds_px.view(-1, 8)[fg_masks_t]
            quad_loss_vec = None
            if pred_q.numel() > 0:
                gq4 = quad_targets_t.view(-1, 4, 2)
                if self.four_way_corners and self.square_aspect_thresh <= 0.0:
                    quad_loss_vec = compute_quad_corner_loss(
                        pred_q, quad_targets_t, quad_diag_t, None, four_way_all=True
                    )
                else:
                    if self.four_way_corners:
                        edge01 = torch.linalg.vector_norm(gq4[:, 1] - gq4[:, 0], dim=1)
                        edge12 = torch.linalg.vector_norm(gq4[:, 2] - gq4[:, 1], dim=1)
                        edge23 = torch.linalg.vector_norm(gq4[:, 3] - gq4[:, 2], dim=1)
                        edge30 = torch.linalg.vector_norm(gq4[:, 0] - gq4[:, 3], dim=1)
                        m02 = 0.5 * (edge01 + edge23)
                        m13 = 0.5 * (edge12 + edge30)
                        card_ratio_sl = torch.minimum(m02, m13) / torch.maximum(m02, m13).clamp(min=1e-6)
                        # Recompute effective_sq directly from gt_classes and gt_quads so aspect gating
                        # always honors four_way_corners and square_aspect_thresh regardless of column 13.
                        effective_sq = quad_is_hand_t | (card_ratio_sl >= self.square_aspect_thresh)
                    else:
                        effective_sq = quad_is_hand_t
                    quad_loss_vec = compute_quad_corner_loss(
                        pred_q, quad_targets_t, quad_diag_t, effective_sq, four_way_all=False
                    )
                loss_quad = self._reduce_quad_loss(quad_loss_vec, fg_level_ids, num_fg_denom)
                convex_loss_vec = compute_quad_convexity_loss(pred_q, quad_diag_t)
                loss_convex = self._reduce_quad_loss(convex_loss_vec, fg_level_ids, num_fg_denom)
                if self.quad_giou_weight > 0.0:
                    pq4 = pred_q.view(-1, 4, 2)
                    pred_xyxy = torch.stack(
                        [pq4[:, :, 0].min(1).values, pq4[:, :, 1].min(1).values,
                         pq4[:, :, 0].max(1).values, pq4[:, :, 1].max(1).values],
                        dim=1,
                    )
                    gt_xyxy = torch.stack(
                        [gq4[:, :, 0].min(1).values, gq4[:, :, 1].min(1).values,
                         gq4[:, :, 0].max(1).values, gq4[:, :, 1].max(1).values],
                        dim=1,
                    )
                    qgiou_loss_vec = _giou_loss_xyxy(pred_xyxy, gt_xyxy)
                    loss_qgiou = self._reduce_quad_loss(qgiou_loss_vec, fg_level_ids, num_fg_denom)
                else:
                    loss_qgiou = outputs.new_tensor(0.0)
            else:
                loss_quad = outputs.new_tensor(0.0)
                loss_qgiou = outputs.new_tensor(0.0)
                loss_convex = outputs.new_tensor(0.0)

            reg_weight = 5.0
            total = (
                reg_weight * loss_iou
                + loss_obj
                + loss_cls
                + loss_l1
                + self.quad_loss_weight * loss_quad
                + self.quad_convex_weight * loss_convex
            )
            if self.quad_giou_weight > 0.0:
                total = total + self.quad_giou_weight * loss_qgiou
            comps = {
                "total_loss": float(total.detach()),
                "loss_iou": float(loss_iou.detach()),
                "loss_obj": float(loss_obj.detach()),
                "loss_cls": float(loss_cls.detach()),
                "loss_quad": float(loss_quad.detach()),
                "loss_qgiou": float(loss_qgiou.detach()),
                "loss_convex": float(loss_convex.detach()),
                "num_fg": float(num_fg),
            }
            for lvl, s in enumerate(self.strides):
                s_int = int(s)
                if quad_loss_vec is not None:
                    lvl_mask = fg_level_ids == lvl
                    lvl_cnt = int(lvl_mask.sum().item())
                    comps[f"fg_s{s_int}"] = float(lvl_cnt)
                    comps[f"loss_quad_s{s_int}"] = (
                        float(quad_loss_vec[lvl_mask].detach().mean()) if lvl_cnt > 0 else 0.0
                    )
                else:
                    comps[f"fg_s{s_int}"] = 0.0
                    comps[f"loss_quad_s{s_int}"] = 0.0
            self.last_loss_components = comps
            # YOLOX.forward unpacks exactly 6 values from self.head(...)
            return total, loss_iou, loss_obj, loss_cls, loss_quad, loss_qgiou

    exp = get_exp(None, QUAD_ARCHS[arch]["exp_name"])
    exp.num_classes = num_classes
    model = exp.get_model()
    model.head = QuadIgnoreHead(model.head)

    if pretrained_path is not None and pretrained_path.is_file():
        from cardvision.export.checkpoint import load_checkpoint, state_dict_of

        sd = state_dict_of(load_checkpoint(pretrained_path, trust=trust_checkpoint))
        own = model.state_dict()
        is_quad_ckpt = any(k.startswith("head.quad_preds.") for k in sd)
        matched_backbone = 0
        matched_total = 0
        for k, v in sd.items():
            if k in own and own[k].shape == v.shape and (is_quad_ckpt or not k.startswith("head.cls_preds.")):
                own[k] = v
                matched_total += 1
                if k.startswith("backbone."):
                    matched_backbone += 1
        if matched_backbone == 0 or matched_total == 0:
            raise ValueError(
                f"{pretrained_path}: checkpoint matched {matched_total} tensors ({matched_backbone} backbone) "
                f"for {arch} — refusing silent wrong-architecture warm start"
            )
        model.load_state_dict(own, strict=True)
    return model


# --------------------------------------------------------------------------- multi-stream dataset & trainer
def _load_stream_records(spec: QuadStreamSpec, *, num_classes: int = QUAD_NUM_CLASSES) -> list[dict[str, Any]]:
    path = Path(spec.jsonl)
    if not path.is_file():
        raise FileNotFoundError(f"stream {spec.name!r}: manifest not found at {path}")
    root = Path(spec.root) if spec.root is not None else path.parent
    out: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        img_path = Path(rec["image"])
        rec["_abs_image"] = str(img_path if img_path.is_absolute() else (root / img_path))
        rec["_hand_supervised"] = bool(rec.get("hand_supervised", spec.hand_supervised))
        rec["_has_cards"] = bool(rec.get("has_cards", spec.has_cards))
        raw_boxes = rec.get("targets") if "targets" in rec else rec.get("boxes", [])
        raw_ignores = rec.get("ignores") if "ignores" in rec else rec.get("ignore_boxes", [])
        if not rec["_has_cards"] and not raw_ignores and not spec.allow_empty_ignores and not rec.get("card_free_negative", False):
            raise ValueError(
                f"stream {spec.name!r} line {line_no} ({rec['image']}): has_cards=False requires non-empty "
                "ignores/ignore_boxes (or card_free_negative=true / allow_empty_ignores=true) so unlabeled cards "
                "are not penalized as background"
            )
        for b in raw_boxes:
            cls = int(b.get("cls", 0))
            if cls < 0 or cls >= num_classes:
                raise ValueError(
                    f"stream {spec.name!r} line {line_no}: class {cls} out of range [0, {num_classes})"
                )
        out.append(rec)
    if not out:
        raise ValueError(f"stream {spec.name!r}: {path} has zero rows")
    return out


def clip_and_pack_quad_targets(
    targets: list[tuple[int, np.ndarray, bool, bool, tuple[float, float, float, float]]],
    ignores: list[list[float]],
    max_targets: int,
) -> tuple[np.ndarray, list[list[float]]]:
    """Pack up to ``max_targets`` quad rows (15 cols) and push any overflow targets into ``ignores``."""
    t_arr = np.zeros((max_targets, 15), dtype=np.float32)
    ign_out = list(ignores)
    for k, (cls, q, is_sq, h_sup, clipped_xyxy) in enumerate(targets):
        cx0, cy0, cx1, cy1 = clipped_xyxy
        if k >= max_targets:
            if (cx1 - cx0) > 4.0 and (cy1 - cy0) > 4.0:
                ign_out.append([cx0, cy0, cx1, cy1])
            continue
        t_arr[k, 0] = float(cls)
        t_arr[k, 1:5] = [0.5 * (cx0 + cx1), 0.5 * (cy0 + cy1), cx1 - cx0, cy1 - cy0]
        t_arr[k, 5:13] = q.reshape(8)
        t_arr[k, 13] = 1.0 if is_sq else 0.0
        t_arr[k, 14] = 1.0 if h_sup else 0.0
    return t_arr, ign_out


def _quad_collate(batch: list[tuple[Any, Any, Any, bool]]) -> tuple[Any, Any, list[Any], list[bool]]:
    import torch

    imgs = torch.stack([b[0] for b in batch], dim=0)
    targets = torch.stack([b[1] for b in batch], dim=0)
    ignores = [b[2] for b in batch]
    hand_sups = [b[3] for b in batch]
    return imgs, targets, ignores, hand_sups


def train_quad(
    config: QuadTrainConfig,
    out_dir: str | Path,
    *,
    init: str | Path | None = None,
    download_pretrained: bool = False,
    trust_checkpoint: bool = False,
    device: str = "auto",
    overwrite: bool = False,
    config_sha256: str | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Train a 3-class 4-corner quad YOLOX detector and save ``last.pth``, ``run.json``, and ``metrics.json``."""
    import cv2
    import torch
    from torch.utils.data import DataLoader, Dataset

    from cardvision.train_detector.model import RANDOM_INIT, learning_rate
    from cardvision.train_detector.trainer import (
        CHECKPOINT_NAME,
        DIVERGED_NAME,
        LOG_NAME,
        METRICS_NAME,
        RUN_RECORD,
        Diverged,
        choose_device,
    )

    say = log if log is not None else (lambda _line: None)
    out_dir = Path(out_dir)
    if (out_dir / CHECKPOINT_NAME).exists() and not overwrite:
        raise FileExistsError(f"{out_dir} already holds {CHECKPOINT_NAME}; pass --overwrite to replace it")

    chosen = choose_device(device)
    dev = torch.device(chosen)
    stream_rows = [(spec, _load_stream_records(spec, num_classes=config.num_classes)) for spec in config.streams]
    weights = [spec.weight for spec, _ in stream_rows]
    weight_sum = sum(weights)
    probs = [w / weight_sum for w in weights]

    val_rows: list[dict[str, Any]] = []
    if config.val_jsonl:
        val_spec = QuadStreamSpec(
            name="val",
            jsonl=config.val_jsonl,
            weight=1.0,
            root=config.val_root,
            hand_supervised=True,
            has_cards=True,
            allow_empty_ignores=True,
        )
        val_rows = _load_stream_records(val_spec, num_classes=config.num_classes)

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    named_init = init if init is not None else config.init
    ckpt_path: Path | None
    if named_init is None:
        ckpt_path = fetch_quad_pretrained(config.arch, download=download_pretrained)
    elif str(named_init) == RANDOM_INIT:
        ckpt_path = None
    else:
        ckpt_path = Path(named_init)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"{ckpt_path}: init checkpoint not found")

    model = build_yolox_quad(
        arch=config.arch,
        num_classes=config.num_classes,
        pretrained_path=ckpt_path,
        quad_loss_weight=config.quad_loss_weight,
        quad_giou_weight=config.quad_giou_weight,
        quad_convex_weight=config.quad_convex_weight,
        per_level_quad_loss=config.per_level_quad_loss,
        stride_quad_weights=config.stride_quad_weights,
        four_way_corners=config.four_way_corners,
        square_aspect_thresh=config.square_aspect_thresh,
        ignore_overlap=config.ignore_overlap,
        trust_checkpoint=trust_checkpoint,
    ).to(dev)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    opt_cfg = config.optimizer
    param_groups = split_quad_param_groups(
        model.named_parameters(),
        head_lr_mult=config.head_lr_mult,
        base_lr=opt_cfg.lr,
    )
    if opt_cfg.name == "sgd":
        optimizer: torch.optim.Optimizer = torch.optim.SGD(
            param_groups, lr=opt_cfg.lr, momentum=opt_cfg.momentum,
            weight_decay=opt_cfg.weight_decay, nesterov=True,
        )
    else:
        optimizer = torch.optim.AdamW(param_groups, lr=opt_cfg.lr, weight_decay=opt_cfg.weight_decay)

    class _QuadDataset(Dataset):
        def __init__(self) -> None:
            self.total = config.steps * config.batch_size
            self.no_aug_idx = config.no_augment_from * config.batch_size
            self.aug = config.augment

        def __len__(self) -> int:
            return self.total

        def _read_sample(self, rec: dict[str, Any]) -> tuple[np.ndarray, list[dict[str, Any]], list[list[float]]]:
            img = cv2.imread(rec["_abs_image"], cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(f"failed to decode training image {rec['_abs_image']}")
            boxes = rec.get("targets") if "targets" in rec else rec.get("boxes", [])
            ignores = rec.get("ignores") if "ignores" in rec else rec.get("ignore_boxes", [])
            return img, boxes, ignores

        def _project_sample(
            self,
            rec: dict[str, Any],
            rng: random.Random,
            *,
            use_aug: bool,
            intensity: float = 1.0,
        ) -> tuple[np.ndarray, list[tuple[int, np.ndarray, bool, bool, tuple[float, float, float, float]]], list[list[float]]]:
            img, raw_boxes, raw_ignores = self._read_sample(rec)
            h, w = img.shape[:2]
            ow, oh = config.input_w, config.input_h
            h_sup = bool(rec["_hand_supervised"])
            if use_aug:
                h_mat = build_projective_matrix(w, h, ow, oh, rng, self.aug, intensity=intensity)
                canvas = cv2.warpPerspective(
                    img, h_mat, (ow, oh),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(114, 114, 114),
                )
                canvas = random_photometric(canvas, rng, self.aug, intensity=intensity)
            else:
                ratio = min(oh / h, ow / w)
                nw, nh = int(round(w * ratio)), int(round(h * ratio))
                canvas = np.full((oh, ow, 3), 114, dtype=np.uint8)
                canvas[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
                h_mat = np.array([[ratio, 0, 0], [0, ratio, 0], [0, 0, 1]], dtype=np.float32)

            min_short = max(7.0, 9.0 * (ow / 960.0))
            targets: list[tuple[int, np.ndarray, bool, bool, tuple[float, float, float, float]]] = []
            ign_out: list[list[float]] = []
            for b in raw_boxes:
                cls = int(b.get("cls", 0))
                if cls < 0 or cls >= config.num_classes:
                    continue
                if "quad" in b and b["quad"] is not None:
                    q_src = np.asarray(b["quad"], dtype=np.float32).reshape(4, 2)
                else:
                    bx, by, bw, bh = [float(v) for v in b["box"]]
                    q_src = np.array([[bx, by], [bx + bw, by], [bx + bw, by + bh], [bx, by + bh]], dtype=np.float32)
                q_dst = transform_points_homography(q_src, h_mat, min_denom=self.aug.min_proj_denom)
                if not np.all(np.isfinite(q_dst)):
                    continue
                x0, y0 = float(q_dst[:, 0].min()), float(q_dst[:, 1].min())
                x1, y1 = float(q_dst[:, 0].max()), float(q_dst[:, 1].max())
                cx0, cy0 = max(0.0, x0), max(0.0, y0)
                cx1, cy1 = min(float(ow), x1), min(float(oh), y1)
                orig_area = max(1.0, (x1 - x0) * (y1 - y0))
                in_area = max(0.0, cx1 - cx0) * max(0.0, cy1 - cy0)
                if in_area <= 0.0:
                    continue
                vis_frac = in_area / orig_area
                short_side = min(cx1 - cx0, cy1 - cy0)
                ctr_x, ctr_y = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                cent_x, cent_y = float(q_dst[:, 0].mean()), float(q_dst[:, 1].mean())
                center_in = (0.0 <= ctr_x <= ow and 0.0 <= ctr_y <= oh and 0.0 <= cent_x <= ow and 0.0 <= cent_y <= oh)
                if vis_frac < 0.40 or short_side < min_short or not center_in or not _is_convex_quad_np(q_dst):
                    if in_area > 36.0:
                        ign_out.append([cx0, cy0, cx1, cy1])
                    continue
                is_card = cls != 2
                q_canon, ratio_sl = canonicalize_quad_np(q_dst, is_card=is_card)
                is_sq = uses_four_way_symmetry(
                    ratio_sl,
                    is_card=is_card,
                    four_way_corners=config.four_way_corners,
                    square_aspect_thresh=config.square_aspect_thresh,
                )
                targets.append((cls, q_canon, is_sq, h_sup, (cx0, cy0, cx1, cy1)))

            for ig in raw_ignores:
                if len(ig) == 4:
                    ix0, iy0, ix1, iy1 = [float(v) for v in ig]
                    ic = np.array([[ix0, iy0], [ix1, iy0], [ix1, iy1], [ix0, iy1]], dtype=np.float32)
                    idst = transform_points_homography(ic, h_mat, min_denom=self.aug.min_proj_denom)
                    if not np.all(np.isfinite(idst)):
                        continue
                    nx0 = float(np.clip(idst[:, 0].min(), 0.0, ow - 1))
                    ny0 = float(np.clip(idst[:, 1].min(), 0.0, oh - 1))
                    nx1 = float(np.clip(idst[:, 0].max(), 0.0, ow - 1))
                    ny1 = float(np.clip(idst[:, 1].max(), 0.0, oh - 1))
                    if (nx1 - nx0) > 4.0 and (ny1 - ny0) > 4.0:
                        ign_out.append([nx0, ny0, nx1, ny1])
            return canvas, targets, ign_out

        def _mosaic(
            self, rng: random.Random
        ) -> tuple[np.ndarray, list[tuple[int, np.ndarray, bool, bool, tuple[float, float, float, float]]], list[list[float]], bool]:
            ow, oh = config.input_w, config.input_h
            yc = rng.randint(int(oh * 0.32), int(oh * 0.68))
            xc = rng.randint(int(ow * 0.32), int(ow * 0.68))
            canvas = np.full((oh, ow, 3), 114, dtype=np.uint8)
            all_t: list[tuple[int, np.ndarray, bool, bool, tuple[float, float, float, float]]] = []
            all_i: list[list[float]] = []
            any_hand_sup = False
            min_short = max(7.0, 9.0 * (ow / 960.0))
            for dx0, dy0, dx1, dy1 in ((0, 0, xc, yc), (xc, 0, ow, yc), (0, yc, xc, oh), (xc, yc, ow, oh)):
                s_idx = rng.choices(range(len(stream_rows)), weights=probs, k=1)[0]
                _, rows = stream_rows[s_idx]
                rec = rows[rng.randrange(len(rows))]
                tile_hsup = bool(rec["_hand_supervised"])
                any_hand_sup = any_hand_sup or tile_hsup
                tile_img, tile_t, tile_i = self._project_sample(rec, rng, use_aug=True, intensity=1.0)
                tw, th = dx1 - dx0, dy1 - dy0
                sx0 = rng.randint(0, max(0, ow - tw))
                sy0 = rng.randint(0, max(0, oh - th))
                canvas[dy0:dy1, dx0:dx1] = tile_img[sy0 : sy0 + th, sx0 : sx0 + tw]
                ox, oy = float(dx0 - sx0), float(dy0 - sy0)
                for cls, q, is_sq, target_hsup, _clipped in tile_t:
                    q_sh = q.copy()
                    q_sh[:, 0] += ox
                    q_sh[:, 1] += oy
                    x0, y0 = float(q_sh[:, 0].min()), float(q_sh[:, 1].min())
                    x1, y1 = float(q_sh[:, 0].max()), float(q_sh[:, 1].max())
                    cx0, cy0 = max(float(dx0), x0), max(float(dy0), y0)
                    cx1, cy1 = min(float(dx1), x1), min(float(dy1), y1)
                    orig_a = max(1.0, (x1 - x0) * (y1 - y0))
                    in_a = max(0.0, cx1 - cx0) * max(0.0, cy1 - cy0)
                    if in_a <= 0.0:
                        continue
                    ctr_x, ctr_y = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                    cent_x, cent_y = float(q_sh[:, 0].mean()), float(q_sh[:, 1].mean())
                    center_in_tile = (dx0 <= ctr_x <= dx1 and dy0 <= ctr_y <= dy1 and dx0 <= cent_x <= dx1 and dy0 <= cent_y <= dy1)
                    if (in_a / orig_a) < 0.55 or min(cx1 - cx0, cy1 - cy0) < min_short or not center_in_tile:
                        if in_a > 36.0:
                            all_i.append([cx0, cy0, cx1, cy1])
                        continue
                    all_t.append((cls, q_sh, is_sq, target_hsup, (cx0, cy0, cx1, cy1)))
                for ix0, iy0, ix1, iy1 in tile_i:
                    nx0, ny0 = max(float(dx0), ix0 + ox), max(float(dy0), iy0 + oy)
                    nx1, ny1 = min(float(dx1), ix1 + ox), min(float(dy1), iy1 + oy)
                    if (nx1 - nx0) > 4.0 and (ny1 - ny0) > 4.0:
                        all_i.append([nx0, ny0, nx1, ny1])
            return canvas, all_t, all_i, any_hand_sup

        def __getitem__(self, idx: int):
            rng = random.Random(config.seed * 1_000_003 + idx * 7919)
            in_final_phase = idx >= self.no_aug_idx
            if not in_final_phase and rng.random() < self.aug.mosaic_prob:
                canvas, targets, ign, hand_sup = self._mosaic(rng)
            else:
                s_idx = rng.choices(range(len(stream_rows)), weights=probs, k=1)[0]
                _, rows = stream_rows[s_idx]
                rec = rows[rng.randrange(len(rows))]
                # In the final phase, disable Mosaic and scale augmentation by
                # final_aug_intensity (default 0.65; set 0.0 for clean upright frames).
                intensity = self.aug.final_aug_intensity if in_final_phase else 1.0
                canvas, targets, ign = self._project_sample(rec, rng, use_aug=intensity > 0.0, intensity=intensity)
                hand_sup = bool(rec["_hand_supervised"])

            t_arr, ign = clip_and_pack_quad_targets(targets, ign, self.aug.max_targets)
            img_t = torch.from_numpy(np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32))
            ign_t = torch.tensor(ign, dtype=torch.float32) if ign else torch.zeros((0, 4), dtype=torch.float32)
            return img_t, torch.from_numpy(t_arr), ign_t, hand_sup

    out_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "format": QUAD_RECORD_FORMAT,
        "formatVersion": QUAD_RECORD_VERSION,
        "arch": config.arch,
        "quad": True,
        "input": [config.input_w, config.input_h],
        "classes": config.num_classes,
        "seed": config.seed,
        "steps": config.steps,
        "config": config.to_json(),
        "configSha256": config_sha256,
        "init": str(ckpt_path) if ckpt_path is not None else RANDOM_INIT,
        "streams": {spec.name: {"count": len(rows), "weight": spec.weight} for spec, rows in stream_rows},
        "device": chosen,
    }
    (out_dir / RUN_RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    dataset = _QuadDataset()
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.workers,
        collate_fn=_quad_collate,
        drop_last=True,
        pin_memory=dev.type == "cuda",
    )

    def _eval_val_loss() -> float | None:
        if not val_rows:
            return None
        val_rng = random.Random(config.seed + 999)
        ema_was_training = ema.training
        ema.train()
        ema.head.use_l1 = False
        tot_loss = 0.0
        n_batches = 0
        try:
            with torch.no_grad():
                for start in range(0, len(val_rows), max(1, min(8, config.batch_size))):
                    batch_recs = val_rows[start : start + max(1, min(8, config.batch_size))]
                    b_imgs, b_targs, b_igns, b_hs = [], [], [], []
                    for vr in batch_recs:
                        c_img, v_t, v_i = dataset._project_sample(vr, val_rng, use_aug=False)
                        ta, v_i = clip_and_pack_quad_targets(v_t, v_i, config.augment.max_targets)
                        b_imgs.append(torch.from_numpy(np.ascontiguousarray(c_img.transpose(2, 0, 1), dtype=np.float32)))
                        b_targs.append(torch.from_numpy(ta))
                        b_igns.append(torch.tensor(v_i, dtype=torch.float32) if v_i else torch.zeros((0, 4), dtype=torch.float32))
                        b_hs.append(bool(vr["_hand_supervised"]))
                    ema.head.ignore_boxes = [ig.to(dev) for ig in b_igns]
                    ema.head.hand_supervised = b_hs
                    v_out = ema(torch.stack(b_imgs).to(dev), torch.stack(b_targs).to(dev))
                    v_l = float((v_out["total_loss"] if isinstance(v_out, dict) else v_out[0]).detach())
                    if math.isfinite(v_l):
                        tot_loss += v_l
                        n_batches += 1
        finally:
            ema.train(ema_was_training)
        return (tot_loss / n_batches) if n_batches > 0 else None

    def _save_ckpt(path: Path, extra_summary: dict[str, Any]) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(
            {
                "model": {k: v.detach().cpu() for k, v in ema.state_dict().items()},
                "raw": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "arch": config.arch,
                "quad": True,
                "input": [config.input_w, config.input_h],
                "num_classes": config.num_classes,
                "summary": extra_summary,
                "config": config.to_json(),
            },
            tmp,
        )
        os.replace(tmp, path)

    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    losses: list[float] = []
    best_val_loss: float | None = None
    best_step: int | None = None
    started = time.time()
    model.train()
    say(f"training quad {config.arch} ({config.input_w}x{config.input_h}) for {config.steps} steps on {chosen}")

    with open(out_dir / LOG_NAME, "w", encoding="utf-8") as log_file:
        for step, (imgs, targets, ignores, hand_sups) in enumerate(loader):
            lr = learning_rate(step, opt_cfg.lr, opt_cfg.warmup_steps, config.no_augment_from, opt_cfg.final_lr_ratio)
            apply_param_group_lrs(optimizer.param_groups, lr)
            head_lr = next((pg["lr"] for pg in optimizer.param_groups if pg.get("name") == "head"), lr)
            model.head.use_l1 = step >= config.no_augment_from
            model.head.ignore_boxes = [ig.to(dev) for ig in ignores]
            model.head.hand_supervised = hand_sups
            imgs = imgs.to(dev, non_blocking=True)
            targets = targets.to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                out = model(imgs, targets)
            loss = out["total_loss"] if isinstance(out, dict) else out[0]
            comps = dict(getattr(model.head, "last_loss_components", {}))
            if "total_loss" not in comps:
                comps["total_loss"] = float(loss.detach())
            if not torch.isfinite(loss):
                (out_dir / DIVERGED_NAME).write_text(json.dumps({"step": step + 1}) + "\n", encoding="utf-8")
                raise Diverged(f"quad detector loss diverged at step {step + 1}")
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), opt_cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), opt_cfg.grad_clip)
                optimizer.step()

            decay = opt_cfg.ema_decay * (1.0 - math.exp(-(step + 1) / 200.0))
            with torch.no_grad():
                msd = model.state_dict()
                for k, v in ema.state_dict().items():
                    if v.dtype.is_floating_point:
                        v.mul_(decay).add_(msd[k].detach(), alpha=1.0 - decay)
                    else:
                        v.copy_(msd[k])

            loss_val = comps["total_loss"]
            losses.append(loss_val)
            log_row: dict[str, Any] = {"step": step + 1, "lr": lr, "head_lr": head_lr, **comps}
            if config.checkpoint_every > 0 and (step + 1) % config.checkpoint_every == 0 and (step + 1) < config.steps:
                v_loss = _eval_val_loss()
                if v_loss is not None:
                    log_row["val_loss"] = round(v_loss, 4)
                    if best_val_loss is None or v_loss < best_val_loss:
                        best_val_loss = v_loss
                        best_step = step + 1
                        _save_ckpt(out_dir / "best.pth", {"step": step + 1, "valLoss": v_loss})
                _save_ckpt(out_dir / f"step_{step + 1}.pth", {"step": step + 1, "loss": loss_val, "valLoss": v_loss})
                say(f"saved checkpoint step_{step + 1}.pth" + (f" (val_loss {v_loss:.4f})" if v_loss is not None else ""))

            log_file.write(json.dumps(log_row) + "\n")
            log_file.flush()
            if step < 2 or (step + 1) % 50 == 0 or step + 1 == config.steps:
                say(
                    f"step {step + 1}/{config.steps}  lr {lr:.6f}  total {loss_val:.4f}  "
                    f"iou {comps.get('loss_iou', 0.0):.3f} obj {comps.get('loss_obj', 0.0):.3f} "
                    f"cls {comps.get('loss_cls', 0.0):.3f} quad {comps.get('loss_quad', 0.0):.3f} "
                    f"conv {comps.get('loss_convex', 0.0):.3f} fg {comps.get('num_fg', 0.0):.0f}"
                )

    final_val = _eval_val_loss()
    summary = {
        "arch": config.arch,
        "quad": True,
        "input": [config.input_w, config.input_h],
        "classes": config.num_classes,
        "steps": len(losses),
        "firstLoss": losses[0],
        "lastLoss": losses[-1],
        "finalValLoss": final_val,
        "bestValLoss": best_val_loss,
        "bestStep": best_step,
        "wallMinutes": round((time.time() - started) / 60.0, 2),
        "device": chosen,
    }
    if final_val is not None and (best_val_loss is None or final_val < best_val_loss):
        summary["bestValLoss"] = final_val
        summary["bestStep"] = len(losses)
        _save_ckpt(out_dir / "best.pth", summary)
    _save_ckpt(out_dir / CHECKPOINT_NAME, summary)
    (out_dir / METRICS_NAME).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
