# SPDX-License-Identifier: Apache-2.0
"""Tests for native 4-corner quad detector training, geometry, config, and CLI wiring."""

from __future__ import annotations

import importlib.util
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cardvision import cli
from cardvision.train_detector.model import learning_rate
from cardvision.train_detector.quad import (
    QUAD_ARCHS,
    QuadAugment,
    QuadStreamSpec,
    QuadTrainConfig,
    _homography_denoms,
    _is_convex_quad_np,
    _load_stream_records,
    apply_param_group_lrs,
    build_projective_matrix,
    canonicalize_quad_np,
    clip_and_pack_quad_targets,
    fpn_level_ranges,
    load_quad_config,
    parse_quad_config,
    quad_aspect_ratio_np,
    reduce_quad_loss_np,
    split_quad_param_groups,
    transform_points_homography,
    uses_four_way_symmetry,
)

_HAS_TORCH = importlib.util.find_spec("torch") is not None
_HAS_YOLOX = importlib.util.find_spec("yolox") is not None


def test_parse_and_load_quad_config_defaults_and_validation(tmp_path: Path) -> None:
    stream_file = tmp_path / "train.jsonl"
    stream_file.write_text("", encoding="utf-8")
    cfg_file = tmp_path / "quad.json"
    cfg_file.write_text(
        json.dumps({
            "arch": "yolox-s",
            "steps": 1200,
            "batch_size": 8,
            "streams": [
                {"name": "comp", "jsonl": "train.jsonl", "weight": 0.6},
                {"name": "hands", "jsonl": "train.jsonl", "weight": 0.4, "hand_supervised": True, "has_cards": False},
            ],
            "augment": {"perspective_prob": 0.55, "aspect_range": [0.78, 1.28]},
            "optimizer": {"name": "adamw", "lr": 3e-4},
        }),
        encoding="utf-8",
    )
    cfg = load_quad_config(cfg_file)
    assert cfg.arch == "yolox-s"
    assert (cfg.input_w, cfg.input_h, cfg.num_classes) == (960, 544, 3)
    assert cfg.no_augment_from == 1080
    assert len(cfg.streams) == 2
    assert Path(cfg.streams[0].jsonl) == stream_file
    assert cfg.streams[1].has_cards is False
    assert cfg.augment.perspective_prob == pytest.approx(0.55)
    assert cfg.augment.aspect_range == (0.78, 1.28)
    assert cfg.optimizer.lr == pytest.approx(3e-4)
    assert cfg.quad_giou_weight == 0.0
    assert cfg.per_level_quad_loss is False
    assert cfg.stride_quad_weights == (1.0, 1.0, 1.0)
    assert cfg.square_aspect_thresh == pytest.approx(0.0)
    assert cfg.head_lr_mult == pytest.approx(1.0)
    assert cfg.augment.final_aug_intensity == pytest.approx(0.65)

    nano = parse_quad_config({"arch": "yolox-nano", "streams": [{"jsonl": "a.jsonl"}]})
    assert (nano.input_w, nano.input_h) == (640, 384)
    assert set(QUAD_ARCHS) == {"yolox-nano", "yolox-s"}

    with pytest.raises(ValueError, match="unsupported quad arch"):
        parse_quad_config({"arch": "yolox-x", "streams": [{"jsonl": "a.jsonl"}]})
    with pytest.raises(ValueError, match="multiples of 32"):
        parse_quad_config({"arch": "yolox-s", "input_w": 500, "streams": [{"jsonl": "a.jsonl"}]})
    with pytest.raises(ValueError, match="at least one entry"):
        parse_quad_config({"arch": "yolox-s", "streams": []})
    with pytest.raises(ValueError, match="duplicate stream name"):
        parse_quad_config({"arch": "yolox-s", "streams": [{"name": "a", "jsonl": "a.jsonl"}, {"name": "a", "jsonl": "b.jsonl"}]})
    with pytest.raises(ValueError, match="must be a boolean"):
        parse_quad_config({"arch": "yolox-s", "streams": [{"jsonl": "a.jsonl", "hand_supervised": "false"}]})


def test_virtual_camera_homography_cheirality_and_steep_pitch() -> None:
    rng = random.Random(7)
    aug = QuadAugment(perspective_prob=1.0, max_pitch_deg=55.0, min_proj_denom=0.25)
    corners = np.array([[0.0, 0.0], [1280.0, 0.0], [1280.0, 720.0], [0.0, 720.0]], dtype=np.float32)
    for _ in range(50):
        h_mat = build_projective_matrix(1280, 720, 960, 544, rng, aug)
        denoms = _homography_denoms(corners, h_mat)
        assert float(denoms.min()) >= 0.25
        warped = transform_points_homography(corners, h_mat, min_denom=0.25)
        assert np.all(np.isfinite(warped))

    # Point crossing behind the camera (w <= 0) must become NaN, never a giant inverted coordinate.
    bad_h = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -0.01, 1.0]], dtype=np.float32)
    out = transform_points_homography(np.array([[10.0, 10.0], [10.0, 200.0]], dtype=np.float32), bad_h, min_denom=0.25)
    assert np.all(np.isfinite(out[0]))
    assert np.all(np.isnan(out[1]))

    # Strict convexity check catches self-crossing bowties.
    cw_rect = np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 60.0], [0.0, 60.0]], dtype=np.float32)
    bowtie = np.array([[0.0, 0.0], [40.0, 60.0], [40.0, 0.0], [0.0, 60.0]], dtype=np.float32)
    assert _is_convex_quad_np(cw_rect) is True
    assert _is_convex_quad_np(bowtie) is False


def test_load_stream_records_enforces_has_cards_ignores_and_valid_classes(tmp_path: Path) -> None:
    missing_ign = tmp_path / "missing_ign.jsonl"
    missing_ign.write_text(json.dumps({"image": "a.jpg", "targets": [{"cls": 2, "box": [0, 0, 50, 50]}]}) + "\n")
    with pytest.raises(ValueError, match="has_cards=False requires non-empty ignores"):
        _load_stream_records(QuadStreamSpec(name="hands", jsonl=str(missing_ign), has_cards=False))

    # Valid when ignores present or explicitly card_free_negative
    ok_ign = tmp_path / "ok_ign.jsonl"
    ok_ign.write_text(
        json.dumps({"image": "a.jpg", "targets": [{"cls": 2, "box": [0, 0, 50, 50]}], "ignores": [[100, 100, 160, 180]]}) + "\n"
        + json.dumps({"image": "b.jpg", "targets": [], "card_free_negative": True}) + "\n"
    )
    rows = _load_stream_records(QuadStreamSpec(name="hands", jsonl=str(ok_ign), has_cards=False))
    assert len(rows) == 2

    bad_cls = tmp_path / "bad_cls.jsonl"
    bad_cls.write_text(json.dumps({"image": "a.jpg", "targets": [{"cls": 5, "box": [0, 0, 50, 50]}]}) + "\n")
    with pytest.raises(ValueError, match="out of range"):
        _load_stream_records(QuadStreamSpec(name="bad", jsonl=str(bad_cls)))


def test_clip_and_pack_quad_targets_overflow_and_per_target_hand_sup() -> None:
    q1 = np.array([[10.0, 10.0], [70.0, 10.0], [70.0, 110.0], [10.0, 110.0]], dtype=np.float32)
    q2 = np.array([[200.0, 50.0], [280.0, 50.0], [280.0, 150.0], [200.0, 150.0]], dtype=np.float32)
    q3 = np.array([[400.0, 60.0], [470.0, 60.0], [470.0, 160.0], [400.0, 160.0]], dtype=np.float32)
    targets = [
        (0, q1, False, False, (10.0, 10.0, 70.0, 110.0)),  # card from hand_supervised=False tile
        (2, q2, True, True, (200.0, 50.0, 280.0, 150.0)),   # hand from hand_supervised=True tile
        (0, q3, False, True, (400.0, 60.0, 470.0, 160.0)),  # overflow beyond max_targets=2 -> ignore!
    ]
    t_arr, ign = clip_and_pack_quad_targets(targets, [], max_targets=2)
    assert t_arr.shape == (2, 15)
    assert t_arr[0, 0] == 0.0 and t_arr[0, 14] == 0.0
    assert t_arr[1, 0] == 2.0 and t_arr[1, 14] == 1.0
    assert ign == [[400.0, 60.0, 470.0, 160.0]]


def test_quad_canonicalization_and_projective_homography() -> None:
    # Counter-clockwise landscape card -> wound CW and rolled so p0->p1 is short edge
    ccw = np.array([[0.0, 0.0], [0.0, 60.0], [100.0, 60.0], [100.0, 0.0]], dtype=np.float32)
    canon, ratio = canonicalize_quad_np(ccw, is_card=True)
    e01 = float(np.hypot(*(canon[1] - canon[0])))
    e12 = float(np.hypot(*(canon[2] - canon[1])))
    assert e01 < e12
    assert ratio == pytest.approx(0.6, abs=1e-4)

    rng = random.Random(42)
    h_mat = build_projective_matrix(1280, 720, 960, 544, rng, QuadAugment(perspective_prob=1.0))
    assert h_mat.shape == (3, 3) and np.all(np.isfinite(h_mat))
    pts = np.array([[200.0, 200.0], [400.0, 200.0], [400.0, 480.0], [200.0, 480.0]], dtype=np.float32)
    warped = transform_points_homography(pts, h_mat)
    assert warped.shape == (4, 2) and np.all(np.isfinite(warped))


def test_quad_cli_flags_present_in_help(capsys) -> None:
    with pytest.raises(SystemExit) as e1:
        cli.main(["train-detector", "--help"])
    assert e1.value.code == 0
    out1 = capsys.readouterr().out
    assert "--quad" in out1 and "--arch" in out1
    assert "--quad-giou-weight" in out1 and "--head-lr-mult" in out1 and "--final-aug-intensity" in out1

    with pytest.raises(SystemExit) as e2:
        cli.main(["export", "--help"])
    assert e2.value.code == 0
    out2 = capsys.readouterr().out
    assert "--quad" in out2 and "--int8-weights" in out2 and "--backbone" in out2


def _corner_angles_deg(quad_4x2: np.ndarray) -> list[float]:
    angles: list[float] = []
    for i in range(4):
        v1 = quad_4x2[(i - 1) % 4] - quad_4x2[i]
        v2 = quad_4x2[(i + 1) % 4] - quad_4x2[i]
        cos_a = float(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12), -1.0, 1.0))
        angles.append(math.degrees(math.acos(cos_a)))
    return angles


def test_qgiou_zero_equilibrium_vs_shear_on_rotation_ambiguous_targets() -> None:
    # Symmetric distribution of tilted 63x88 rectangular cards normalized by AABB diagonal.
    # On a rotation-blind head output, min/max enclosing-AABB GIoU routes outward gradients
    # solely through two argmin/argmax corners and breaks orthogonality into shear.
    hw, hh = 31.5, 44.0
    base = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float64)
    g_list = []
    b_list = []
    for ang_deg in (-35.0, -20.0, 0.0, 20.0, 35.0):
        rad = math.radians(ang_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
        q = base @ rot.T
        x0, y0 = float(q[:, 0].min()), float(q[:, 1].min())
        x1, y1 = float(q[:, 0].max()), float(q[:, 1].max())
        bw, bh = x1 - x0, y1 - y0
        diag = math.hypot(bw, bh)
        qc, _ = canonicalize_quad_np(q, is_card=True)
        g_list.append(qc.astype(np.float64) / diag)
        b_list.append(np.array([-0.5 * bw / diag, -0.5 * bh / diag, 0.5 * bw / diag, 0.5 * bh / diag]))
    targets = np.stack(g_list, axis=0)
    boxes = np.stack(b_list, axis=0)

    def smooth_l1(delta: np.ndarray, beta: float = 0.05) -> np.ndarray:
        abs_d = np.abs(delta)
        return np.where(abs_d < beta, 0.5 * delta * delta / beta, abs_d - 0.5 * beta)

    def eval_loss(p_flat: np.ndarray, qgiou_weight: float) -> float:
        p = p_flat.reshape(4, 2)
        best = np.full(len(targets), 1e18, dtype=np.float64)
        for shift in (0, 2):
            gs = np.roll(targets, shift, axis=1)
            best = np.minimum(best, smooth_l1(p[None] - gs).mean(axis=(1, 2)))
        loss_q = float(best.mean())
        if qgiou_weight == 0.0:
            return 8.0 * loss_q
        px0, py0 = p[:, 0].min(), p[:, 1].min()
        px1, py1 = p[:, 0].max(), p[:, 1].max()
        pa = max(0.0, px1 - px0) * max(0.0, py1 - py0)
        tx0, ty0, tx1, ty1 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        ta = (tx1 - tx0) * (ty1 - ty0)
        inter = (
            np.maximum(0.0, np.minimum(px1, tx1) - np.maximum(px0, tx0))
            * np.maximum(0.0, np.minimum(py1, ty1) - np.maximum(py0, ty0))
        )
        union = np.maximum(1e-9, pa + ta - inter)
        c_area = np.maximum(
            1e-9,
            (np.maximum(px1, tx1) - np.minimum(px0, tx0))
            * (np.maximum(py1, ty1) - np.minimum(py0, ty0)),
        )
        giou = inter / union - (c_area - union) / c_area
        return 8.0 * loss_q + qgiou_weight * float((1.0 - giou).mean())

    init_base = np.array([[-0.275, -0.39], [0.275, -0.39], [0.275, 0.39], [-0.275, 0.39]], dtype=np.float64)
    perturb = np.array([[0.005, 0.005], [0.005, -0.005], [-0.005, -0.005], [-0.005, 0.005]], dtype=np.float64)
    max_skew: dict[float, float] = {}
    for qw in (0.0, 2.0):
        p = init_base + perturb
        m_adam = np.zeros_like(p)
        v_adam = np.zeros_like(p)
        eps = 1e-5
        for step in range(1, 251):
            grad = np.zeros_like(p)
            for r in range(4):
                for c in range(2):
                    p[r, c] += eps
                    fp = eval_loss(p.reshape(-1), qw)
                    p[r, c] -= 2.0 * eps
                    fm = eval_loss(p.reshape(-1), qw)
                    p[r, c] += eps
                    grad[r, c] = (fp - fm) / (2.0 * eps)
            m_adam = 0.9 * m_adam + 0.1 * grad
            v_adam = 0.999 * v_adam + 0.001 * grad * grad
            p -= 0.015 * (m_adam / (1.0 - 0.9**step)) / (np.sqrt(v_adam / (1.0 - 0.999**step)) + 1e-8)
        angles = _corner_angles_deg(p)
        max_skew[qw] = max(abs(a - 90.0) for a in angles)

    assert max_skew[0.0] < 1.0
    assert max_skew[2.0] > 5.0


def test_aspect_gated_four_way_symmetry_helper() -> None:
    rect_card = np.array([[0.0, 0.0], [71.0, 0.0], [71.0, 100.0], [0.0, 100.0]], dtype=np.float32)
    near_sq = np.array([[0.0, 0.0], [95.0, 0.0], [95.0, 100.0], [0.0, 100.0]], dtype=np.float32)
    assert quad_aspect_ratio_np(rect_card) == pytest.approx(0.71, abs=1e-5)
    assert quad_aspect_ratio_np(near_sq) == pytest.approx(0.95, abs=1e-5)

    assert uses_four_way_symmetry(0.71, is_card=True, four_way_corners=True) is True
    assert uses_four_way_symmetry(0.71, is_card=True, four_way_corners=True, square_aspect_thresh=0.0) is True
    assert uses_four_way_symmetry(0.71, is_card=True, four_way_corners=False, square_aspect_thresh=0.0) is False
    assert uses_four_way_symmetry(0.71, is_card=False, four_way_corners=False, square_aspect_thresh=0.0) is True
    assert uses_four_way_symmetry(0.71, is_card=True, four_way_corners=True, square_aspect_thresh=0.88) is False
    assert uses_four_way_symmetry(0.95, is_card=True, four_way_corners=True, square_aspect_thresh=0.88) is True
    assert uses_four_way_symmetry(0.88, is_card=True, four_way_corners=True, square_aspect_thresh=0.88) is True
    assert uses_four_way_symmetry(0.95, is_card=True, four_way_corners=False, square_aspect_thresh=0.88) is False
    assert uses_four_way_symmetry(0.50, is_card=False, four_way_corners=False, square_aspect_thresh=0.88) is True
    with pytest.raises(ValueError, match="square_aspect_thresh"):
        uses_four_way_symmetry(0.90, square_aspect_thresh=-0.01)
    with pytest.raises(ValueError, match="square_aspect_thresh"):
        uses_four_way_symmetry(0.90, square_aspect_thresh=1.2)


def test_fpn_level_ranges_and_per_level_quad_loss_reduction() -> None:
    nano_ranges = fpn_level_ranges(640, 384, (8, 16, 32))
    assert nano_ranges == ((0, 3840), (3840, 4800), (4800, 5040))
    s_ranges = fpn_level_ranges(960, 544, (8, 16, 32))
    assert s_ranges == ((0, 8160), (8160, 10200), (10200, 10710))
    with pytest.raises(ValueError, match="divisible"):
        fpn_level_ranges(640, 380, (8, 16, 32))

    # Realistic imbalance: 6 anchors on S8, 34 on S16, 3 on S32 (~7% of positives).
    # Global mean suppresses S32 error (1.0) down to ~0.07; per-level mean gives S32 1/3 weight.
    losses = np.array([0.0] * 6 + [0.0] * 34 + [1.0] * 3, dtype=np.float64)
    levels = np.array([0] * 6 + [1] * 34 + [2] * 3, dtype=np.int64)
    assert reduce_quad_loss_np(losses, levels) == pytest.approx(3.0 / 43.0)
    assert reduce_quad_loss_np(losses, levels, per_level=False) == pytest.approx(3.0 / 43.0)
    assert reduce_quad_loss_np(losses, levels, per_level=True) == pytest.approx(1.0 / 3.0)

    # Custom stride weights scale active levels proportionally.
    weighted = reduce_quad_loss_np(losses, levels, per_level=True, stride_weights=(1.0, 1.0, 2.0))
    assert weighted == pytest.approx(2.0 / 4.0)

    # Stride-32 with 0 positives must not produce NaN or dilute the remaining active levels.
    no_s32_losses = np.array([0.2, 0.2, 0.6, 0.6], dtype=np.float64)
    no_s32_levels = np.array([0, 0, 1, 1], dtype=np.int64)
    res_no_s32 = reduce_quad_loss_np(no_s32_losses, no_s32_levels, per_level=True)
    assert math.isfinite(res_no_s32)
    assert res_no_s32 == pytest.approx(0.4)

    # Empty anchors and zero-weight active level return 0.0 safely.
    assert reduce_quad_loss_np(np.array([]), np.array([], dtype=np.int64), per_level=True) == 0.0
    assert reduce_quad_loss_np(np.array([1.0]), np.array([2]), per_level=True, stride_weights=(1.0, 1.0, 0.0)) == 0.0

    with pytest.raises(ValueError, match="out of range"):
        reduce_quad_loss_np(np.array([1.0]), np.array([3]), num_levels=3)


def test_quad_config_validation_and_param_group_lr_scaling() -> None:
    cfg = parse_quad_config({"streams": [{"jsonl": "a.jsonl"}]})
    assert cfg.quad_giou_weight == 0.0
    assert cfg.per_level_quad_loss is False
    assert cfg.stride_quad_weights == (1.0, 1.0, 1.0)
    assert cfg.head_lr_mult == pytest.approx(1.0)
    assert cfg.square_aspect_thresh == pytest.approx(0.0)
    assert cfg.augment.final_aug_intensity == pytest.approx(0.65)
    assert (
        parse_quad_config({"streams": [{"jsonl": "a.jsonl"}], "square_aspect_thresh": 0.0}).square_aspect_thresh
        == pytest.approx(0.0)
    )

    # Invalid values rejected both in parse_quad_config and direct dataclass construction.
    for bad_cfg in (
        {"head_lr_mult": 0.0},
        {"head_lr_mult": -2.0},
        {"head_lr_mult": True},
        {"head_lr_mult": float("nan")},
        {"head_lr_mult": float("inf")},
        {"square_aspect_thresh": -0.01},
        {"square_aspect_thresh": 1.01},
        {"square_aspect_thresh": False},
        {"square_aspect_thresh": float("nan")},
        {"quad_giou_weight": -0.1},
        {"quad_giou_weight": True},
        {"quad_giou_weight": float("inf")},
        {"per_level_quad_loss": 1},
        {"stride_quad_weights": [1.0, 1.0]},
        {"stride_quad_weights": [0.0, 0.0, 0.0]},
        {"stride_quad_weights": [1.0, -0.5, 1.0]},
        {"stride_quad_weights": [1.0, True, 1.0]},
        {"augment": {"final_aug_intensity": -0.1}},
        {"augment": {"final_aug_intensity": 1.1}},
        {"augment": {"final_aug_intensity": True}},
        {"augment": {"final_aug_intensity": float("nan")}},
    ):
        with pytest.raises(ValueError):
            parse_quad_config({"streams": [{"jsonl": "a.jsonl"}], **bad_cfg})

    # Direct dataclass defaults and list-to-tuple normalization match parsed defaults.
    direct_cfg = QuadTrainConfig(
        streams=(QuadStreamSpec(name="s", jsonl="a.jsonl"),),
        stride_quad_weights=[1.0, 2.0, 3.0],  # type: ignore[arg-type]
    )
    direct_aug = QuadAugment()
    assert direct_cfg.quad_giou_weight == 0.0
    assert direct_cfg.per_level_quad_loss is False
    assert direct_cfg.stride_quad_weights == (1.0, 2.0, 3.0)
    assert isinstance(direct_cfg.stride_quad_weights, tuple)
    assert direct_cfg.head_lr_mult == pytest.approx(1.0)
    assert direct_cfg.square_aspect_thresh == pytest.approx(0.0)
    assert direct_aug.final_aug_intensity == pytest.approx(0.65)

    with pytest.raises(ValueError, match="head_lr_mult"):
        QuadTrainConfig(head_lr_mult=0.0, streams=(QuadStreamSpec(name="s", jsonl="a.jsonl"),))
    with pytest.raises(ValueError, match="final_aug_intensity"):
        QuadAugment(final_aug_intensity=1.5)

    # Differential head LR grouping skips frozen params and preserves ratios across schedule steps.
    named = [
        ("backbone.stem.conv.weight", SimpleNamespace(requires_grad=True)),
        ("backbone.frozen.weight", SimpleNamespace(requires_grad=False)),
        ("head.reg_convs.2.0.weight", SimpleNamespace(requires_grad=True)),
        ("head.quad_preds.2.weight", SimpleNamespace(requires_grad=True)),
    ]
    groups = split_quad_param_groups(named, head_lr_mult=3.0, base_lr=4e-4)
    assert [g["name"] for g in groups] == ["backbone", "head"]
    assert len(groups[0]["params"]) == 1
    assert len(groups[1]["params"]) == 2
    assert groups[0]["lr"] == pytest.approx(4e-4)
    assert groups[1]["lr"] == pytest.approx(1.2e-3)

    for step in (0, 60, 120, 600, 1080, 1200):
        base = learning_rate(step, 4e-4, 120, 1080, 0.05)
        applied = apply_param_group_lrs(groups, base)
        assert applied[0] == pytest.approx(base)
        assert applied[1] == pytest.approx(base * 3.0)
        assert groups[1]["lr"] / groups[0]["lr"] == pytest.approx(3.0)

    uniform = split_quad_param_groups(named, base_lr=4e-4)
    assert uniform[0]["lr"] == pytest.approx(4e-4)
    assert uniform[1]["lr"] == pytest.approx(4e-4)
    assert uniform[1]["lr_mult"] == pytest.approx(1.0)
    head_only = split_quad_param_groups(named[2:], head_lr_mult=3.0, base_lr=4e-4)
    assert [g["name"] for g in head_only] == ["head"]


def test_quad_cli_override_forwarding_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cardvision.train_detector import cli as train_cli
    from cardvision.train_detector import quad as quad_mod

    cfg_file = tmp_path / "quad.json"
    cfg_file.write_text(
        json.dumps({
            "quad_giou_weight": 2.0,
            "head_lr_mult": 1.0,
            "augment": {"final_aug_intensity": 0.5},
            "streams": [{"jsonl": "a.jsonl"}],
        }),
        encoding="utf-8",
    )
    captured: list[QuadTrainConfig] = []
    monkeypatch.setattr(train_cli, "_require_train_extra", lambda: None)
    monkeypatch.setattr(quad_mod, "train_quad", lambda cfg, *_args, **_kw: (captured.append(cfg) or {}))

    # Explicit 0.0 overrides must not be dropped as falsy.
    rc_zero = cli.main([
        "train-detector", "--quad", "--config", str(cfg_file), "--out", str(tmp_path / "out"),
        "--init", "random", "--quad-giou-weight", "0.0", "--head-lr-mult", "2.5", "--final-aug-intensity", "0.0",
    ])
    assert rc_zero == 0
    assert captured[-1].quad_giou_weight == 0.0
    assert captured[-1].head_lr_mult == pytest.approx(2.5)
    assert captured[-1].augment.final_aug_intensity == 0.0

    rc_pos = cli.main([
        "train-detector", "--quad", "--config", str(cfg_file), "--out", str(tmp_path / "out"),
        "--init", "random", "--quad-giou-weight", "1.5", "--head-lr-mult", "4.0", "--final-aug-intensity", "0.35",
    ])
    assert rc_pos == 0
    assert captured[-1].quad_giou_weight == pytest.approx(1.5)
    assert captured[-1].head_lr_mult == pytest.approx(4.0)
    assert captured[-1].augment.final_aug_intensity == pytest.approx(0.35)

    for bad_flag, bad_val in (
        ("--quad-giou-weight", "-1.0"),
        ("--head-lr-mult", "0.0"),
        ("--final-aug-intensity", "1.5"),
    ):
        rc_bad = cli.main([
            "train-detector", "--quad", "--config", str(cfg_file), "--out", str(tmp_path / "out"),
            "--init", "random", bad_flag, bad_val,
        ])
        assert rc_bad == 2


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch is not installed")
def test_quad_corner_loss_permutation_invariance_torch() -> None:
    torch = pytest.importorskip("torch")
    from cardvision.train_detector.quad import compute_quad_convexity_loss, compute_quad_corner_loss

    # Card quad (rectangle 60x100) rotated by 180 deg must have 0 corner loss; 90 deg has >0 loss unless square/hand or four_way_all
    gt = torch.tensor([[10.0, 10.0, 70.0, 10.0, 70.0, 110.0, 10.0, 110.0]], dtype=torch.float32)
    pred_180 = torch.cat([gt[:, 4:8], gt[:, 0:4]], dim=1)
    pred_90 = torch.cat([gt[:, 2:8], gt[:, 0:2]], dim=1)
    diag = torch.tensor([[116.6]], dtype=torch.float32)
    is_card = torch.tensor([False])
    is_hand = torch.tensor([True])

    assert float(compute_quad_corner_loss(pred_180, gt, diag, is_card)[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(compute_quad_corner_loss(pred_90, gt, diag, is_card)[0]) > 0.1
    assert float(compute_quad_corner_loss(pred_90, gt, diag, is_hand)[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(compute_quad_corner_loss(pred_90, gt, diag, is_card, four_way_all=True)[0]) == pytest.approx(0.0, abs=1e-6)

    # Convex CW quad has zero convexity penalty; self-crossing bowtie has strictly positive penalty.
    bowtie = torch.tensor([[10.0, 10.0, 70.0, 110.0, 70.0, 10.0, 10.0, 110.0]], dtype=torch.float32)
    assert float(compute_quad_convexity_loss(gt, diag)[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(compute_quad_convexity_loss(bowtie, diag)[0]) > 0.05


@pytest.mark.skipif(not (_HAS_TORCH and _HAS_YOLOX), reason="PyTorch and YOLOX are not installed")
def test_build_yolox_quad_train_and_eval_forward_contract() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("yolox")
    from cardvision.train_detector.quad import build_yolox_quad

    m = build_yolox_quad("yolox-nano", num_classes=3).train()
    assert m.head.quad_giou_weight == 0.0
    assert m.head.per_level_quad_loss is False
    assert m.head.stride_quad_weights == (1.0, 1.0, 1.0)
    assert m.head.square_aspect_thresh == pytest.approx(0.0)

    # Verify differential head LR groups cover all trainable params with 3x ratio preserved.
    groups = split_quad_param_groups(m.named_parameters(), head_lr_mult=3.0, base_lr=1e-4)
    assert [g["name"] for g in groups] == ["backbone", "head"]
    opt = torch.optim.AdamW(groups, lr=1e-4)
    for step in (0, 50, 100):
        apply_param_group_lrs(opt.param_groups, learning_rate(step, 1e-4, 20, 100, 0.05))
        assert opt.param_groups[1]["lr"] / opt.param_groups[0]["lr"] == pytest.approx(3.0)

    x = torch.zeros(2, 3, 384, 640)
    t = torch.zeros(2, 6, 15)
    t[0, 0] = torch.tensor([0, 100, 100, 60, 84, 70, 58, 130, 58, 130, 142, 70, 142, 0, 0])
    t[1, 0] = torch.tensor([2, 200, 180, 90, 90, 155, 135, 245, 135, 245, 225, 155, 225, 1, 1])
    m.head.ignore_boxes = [torch.zeros(0, 4), torch.tensor([[50.0, 50.0, 110.0, 134.0]])]
    m.head.hand_supervised = [False, True]
    out = m(x, t)
    loss = out["total_loss"] if isinstance(out, dict) else out[0]
    assert torch.isfinite(loss)
    assert "loss_convex" in m.head.last_loss_components
    assert m.head.last_loss_components["loss_qgiou"] == 0.0
    assert "loss_quad_s32" in m.head.last_loss_components
    m.eval()
    with torch.no_grad():
        ev = m(x[:1])
    assert tuple(ev.shape) == (1, 5040, 16)


@pytest.mark.skipif(not (_HAS_TORCH and _HAS_YOLOX), reason="PyTorch and YOLOX are not installed")
def test_per_level_quad_loss_stride32_gradient_parity_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("yolox")
    from cardvision.train_detector.quad import build_yolox_quad

    m = build_yolox_quad("yolox-nano", num_classes=3).train()
    # 10 anchors on S16 (level 1) and 1 anchor on S32 (level 2), each with unit error.
    lvl_ids = torch.tensor([1] * 10 + [2], dtype=torch.int64)
    errors = torch.ones(11, dtype=torch.float32, requires_grad=True)

    m.head.per_level_quad_loss = False
    loss_global = m.head._reduce_quad_loss(errors, lvl_ids, 11.0)
    loss_global.backward()
    grad_global = errors.grad.detach().clone()
    assert float(grad_global[:10].sum()) / float(grad_global[10]) == pytest.approx(10.0)

    errors.grad = None
    m.head.per_level_quad_loss = True
    loss_bal = m.head._reduce_quad_loss(errors, lvl_ids, 11.0)
    loss_bal.backward()
    grad_bal = errors.grad.detach().clone()
    assert float(grad_bal[:10].sum()) == pytest.approx(float(grad_bal[10]))
    assert float(grad_bal[:10].sum()) == pytest.approx(0.5)
    assert float(grad_bal[10]) == pytest.approx(0.5)

    # All 3 FPN levels with non-unit stride weights (both per_level=True and False).
    all3_lvls = torch.tensor([0, 0, 1, 2], dtype=torch.int64)
    all3_errs = torch.tensor([1.0, 1.0, 2.0, 3.0], dtype=torch.float32)
    m.head.stride_quad_weights = (1.0, 2.0, 3.0)
    m.head.per_level_quad_loss = True
    assert float(m.head._reduce_quad_loss(all3_errs, all3_lvls, 4.0)) == pytest.approx(
        (1.0 * 1.0 + 2.0 * 2.0 + 3.0 * 3.0) / 6.0
    )
    m.head.per_level_quad_loss = False
    assert float(m.head._reduce_quad_loss(all3_errs, all3_lvls, 4.0)) == pytest.approx(
        (1.0 + 1.0 + 4.0 + 9.0) / 4.0
    )

    # Empty anchor tensor returns 0.0 cleanly.
    assert float(m.head._reduce_quad_loss(torch.zeros(0), torch.zeros(0, dtype=torch.int64), 1.0)) == 0.0

    # Controlled get_quad_losses check: all 3 levels active, all-empty batch, and four_way_corners=False vs True.
    m.head.use_l1 = False
    m.head.ignore_boxes = None
    m.head.hand_supervised = None
    m.head.stride_quad_weights = (1.0, 1.0, 1.0)
    m.head.per_level_quad_loss = True
    x_shifts = [torch.zeros(1, 3840), torch.zeros(1, 960), torch.zeros(1, 240)]
    y_shifts = [torch.zeros(1, 3840), torch.zeros(1, 960), torch.zeros(1, 240)]
    exp_strides = [torch.full((1, 3840), 8.0), torch.full((1, 960), 16.0), torch.full((1, 240), 32.0)]
    outputs = torch.zeros(1, 5040, 8, dtype=torch.float32)
    fg_indices = [0, 3840, 4800]
    outputs[0, fg_indices, :] = torch.tensor([200.0, 200.0, 95.0, 100.0, 0.0, 0.0, 0.0, 0.0])
    half_diag = 0.5 * math.sqrt(95.0**2 + 100.0**2 + 1e-4)
    gt_quad = torch.tensor([152.5, 150.0, 247.5, 150.0, 247.5, 250.0, 152.5, 250.0], dtype=torch.float32)
    pred_90 = torch.cat([gt_quad[2:8], gt_quad[0:2]], dim=0)
    center_rep = torch.tensor([200.0, 200.0] * 4, dtype=torch.float32)
    quad_raw_all = torch.zeros(1, 5040, 8, dtype=torch.float32)
    quad_raw_all[0, fg_indices, :] = (pred_90 - center_rep) / half_diag

    fg_mask = torch.zeros(5040, dtype=torch.bool)
    fg_mask[fg_indices] = True
    monkeypatch.setattr(
        m.head,
        "get_assignments",
        lambda *_args: (
            torch.zeros(3, dtype=torch.float32),
            fg_mask,
            torch.ones(3, dtype=torch.float32),
            torch.zeros(3, dtype=torch.int64),
            3,
        ),
    )

    labels = torch.zeros(1, 1, 15, dtype=torch.float32)
    labels[0, 0, 1:5] = torch.tensor([200.0, 200.0, 95.0, 100.0])
    labels[0, 0, 5:13] = gt_quad
    labels[0, 0, 13] = 1.0

    m.head.four_way_corners = True
    m.head.get_quad_losses(None, x_shifts, y_shifts, exp_strides, labels, outputs, [], quad_raw_all, torch.float32)
    assert m.head.last_loss_components["fg_s8"] == 1.0
    assert m.head.last_loss_components["fg_s16"] == 1.0
    assert m.head.last_loss_components["fg_s32"] == 1.0
    assert m.head.last_loss_components["loss_quad"] == pytest.approx(0.0, abs=1e-4)

    m.head.four_way_corners = False
    m.head.get_quad_losses(None, x_shifts, y_shifts, exp_strides, labels, outputs, [], quad_raw_all, torch.float32)
    assert m.head.last_loss_components["loss_quad"] > 0.2

    empty_labels = torch.zeros(1, 1, 15, dtype=torch.float32)
    m.head.get_quad_losses(None, x_shifts, y_shifts, exp_strides, empty_labels, outputs, [], quad_raw_all, torch.float32)
    assert m.head.last_loss_components["loss_quad"] == 0.0
    assert m.head.last_loss_components["fg_s8"] == 0.0
    assert m.head.last_loss_components["fg_s16"] == 0.0
    assert m.head.last_loss_components["fg_s32"] == 0.0


@pytest.mark.skipif(not (_HAS_TORCH and _HAS_YOLOX), reason="PyTorch and YOLOX are not installed")
def test_unconditional_four_way_vs_aspect_gated_rect_card_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("yolox")
    from cardvision.train_detector.quad import build_yolox_quad

    m = build_yolox_quad("yolox-nano", num_classes=3).train()
    m.head.use_l1 = False
    m.head.ignore_boxes = None
    m.head.hand_supervised = None
    m.head.stride_quad_weights = (1.0, 1.0, 1.0)
    m.head.per_level_quad_loss = False

    x_shifts = [torch.zeros(1, 3840), torch.zeros(1, 960), torch.zeros(1, 240)]
    y_shifts = [torch.zeros(1, 3840), torch.zeros(1, 960), torch.zeros(1, 240)]
    exp_strides = [torch.full((1, 3840), 8.0), torch.full((1, 960), 16.0), torch.full((1, 240), 32.0)]

    # Horizontal/tapped rectangular card (84x60, short/long ratio ~0.714 < 0.88).
    w, h = 84.0, 60.0
    outputs = torch.zeros(1, 5040, 8, dtype=torch.float32)
    outputs[0, 0, :] = torch.tensor([200.0, 200.0, w, h, 0.0, 0.0, 0.0, 0.0])
    half_diag = 0.5 * math.sqrt(w**2 + h**2 + 1e-4)
    gt_quad = torch.tensor([158.0, 170.0, 242.0, 170.0, 242.0, 230.0, 158.0, 230.0], dtype=torch.float32)
    pred_90 = torch.cat([gt_quad[2:8], gt_quad[0:2]], dim=0)
    center_rep = torch.tensor([200.0, 200.0] * 4, dtype=torch.float32)
    quad_raw_all = torch.zeros(1, 5040, 8, dtype=torch.float32)
    quad_raw_all[0, 0, :] = (pred_90 - center_rep) / half_diag

    fg_mask = torch.zeros(5040, dtype=torch.bool)
    fg_mask[0] = True
    monkeypatch.setattr(
        m.head,
        "get_assignments",
        lambda *_args: (
            torch.zeros(1, dtype=torch.float32),
            fg_mask,
            torch.ones(1, dtype=torch.float32),
            torch.zeros(1, dtype=torch.int64),
            1,
        ),
    )

    labels = torch.zeros(1, 1, 15, dtype=torch.float32)
    labels[0, 0, 1:5] = torch.tensor([200.0, 200.0, w, h])
    labels[0, 0, 5:13] = gt_quad
    labels[0, 0, 13] = 0.0

    # Default unconditional 4-way matching accepts 90-degree-rotated horizontal card corners with zero loss.
    m.head.four_way_corners = True
    m.head.square_aspect_thresh = 0.0
    m.head.get_quad_losses(None, x_shifts, y_shifts, exp_strides, labels, outputs, [], quad_raw_all, torch.float32)
    assert m.head.last_loss_components["loss_quad"] == pytest.approx(0.0, abs=1e-4)

    # Explicit aspect gating keeps rectangular cards on 2-way (0/180) matching.
    m.head.square_aspect_thresh = 0.88
    m.head.get_quad_losses(None, x_shifts, y_shifts, exp_strides, labels, outputs, [], quad_raw_all, torch.float32)
    assert m.head.last_loss_components["loss_quad"] > 0.1

    # Disabling four_way_corners forces 2-way matching for cards even when square_aspect_thresh=0.0.
    m.head.four_way_corners = False
    m.head.square_aspect_thresh = 0.0
    m.head.get_quad_losses(None, x_shifts, y_shifts, exp_strides, labels, outputs, [], quad_raw_all, torch.float32)
    assert m.head.last_loss_components["loss_quad"] > 0.1
