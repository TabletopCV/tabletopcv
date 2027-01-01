# SPDX-License-Identifier: Apache-2.0
"""Cross-language parity between Python and browser spatial.bin writers.

Decoded headers and raw quantized payloads match identically across Python and JS. Raw container
bytes also match whenever JSON float formatting agrees (Python emits ``0.0`` and ``1e-05`` while
JS ``JSON.stringify`` emits ``0`` and ``0.00001`` for zero or ``< 1e-4`` medians).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from cardvision.spatial.index import (
    SPATIAL_PRESETS,
    decode_spatial,
    encode_spatial,
    encode_spatial_v2,
    normalize_spatial_chw,
    pool_spatial_cells,
)


def _node_bundle() -> Path:
    bundle = Path(__file__).resolve().parents[1] / "browser" / "dist" / "cardvision.js"
    if not shutil.which("node") or not bundle.is_file():
        pytest.skip("requires node and built browser/dist/cardvision.js")
    return bundle


def _run_node(bundle: Path, script: str, payload: dict[str, object]) -> bytes:
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        input=json.dumps(payload).encode("utf-8"),
        capture_output=True,
        text=False,
        check=True,
        env={**os.environ, "BUNDLE_URL": bundle.as_uri()},
    )
    return proc.stdout


def test_spatial_v1_python_ts_bit_for_bit_parity() -> None:
    bundle = _node_bundle()
    rng = np.random.default_rng(2026)
    ids = ["CARD-A", "CARD-B", "CARD-C", "CARD-D"]
    channels, grid_h, grid_w = 16, 8, 8
    raw = rng.standard_normal((len(ids), channels, grid_h, grid_w)).astype(np.float32)
    cells = normalize_spatial_chw(raw)
    art_vs: list[str | None] = ["0123456789abcdef", None, "fedcba9876543210", None]
    bank_sha = "a" * 64

    script = """
import { readFileSync } from "node:fs";
const cv = await import(process.env.BUNDLE_URL);
const inp = JSON.parse(readFileSync(0, "utf-8"));
const cells = Float32Array.from(inp.cells);
const bytes = cv.encodeSpatialV1({
  cardIds: inp.cardIds,
  cells,
  gridH: inp.gridH,
  gridW: inp.gridW,
  channels: inp.channels,
  layer: inp.layer,
  model: inp.model,
  preprocessing: inp.preprocessing,
  bankSha256: inp.bankSha256,
  bits: inp.bits,
  threshold: inp.threshold,
  artVs: inp.artVs,
});
process.stdout.write(Buffer.from(bytes));
"""
    for bits in (1, 2, 8):
        py_bytes = encode_spatial(
            ids,
            cells,
            grid=(grid_h, grid_w),
            layer="patch_tokens",
            model="parity-model",
            preprocessing="dinov2_224",
            bank_sha256=bank_sha,
            bits=bits,
            threshold=0.05,
            art_versions=art_vs,
        )
        ts_bytes = _run_node(
            bundle,
            script,
            {
                "cardIds": ids,
                "cells": cells.reshape(-1).tolist(),
                "gridH": grid_h,
                "gridW": grid_w,
                "channels": channels,
                "layer": "patch_tokens",
                "model": "parity-model",
                "preprocessing": "dinov2_224",
                "bankSha256": bank_sha,
                "bits": bits,
                "threshold": 0.05,
                "artVs": art_vs,
            },
        )
        assert ts_bytes == py_bytes, f"bits={bits}: TS and Python bytes differed"
        py_idx = decode_spatial(py_bytes)
        ts_idx = decode_spatial(ts_bytes)
        assert ts_idx.header == py_idx.header
        assert ts_idx.payload == py_idx.payload


def test_spatial_v2_dinov2_preset_python_ts_bit_for_bit_parity() -> None:
    bundle = _node_bundle()
    rng = np.random.default_rng(4099)
    ids = ["P-0", "P-1", "P-2", "P-3", "P-4"]
    channels, src_h, src_w = 32, 16, 16
    raw = rng.standard_normal((len(ids), channels, src_h, src_w)).astype(np.float32)
    cells16 = normalize_spatial_chw(raw)
    specs = SPATIAL_PRESETS["dinov2"]
    scale_arrays = [pool_spatial_cells(cells16, src_h, src_w, sc.grid_h, sc.grid_w) for sc in specs]
    bank_sha = "b" * 64
    art_vs: list[str | None] = ["0011223344556677", "8899aabbccddeeff", None, None, "1234567890abcdef"]

    py_bytes = encode_spatial_v2(
        ids,
        list(zip(specs, scale_arrays)),
        layer="patch_tokens",
        model="univ-dinov2-s",
        preprocessing="dinov2_224",
        bank_sha256=bank_sha,
        art_versions=art_vs,
    )

    script = """
import { readFileSync } from "node:fs";
const cv = await import(process.env.BUNDLE_URL);
const inp = JSON.parse(readFileSync(0, "utf-8"));
const bytes = cv.encodeSpatialV2({
  cardIds: inp.cardIds,
  scales: inp.scales.map((sc, i) => ({
    spec: cv.SPATIAL_PRESETS.dinov2[i],
    cells: Float32Array.from(sc.cells),
    channels: inp.channels,
  })),
  layer: inp.layer,
  model: inp.model,
  preprocessing: inp.preprocessing,
  bankSha256: inp.bankSha256,
  artVs: inp.artVs,
});
process.stdout.write(Buffer.from(bytes));
"""
    ts_bytes = _run_node(
        bundle,
        script,
        {
            "cardIds": ids,
            "channels": channels,
            "scales": [{"cells": arr.reshape(-1).tolist()} for arr in scale_arrays],
            "layer": "patch_tokens",
            "model": "univ-dinov2-s",
            "preprocessing": "dinov2_224",
            "bankSha256": bank_sha,
            "artVs": art_vs,
        },
    )
    assert ts_bytes == py_bytes
    py_idx = decode_spatial(py_bytes)
    ts_idx = decode_spatial(ts_bytes)
    assert ts_idx.header == py_idx.header
    assert ts_idx.payload == py_idx.payload
    for pos in range(len(ids)):
        for sc_idx in range(len(specs)):
            assert np.array_equal(ts_idx.card_scale_cells(pos, sc_idx), py_idx.card_scale_cells(pos, sc_idx))


def test_spatial_v1_bits1_odd_cards_and_boundary_threshold() -> None:
    """Verify odd N*P median parity and exact float32 threshold boundary parity."""
    bundle = _node_bundle()
    rng = np.random.default_rng(7)
    ids = ["O-0", "O-1", "O-2"]
    channels, grid_h, grid_w = 16, 3, 3  # N*P = 27 (odd)
    cells = normalize_spatial_chw(rng.standard_normal((3, channels, grid_h, grid_w)).astype(np.float32))
    # Force exact float32 boundary values including +/-0.05 and 0.0 on card 0 cell 0.
    cells[0, 0, :4] = np.array([-np.float32(0.05), np.float32(0.0), np.float32(0.05), np.nextafter(np.float32(0.05), np.float32(0.0))], dtype=np.float32)

    script = """
import { readFileSync } from "node:fs";
const cv = await import(process.env.BUNDLE_URL);
const inp = JSON.parse(readFileSync(0, "utf-8"));
const bytes = cv.encodeSpatialV1({
  cardIds: inp.cardIds,
  cells: Float32Array.from(inp.cells),
  gridH: inp.gridH,
  gridW: inp.gridW,
  channels: inp.channels,
  layer: "mid",
  bits: inp.bits,
  threshold: 0.05,
});
process.stdout.write(Buffer.from(bytes));
"""
    for bits in (1, 2):
        py_bytes = encode_spatial(ids, cells, grid=(grid_h, grid_w), layer="mid", bits=bits, threshold=0.05)
        ts_bytes = _run_node(
            bundle,
            script,
            {"cardIds": ids, "cells": cells.reshape(-1).tolist(), "gridH": grid_h, "gridW": grid_w, "channels": channels, "bits": bits},
        )
        assert ts_bytes == py_bytes, f"bits={bits} odd/boundary mismatch"


def test_spatial_v1_bits1_zero_and_tiny_median_semantic_and_payload_parity() -> None:
    """Zero and < 1e-4 channel medians keep identical decoded headers and bit-identical payloads."""
    bundle = _node_bundle()
    ids = ["Z-0", "Z-1"]
    channels, grid_h, grid_w = 8, 1, 1
    cells = np.array(
        [
            [[0.0, 1e-5, -1e-7, 0.5, -0.5, 0.25, -0.25, 0.1]],
            [[0.0, 1e-5, -1e-7, 0.5, -0.5, 0.25, -0.25, 0.1]],
        ],
        dtype=np.float32,
    )
    script = """
import { readFileSync } from "node:fs";
const cv = await import(process.env.BUNDLE_URL);
const inp = JSON.parse(readFileSync(0, "utf-8"));
const bytes = cv.encodeSpatialV1({
  cardIds: inp.cardIds,
  cells: Float32Array.from(inp.cells),
  gridH: inp.gridH,
  gridW: inp.gridW,
  channels: inp.channels,
  layer: "mid",
  bits: 1,
  threshold: 0.05,
});
process.stdout.write(Buffer.from(bytes));
"""
    py_bytes = encode_spatial(ids, cells, grid=(grid_h, grid_w), layer="mid", bits=1, threshold=0.05)
    ts_bytes = _run_node(
        bundle,
        script,
        {"cardIds": ids, "cells": cells.reshape(-1).tolist(), "gridH": grid_h, "gridW": grid_w, "channels": channels},
    )
    py_idx = decode_spatial(py_bytes)
    ts_idx = decode_spatial(ts_bytes)
    assert ts_idx.header == py_idx.header
    assert ts_idx.payload == py_idx.payload
