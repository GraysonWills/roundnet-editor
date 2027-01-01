"""Fit nonnegative readout weights for the decision to move each clip edge.

A larger local maximum of any risk channel can only reduce the amount removed.
All rows operate on the original, uncut source clock.
"""

from __future__ import annotations
import numpy as np
from . import serve_edge_risk as risk
from .intervals import edl_parts

NAMES = (
    "motion",
    "play",
    "ongoing",
    "contact",
    "cue",
    "visual",
    "activity",
    "live",
    "retry",
    "posture",
    "ending",
    "blocked",
)


def signals(b, z):
    n = len(b["x_cue"])
    if z.shape != (n, 5):
        raise ValueError("Unaligned motion readout")
    raw = b["raw"]
    traces = np.column_stack(
        [
            b["x_best"],
            np.maximum(z[:, 0], z[:, 4]),
            raw[:, :, 7].max(0),
            z[:, 1],
            b["x_cue"],
            b["x_vision_any"],
            raw[:, :, 4].max(0),
            b["x_live"],
            raw[:, :, 0].max(0),
            b["x_risk"],
            z[:, 3],
            8.0 * b["x_blocked"] - 5.0,
        ]
    )
    if traces.shape != (n, len(NAMES)) or not np.isfinite(traces).all():
        raise ValueError("Inconsistent motion features")
    return np.clip(traces, -12.0, 12.0)


def edge_series(edl, side, features):
    _, kept = edl_parts(edl)
    anchor = np.rint(np.asarray(kept)[:, side] * 10).astype(int)
    offsets = np.arange(-5, risk.SAMPLES)
    grid = anchor[:, None] + (offsets if not side else -1 - offsets)
    samples = features[np.clip(grid, 0, len(features) - 1)]
    return np.maximum.accumulate(samples, axis=1)[:, 5:]


def read(matrix, weights, threshold, ahead):
    w = np.asarray(weights, dtype=float)
    if (
        w.shape != (len(NAMES),)
        or not np.isfinite(w).all()
        or (w < 0.0).any()
        or abs(w.sum() - 1.0) > 1e-5
        or not np.isfinite(threshold)
        or not isinstance(ahead, int)
        or not 0 <= ahead <= 18
    ):
        raise ValueError("Invalid motion safety weights")
    if not np.isfinite(matrix).all() or matrix.shape[1:] != (risk.SAMPLES, len(w)):
        raise ValueError("Invalid motion activation matrix")
    values = matrix @ w
    return risk.allowance(values, threshold, ahead)


def trim(b, edl, z, params):
    _, original = edl_parts(edl)
    if len(params) != 2:
        raise ValueError("Need approach and follow-through readouts")
    ends = np.asarray(original, dtype=float)
    features = signals(b, z)
    sides = risk.restrictions(b, edl)
    for side, rows in enumerate(params):
        if not rows or len(rows) > 4:
            raise ValueError("Unexpected number of readouts")
        source = edge_series(edl, side, features)
        proposed = np.maximum.reduce([read(source, **r) for r in rows])
        ticks = np.minimum(sides[side][1], proposed)
        step = ticks * (-0.1 if side else 0.1)
        v = ends[:, side]
        ends[:, side] = np.where(ticks != 0, np.round(v + step, 3), v)
    if (ends[:, 1] <= ends[:, 0]).any():
        raise ValueError("Empty clip")
    return [tuple(map(float, p)) for p in ends]
