"""Finite temporal filters on the penultimate RetryNet activations.

Training edits a copy of the central contact row, plus a short temporal
correction. The original v14 rows continue to determine the reference cut.
"""

from __future__ import annotations
import numpy as np
from .serve_readout import contact_features


def filters(mode):
    # Sample offsets are in 100 ms ticks. Average the immediate context
    # separately from the later reset, which might include another serve.
    return {
        "center": (),
        "contrast": ((-30, -8), (8, 30)),
        "reset": ((-26, -8), (8, 26), (30, 60), (65, 115), (116, 170)),
        "near": ((-17, -6), (-5, -2), (2, 5), (6, 17), (18, 38)),
        "wide": (
            (-45, -21),
            (-19, -6),
            (-5, -2),
            (2, 5),
            (6, 19),
            (21, 45),
            (50, 85),
            (90, 135),
        ),
    }[mode]


def rolling(x, lo, hi):
    # Inclusive range. Compensate at the ends without wrapping.
    n = len(x)
    a = np.clip(np.arange(n) + lo, 0, n - 1)
    b = np.clip(np.arange(n) + hi + 1, 1, n)
    total = np.empty((n + 1, *x.shape[1:]), dtype=np.float64)
    total[0] = 0
    np.cumsum(x, axis=0, out=total[1:])
    scale = (b - a).reshape(n, *([1] * (x.ndim - 1)))
    return (total[b] - total[a]) / scale


def design(h, mode, indices):
    center = h[indices]
    columns = [center]
    for a, b in filters(mode):
        columns.append(center - rolling(h, a, b)[indices])
    return np.concatenate(columns, axis=1)


def project(base, h, mode, delta):
    matrix = np.asarray(delta, dtype=float)
    if matrix.shape != (len(filters(mode)) + 1, 80) or not np.isfinite(matrix).all():
        raise ValueError("Invalid temporal delta")
    # Projection commutes with each time average. Compute the small scalar
    # traces only, avoiding a large tensor of redundant context features.
    parts = h @ matrix.T
    values = base + parts[:, 0]
    for i, (a, b) in enumerate(filters(mode), 1):
        values += parts[:, i] - rolling(parts[:, i], a, b)
    return values


def read(b, params):
    base, h = contact_features(b, params["mix"])
    return project(base, h, params["context"], params["delta"])
