"""Predict per-clip safety margins at the first and last confident action frames."""

from __future__ import annotations

import numpy as np

from . import serve_decisions as dec


KEYS = (
    "live",
    "style",
    "strike",
    "late",
    "finish",
    "ending",
    "approach",
    "reset",
    "fault",
    "phase",
    "flight",
    "extension",
    "editor",
    "active",
    "vision",
    "mic",
)
BINS = (-42, -25, -14, -6, 0, 7, 16, 27, 40)


def design(features, intervals, reverse=False):
    """Anchor on a change of state. Positive offsets always point away from play."""
    values = np.column_stack([features[k] for k in KEYS])
    if reverse:
        values = values[::-1]
    n = len(values)
    # Each item is independent of clip index, position in the video and game ID.
    x = np.tanh(values / 3.8)
    padded = np.pad(x, ((-BINS[0], BINS[-1]), (0, 0)), mode="edge")
    edges = np.cumsum(np.pad(padded, ((1, 0), (0, 0))), axis=0, dtype="f8")
    ids = []
    for j, (a, b) in enumerate(intervals):
        start, end = round(10 * a), min(n, round(10 * b))
        if reverse:
            start, end = n - end, n - start
        pulse = np.flatnonzero(values[start:end, 0] >= 0)
        if len(pulse):
            ids.append((j, int(start + pulse[-1] + 1)))
    if not ids:
        return [], None
    points = np.array([i for _, i in ids]) - BINS[0]
    matrix = [
        (edges[points + b] - edges[points + a]) / (b - a)
        for a, b in zip(BINS, BINS[1:])
    ]
    matrix.append(np.ones((len(points), 1)))
    anchors = [(j, (n - i if reverse else i) / 10) for j, i in ids]
    return anchors, np.column_stack(matrix)


def shorten(features, intervals, config):
    result = list(intervals)
    for key, rev in (("right", False), ("left", True)):
        if key not in config:
            continue
        anchors, x = design(features, intervals, rev)
        if not anchors:
            continue
        weights = np.asarray(config[key]["weights"])
        if not np.isfinite(weights).all() or weights.shape != (x.shape[1],):
            raise ValueError("Invalid edge coefficients")
        pred = np.maximum(config[key]["floor"], x @ weights + config.get("buffer", 0))
        steps = np.ceil(pred * 10 - 1.0e-6) / 10
        for (j, t), offset in zip(anchors, steps):
            a, b = result[j]
            left, right = (
                (max(a, round(t - offset, 1)), b)
                if rev
                else (a, min(b, round(t + offset, 1)))
            )
            if right - left >= config.get("min_seconds", 2.8) - 1e-6:
                result[j] = (left, right)
    return result


def refine(bits, features, duration, config):
    n = len(features["live"])
    intervals = dec.spans(bits, n, duration)
    if not intervals:
        return bits
    new = shorten(features, intervals, config)
    return dec.window_bits(new, n)
