"""Fuse cross-fitted trajectory scores with an independent high-rate microphone head."""

from __future__ import annotations

import numpy as np

from . import serve_decisions as dec
from .serve_detector import fractional
from .serve_refinement import fit_logistic


BINS = (
    -180,
    -120,
    -85,
    -50,
    -30,
    -19,
    -12,
    -7,
    -4,
    -2,
    2,
    4,
    7,
    12,
    19,
    30,
    50,
    85,
    120,
    180,
)


def acoustic(score):
    return dec.smooth(0.65 * score[:, 0] + 0.35 * score[:, 1])


def features(raw, impact, strength):
    """Represent evidence on either side of the proposed edit, with no clip count or times."""
    z = np.column_stack(
        [raw[m][strength] for m in ("editor", "joint", "visual", "audio")] + [impact]
    )
    if not np.isfinite(z).all() or len(z) == 0:
        raise ValueError("Invalid signal")
    # Compare against typical background and strong evidence in this recording.
    lo, hi = np.percentile(z, (35, 97.5), axis=0).astype("f4")
    relative = np.clip((z - lo) / np.maximum(4.0, hi - lo), -0.25, 1.25)
    h = np.tanh(z / 3.5)
    # Allow strong, isolated sound or movement to override an obstructed view or loud crowd.
    mix = np.column_stack(
        (
            np.maximum(h[:, 4], h[:, 8]),
            np.maximum(h[:, 6], h[:, 8]),
            np.minimum(h[:, 4], h[:, 8]),
            np.minimum(h[:, 2], h[:, 6]),
        )
    )
    core = np.column_stack((h, relative, mix))
    x = np.pad(core, ((-BINS[0], BINS[-1]), (0, 0)), mode="edge")
    totals = np.cumsum(np.pad(x, ((1, 0), (0, 0))), axis=0, dtype="f8")
    chunks = []
    for a, b in zip(BINS, BINS[1:]):
        i, j = a - BINS[0], b - BINS[0]
        avg = ((totals[j : j + len(z)] - totals[i : i + len(z)]) / (b - a)).astype("f4")
        chunks.append(avg)
        if b - a > 10:
            hits = x[i : j + len(z) - 1, 2:10:2]
            chunks.append(
                np.lib.stride_tricks.sliding_window_view(hits, b - a, axis=0).max(-1)
            )
    return np.column_stack([*chunks, np.ones(len(z), dtype="f4")])


def labels(game, n):
    edges = np.minimum(np.arange(n + 1) / 10, game["video_duration"])
    t = (edges[:-1] + edges[1:]) * 0.5
    distance = np.min(abs(t[:, None] - np.array(game["contacts"])), axis=1)
    center = np.exp(-0.5 * (distance / 0.23) ** 2)
    style = fractional(edges, game["target"])
    live = fractional(edges, game["play"])
    uncertain = fractional(edges, game["ambiguous"]) > 0
    w = (~uncertain | (live > 0)).astype(float)
    w_contact = w * (1 + 6 * center) * (1 + 0.65 * fractional(edges, game["faults"]))
    return np.column_stack(
        [
            center,
            style,
            live,
            w_contact,
            w * game["paired"] * (1 + style),
            w * (1 + live),
        ]
    )


def fit(games, exclude):
    train = [g for g in games if g["fold"] != exclude and not g["decline"]]
    x = np.concatenate([g["x"][::2] for g in train])
    y = np.concatenate([g["y"][::2] for g in train])
    return np.column_stack(
        [
            fit_logistic(x, y[:, i], y[:, i + 3], ridge=0.0017, iterations=9)
            for i in range(3)
        ]
    )


def masks(out, setting):
    scores = out["logits"]
    style = dec.above(scores[:, 1], *setting["style"])
    live = dec.above(scores[:, 2], *setting["live"])
    service = dec.above(scores[:, 0], *setting["service"])
    return style, live, service


def decide(out, setting, duration, decline, original):
    n = len(out["logits"])
    if decline:
        return [(0.0, duration)]
    style, live, service = masks(out, setting)
    bits = style | live | service
    if setting.get("include_original"):
        bits |= dec.window_bits(original, n)
    if not bits:
        return [(0.0, duration)]
    return dec.spans(dec.close_gaps(bits, n, setting["gap"]), n, duration)
