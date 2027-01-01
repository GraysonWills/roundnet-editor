"""Extend an individual delivery when other training folds predict a timing error."""

from __future__ import annotations

import numpy as np

from . import serve_adaptive as adaptive, serve_protection as protect
from . import serve_decisions as dec, serve_sequence as seq


def coordinates(x, r, estimates, spec):
    """Raw proposal boundaries and local uncertainty. No absolute time in the design."""
    idx = r["indices"]
    cfg = spec["policy"]
    chosen = (
        (r["strength"] >= cfg["attack"])
        | (r["support"] >= cfg["support"])
        | (x["cue"][idx] >= cfg["cue"])
    )
    if not chosen.any():
        return np.empty(0, dtype=int), np.empty((0, 2))
    if cfg.get("first_only") or cfg.get("preserve_end"):
        raise ValueError("Expected independent start and end readouts")
    edges = np.asarray(adaptive.windows(x, r, estimates, cfg), "f8")
    if edges.shape != (int(chosen.sum()), 2):
        raise ValueError("Different proposal and edge counts")
    return np.flatnonzero(chosen), edges


def design(x, r, proposals, side):
    """Low-rank predictors of excess risk, including late independent reactions."""
    idx = r["indices"][proposals]
    terminal = np.clip(1 - r["repeat"][proposals], 0, 1)
    live = r["live"][proposals]
    anchor = r["anchor"][proposals]
    uncertain = np.clip((2 - r["support"][proposals]) / 2.5, 0, 1)
    shift = r["center"][proposals] - r["peak"][proposals]
    risk = np.column_stack(
        (
            terminal,
            terminal * (1 - terminal) * 4,
            np.clip((anchor - 1.65) / 2, 0, 1),
            np.clip((anchor - 3) / 6, 0, 1),
            np.tanh((r["q90"][proposals] - live) / 1.5),
            np.tanh((r["style"][proposals] - live) / 1.5),
            np.tanh((r["out"][proposals] - live) / 1.5),
            r["occluded"][proposals],
            uncertain,
            np.tanh(shift * 4),
        )
    )
    if side == "right":
        i = np.clip(idx + np.rint(anchor * 10).astype(int), 0, len(x["live"]) - 1)
        keys = (
            "live",
            "ongoing",
            "last_motion",
            "context",
            "context_finish",
            "continuation",
            "finish",
            "history",
            "flight",
            "style",
            "editor",
        )
        windows = [(-10, -3), (-3, 4), (4, 9), (9, 15), (15, 23), (23, 32)]
    elif side == "left":
        i = idx
        keys = (
            "cue",
            "second_view",
            "mic",
            "vision",
            "context_approach",
            "style",
            "editor",
            "recovery",
            "phase",
            "approach",
        )
        windows = [(-32, -22), (-22, -15), (-15, -9), (-9, -4), (-4, 2), (2, 7)]
    else:
        raise ValueError("Unknown edge")
    scores = [np.tanh(seq.pooled(x, i, keys, a, b) / 3.5) for a, b in windows]
    data = np.column_stack([risk, *scores, np.ones(len(idx))]).astype("f8")
    if not np.isfinite(data).all():
        raise ValueError("Invalid local timing features")
    return data


def bias(data, fit):
    w = np.asarray(fit["delta"], dtype="f8")
    if w.shape != (data.shape[1],) or not np.isfinite(w).all():
        raise ValueError("Wrong correction for the local feature basis")
    return np.maximum(data @ w, 0)


def bits(x, r, estimates, spec, correction, strength):
    if not 0 <= strength <= 1:
        raise ValueError("Invalid timing correction")
    ids, edges = coordinates(x, r, estimates, spec)
    n = len(x["live"])
    if not len(ids):
        return 0
    if strength:
        for side, sign, j in (("left", -1, 0), ("right", 1, 1)):
            residual = bias(design(x, r, ids, side), correction[side])
            edges[:, j] += sign * strength * residual
    cfg = spec["policy"]
    mask = dec.window_bits(edges, n)
    mask |= protect.guard(x, cfg)
    # Allow a faint continuation near a real attempt. A distant movement cannot
    # start a new point unless an independent service or obstruction cue exists.
    if spec.get("tail"):
        level, pad, after = spec["tail"]
        witness = dec.above(x["ongoing"], level, 0, 0) & dec.expand(mask, 0, pad)
        mask |= dec.expand(witness, 2, after) & ((1 << n) - 1)
    return dec.close_gaps(mask, n, cfg["gap"])


def decide(x, r, estimates, spec, correction, strength, duration, decline):
    if decline or not len(r["indices"]):
        return [(0.0, duration)]
    mask = bits(x, r, estimates, spec, correction, strength)
    return dec.spans(mask, len(x["live"]), duration) or [(0.0, duration)]
