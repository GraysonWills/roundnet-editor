"""Predict asymmetric allowances for a serve or ending from synchronized evidence."""

from __future__ import annotations

import numpy as np

from . import (
    serve_adaptive as adaptive,
    serve_decisions as dec,
    serve_protection as guard,
)


def displacement(signal, at):
    """Center and width of the strongest response within 800 ms of the proposal."""
    k = np.arange(-8, 9)
    sample = np.asarray(signal, "f8")[np.clip(at[:, None] + k, 0, len(signal) - 1)]
    peak = sample.max(axis=1, keepdims=True)
    p = np.exp(np.maximum(-40, 2.5 * (sample - peak)))
    p /= p.sum(axis=1, keepdims=True)
    t = (p @ k) / 10
    sd = np.sqrt(np.maximum(0, (p @ (k * k)) / 100 - t * t))
    return t, sd, np.tanh(peak.ravel() / 3)


def design(x, r, side):
    """Compare timing of audio, combined visual evidence, and the context head."""
    indices = r["indices"]
    t1, w1, s1 = displacement(x["mic"], indices)
    t2, w2, s2 = displacement(x["vision"], indices)
    t3, w3, s3 = displacement(x["second_view"], indices)
    agreement = np.stack([t1, t2, t3], axis=1)
    same = r["repeat"]
    short = np.clip(3.0 - r["anchor"], 0, 1)
    focus = np.column_stack(
        [
            t1,
            w1,
            s1,
            t2,
            w2,
            s2,
            t3,
            w3,
            s3,
            np.abs(t1 - t2),
            np.abs(t2 - t3),
            np.abs(t3 - t1),
            agreement.std(1),
            np.minimum(s1, s2),
            np.tanh((r["center"] - r["peak"]) * 4),
            same * short,
            (1 - same) * short,
            np.clip(r["occluded"] * 2, 0, 1),
            np.clip((2 - r["support"]) / 2, 0, 1),
        ]
    )
    if side == "right":
        end = np.clip(
            indices + np.rint(r["anchor"] * 10).astype(int), 0, len(x["cue"]) - 1
        )
        # Independent estimates of the last movement can disagree on a dive.
        clocks = np.stack(
            [r["q90"], r["live"], r["style"], r["out"], r["anchor"]], axis=1
        )
        extra = [np.tanh(clocks.std(1)), np.tanh((clocks.max(1) - r["anchor"]) / 1.4)]
        for name in ("mic", "context_finish", "finish", "ongoing", "last_motion"):
            extra.extend(displacement(x[name], end))
        focus = np.column_stack([focus, *extra])
    z = np.column_stack([adaptive.design(r, side), focus])
    if not np.isfinite(z).all():
        raise ValueError("Non-finite service timing feature")
    return z


def predict(z, model, level):
    """Level zero is the style fit, one the quantile, two the projected weights."""
    if level not in (0, 1, 2):
        raise ValueError("Unknown timing level")
    f = adaptive.expand(z, model)
    w = np.asarray([model[k] for k in ("style", "change", "projection")], dtype="f8")
    if w.shape != (3, f.shape[1]) or not np.isfinite(w).all():
        raise ValueError("Wrong asymmetric timing model")
    return f @ np.sum(w[: level + 1], axis=0)


def ends(x, r, weights, level):
    return {s: predict(design(x, r, s), weights[s], level) for s in ("left", "right")}


def bits(x, r, offsets, cfg):
    n = len(x["cue"])
    if not len(r["indices"]):
        return 0
    policy = cfg["policy"]
    raw = adaptive.windows(x, r, offsets, policy)
    rescue = guard.guard(x, policy)
    if cfg.get("contextual"):
        # A nearby passer alone is a poor indicator of a point. Protect
        # serious occlusions unconditionally inside a run of play. Retain
        # moderate ones when there is independent evidence of a strike.
        other = np.maximum.reduce(
            [x["phase"], x["recovery"], x["second_view"], x["mic"] - 0.9]
        )
        chance = dec.above(other, -1.05, 29, 35)
        blocked = dec.above(x["visibility"], 0.52, 22, 32)
        simple = dict(policy)
        simple.pop("block")
        rescue = guard.guard(x, simple) | (rescue & (chance | blocked))
        second = dec.above(x["second_view"], -0.25, 19, 22)
        rescue |= second & dec.above(x["visibility"], 0.18, 23, 29)
    mask = dec.window_bits(raw, n) | rescue
    if "reach" in cfg:
        level, recent, pad = cfg["reach"]
        # Never start a new point based on a late reaction by itself.
        near = dec.expand(mask, 0, recent)
        reaction = dec.above(x["ongoing"], level, 0, 0) & near
        mask |= dec.expand(reaction, 2, pad) & ((1 << n) - 1)
    return dec.close_gaps(mask, n, policy["gap"])


def decide(x, r, offsets, cfg, duration, decline):
    if decline or not len(r["indices"]):
        return [(0.0, duration)]
    return dec.spans(bits(x, r, offsets, cfg), len(x["cue"]), duration) or [
        (0.0, duration)
    ]
