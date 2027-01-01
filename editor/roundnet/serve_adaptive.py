"""Conditional edit boundaries for clear first faults and uncertain rallies."""

from __future__ import annotations

import numpy as np

from . import serve_decisions as dec, serve_protection as protect


def design(r, side):
    """Contact-centered features only. Keep a distinct readout for probable retries."""
    if side not in ("left", "right"):
        raise ValueError("Unknown edge")
    x = np.asarray(r[side][:, :-1], "f8")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite event information")
    repeat = r["repeat"]
    if not np.isfinite(repeat).all() or np.any((repeat < 0) | (repeat > 1)):
        raise ValueError("Invalid repeat probability")
    short = np.clip(3 - r["anchor"], 0, 1)
    uncertainty = np.clip(1 - r["support"] / 2, 0, 1)
    group = np.column_stack(
        [
            repeat,
            short,
            repeat * short,
            np.minimum(1, repeat * (1 - repeat) * 4),
            uncertainty,
            r["occluded"],
            np.tanh((r["strength"] - 2.5) / 3),
            np.tanh(r["center"] - r["peak"]),
            np.tanh(r["q90"] - r["anchor"]),
            np.tanh(r["live"] - r["anchor"]),
            np.tanh(r["out"] - r["anchor"]),
        ]
    )
    return np.column_stack([x, group])


def expand(values, spec):
    """Fixed nonlinear basis. All fitted information lives in the readout and normalization."""
    x = np.asarray(values, "f8")
    mean, scale = np.asarray(spec["mean"]), np.asarray(spec["scale"])
    if (
        x.ndim != 2
        or x.shape[1:] != mean.shape
        or mean.shape != scale.shape
        or not np.isfinite(x).all()
        or not np.isfinite(mean).all()
        or not np.isfinite(scale).all()
        or np.any(scale <= 0)
    ):
        raise ValueError("Invalid boundary features")
    z = np.clip((x - mean) / scale, -4.0, 4.0)
    features = [z]
    if spec["width"]:
        rng = np.random.default_rng(spec["seed"])
        w = rng.standard_normal((z.shape[1], spec["width"]))
        # Random Fourier features lift local co-occurrences without storing
        # training examples, game identifiers or contact times.
        a = z @ w * (spec["bandwidth"] / np.sqrt(z.shape[1]))
        features.extend([np.sin(a), np.cos(a)])
    features.append(np.ones(len(x)))
    return np.column_stack(features)


def read(values, params, strength):
    if not 0 <= strength <= 1:
        raise ValueError("Unknown safety weight")
    x = expand(values, params)
    w = np.asarray(params["base"])
    delta = np.asarray(params["delta"])
    if (
        w.shape != (x.shape[1],)
        or w.shape != delta.shape
        or not np.isfinite(w + delta).all()
    ):
        raise ValueError("Incompatible edit weights")
    return x @ (w + strength * delta)


def decision_features(r, weights, strength):
    return {
        side: read(design(r, side), weights[side], strength)
        for side in ("left", "right")
    }


def windows(x, r, boundaries, params):
    if not len(r["indices"]):
        return []
    idx = r["indices"]
    keep = (r["strength"] >= params["attack"]) | (r["support"] >= params["support"])
    keep |= x["cue"][idx] >= params["cue"]
    p = np.clip((r["repeat"] - 0.62) / 0.30, 0, 1)
    unambiguous = (
        p * np.clip(3 - r["anchor"], 0, 1) * np.clip((r["support"] + 1) / 2, 0, 1)
    )
    # If an attempt has little audiovisual support or a late continuation,
    # lengthen it, regardless of the first-fault classifier's confidence.
    risk = np.maximum(np.clip((1.35 - r["support"]) / 1.85, 0, 1), r["occluded"])
    long = np.clip((r["anchor"] - 2.0) / 1.7, 0, 1)
    left = np.maximum(r["setup"] + boundaries["left"], params["lead"] + 0.32 * risk)
    tail = np.maximum.reduce(
        [
            r["anchor"] + boundaries["right"],
            r["live"] + params["response"] + params["follow"] * long,
            r["upper"] + params["upper"] + 0.19 * long,
            r["q90"] + params["tail"] + 0.25 * long,
            np.full(len(idx), params["minimum"]),
        ]
    )
    a = r["center"] - np.minimum(6.5, left) - params["pre"]
    b = r["peak"] + tail + 0.22 * risk + params["post"]
    if params.get("preserve_end"):
        # The dominant out-of-group error was premature exit from
        # exchanges. Preserve the conservative endpoint for those.
        baseline = params["reference"]
        low, high, accepted = protect.intervals(x, r, baseline)
        retry = (unambiguous >= 0.90) & (r["q90"] < 3.15) & (r["occluded"] < 0.20)
        a = np.where(retry, np.minimum(a, low + 0.50), np.minimum(a, low + 0.22))
        b = np.maximum(b, high - 0.43 * retry)
        keep |= accepted
    if params.get("first_only"):
        # For this ablation change only high-confidence repeat situations.
        baseline = params["reference"]
        low, high, accepted = protect.intervals(x, r, baseline)
        trim = (unambiguous >= 0.90) & (r["q90"] < 3.15) & (r["occluded"] < 0.20)
        a = np.where(trim, np.maximum(a, low), low)
        b = np.where(trim, np.minimum(b, high), high)
        keep = accepted
    if not np.isfinite(a + b).all() or np.any(a >= b):
        raise ValueError("Invalid predicted window")
    return list(zip(a[keep], b[keep]))


def bits(x, r, boundaries, params):
    n = len(x["cue"])
    kept = dec.window_bits(windows(x, r, boundaries, params), n)
    kept |= protect.guard(x, params)
    if "witness" in params:
        # A weak late reaction or an ambiguous impact can only extend the
        # clip if it has independent support. Never trim an unrelated clip.
        limit, gap, pad = params["witness"]
        sound = dec.above(x["shadow_peak"], 0.55, 20, 31)
        blocked = dec.above(x["visibility"], 0.16, 42, 48)
        kept |= sound & blocked
        active = np.maximum(x["last_motion"], x["ongoing"] - 0.4)
        uncertain = dec.above(active, limit, 3, pad)
        # Allow isolated late evidence near the tail, outside the ordinary
        # reset. The gap threshold applies only to extending this evidence.
        beyond = dec.expand(kept, 0, gap) & ~kept
        continued = dec.mask_bits(active >= limit) & beyond
        kept |= uncertain & dec.expand(continued, 3, pad)
    if params.get("preserve_end"):
        # Retain extended evidence after rallies and on uncertain outcomes.
        # Suppress the generic tail pad only near a very likely first fault.
        early = (
            (r["repeat"] >= 0.96)
            & (r["support"] > 1.2)
            & (r["occluded"] < 0.2)
            & (r["q90"] < 3.15)
        )
        neighborhood = dec.window_bits([(t - 3, t + 4) for t in r["center"][early]], n)
        kept |= protect.guard(x, params["reference"]) & ~neighborhood
    return dec.close_gaps(kept, n, params["gap"])


def decide(x, r, boundaries, params, duration, decline):
    if decline or not len(r["indices"]):
        return [(0.0, duration)]
    mask = bits(x, r, boundaries, params)
    return dec.spans(mask, len(x["cue"]), duration) or [(0.0, duration)]
