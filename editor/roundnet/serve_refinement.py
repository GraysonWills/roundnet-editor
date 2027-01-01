"""Learn narrower boundaries from out-of-fold audiovisual trajectories."""

from __future__ import annotations

import numpy as np
from . import serve_decisions as dec


# Each interval pools logit trajectories relative to the frame being edited.
# The long flanks can distinguish an isolated dead ball from a sustained exchange.
BINS = (-200, -140, -95, -60, -40, -30, -22, -15, -10, -6, -3, 3, 6, 10, 15, 22, 30, 40, 60, 95, 140, 200)
PRESETS = ("trim", "trim_lean", "trim_style", "reset", "reset_buffer")


def local_features(raw):
    i = 2
    base = raw["editor"][i].astype("f4")
    columns = [base]
    for mode in ("joint", "visual", "audio"):
        columns.append(raw[mode][i])
    z = np.column_stack(columns).astype("f4")
    # Use soft and high-confidence evidence, avoiding domination by quiet negatives.
    x = np.column_stack((np.tanh(z / 4), np.tanh(z - 1.5)))
    x = np.pad(x, ((-BINS[0], BINS[-1]), (0, 0)), mode="edge")
    integral = np.cumsum(np.pad(x, ((1, 0), (0, 0))), axis=0, dtype="f8")
    features = []
    for a, b in zip(BINS, BINS[1:]):
        left = a - BINS[0]
        right = b - BINS[0]
        avg = (integral[right : right + len(z)] - integral[left : left + len(z)]) / (b - a)
        features.append(avg.astype("f4"))
        if b - a >= 20:
            # Detect an upcoming attempt even if no exact gap length is typical.
            x0 = x[left : right + len(z) - 1, 2:8:2]
            features.append(np.lib.stride_tricks.sliding_window_view(x0, b - a, axis=0).max(-1))
    features.append(np.ones((len(z), 1), "f4"))
    return np.column_stack(features)


def fit_logistic(x, y, w, ridge=0.004, iterations=10):
    """Penalized Newton steps, damped to avoid overconfident tail predictions."""
    x = np.asarray(x, "f8")
    y = np.asarray(y, "f8")
    w = np.asarray(w, "f8")
    if x.ndim != 2 or x.shape[0] != len(y) or not np.any(w > 0):
        raise ValueError("Missing boundary training data")
    coef = np.zeros(x.shape[1])
    reg = np.full(len(coef), ridge * w.sum())
    reg[-1] = 0.001
    for step in range(iterations):
        p = 1 / (1 + np.exp(np.clip(-(x @ coef), -40, 40)))
        diff = x.T @ (w * (p - y)) + reg * coef
        weight = w * p * (1 - p)
        system = (x.T * weight) @ x
        system[np.diag_indices_from(system)] += reg
        delta = np.linalg.solve(system, diff)
        coef -= delta * min(1.0, 1.4 / (np.linalg.norm(delta) + 1e-9))
        if np.linalg.norm(delta) < 1e-5:
            break
    if not np.all(np.isfinite(coef)):
        raise ValueError("Numerical error in timing calibration")
    return coef.astype("f4")


def fit(data, fold):
    # Equal spending on paired and action clocks is not appropriate. The first
    # readout is deliberately masked outside the paired games.
    games = [g for g in data if g["fold"] != fold and not g["decline"]]
    x = np.concatenate([g["features"][::3] for g in games])
    targets = np.concatenate([g["targets"][::3] for g in games])
    models = []
    for i in (0, 1):
        y = targets[:, i]
        w = targets[:, i + 2] * (1 + y)
        models.append(fit_logistic(x, y, w))
    return np.column_stack(models)


def refine(raw, base, model, config, duration, decline=False):
    if decline:
        return [(0.0, duration)]
    if "zones" in config:
        logits = local_features(raw) @ model
        n = len(logits)
        zones = scope(raw, config["zones"])
        live, style = protection(logits, config["detector"], raw), dec.above(logits[:, 0], *config["style"])
        original = dec.window_bits(base, n)
        cut = dec.close_gaps((~zones | style | live) & original, n, config["gap"])
        return dec.spans(cut, n, duration) or base
    return trim(local_features(raw) @ model, base, config, duration)


def trim(logits, base, config, duration):
    n = len(logits)
    mask = dec.window_bits(base, n)
    cuts = 0
    for i, key in enumerate(("style", "live")):
        threshold, left, right = config[key]
        cuts |= dec.above(logits[:, i], threshold, left, right)
    cuts = dec.close_gaps(cuts & mask, n, config["gap"])
    return dec.spans(cuts, n, duration) or base


def scope(raw, spec):
    """Potentially reclaim time near confident deliveries. No expected point counts."""
    limit, gap, activity = spec
    signal = dec.detector_score_curve(raw, "blend", 2)
    follow = dec.smooth(raw["editor"][2, :, 1])
    hits = [t for t, s in dec.peaks(signal, min_interval=3.0) if s >= limit]
    areas = []
    n = len(signal)
    for j, t in enumerate(hits):
        following = hits[j + 1] if j + 1 < len(hits) else n / 10 + 50
        period = following - t
        # Preserve the full conservative cut away from unambiguous contact
        # neighborhoods. A second stroke by itself is insufficient. Active
        # exchange scores over the next seconds rule out a quick reset.
        after = follow[round(10 * (t + 1.4)) : round(10 * (t + 3.1))]
        if gap and (period > gap or period < 4.0 or not len(after) or np.mean(after) > activity):
            continue
        areas.append((max(0, t + 0.75), min(t + 9.0, following - 3.5, n / 10)))
    return dec.window_bits(areas, n)


def protection(logits, spec, raw):
    level, after, post = spec
    live = dec.above(logits[:, 1], level, 5, after)
    guard = dec.above(dec.detector_score_curve(raw, "blend", 2), 0.5, 28, post)
    return live | guard
