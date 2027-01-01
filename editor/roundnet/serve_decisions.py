"""Temporal decoding, one-to-one attempt matching and out-of-fold calibration utilities."""

from __future__ import annotations

import math
import numpy as np

from .serve_evidence import HZ


def smooth(a):
    x = np.pad(a, (1, 1), mode="edge")
    return (x[:-2] + 2 * x[1:-1] + x[2:]) * 0.25


def serve_score(scores):
    return smooth(0.72 * scores[:, 0] + 0.28 * scores[:, 1])


def detector_score_curve(raw, mode, strength_index):
    if mode == "blend":
        return serve_score((raw["joint"][strength_index] + raw["visual"][strength_index]) * 0.5)
    if mode not in ("audio", "visual", "joint"):
        raise ValueError("Unknown detector")
    return serve_score(raw[mode][strength_index])


def editorial_score(scores):
    return smooth(0.65 * scores[:, 0] + 0.35 * scores[:, 1])


def peaks(values, min_interval=2.0):
    """Resolve local maxima in decreasing confidence order, independent of point count."""
    potential = np.flatnonzero((values >= np.r_[-np.inf, values[:-1]]) & (values > np.r_[values[1:], -np.inf]))
    taken = np.zeros(len(values), dtype=bool)
    result = []
    steps = round(min_interval * HZ)
    for i in potential[np.argsort(-values[potential], kind="stable")]:
        if not taken[i]:
            result.append((float((i + 0.5) / HZ), float(values[i])))
            taken[max(0, i - steps + 1) : i + steps] = True
    return sorted(result)


def match(expected, detected, tolerance=1.0):
    """Chronological maximum cardinality matching with unit capacity on both sides."""
    if any(b < a for a, b in zip(expected, expected[1:])) or any(b < a for a, b in zip(detected, detected[1:])):
        raise ValueError("Time-ordered attempts required")
    i = j = 0
    pairs = []
    while i < len(expected) and j < len(detected):
        if detected[j] < expected[i] - tolerance:
            j += 1
        elif detected[j] > expected[i] + tolerance:
            i += 1
        else:
            pairs.append((i, j))
            i += 1
            j += 1
    return pairs


def detector_score(expected, faults, detected, tolerance=1.0):
    pairs = match(expected, detected, tolerance)
    matched = {i for i, _ in pairs}
    fault_ids = {i for i, t in enumerate(expected) if any(a <= t <= b for a, b in faults)}
    err = [abs(expected[i] - detected[j]) for i, j in pairs]
    return dict(
        attempts=len(expected),
        detected=len(detected),
        matched=len(pairs),
        faults=len(fault_ids),
        faults_matched=len(matched & fault_ids),
        unmatched_contacts=[t for i, t in enumerate(expected) if i not in matched],
        offsets=err,
        tolerance_seconds=tolerance,
    )


def combine_detection(scores):
    keys = ("attempts", "detected", "matched", "faults", "faults_matched")
    result = {key: sum(r[key] for r in scores) for key in keys}
    n = result["matched"]
    err = [e for r in scores for e in r["offsets"]]
    return dict(
        result,
        precision=n / max(result["detected"], 1),
        recall=n / max(result["attempts"], 1),
        f1=2 * n / max(1, result["detected"] + result["attempts"]),
        median_abs_seconds=float(np.median(err)) if err else None,
    )


def mask_bits(mask):
    """One low-order bit per 100 ms. Enables large grids without a frames x settings array."""
    return int.from_bytes(np.packbits(mask, bitorder="little").tobytes(), "little")


def window_bits(intervals, n, margin=0.0):
    bits = 0
    for start, end in intervals:
        a = max(0, math.floor((start - margin) * HZ + 1e-7))
        b = min(n, math.ceil((end + margin) * HZ - 1e-7))
        if a < b:
            bits |= ((1 << (b - a)) - 1) << a
    return bits


def expand(bits, before, after):
    """Dilate a binary time series without wrapping at the source edges."""
    width = before + after
    step = 1
    while width:
        take = min(step, width)
        bits |= bits << take
        width -= take
        step *= 2
    return bits >> before


def close_gaps(bits, n, min_cut=12):
    # Fill only internal gaps shorter than min_cut. Expand then erode using
    # unbounded bits so a clip touching a source edge stays intact.
    span = min_cut - 1
    grown = expand(bits, 0, span)
    holes = ((1 << (n + span)) - 1) ^ grown
    return (~expand(holes, span, 0)) & ((1 << n) - 1)


def above(score, limit, before, after):
    bits = mask_bits(score >= limit)
    return expand(bits, before, after) & ((1 << len(score)) - 1)


def spans(bits, n, duration):
    if not n or abs(n / HZ - duration) > 0.10001 or duration <= (n - 1) / HZ - 1e-6:
        raise ValueError("Wrong clock for decisions")
    mask = np.unpackbits(np.frombuffer(bits.to_bytes((n + 7) // 8, "little"), dtype="u1"), bitorder="little")[
        :n
    ]
    edges = np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1, 2)
    return [(float(a / HZ), min(float(b / HZ), duration)) for a, b in edges]


def unreliable(editor, setting):
    """Decline to shorten footage if the editor finds very little strong evidence."""
    gate = setting.get("confidence_gate")
    return bool(gate and np.mean(editor > gate["logit"]) < gate["min_fraction"])


def decision(editor, service, setting, duration):
    n = len(editor)
    if unreliable(editor, setting):
        return [(0.0, duration)]
    cut = above(editor, setting["editor_logit"], setting["pad"], setting.get("end_pad", setting["pad"]))
    if service is not None:
        if len(service) != n:
            raise ValueError("Mismatched service clock")
        cut |= above(service, setting["service_logit"], setting["before"], setting["after"])
    return spans(close_gaps(cut, n, setting["min_cut"]), n, duration)
