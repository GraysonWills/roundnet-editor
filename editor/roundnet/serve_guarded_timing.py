"""Time a point using frozen proposals and a second, independent retry detector.

No review, location, player identifier, or desired output duration is an
input. The player and audio encoder is independent of the end readout.
"""

from __future__ import annotations
import numpy as np
from . import serve_decisions as dec, serve_timing as timing, serve_retest as policy
from . import serve_margins as old, serve_rescue as net

EXTRA = (
    "pause",
    "terminal",
    "residual",
    "blur",
    "very_fast",
    "two_seconds",
    "fast_unclear",
    "mid",
    "strong",
    "crossover",
    "covered",
    "repeat_return",
    "return_tail",
    "visible",
    "close_view",
    "limbs",
    "continuation",
    "any_retry",
    "active_late",
    "live_late",
    "end_late",
    "activity",
    "in_doubt",
    "corroboration",
    "drift",
    "after_short",
    "stopped_short",
    "setup",
    "low_volley",
    "return_reset",
    "return_movement",
    "muted_motion",
    "hidden_short",
)
UPPER = np.asarray((*old.BOUNDS, *([1.35] * len(EXTRA))), float)
PARAMETERS = old.FACTORS + EXTRA


def detector(logits):
    if (
        logits.ndim != 3
        or logits.shape[0] != 2
        or logits.shape[-1] != len(net.LABELS)
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Expected independent synchronized retry logits")
    streams = dict(zip(net.LABELS, np.moveaxis(logits, 2, 0), strict=True))
    score = (
        0.70 * streams["contact"]
        + 0.13 * streams["service"]
        + 0.17 * np.maximum(streams["stopped"], streams["retry"])
    )
    mixed = {k: v.mean(0) for k, v in streams.items()}
    mixed.update(
        peak=dec.smooth(0.6 * score.mean(0) + 0.4 * score.max(0)),
        strong=score.max(0),
        certain=score.min(0),
        motion=streams["active"].max(0),
        ongoing=streams["continues"].max(0),
    )
    return mixed


def contact_times(a, readout, thresholds):
    """Do not displace a strong existing contact with a proposed neighbor."""
    base = [
        float(t)
        for t, q in zip(a["clocks"], a["score"], strict=True)
        if q >= thresholds["consensus"]
    ]
    candidates = dec.peaks(readout["peak"], 1.8)
    single = [float(t) for t, v in candidates if v >= thresholds["retry"]]
    extra = [
        t
        for t, v in candidates
        if v >= thresholds["supplement"] and all(abs(t - j) >= 1.8 for j in base)
    ]
    return {
        k: [round(t, 4) for t in seq]
        for k, seq in (
            ("consensus", base),
            ("retry", single),
            ("combined", sorted(base + extra)),
        )
    }


def extra_guard(x, a, y, level):
    """Support missing proposals even when only one image scale sees the contact."""
    n = len(x["cue"])
    if not len(y["peak"]) == n:
        raise ValueError("Different rescue clock")
    kept = a["clocks"][a["score"] >= timing.CUTOFF]
    isolated = [
        t
        for t, score in dec.peaks(y["peak"], 1.8)
        if score >= level and np.all(np.abs(kept - t) > 1.15)
    ]
    bits = dec.window_bits([(t - 2.15, t + 3.0) for t in isolated], n)
    # Start a separate rescue on a clear visible delivery or activity
    # outside the context already reserved by the parent model.
    bits |= dec.above(y["active"], 1.25, 3, 5)
    bits |= dec.above(y["service"], 1.65, 5, 5)
    if isolated:
        continuing = dec.above(y["ongoing"], -1.8, 0, 0) | dec.above(
            x["best"], -0.6, 0, 0
        )
        region = dec.window_bits([(t - 1.3, t + 3.0) for t in isolated], n)
        for _ in range(18):
            more = dec.expand(continuing & dec.expand(region, 0, 11), 2, 9) & (
                (1 << n) - 1
            )
            if more & ~region == 0:
                break
            region |= more
        bits |= region
    return bits


def measures(x, a, z, y):
    q = policy.limits(a)
    features, base, editorial = old.measure(x, a, q, z)
    if not len(a["positions"]):
        return np.empty((0, len(PARAMETERS))), base, editorial
    n = len(x["cue"])
    j = a["positions"]

    def clip(v):
        return np.clip(v, 0, 1)

    def local(v, at, left, right):
        positions = (at[:, None] + np.arange(left, right + 1)).clip(0, n - 1)
        return v[positions].max(1)

    weak = features[:, 12]
    h = local(y["peak"], j, -5, 5)
    dis = clip((local(y["strong"], j, -5, 5) - local(y["certain"], j, -5, 5)) * 0.33)
    immediate = base
    origin = j + np.rint(immediate * 10).astype(int)
    fast = clip((2.5 - immediate) / 0.80)
    short = clip((3.3 - immediate) / 1.2)
    long = clip((immediate - 2) / 2.0)
    mid = clip(1 - np.abs(immediate - 2.35) / 1.2)
    positive = local(y["stopped"], j, -6, 6)
    repeat = clip(0.42 + 0.09 * positive + 0.075 * a["repeat"])
    real = 1 - repeat
    rough = clip((4.0 - h) * 0.20)
    risk = clip((3.0 - a["score"]) / 4.5)
    air = clip((local(y["ongoing"], origin, -2, 11) + 3) / 4)
    late = clip((local(y["active"], origin, 3, 15) + 4) / 5)
    strike = clip((local(x["live"], origin, 1, 14) + 4) / 5)
    end = clip((local(y["ending"], origin, 3, 13) + 3) / 4)
    near = clip((local(y["motion"], origin, -1, 10) + 3) / 5)
    later = clip((local(x["risk"], origin, -1, 11) + 4) / 5)
    action = clip((local(y["continues"], origin, -7, 1) + 3) / 5)
    sound = clip((local(x["audio"], origin, -5, 14) + 4) / 6)
    hidden = clip(local(x["blocked"], origin, -10, 16) * 2.0)
    tail = clip((z["end"][0.95] - z["end"][0.5]) * 0.82)
    gap = clip(np.abs(z["end"][0.5] - q[1][0.5]) / 0.8)
    oldtail = clip((q[1][0.95] - q[1][0.5]) * 0.82)
    conditional = np.maximum(later, air)
    extra = np.column_stack(
        [
            repeat,
            real,
            rough,
            dis,
            fast,
            short,
            short * real,
            mid,
            long,
            mid * real,
            hidden,
            real * tail,
            real * oldtail,
            1 - risk,
            near,
            action,
            air,
            clip((local(y["retry"], j, -6, 6) + 3) / 5),
            late,
            strike,
            end,
            conditional,
            weak * conditional,
            np.minimum(strike, late),
            gap,
            short * conditional,
            repeat * short,
            1 - conditional,
            real * fast,
            real * (1 - air),
            real * near,
            (1 - sound) * air,
            hidden * short,
        ]
    )
    final = np.column_stack([features, extra]).astype("f8")
    if final.shape[1] != len(PARAMETERS) or not np.isfinite(final).all():
        raise ValueError("Wrong margin features")
    return final, base, editorial


def original(coefficients):
    if len(coefficients) != len(old.FACTORS):
        raise ValueError("Inconsistent parent")
    return np.r_[coefficients, np.zeros(len(EXTRA))].astype("f8")


def weights(initial, delta, strength):
    first, update = np.asarray(initial, dtype="f8"), np.asarray(delta, dtype="f8")
    if (
        strength not in net.STRENGTHS
        or first.shape != UPPER.shape
        or update.shape != UPPER.shape
    ):
        raise ValueError("Unknown end-weight change")
    last = first + strength * update
    if (
        not np.isfinite(last).all()
        or (last < -1e-7).any()
        or (last > UPPER + 1.0e-7).any()
    ):
        raise ValueError("End-weight change outside the agreed range")
    return last


def timing_mask(x, a, z, y, settings, strength):
    n = len(x["cue"])
    if policy.declined(x, a):
        return (1 << n) - 1
    values = measures(x, a, z, y)
    coefficients = weights(settings["initial"], settings["delta"], strength)
    left = timing.starts(a, policy.limits(a), z, settings["lead"])
    right = np.maximum(values[2], values[1] + values[0] @ coefficients)
    bits = policy.spans(a, left, right, timing.CUTOFF, n)
    bits |= timing.guards(x, a, settings["lead"] == "protected")
    bits |= extra_guard(x, a, y, settings["guard"])
    return timing.finalize(
        bits, n, settings["extend"], timing.extend_signal(x, settings["extend"])
    )
