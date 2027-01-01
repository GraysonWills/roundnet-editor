"""Joint clock estimates for service windows, rallies and corrected editorial cuts."""

from __future__ import annotations
import numpy as np
from . import (
    serve_ranges as net,
    serve_guarded_timing as guard,
    serve_retest as policy,
    serve_decisions as dec,
    serve_timing as timing,
)

HEADS = ("begin", "end", "reset", "service", "role")
QUANTILES = (0.5, 0.85, 0.95, 0.98, 0.995, 0.999, 0.9998)
LEAD = ("compact", "natural", "wide")
STYLE = ("brief", "natural", "extra")
KEEP = ("all", "paired", "local")


def estimates(scores, idx):
    if (
        len(scores) != 2
        or idx not in (0, 1, 2)
        or scores[0].shape != scores[1].shape
        or scores[0].shape[0] != 3
    ):
        raise ValueError("Two matched timestamp models required")
    views = [net.probability(z[idx]) for z in scores]
    prob = (views[0] + views[1]) * 0.5

    def level(k, q):
        return net.quantile(prob[:, k], q)

    plays = [net.quantile(z[:, 3], 0.5) for z in views]
    return dict(
        start={q: level(5, q) for q in (0.35, 0.5, 0.67)},
        stop={q: level(6, q) for q in (0.35, 0.5, 0.67)},
        setup={q: level(1, q) for q in (0.01, 0.05, 0.20)},
        hit={q: level(0, q) for q in (0.01, 0.05, 0.50)},
        service={q: level(2, q) for q in QUANTILES},
        reset={q: level(4, q) for q in QUANTILES},
        play={q: level(3, q) for q in QUANTILES},
        spread=abs(plays[1] - plays[0]),
    )


def starts(est, a, mode):
    if mode not in LEAD:
        raise ValueError("Unknown lead")
    if mode == "compact":
        return (
            np.minimum.reduce(
                [
                    est["start"][0.67],
                    est["hit"][0.05] - 1.25,
                    est["setup"][0.2],
                    np.full_like(a["clocks"], -1.36),
                ]
            )
            - 0.24 * a["doubt"]
        )
    q = 0.5 if mode == "natural" else 0.35
    pad = 0.05 if mode == "natural" else 0.19
    return (
        np.minimum.reduce(
            [
                est["start"][q],
                est["setup"][0.05],
                est["hit"][0.01] - 1.25,
                np.full_like(a["clocks"], -1.39),
            ]
        )
        - pad
        - 0.30 * a["doubt"]
    )


def ends(est, a, z, q, action, quantile, extra, style):
    if (
        action not in ("reset", "play")
        or quantile not in QUANTILES
        or style not in STYLE
    ):
        raise ValueError("Invalid range setting")
    typical = est[action][0.5]
    bound = est[action][quantile]
    service = est["service"][0.999]
    floor = np.maximum(1.12, service)
    if style == "brief":
        editorial = est["stop"][0.35]
    elif style == "natural":
        editorial = est["stop"][0.5]
    else:
        editorial = (est["stop"][0.67] + z["edit_end"] + q[3]) / 3
    # Cap isolated peaks from a later point. Keep an uncertainty allowance
    # where the player or timing networks disagree.
    doubt = np.maximum(a["doubt"], np.minimum(1, est["spread"] * 1.35))
    ceiling = typical + 2.8 + doubt * 2.2
    upper = np.minimum(bound, ceiling) + 0.21 * doubt + extra
    return np.maximum.reduce([upper, editorial, typical + 0.1, floor])


def safeguards(x, a, y, mode, threshold):
    if mode not in KEEP:
        raise ValueError("Unknown fallback")
    n = len(x["cue"])
    old = timing.guards(x, a, False)
    aux = guard.extra_guard(x, a, y, threshold)
    if mode == "all":
        return old | aux
    # Relax redundant safety windows around unambiguous, well supported
    # hits while preserving protection for all isolated and blocked strokes.
    active = a["positions"]
    present = timing.certainty(a, x)
    j = (active[:, None] + np.arange(-6, 7)).clip(0, n - 1)
    quality = y["peak"][j].max(1)
    strong = present & (quality > 0.65)
    around = dec.window_bits(((t - 2.95, t + 4.25) for t in a["clocks"][strong]), n)
    service = dec.above(y["service"], 2.0, 2, 2)
    ongoing = dec.above(y["continues"], 1.6, 1, 5)
    if mode == "paired":
        return (old & ~around) | aux | ongoing
    return ((old | aux) & ~around) | service | ongoing


def mask(x, a, z, y, est, settings):
    n = len(x["cue"])
    if policy.declined(x, a):
        return (1 << n) - 1
    q = policy.limits(a)
    left = starts(est, a, settings["lead"])
    right = ends(
        est,
        a,
        z,
        q,
        settings["action"],
        settings["quantile"],
        settings["extra"],
        settings["style"],
    )
    guard_bits = safeguards(x, a, y, settings["safety"], settings["level"])
    bits = policy.spans(a, left, right, timing.CUTOFF, n) | guard_bits
    return timing.finalize(bits, n, 0, 0)
