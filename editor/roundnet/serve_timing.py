"""Adjust clip length when independent end-time estimates and strike cues agree.

The prior fallback, proposal threshold and rescue signals do not require any
review information. Only strong, well localized strikes can suppress an
otherwise redundant rescue window from that very same spike.
"""

from __future__ import annotations

import numpy as np
from . import serve_decisions as dec, serve_finish as finish, serve_retest as prior

POINTS = (0.5, 0.8, 0.9, 0.95, 0.975, 0.99, 0.997)
LEADS = ("protected", "wide", "standard", "tight")
STYLES = ("mix", "upper", "local", "prior")
EXTEND = (None, ("last", -1.2, 11, 5), ("best", -1.0, 10, 6), ("risk", -1.6, 11, 7))
CUTOFF = -0.65


def quantiles(p, points):
    if (
        p.ndim != 2
        or p.shape[1] != len(finish.TICKS)
        or np.any(p < 0)
        or not np.isfinite(p).all()
        or not np.allclose(p.sum(1), 1)
        or any(not 0 < q < 1 for q in points)
    ):
        raise ValueError("Expected normalized per-proposal densities")
    cdf = np.cumsum(p, dtype="f8", axis=1)
    j = np.arange(len(p))
    result = {}
    for q in points:
        i = (cdf < q).sum(1).clip(0, len(finish.TICKS) - 1)
        h = np.clip((cdf[j, i] - q) / np.maximum(p[j, i], 1e-12), 0, 1)
        result[q] = finish.SECONDS[i] + 0.05 - 0.10 * h
    return result


def estimate(votes, strength):
    if set(votes) != {1, 2} or votes[1].shape != votes[2].shape:
        raise ValueError("Two aligned input scales required")
    first, second = (finish.distributions(votes[k], strength) for k in (1, 2))
    p = (first + second) * 0.5
    hi = quantiles(p[:, 0], POINTS)
    med = [quantiles(m[:, 0], [0.5])[0.5] for m in (first, second)]
    return dict(
        end=hi,
        edit_end=quantiles(p[:, 1], [0.5])[0.5],
        hit=quantiles(p[:, 2], [0.01, 0.05, 0.5]),
        edit_start=quantiles(p[:, 3], [0.5])[0.5],
        spread=np.abs(med[0] - med[1]),
    )


def without_completion(q):
    """Hold the rules constant but substitute the original boundary estimates."""
    return dict(
        end=q[1],
        edit_end=q[3],
        hit={k: v + 1.25 for k, v in q[0].items()},
        edit_start=q[2],
        spread=np.zeros_like(q[2]),
    )


def certainty(a, x):
    k = a["positions"]
    # When a faint off-camera strike or a different local peak may be
    # responsible for the decision, keep the entire original safeguard.
    return (a["score"] >= 1.5) & (a["doubt"] < 0.6) & (x["cue"][k] >= 1)


def guards(x, a, keep_lead):
    n = len(x["weak"])
    full = (1 << n) - 1
    strong = a["clocks"][certainty(a, x)]
    own = dec.window_bits(((t - 0.95, t + 0.95) for t in strong), n)
    weak = dec.above(x["weak"], -2, 0, 0)
    # Always leave the full protection around unrelated or occluded events.
    bits = dec.expand(weak & ~own, 21, 25)
    if keep_lead:
        bits |= dec.expand(weak, 21, 0)
    bits |= prior.guard(x, dict(block=[0.23, 22, 29], rescue=[["live", 0.85, 3, 6]]))
    return bits & full


def starts(a, q, z, lead):
    if lead not in LEADS:
        raise ValueError("Bad lead")
    if lead == "protected":
        return prior.left(a, q, 0.01, 0.12) - 0.20
    if lead == "wide":
        return prior.left(a, q, 0.05, 0.05) - 0.10
    pad, limit, hit = (0.11, 0.05, 0.01) if lead == "standard" else (0.04, 0.15, 0.05)
    # The service window begins before contact. An earlier aim from the
    # corrected human cuts may also keep the server setting up.
    guess = 0.5 * (q[2] + z["edit_start"])
    return (
        np.minimum.reduce(
            [q[0][limit], guess, z["hit"][hit] - 1.25, np.full_like(guess, -1.40)]
        )
        - pad
        - 0.35 * a["doubt"]
    )


def ends(a, q, z, level, method, pad, risk):
    if method not in STYLES or level not in POINTS or pad < 0 or risk < 0:
        raise ValueError("Bad end setting")
    old, local = q[1], z["end"]
    med, here = old[0.5], local[0.5]
    doubt = a["doubt"]
    # Cap disconnected modes (often the next attempt). Neither estimate
    # alone can overrule strong evidence of continuing activity.
    first = np.minimum(old[level], med + 2.6 + 1.8 * doubt)
    second = np.minimum(local[level], here + 2.6 + 1.8 * doubt)
    if method == "prior":
        top = first
    elif method == "local":
        top = second
    elif method == "mix":
        top = 0.5 * (first + second)
    else:
        top = np.maximum(first, second)
    style = 0.5 * (q[3] + z["edit_end"])
    diffusion = np.maximum(np.abs(med - here), z["spread"])
    insecure = np.maximum(doubt, np.clip((diffusion - 0.25) / 1.25, 0, 1))
    # Preserve extra context for short returns that look like a quick miss
    # to one model, yet have little evidence for a second delivery.
    quick = np.maximum(med, here) < 2.55
    possible_return = quick * np.clip((3.5 - a["repeat"]) / 4, 0, 1)
    margin = pad + 0.35 * doubt + risk * np.maximum(insecure, possible_return)
    return np.maximum.reduce(
        [top + margin, np.maximum(med, here) + 0.12, style, np.full_like(style, 1.25)]
    )


def masks(x, a, prior_limits, z, lead, level, method, pad, risk):
    n = len(x["cue"])
    before = starts(a, prior_limits, z, lead)
    after = ends(a, prior_limits, z, level, method, pad, risk)
    return prior.spans(a, before, after, CUTOFF, n) | guards(x, a, lead == "protected")


def finalize(bits, n, extend, signal):
    full = (1 << n) - 1
    if extend:
        _, _, lag, pad = EXTEND[extend]
        for _ in range(3):
            more = signal & dec.expand(bits, 0, lag)
            changed = (bits | dec.expand(more, 2, pad)) & full
            if changed == bits:
                break
            bits = changed
    return dec.close_gaps(bits, n, 12) or full


def extend_signal(x, extend):
    cfg = EXTEND[extend]
    return dec.above(x[cfg[0]], cfg[1], 0, 0) if cfg else 0


def mask(x, a, z, cfg):
    if prior.declined(x, a):
        return (1 << len(x["cue"])) - 1
    if len(z["edit_end"]) != len(a["positions"]):
        raise ValueError("Completion predictions on a different proposal grid")
    cfg = dict(cfg)
    extend = cfg.pop("extend")
    bits = masks(x, a, prior.limits(a), z, **cfg)
    return finalize(bits, len(x["cue"]), extend, extend_signal(x, extend))


def decide(x, a, z, cfg, duration):
    n = len(x["cue"])
    bits = mask(x, a, z, cfg)
    return dec.spans(bits, n, duration), bool(bits == (1 << n) - 1)
