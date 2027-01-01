"""Turn contact-relative action and style predictions into source-clock cuts.

There are no required point counts, input timestamps, fixed output lengths or
per-venue rules. A proposal supplies a keep interval. Additional evidence can
extend it, or contribute a new interval when confidence is low.
"""

from __future__ import annotations

import numpy as np

from . import serve_decisions as dec
from . import serve_windows as win


def proposal(x, at, pdf, flags):
    n = len(x["cue"])
    if (
        at.ndim != 1
        or np.any(np.diff(at) <= 0)
        or np.any(at < 0)
        or np.any(at >= n)
        or pdf.shape != (len(at), 4, len(win.T))
        or flags.shape != (len(at), 2)
        or not np.isfinite(flags).all()
    ):
        raise ValueError("Bad endpoint predictions")
    weak = x["weak"][at]
    cue = x["cue"][at]
    # A poor presence score can only reduce a proposal by a small amount.
    # Agreement and disagreement between independently trained heads carry
    # information about likely timing errors, especially under occlusion.
    score = 0.5 * (weak + cue) + 0.24 * flags[:, 0].clip(-3.0, 3.0)
    j = at[:, None] + np.arange(-6, 7)
    j = j.clip(0, n - 1)
    pos = np.stack([x[k][j].argmax(1) for k in ("joint", "visual", "strike")], 1)
    spread = pos.std(1) / 10
    occ = x["blocked"][j].max(1)
    doubt = np.maximum.reduce(
        (
            (0.55 - cue / 4).clip(0.0, 1.0),
            (spread * 2.5).clip(0.0, 1.0),
            (occ * 2.0).clip(0.0, 1.0),
        )
    )
    return dict(
        positions=at,
        score=score,
        raw=cue,
        doubt=doubt,
        clocks=(at + 0.5) / 10,
        presence=flags[:, 0],
        repeat=flags[:, 1],
        pdf=pdf,
    )


def limits(a):
    """Precompute the same quantiles for deployment and the calibration grid."""
    p = a["pdf"]
    lo = {u: win.quantile(p[:, 0], u) for u in (0.5, 0.15, 0.05, 0.01, 0.002)}
    hi = {
        u: win.quantile(p[:, 1], u) for u in (0.5, 0.8, 0.9, 0.95, 0.975, 0.99, 0.997)
    }
    style = [win.quantile(p[:, i], 0.5) for i in (2, 3)]
    return lo, hi, *style


def left(a, q, quantile, pad):
    lo, _, style, _ = q
    base = np.minimum(-1.30, np.minimum(lo[quantile], style))
    return np.minimum(base, lo[0.5] - 0.15) - pad - a["doubt"] * (0.20 + pad * 0.45)


def right(a, q, quantile, pad):
    _, hi, _, style = q
    typical = hi[0.5]
    # Cap the influence of the remote tail of the distribution. Continuing
    # action in the temporal network can still extend the cut indefinitely.
    upper = np.minimum(hi[quantile], typical + 2.6 + 1.8 * a["doubt"])
    return (
        np.maximum.reduce([upper, style, typical + 0.25, np.full_like(style, 1.1)])
        + pad
        + a["doubt"] * 0.32
    )


def spans(a, start_offsets, end_offsets, cutoff, n):
    if (
        not np.isfinite(start_offsets).all()
        or not np.isfinite(end_offsets).all()
        or (start_offsets >= end_offsets).any()
    ):
        raise ValueError("Invalid window bounds")
    ok = a["score"] >= cutoff
    starts, ends = (a["clocks"] + start_offsets)[ok], (a["clocks"] + end_offsets)[ok]
    return dec.window_bits(zip(starts, ends, strict=True), n)


def guard(x, cfg):
    """Small protection intervals independent of the learned boundary choices."""
    bits = 0
    for key, level, before, after in cfg.get("rescue", []):
        if key == "local":
            # The height and width of some strong spikes change when using
            # the readout delta. Voting once per local maximum keeps a wide
            # peak from also extending the action on both sides.
            peaks = dec.peaks(x["weak"], win.SEPARATION)
            bits |= dec.window_bits(
                [(t - before * 0.1, t + after * 0.1) for t, v in peaks if v >= level],
                len(x["cue"]),
            )
        else:
            bits |= dec.above(x[key], level, before, after)
    if "block" in cfg:
        level, before, after = cfg["block"]
        blocked = dec.above(x["blocked"], level, before, after)
        possible = dec.above(x["weak"], -5.0, 32, 43)
        bits |= blocked & (possible | dec.above(x["blocked"], 0.52, before, after))
    return bits


def declined(x, a):
    if len(a["positions"]) == 0:
        return True
    # On empty or radically different recordings retain the complete original.
    return bool(
        np.mean(x["live"] > 0) < 0.05
        or np.mean(x["cue"] > 1) < 0.008
        or np.mean(x["cue"] > -0.1) < 0.012
    )


def finish(x, bits, cfg):
    n = len(x["cue"])
    mask = (1 << n) - 1
    if "extend" in cfg:
        key, level, lag, pad = cfg["extend"]
        # A reaction shortly after a window reinforces an existing point.
        # Iterate to track a long chase, but never use the end of the source
        # or a presumed next point as the end of the current exchange.
        evidence = dec.above(x[key], level, 0, 0)
        for _ in range(3):
            extra = evidence & dec.expand(bits, 0, lag)
            bits |= dec.expand(extra, 2, pad) & mask
    before, after = cfg.get("margin", (0, 0))
    return dec.close_gaps(dec.expand(bits, before, after) & mask, n, cfg["gap"])


def mask(x, a, cfg, precomputed=None):
    n = len(x["cue"])
    if declined(x, a):
        return (1 << n) - 1
    q = limits(a) if precomputed is None else precomputed
    if cfg.get("median"):
        starts = np.minimum(q[0][0.5], q[2])
        ends = np.maximum(q[1][0.5], q[3])
        bits = spans(a, starts, ends, cfg["threshold"], n)
    else:
        starts = left(a, q, *cfg["left"])
        ends = right(a, q, *cfg["right"])
        bits = spans(a, starts, ends, cfg["threshold"], n)
    return finish(x, bits | guard(x, cfg), cfg)


def decide(x, a, cfg, duration):
    n = len(x["cue"])
    bits = mask(x, a, cfg)
    all_bits = (1 << n) - 1
    return dec.spans(bits or all_bits, n, duration), bool(bits == 0 or bits == all_bits)
