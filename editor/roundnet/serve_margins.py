"""Learn the time to leave after an estimated end on grouped development games.

All inputs here come from the frozen detectors or the two local predictions.
The original timing model can be used alone as a control on the same rules.
"""

from __future__ import annotations

import numpy as np

from . import serve_retest as prior, serve_timing as timing

FACTORS = (
    "bias",
    "early",
    "long",
    "fault",
    "return",
    "uncertain",
    "tail",
    "local_tail",
    "motion",
    "sound",
    "flight",
    "settled",
    "weak",
    "spread",
)
BOUNDS = (4.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.25, 1.25, 1.0, 0.75, 0.75, 0.85, 1.4, 1.4)


def measure(x, a, q, z):
    med = q[1][0.5]
    local = z["end"][0.5]
    guess = 0.5 * (med + local)
    old = (q[1][0.997] - med).clip(0, 3)
    new = (z["end"][0.997] - local).clip(0, 3)
    repeat = np.clip((a["repeat"] + 2) / 5, 0, 1)
    error = np.maximum(np.abs(local - med), z["spread"]).clip(0, 1.5)
    weak = np.clip((3 - a["score"]) / 3, 0, 1)
    doubt = np.maximum(weak, a["doubt"])
    # Very short deliveries are hardest to distinguish from continuing play.
    quick = np.clip((3.25 - guess) / 1.35, 0, 1)
    early = np.clip((2.5 - guess) / 0.75, 0, 1)
    long = np.clip((guess - 2.25) / 2.0, 0, 1)
    offsets = np.arange(2, 21)
    ix = (
        a["positions"][:, None] + np.rint(guess * 10).astype(int)[:, None] + offsets
    ).clip(0, len(x["live"]) - 1)

    def evidence(key, shift, scale):
        return np.clip((x[key][ix].max(1) + shift) / scale, 0, 1)

    motion = evidence("best", 4.5, 5.0)
    sound = evidence("audio", 3.0, 6.0)
    flight = evidence("ball", -0.25, 2.5)
    unsettled = np.clip((4 - x["settled"][ix].min(1)) / 4.0, 0, 1)
    # A quick apparent point ending without evidence of a second attempt
    # may actually be the start of a longer exchange.
    features = np.column_stack(
        (
            np.ones(len(med)),
            early,
            long,
            repeat,
            1 - repeat,
            quick * np.clip((5 - a["repeat"]) / 3, 0, 1),
            old,
            new,
            motion,
            sound,
            flight,
            unsettled,
            doubt,
            error,
        )
    ).astype("f8")
    # Keep the editorial proposal as a separate lower bound. Limiting
    # the margin to action avoids adding the same padding on top of style.
    base = np.maximum.reduce([med, local, np.full_like(med, 1.2)])
    editorial = np.maximum(base + 0.08, q[3] * 0.55 + z["edit_end"] * 0.45)
    if (
        not np.isfinite(features).all()
        or not np.isfinite(base).all()
        or not np.isfinite(editorial).all()
    ):
        raise ValueError("Invalid time estimates")
    return features, base, editorial


def end(values, coef):
    features, base, style = values
    b = np.asarray(coef, "f8")
    if (
        b.shape != (len(FACTORS),)
        or not np.isfinite(b).all()
        or np.any(b < -1e-8)
        or np.any(b > np.asarray(BOUNDS) + 1e-8)
    ):
        raise ValueError("Invalid timing coefficients")
    return np.maximum(style, base + features @ b)


def mask(x, a, z, cfg):
    if prior.declined(x, a):
        return (1 << len(x["cue"])) - 1
    q = prior.limits(a)
    n = len(x["cue"])
    before = timing.starts(a, q, z, cfg["lead"])
    after = end(measure(x, a, q, z), cfg["coefficients"])
    bits = prior.spans(a, before, after, timing.CUTOFF, n)
    bits |= timing.guards(x, a, cfg["lead"] == "protected")
    ext = cfg["extend"]
    return timing.finalize(bits, n, ext, timing.extend_signal(x, ext))
