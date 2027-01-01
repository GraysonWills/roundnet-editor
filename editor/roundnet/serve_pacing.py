"""Abstain from another edit when the rhythm already resembles a condensed match.

The screen only sees detected contacts and the input duration. An uncertain
classification can never delete footage.
"""

from __future__ import annotations

import numpy as np

MIN_CONTACTS = 5
FEATURES = ("per_minute", "median_gap", "upper_gap")


def describe(times, duration):
    t = np.asarray(times, "f8")
    if (
        t.ndim != 1
        or not np.isfinite(duration)
        or duration <= 0
        or not np.isfinite(t).all()
        or np.any(t < 0)
        or np.any(t >= duration + 0.051)
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Invalid contact clock")
    if len(t) < MIN_CONTACTS:
        return None
    median, high = np.percentile(np.diff(t), [50, 75])
    return dict(
        per_minute=60 * len(t) / duration,
        median_gap=float(median),
        upper_gap=float(high),
    )


def screen(times, duration, thresholds):
    if set(thresholds) != set(FEATURES) or any(
        not np.isfinite(v) or v <= 0 for v in thresholds.values()
    ):
        raise ValueError("Bad pacing limits")
    features = describe(times, duration)
    if features is None:
        return dict(status="too_few_contacts", signals=[], features=None)
    fast = [
        k
        for k in FEATURES
        if (
            features[k] >= thresholds[k]
            if k == "per_minute"
            else features[k] <= thresholds[k]
        )
    ]
    return dict(
        status="dense" if len(fast) >= 2 else "ordinary",
        signals=fast,
        features=features,
    )


def classify(peaks, settings):
    condition = "aligned" if peaks["audio"] == "present" else "vision"
    return screen(
        peaks["contacts"][condition]["consensus"], peaks["duration"], settings["limits"]
    )


def keep_original(cut, decision):
    if decision["status"] == "ordinary":
        return cut
    if decision["status"] not in ("dense", "too_few_contacts"):
        raise ValueError("Unknown pacing outcome")
    return dict(
        cut,
        mode="original",
        requested_mode=cut.get("requested_mode", cut["mode"]),
        fallback_full_source=True,
        fallback_reason=decision["status"],
        kept=[dict(start=0.0, end=cut["duration"])],
    )
