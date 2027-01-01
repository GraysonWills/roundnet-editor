"""Find abrupt changes in multiple player locations at a likely camera cut.

The screen only decides whether to leave an input intact. It does not
change a single serve, rally or clip prediction.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import serve_evidence as evidence, serve_pacing as pace

WIDTH = 5
RADIUS = 4
HZ = 10


def read(path, identity):
    with np.load(Path(path), allow_pickle=False) as values:
        info = json.loads(str(values["metadata"]))
        if (
            info["source_id"] != identity["source_id"]
            or info["source_sha256"] != identity["source_sha256"]
            or info["version"] != evidence.FORMAT
            or (info.get("width"), info.get("height")) != (576, 320)
            or info["scale"] != 2
            or info["fps"] != HZ
            or info.get("control") is not None
        ):
            raise ValueError("Wrong pose clock or source")
        pose = values["pose"]
        if len(pose) != info["frames"]:
            raise ValueError("Truncated pose sequence")
        return boxes(pose)


def boxes(pose):
    if pose.ndim != 3 or pose.shape[1] < WIDTH or pose.shape[2] < 5 or len(pose) == 0:
        raise ValueError("Expected a series of person boxes")
    z = pose[:, :, :5].astype("f4")
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite player coordinates")
    x, y, x2, y2, p = (z[:, :, i] for i in range(5))
    h = (y2 - y).clip(10, 320)
    # Give more influence to foreground court players. Do not assume a fixed
    # detector order or even that everyone can be seen at once.
    quality = ((p - 0.15) / 0.6).clip(0, 1) * ((h - 12) / 60).clip(0, 1)
    at = np.argsort(-quality, axis=1, kind="stable")[:, :WIDTH]
    rows = np.arange(len(z))[:, None]
    return np.stack(
        [f[rows, at] for f in ((x + x2) / 2, (y + y2) / 2, h, quality)], axis=2
    )


def distance(a, b):
    """Symmetric nearest-person change in body-height units, allowing occlusion."""
    x, y, h, qa = (a[:, :, None, k] for k in range(4))
    u, v, g, qb = (b[:, None, :, k] for k in range(4))
    d = np.sqrt((x - u) ** 2 + (y - v) ** 2 + 0.25 * (h - g) ** 2) / (6 + 0.5 * (h + g))
    left = np.minimum(d + 0.64 * (1 - qb), 1.5).min(2)
    right = np.minimum(d + 0.64 * (1 - qa), 1.5).min(1)
    q = np.concatenate((qa[:, :, 0], qb[:, 0, :]), axis=1)
    movement = np.concatenate((left, right), axis=1)
    norm = np.maximum(q.sum(1), 1)
    weighted = np.sort(movement * q, axis=1)
    return np.column_stack(
        [
            weighted.sum(1) / norm,
            weighted[:, -1],
            weighted[:, -3],
            weighted[:, -5],
            ((movement - 0.24).clip(0, 0.65) * q).sum(1) / norm,
            weighted.sum(1) / 6,
        ]
    )


def features(b):
    if (
        b.ndim != 3
        or b.shape[1:] != (WIDTH, 4)
        or len(b) < 1
        or not np.isfinite(b).all()
    ):
        raise ValueError("Invalid box sequence")
    t = np.arange(len(b))
    jump = distance(b[(t - 1).clip(min=0)], b)
    # A normal chase produces continuous motion. A cut is more likely when
    # positions change sharply between two locally steady groups of frames.
    near = np.stack(
        [jump[(t + i).clip(0, len(b) - 1)] for i in range(-RADIUS, RADIUS + 1) if i]
    )
    typical = near.mean(0)
    side = np.maximum(near[RADIUS - 1], near[RADIUS])
    far = distance(b[(t - 2).clip(min=0)], b[(t + 1).clip(max=len(b) - 1)])
    return np.column_stack(
        (
            jump,
            jump - typical,
            jump - side,
            np.minimum(jump, far),
            np.log((jump + 0.042) / (typical + 0.042)),
        )
    ).astype("f4")


def score(x, coef):
    weight = np.asarray(coef["weight"], "f8")
    bias = float(coef["bias"])
    if (
        x.ndim != 2
        or x.shape[1:] != weight.shape
        or not np.isfinite(x).all()
        or not np.isfinite(weight).all()
        or not np.isfinite(bias)
    ):
        raise ValueError("Unexpected discontinuity model")
    return x.astype("f8") @ weight + bias


def events(logits, cutoff):
    if (
        not np.isfinite(cutoff)
        or logits.ndim != 1
        or not np.isfinite(logits).all()
        or not len(logits)
    ):
        raise ValueError("Bad discontinuity scores")
    candidate = np.flatnonzero(
        (logits >= cutoff)
        & (logits >= np.r_[-np.inf, logits[:-1]])
        & (logits > np.r_[logits[1:], -np.inf])
    )
    result = []
    busy = np.zeros(len(logits), bool)
    for i in candidate[np.argsort(-logits[candidate], kind="stable")]:
        if not busy[i]:
            busy[max(0, i - HZ + 1) : i + HZ] = True
            result.append(int(i))
    return sorted(result)


def screen(logits, settings):
    if (
        not isinstance(settings["minimum"], int)
        or settings["minimum"] < 1
        or not np.isfinite(settings["per_minute"])
        or settings["per_minute"] <= 0
    ):
        raise ValueError("Invalid splice limits")
    peaks = events(logits, settings["cutoff"])
    rate = len(peaks) * 60 * HZ / len(logits)
    status = (
        "splices"
        if len(peaks) >= settings["minimum"] and rate >= settings["per_minute"]
        else "ordinary"
    )
    return dict(status=status, per_minute=round(rate, 5), times=[j / HZ for j in peaks])


def combine(pacing, visual):
    if visual["status"] not in {"splices", "ordinary"}:
        raise ValueError("Unknown splice outcome")
    if pacing["status"] != "ordinary" or visual["status"] == "ordinary":
        return pacing
    return dict(pacing, status="splices", signals=["visual_discontinuities"])


def apply(cut, pacing, visual):
    """A visual alarm may widen a decision to the full source, never shorten it."""
    decision = combine(pacing, visual)
    if decision["status"] != "splices":
        return pace.keep_original(cut, decision)
    return dict(
        cut,
        mode="original",
        requested_mode=cut.get("requested_mode", cut["mode"]),
        fallback_full_source=True,
        fallback_reason="splices",
        kept=[dict(start=0.0, end=cut["duration"])],
    )
