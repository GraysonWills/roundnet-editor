"""Protect late recoveries using recent rally duration and two video readouts.

The original parents with weak or missing sound may receive extra footage
but cannot lose time. A positive tick always means a shorter right edge.
"""

from __future__ import annotations

import numpy as np

from . import serve_tail as tail
from .intervals import edl_parts


LOOK = 160


def observations(kept, movement):
    if len(movement) != 2:
        raise ValueError("Two independent movement readouts required")
    n = len(movement[0])
    if n == 0 or any(z.shape != (n, 5) or not np.isfinite(z).all() for z in movement):
        raise ValueError("Invalid movement evidence")
    left, right = np.rint(np.asarray(kept).T * 10).astype(int)
    if np.any(right > n) or np.any(left < 0):
        raise ValueError("Editing outside of the movement clock")
    ticks = right[:, None] - np.arange(1, LOOK + 1)[None, :]
    valid = ticks >= left[:, None]
    # The second head here measures the protected boundary delayed by 650 ms.
    scores = (movement[0] + movement[1]) * 0.5
    z = scores[np.maximum(0, ticks)]
    result = {
        "active": ((z[:, :, 4] >= 0) & valid).sum(1),
        "strong": ((z[:, :, 4] >= 1) & valid).sum(1),
        "width": right - left,
    }
    for k, key in enumerate(("play", "delayed", "late", "end", "rally")):
        seen = valid & (z[:, :, k] >= 0)
        result[key] = (~np.maximum.accumulate(seen, axis=1)).sum(1)
    return result


def vote(v, columns, enabled, proposed, spec):
    """Cap optimistic estimates and request recoveries on two kinds of finish."""
    active = v["active"]
    strong = v["strong"]
    age = v["rally"]
    short = v["delayed"]
    long = (strong >= spec["sustained"]) & (age <= spec["recent"])
    # More motion alone is insufficient. Seek corroboration in the
    # audio-visual readouts or require stronger video evidence in isolation.
    close = (strong >= spec["chase"]) & (age <= 17) & (short <= 5)
    visual_only = (v["play"] <= 11) & (short <= 3)
    fast = visual_only
    if columns is not None:
        agree = (np.maximum(columns["2.play@0"], columns["3.play@0"]) <= 6)
        fast = np.where(enabled, agree, visual_only)
    chase = close & fast
    pad = np.maximum(
        np.where(long, np.clip(spec["hold"] - age, 0, 22), 0),
        np.where(chase, np.clip(8 - short, 0, 7), 0),
    )
    # Bound each cut by physical quiet at the end of this particular clip.
    # More caution after sustained exchanges, where recovery can be slow.
    room = np.minimum(v["play"] - spec["quiet"], age - spec["quiet"] - 4)
    room = np.where(active >= spec["medium"], np.minimum(room, age - spec["extra"]), room)
    room = np.where((strong >= spec["hard"]) & (age <= 32), 0, room)
    if columns is not None:
        first = columns["0.play@0"]
        second = columns["1.play@0"]
        room = np.where(first + second >= spec["minimum"], room, 0)
    room = np.where(enabled, np.maximum(0, room), 0)
    return np.where(pad > 0, -pad, np.minimum(proposed, room))


def apply(base, signed):
    duration, spans = edl_parts(base)
    if (signed.shape != (len(spans),) or not np.issubdtype(signed.dtype, np.integer)
            or np.any((signed > tail.CAP) | (signed < -36))
            or (np.any(signed > 0) and not tail.eligible(base))
            or (np.any(signed != 0) and base["fallback_full_source"])):
        raise ValueError("Unsafe signed edit")
    adjustments = signed.copy()
    result = []
    for i, (left, right) in enumerate(spans):
        # Keep a real gap at clip seams and never run beyond the source.
        stop = duration if i + 1 == len(spans) else spans[i + 1][0] - 0.1
        room = max(0, int(np.floor((stop - right) * 10 + 1e-6)))
        adjustments[i] = max(int(signed[i]), -room)
        end = round(right - int(adjustments[i]) / 10, 6) if adjustments[i] else right
        if adjustments[i] > 0 and end - left < 3.4 - 1e-6:
            raise ValueError("Insufficient clip left")
        result.append(dict(start=left, end=end))
    out = dict(base, kept=result)
    edl_parts(out)
    return out, adjustments
