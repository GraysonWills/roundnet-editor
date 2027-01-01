"""An independent last-movement signal using only both resolutions of the video.

No microphone, inferred contact time, ball detections, clip positions or
editor decisions enter these filters. Reuse the two normalized views already
produced by the frozen parent. Each output score lies on its 10 Hz clock.
"""

from __future__ import annotations
import numpy as np


def inputs(streams):
    a, b = streams[1], streams[2]
    n = len(a["pose"])
    if any(
        len(s["pose"]) != n
        or s["pose"].shape[1] != 461
        or len(s["motion"]) != n
        or s["motion"].shape[1] < 48
        for s in (a, b)
    ):
        raise ValueError("Unexpected court measurements")
    # 13 formation, 64 peak and 64 averaged velocities/posture channels.
    p, q = a["pose"][:, :141], b["pose"][:, :141]
    field = (a["motion"][:, :48] + b["motion"][:, :48]) * 0.5
    # Disagreement on limb velocities and the number of detected people.
    mismatch = np.abs(p - q)
    x = np.column_stack([0.5 * (p + q), field, mismatch[:, 0], mismatch[:, 41:59]])
    if x.shape != (n, 208) or not np.isfinite(x).all():
        raise ValueError("Bad motion clock")
    return (x / 3.0).astype("f4")
