"""Recovery-only readout for an absent or silent microphone.

Keep the previous visual fallback in full. A second pass uses the signal
combination trained with the microphone masked on both spatial scales.
"""

import numpy as np
from . import serve_readout as edit, serve_edge_risk as risk
from .intervals import edl_parts
from .point_editor import subtract
from . import serve_recovery as recovery


def eligible(edl):
    return (
        edl.get("mode") == "protected"
        and edl.get("condition") == "vision"
        and edl.get("audio") in ("silent", "missing")
        and edl.get("fallback_reason") == "silent_vision"
        and edl.get("fallback_full_source") is False
    )


def fall_bits(edl, episodes, n):
    """Reuse v14's sustained fall hold, which its silent branch skips."""
    duration, original = edl_parts(edl)
    extensions = []
    for onset, finish, strength, length in recovery._windows(episodes, duration):
        if strength < 0.65 or length < 3.0:
            continue
        for a, b in original:
            if a <= onset and onset + 1.0 <= b <= finish:
                end = min(
                    duration, b + recovery.MAX_HOLD, round(finish + recovery.SETTLE, 1)
                )
                if end > b:
                    extensions.append((b, end))
    return edit.dec.window_bits(extensions, n)


def restore(edl, z, parameters, episodes=()):
    if not eligible(edl):
        return dict(edl)
    d, original = edl_parts(edl)
    n = len(z)
    if not 0 <= n / 10 - d < 0.10001 or z.shape != (n, 5) or not np.isfinite(z).all():
        raise ValueError("Wrong visual recovery clock or nonfinite score")
    region = risk.safety_bits(
        z, np.zeros(n), boost=None, weak=0.0, **parameters["guard"]
    )
    initial = edit.dec.window_bits(original, n)
    region |= fall_bits(edl, episodes, n)
    if not region & ~initial:
        return dict(edl)
    combined = edit.dec.close_gaps(initial | region, n, parameters["join"])
    pieces = edit.dec.spans(combined, n, d)
    if subtract(original, pieces):
        raise ValueError("A silent recovery cannot remove a prior selection")
    return edit.decision(edl, pieces, silent_recovery=True)
