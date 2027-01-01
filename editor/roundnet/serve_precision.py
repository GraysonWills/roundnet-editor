"""Source-only decoding of corrected timing with independent strike and follow-through guards."""

from __future__ import annotations

import numpy as np

from . import serve_decisions as dec, serve_fusion as fusion, serve_boundaries as edge


def peak_curve(v):
    """Store only local maxima, suppressing duplicates within the same swing."""
    a = np.full_like(v, -1.0e4)
    for t, value in dec.peaks(v, 1.6):
        a[int(t * 10)] = value
    return a


def recent(x, start, end):
    """Maximum in a rolling interval in the past, in tenths of a second."""
    padded = np.pad(x, (end, 0), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded, end - start + 1)[
        : len(x)
    ].max(1)


def uncertain(x, width=22):
    # A weak local maximum away from stronger evidence gets more time
    # than a confident, precisely localized onset or end.
    neighborhood = recent(recent(x, 0, width)[::-1], 0, width)[::-1]
    return x - 1.8 * np.maximum(0, neighborhood - 0.8)


def signals(raw, impact, phases, aligned):
    """All layers share a clock. High scores are evidence in favor of keeping time."""
    a, b = phases
    means = (a + b) * 0.5
    maxp = np.maximum(a, b)
    z = np.mean(aligned, axis=0)
    if len(z) != len(impact) or not np.isfinite(z).all() or not len(z):
        raise ValueError("Invalid paired action scores")
    peak, live, style, during, finish, fault, lead, ending, reset = z.T
    edit = np.mean(raw["editor"][[0, -1]], axis=0)
    joint, visual, audio = [
        dec.serve_score(np.mean(raw[key][[0, -1]], axis=0))
        for key in ("joint", "visual", "audio")
    ]
    mic = fusion.acoustic(impact)
    # Temporal alignment can be overconfident when part of the court is hidden.
    # Give a strong sighting in either crop and coincident microphone evidence
    # independent influence over the contact list.
    cue = (
        0.60 * peak
        + 0.20 * maxp[:, 0]
        + 0.12 * np.maximum(joint, visual)
        + 0.08 * np.maximum(mic, audio)
    )
    court = 0.46 * live + 0.18 * edit[:, 1] + 0.18 * means[:, 3] - 0.18 * reset
    finish_play = 0.5 * during + 0.3 * maxp[:, 5] + 0.2 * edit[:, 1]
    # Score after the hit, separately from preparation and repositioning.
    risk = 0.46 * maxp[:, 5] + 0.30 * during + 0.14 * edit[:, 0] + 0.10 * ending
    # Late uncertainty is greatest when a rally remains plausible in just one
    # branch. Unlike an unconditional post-roll, this can spare brief faults.
    disagreement = np.maximum.reduce((maxp[:, 5], edit[:, 1], during))
    out = {
        "style": style,
        "fault": fault,
        "live": live,
        "late": during,
        "ending": ending,
        "finish": finish,
        "follow": finish_play,
        "court": court,
        "risk": risk,
        "strike": peak,
        "cue": cue,
        "phase": maxp[:, 0],
        "vision": np.maximum(visual, joint),
        "mic": np.maximum(audio, mic),
        "editor": edit[:, 0],
        "active": edit[:, 1],
        "reset": -reset,
        "approach": lead,
        "flight": maxp[:, 3],
        "extension": maxp[:, 5],
        "history": disagreement,
        "either": np.maximum(cue, 0.56 * maxp[:, 0] + 0.44 * peak),
        "aligned_peak": peak_curve(peak),
        "contact_peak": peak_curve(cue),
        "phase_peak": peak_curve(maxp[:, 0]),
        "flight_peak": peak_curve(0.5 * peak + 0.5 * maxp[:, 0]),
        "late_peak": peak_curve(np.maximum(during, maxp[:, 5])),
    }
    # Cover ambiguous boundaries selectively. A rapid reset when every head
    # agrees need not inherit the padding required by a blocked camera.
    most = np.maximum(maxp[:, 5], during)
    ending_motion = np.maximum(maxp[:, 3], edit[:, 1])
    blend = np.maximum.reduce((finish_play, 0.5 * (ending_motion + most), during))
    out.update(
        {
            "soft_strike": uncertain(cue),
            "soft_serve": uncertain(maxp[:, 0]),
            "soft_lead": uncertain(lead),
            "soft_play": uncertain(live),
            "soft_return": uncertain(most),
            "soft_exchange": uncertain(blend),
            "soft_finish": uncertain(finish),
            "soft_end": uncertain(ending),
            "weak_reset": np.minimum(uncertain(most), 0.65 * recent(live, 5, 23)),
            "slow_exit": np.minimum(recent(most, 11, 18), ending_motion + 2.5),
            "unclear_exit": np.minimum(recent(finish_play, 11, 18), style + 2),
            "after_return": np.minimum(recent(most, 12, 22), 0.6 * edit[:, 0] + 2),
            "tail": np.minimum(recent(blend, 15, 24), 0.7 * style + 2),
            "boundary": np.minimum(
                recent(live, 10, 18), np.maximum(style, edit[:, 0]) + 1
            ),
            "active_tail": np.minimum(recent(most, 7, 14), live + 2.5),
            "fading": np.minimum(recent(finish_play, 9, 16), 0.6 * most + 1.5),
            "late_motion": np.minimum(recent(live, 10, 26), most + 1),
            "last_hit": np.minimum(recent(live, 10, 28), 0.5 * (ending_motion + most)),
            "signal": np.maximum(
                0.5 * (cue + maxp[:, 0]), 0.4 * mic + 0.3 * audio + 0.3 * visual
            ),
            "reposition": np.minimum(recent(live[::-1], 12, 25)[::-1], lead + 2),
            "prepare": np.minimum(recent(peak[::-1], 13, 22)[::-1], style + 2),
        }
    )
    if not all(u.shape == peak.shape and np.isfinite(u).all() for u in out.values()):
        raise ValueError("Inconsistent action evidence")
    return out


def vote(features, key, threshold, before, after):
    return dec.above(features[key], threshold, before, after)


def assemble(features, setting):
    n = len(features["strike"])
    mask = 0
    for spec in setting["include"]:
        mask |= vote(features, *spec)
    margin = setting.get("padding", 0)
    if margin:
        mask = dec.expand(mask, margin, margin) & ((1 << n) - 1)
    mask = dec.close_gaps(mask, n, setting["gap"])
    if "edge" in setting:
        # A fitted allowance can only trim the margins of an existing
        # proposal. A short protected floor stays even if regression is wrong.
        floor = 0
        for spec in setting["edge"].get("preserve", []):
            floor |= vote(features, *spec)
        shorter = edge.refine(mask, features, n / 10, setting["edge"])
        mask = dec.close_gaps(shorter | (mask & floor), n, setting["gap"])
    return mask


def decide(features, setting, duration, decline):
    if decline:
        return [(0.0, duration)]
    bits = assemble(features, setting)
    return dec.spans(bits, len(features["strike"]), duration) or [(0.0, duration)]
