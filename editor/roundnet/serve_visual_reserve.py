"""A second opinion for visually active matches with weak joint contact evidence.

The sparse-activity screen, sound requirement, pacing check and splice
screen remain in force. Two optical views must support an increase in the
combined detector's confidence. A silent or previously cut input cannot
enter this path.
"""

from __future__ import annotations
import numpy as np
from . import serve_decisions as dec
from . import serve_readout as base
from .intervals import edl_parts


def screen(edl, calls):
    return (
        edl.get("mode") == "safe_half"
        and edl.get("fallback_full_source") is True
        and edl.get("condition") == "aligned"
        and edl.get("audio") == "present"
        and calls.get("input_status") == "ordinary"
        and calls.get("splices", {}).get("status") == "ordinary"
        and calls.get("pacing", {}).get("status") == "ordinary"
        and not edl.get("fallback_reason")
    )


def confidence(b, weight):
    if not 0.0 <= weight <= 1.0:
        raise ValueError("Unsupported visual weight")
    # Support from the vision-only head and the more confident of the two
    # retry readouts. Either stream by itself is insufficient.
    c = b["x_cue"]
    support = np.minimum(b["x_vision_any"], b["raw"][:, :, 0].max(0))
    return c + weight * np.maximum(0.0, support - c)


def eligible(b, weight):
    n = len(b["x_cue"])
    if not n or any(
        b[k].shape != (n,) or not np.isfinite(b[k]).all()
        for k in ("x_cue", "x_vision_any", "x_live", "x_visual")
    ):
        raise ValueError("Mismatched or nonfinite visual evidence")
    if b["raw"].shape != (2, n, 10) or not np.isfinite(b["raw"]).all():
        raise ValueError("Mismatched or nonfinite retry readout")
    c = confidence(b, weight)
    return bool(
        len(b["a_positions"])
        and np.mean(b["x_live"] > 0) >= 0.05
        and np.mean(b["x_cue"] > 1) < 0.008
        and np.mean(c > 1) >= 0.008
        and np.mean(b["x_cue"] > -0.1) >= 0.012
        and np.mean(b["x_visual"] > 0) >= 0.012
    )


def signals(b, temporal):
    return dict(
        image=b["x_vision_any"],
        weak=b["x_weak"],
        retry=b["raw"][:, :, 0].max(0),
        motion=b["x_best"],
        ongoing=b["raw"][:, :, 7].max(0),
        play=np.maximum(temporal[:, 0], temporal[:, 4]),
        contact=temporal[:, 1],
    )


def select(s, params):
    n = len(s["image"])
    if any(len(v) != n or not np.isfinite(v).all() for v in s.values()):
        raise ValueError("Mismatched sensor clock")
    votes = (
        (s["image"] >= params["image"])
        | (s["weak"] >= -2.0)
        | (s["retry"] >= params["retry"])
        | (s["contact"] >= params["hit"])
    )
    moving = (s["motion"] >= params["motion"]) | (s["ongoing"] >= params["ongoing"])
    bits = dec.expand(dec.mask_bits(votes), params["lead"], params["tail"])
    bits |= dec.expand(dec.mask_bits(moving), params["lookback"], params["linger"])
    bits |= dec.above(s["play"], params["play"], 7, 10)
    return dec.close_gaps(bits & ((1 << n) - 1), n, params["join"])


def recheck(b, edl, calls, temporal, params):
    if not screen(edl, calls):
        return dict(edl)
    if not eligible(b, params["weight"]):
        # A secondary, visually supported gate uses its own more inclusive
        # retention settings. Never replace a decision of the original gate.
        params = params.get("reserve")
        if params is None or not eligible(b, params["weight"]):
            return dict(edl)
    d, _ = edl_parts(edl)
    s = signals(b, temporal)
    n = len(s["image"])
    if (
        temporal.shape != (n, 5)
        or not np.isfinite(temporal).all()
        or not 0 <= n / 10 - d < 0.10001
    ):
        raise ValueError("Misaligned source clock")
    bits = select(s, params)
    # Retain the entire input if there is no substantial evidence of play.
    if bits.bit_count() / n < 0.12 or bits == (1 << n) - 1:
        return dict(edl)
    # A fall that starts in retained play cannot be cut short.
    reserve = 0
    for i, j, strength, length in b["episodes"]:
        lo = int(i) + 5
        if strength >= 0.35 and ((bits >> lo) & 1):
            reserve |= dec.window_bits([(lo / 10, (int(j) + 3) / 10)], n)
    bits = dec.close_gaps(bits | reserve, n, params["join"])
    pieces = dec.spans(bits, n, d)
    return base.decision(
        edl,
        pieces,
        visual_reserve=True,
        original_density=round(float(np.mean(b["x_cue"] > 1)), 6),
        supported_density=round(float(np.mean(confidence(b, params["weight"]) > 1)), 6),
    )
