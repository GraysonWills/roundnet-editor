"""A monotone linear readout of the risk of advancing each cut by one more tick."""

from __future__ import annotations
import numpy as np
from . import serve_edge_risk as risk, serve_readout as base
from .intervals import edl_parts

NAMES = base.EDGE_COLUMNS + (
    "time_left",
    "room",
    "quiet_motion",
    "quiet_court",
    "quiet_voice",
    "low_activity",
    "no_hit",
    "no_continuation_nearby",
    "outside_play",
    "outside_exchange",
    "uncertainty",
    "future_play",
    "future_exchange",
    "future_hit",
)
TICKS = (12, 18)


def features(b, edl, temporal, side, offset=4):
    """Read from outside toward the first or last supported play.

    All non-constant features stay level or decrease as the trim grows.
    An accepted 10 Hz tick requires every preceding tick to be accepted.
    """
    count = TICKS[side]
    n = len(b["x_cue"])
    if (
        temporal.shape != (n, 5)
        or not np.isfinite(temporal).all()
        or not 0 <= offset <= 10
    ):
        raise ValueError("No valid aligned temporal evidence")
    x, limit = risk.restrictions(b, edl)[side]
    ix = risk.edge_matrix(edl, side, n)
    raw = b["raw"]
    near = ix[:, :count]
    step = np.arange(1, count + 1)

    def low(q, lookahead=0, shift=0.0, scale=6.0):
        at = q[ix]
        z = np.maximum.accumulate(at, axis=1)[:, lookahead : lookahead + count]
        return np.clip((shift - z) / scale, 0.0, 1.0)

    room = np.maximum(0, limit[:, None] - step)
    a = np.broadcast_to(1 - step / (count + 1), room.shape)
    later = np.maximum(temporal[:, 0], temporal[:, 4])
    extra = np.stack(
        [
            a,
            room / float(count),
            low(b["x_best"]),
            low(b["x_live"]),
            low(b["x_audio"]),
            low(raw[:, :, 4].max(0)),
            low(b["x_weak"]),
            low(raw[:, :, 7].max(0)),
            low(temporal[:, 0], shift=2.0, scale=10.0),
            low(temporal[:, 4], shift=2.0, scale=10.0),
            low(temporal[:, 3], shift=2.0, scale=10.0),
            low(later, offset, 2.0, 10.0),
            low(b["x_best"], offset),
            low(temporal[:, 1], offset, 1.0, 9.0),
        ],
        axis=2,
    )
    features = np.concatenate(
        (np.broadcast_to(x[:, None, :], (*near.shape, len(x[0]))), extra), axis=-1
    )
    allowed = step <= limit[:, None]
    if not np.isfinite(features).all() or features.shape[-1] != len(NAMES):
        raise ValueError("Invalid risk features")
    return features, allowed


def ticks(features, allowed, params):
    weight = np.asarray(params["weight"], dtype="f8")
    if (
        weight.shape != (len(NAMES),)
        or not np.isfinite(weight).all()
        or np.any(weight[1:] < 0)
    ):
        raise ValueError("Invalid monotone boundary coefficients")
    decision = (features @ weight) > params["threshold"]
    return np.logical_and.accumulate(decision & allowed, axis=1).sum(1)


def shave(b, edl, temporal, settings):
    _, kept = edl_parts(edl)
    bounds = np.asarray(kept, dtype=float)
    for side, params in enumerate(settings):
        f, v = features(b, edl, temporal, side, params["offset"])
        sizes = ticks(f, v, params)
        change = sizes * (0.1 if side == 0 else -0.1)
        edge = bounds[:, side]
        bounds[:, side] = np.where(sizes, np.round(edge + change, 3), edge)
    return [tuple(map(float, x)) for x in bounds]
