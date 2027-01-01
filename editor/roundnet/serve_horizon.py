"""Infer the full flight and finish from multiple positions on an uncut timeline.

The network has its own weights. No absolute clock, player ID, match identity
or edit annotations enter inference. Each frame predicts whether nearby frames
belong to the same visible action. A contact-conditional survival curve handles
fast faults and longer exchanges without assuming every point lasts as long.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import serve_detector as net
from .serve_evidence import shift

OFFSETS = (-21, -11, -5, 0, 5, 11, 21)
FUTURE = (
    0.8,
    1.1,
    1.4,
    1.7,
    2.0,
    2.3,
    2.6,
    2.9,
    3.2,
    3.6,
    4.0,
    4.5,
    5.0,
    5.5,
    6.0,
    7.0,
    8.0,
    9.0,
    10.0,
    12.0,
)
PRIMARY = (
    "hit",
    "fault",
    "terminal",
    "pre",
    "post",
    "end",
    "late",
    "settled",
    "style",
    "live",
)
OUTPUTS = (
    PRIMARY + tuple(f"live_{i}" for i in OFFSETS) + tuple(f"past_{i}" for i in FUTURE)
)
INPUTS = ("sound", "motion", "pose", "ball")


def target(row, edges):
    t = (edges[1:] + edges[:-1]) * 0.5
    hits = np.array(row["contacts"])
    spans = np.asarray(row["play"])
    if (
        spans.shape != (len(hits), 2)
        or not len(hits)
        or not (
            np.all(spans[:, 0] <= hits)
            and np.all(hits <= spans[:, 1])
            and np.all(np.diff(hits) > 0)
        )
    ):
        raise ValueError("Require an ordered contact and span for every attempt")
    # Legacy observations sometimes include a longer walk-up. Never shorten
    # the required training cut, but standardize the auxiliary wind-up target.
    a = hits - 1.25
    b = spans[:, 1]
    fault = np.array([any(u <= h <= v for u, v in row["faults"]) for h in hits])
    dt = t[:, None] - hits
    close = np.abs(dt).argmin(axis=1)
    hit_delta = t - hits[close]
    wave = np.exp(-0.5 * (hit_delta / 0.215) ** 2)
    broad = np.exp(-0.5 * (hit_delta / 0.42) ** 2)
    first = fault[close]
    post = net.fractional(edges, zip(hits, b))
    pre = net.fractional(edges, zip(np.maximum(0, a), hits))
    finish = np.exp(-0.5 * ((t[:, None] - b) / 0.31) ** 2).max(1)
    late = ((t[:, None] >= hits + 1.5) & (t[:, None] < b)).any(1)
    reset = ~((t[:, None] >= a - 0.28) & (t[:, None] < b + 0.28)).any(1)
    style = net.fractional(edges, row["target"])
    live = net.fractional(edges, row["play"])
    ok = net.fractional(edges, row["ambiguous"]) == 0
    y = np.column_stack(
        (
            wave,
            broad * first,
            broad * (~first),
            pre,
            post,
            finish,
            late,
            reset,
            style,
            live,
        )
    )
    w = (1 + y * np.array([7, 4, 3, 1, 2, 4, 3, 0, 1, 1])) * np.array(
        [1.75, 0.85, 0.55, 0.75, 1.35, 1.35, 0.9, 0.55, 1.2, 1.3]
    )
    w[:, 0] *= 1 + 0.65 * first * broad
    w[:, 5] *= 1 + late
    if not row["paired"]:
        w[:, 8] = 0
    w[~ok] = 0
    # The predictions made just before and after a cutoff supervise one
    # another only via known training targets. Mask missing edge context.
    offset = np.array(OFFSETS)
    ix = np.arange(len(t))[:, None] + offset
    valid = (ix >= 0) & (ix < len(t))
    ix = ix.clip(0, len(t) - 1)
    nearby = live[ix]
    nearby_w = (1.0 + nearby) * 0.32 * valid * ok[ix] * ok[:, None]
    remaining = b[close] - t
    future = np.array(FUTURE)
    survives = (remaining[:, None] > future).astype(float)
    # Only impose this conditional loss near actual strokes. For an
    # off-centre strike the predicted delay is measured from this very tick.
    kernel = np.exp(-0.5 * (hit_delta / 0.36) ** 2) * (abs(hit_delta) < 0.91)
    future_w = kernel[:, None] * (1 + survives * 1.15) * 2.7 * ok[:, None]
    return np.column_stack((y, nearby, survives, w, nearby_w, future_w)).astype("f4")


def features(streams):
    return np.column_stack([streams[k] for k in INPUTS]).astype("f4", copy=False)


class Horizon(net.Temporal):
    """Retain invariance to player order and give the ball a separate projection."""

    def __init__(self, dims, width=96):
        super().__init__("joint", dims, width)
        self.inputs = INPUTS
        self.sizes = [dims[k] for k in INPUTS]
        self.total = sum(self.sizes)
        self.project.append(
            nn.Sequential(
                nn.Dropout(0.12),
                nn.Linear(dims["ball"], 48),
                nn.LayerNorm(48),
                nn.SiLU(),
            )
        )
        self.stem = nn.Linear(48 * len(INPUTS), width)
        self.out = nn.Linear(width, len(OUTPUTS))


@torch.inference_mode()
def predict(model, x, block=12000):
    model.eval()
    device = next(model.parameters()).device
    x = torch.as_tensor(x, device=device, dtype=torch.float32)
    if x.ndim != 2 or x.shape[1] != model.total or not len(x) or block < 1:
        raise ValueError("Incomplete horizon inputs")
    chunks = []
    # Radius is 2 * (1 + 2 + 4 + 8 + 16 + 32) = 126 ticks.
    for i in range(0, len(x), block):
        left = max(i - 140, 0)
        right = min(i + block, len(x))
        z = model(x[None, left : right + 140])[0, i - left : right - left]
        chunks.append(z.cpu())
    raw = torch.cat(chunks, 0).numpy()
    if raw.shape != (len(x), len(OUTPUTS)) or not np.isfinite(raw).all():
        raise ValueError("Invalid follow-through outputs")
    return raw


def decode(raw):
    """Translate nearby estimates back to the time they describe, ignoring padding."""
    if raw.ndim != 2 or raw.shape[1] != len(OUTPUTS) or not np.isfinite(raw).all():
        raise ValueError("Invalid horizon grid")
    base, end = len(PRIMARY), len(PRIMARY) + len(OFFSETS)
    out = dict(zip(PRIMARY, raw[:, :base].T, strict=True))
    t = np.arange(len(raw))
    witness = np.column_stack(
        [shift(raw[:, base + j], -k) for j, k in enumerate(OFFSETS)]
    )
    ix = t[:, None] - np.array(OFFSETS)
    mask = (ix >= 0) & (ix < len(t))
    out["vote"] = np.where(mask, witness, 0).sum(1) / mask.sum(1)
    out["risk"] = np.where(mask, witness, -np.inf).max(1)
    out["survival"] = raw[:, end:]
    return out
