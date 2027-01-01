"""Align serve-relative and end-of-play evidence with paired editorial choices."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import serve_detector as net
from . import serve_phases as phase


OUTPUTS = (
    "center",
    "live",
    "style",
    "continuation",
    "finish",
    "fault",
    "lead",
    "ending",
    "reset",
)


def inputs(raw, impact, phases):
    """Compare both readings of each head, the high-rate sound, and the two pose scales.

    The clock is the local 10 Hz frame grid. No event ID, frame number, target
    duration, published timestamp, point count, or test label enters this network.
    """
    base = ("joint", "editor", "visual", "audio")
    first = np.column_stack([raw[k][0] for k in base])
    last = np.column_stack([raw[k][-1] for k in base])
    if len(phases) != 2 or first.shape != last.shape:
        raise ValueError("Need the original and edited outputs plus both phase models")
    a, b = phases
    avg = (a + b) * 0.5
    score = np.column_stack(((first + last) * 0.5, impact, avg))
    if not np.isfinite(score).all() or not len(score):
        raise ValueError("Missing sound or sight evidence")
    # Supplement absolute confidence with a within-recording contrast measure.
    lo, hi = np.percentile(score, (8.0, 99.0), axis=0).astype("f4")
    scale = np.maximum(hi - lo, 5.0)
    adjusted = np.clip(2.0 * (score - lo) / scale - 1, -1.65, 1.65)
    delta = np.tanh((last - first) / 1.2)
    disagreement = np.tanh(np.abs(a - b) * 0.25)
    return np.column_stack((np.tanh(score / 4), adjusted, delta, disagreement)).astype(
        "f4"
    )


def normalized_play(row):
    return [
        (max(0.0, t - 1.25), b)
        for t, (_, b) in zip(row["contacts"], row["play"], strict=True)
    ]


def targets(row, n):
    edges = np.minimum(np.arange(n + 1) / 10, row["video_duration"])
    y = phase.labels(row, edges)[:, : len(phase.OUTPUTS)]
    live = net.fractional(edges, normalized_play(row))
    style = net.fractional(edges, row["target"])
    center, fault, _, _, finish, late, idle, lead = y.T
    t = (edges[1:] + edges[:-1]) * 0.5
    # Directional evidence for the last 1.5 s of each outcome. Short first
    # attempts and prolonged exchanges contribute separate examples.
    end = np.asarray([b for a, b in row["play"]])
    ending = ((t[:, None] >= end - 1.5) & (t[:, None] < end)).any(1)
    z = np.column_stack((center, live, style, late, finish, fault, lead, ending, idle))
    w = (1 + z * [6, 1.5, 0.3, 2.5, 3, 3, 1, 2, 0]) * [
        1.5,
        1.5,
        1.75,
        1,
        0.75,
        0.5,
        0.6,
        0.8,
        0.55,
    ]
    if not row["paired"]:
        w[:, 2] = 0
    w[net.fractional(edges, row["ambiguous"]) > 0] = 0
    return np.column_stack((z, w)).astype("f4")


class Alignment(nn.Module):
    def __init__(self, dim, width, layers):
        super().__init__()
        self.input = nn.Linear(dim, width)
        self.layers = nn.Sequential(*(net.Residual(width, d) for d in layers))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(OUTPUTS)))

    def forward(self, x):
        if self.training:
            # Model uncertainty in each source's score distribution while
            # preserving the timing relationships within a game.
            shape = (x.shape[0], 1, x.shape[-1])
            gain = 1.0 + 0.08 * torch.randn(shape, device=x.device)
            bias = 0.04 * torch.randn(shape, device=x.device)
            x = (gain * x + bias) * (torch.rand(shape, device=x.device) > 0.045)
        return self.out(self.layers(self.input(x)))


@torch.inference_mode()
def infer(model, x):
    model.eval()
    pieces = []
    for i in range(0, len(x), 12000):
        a = max(0, i - 150)
        b = min(i + 12000, len(x))
        z = model(x[None, a : b + 150])
        pieces.append(z[0, i - a : b - a].cpu())
    out = torch.cat(pieces, 0).numpy()
    if not np.isfinite(out).all() or out.shape != (len(x), len(OUTPUTS)):
        raise ValueError("Incorrect aligned scores")
    return out
