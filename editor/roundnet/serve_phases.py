"""Score the strike, active exchange, finish and reset independently from cut preference."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import serve_detector as net


OUTPUTS = (
    "contact",
    "fault",
    "terminal",
    "flight",
    "finish",
    "long",
    "reset",
    "approach",
)


def labels(row, edges):
    """The original guard covers the toss. Learn a separate, directional outcome signal.

    A few legacy short serves were labelled only through 750 ms after contact.
    For this auxiliary loss give every short outcome 1.5 s to settle. No change
    to the retained labels, the main model, or any test metric.
    """
    t = (edges[:-1] + edges[1:]) * 0.5
    spans = np.asarray(row["play"], dtype=float)
    centers = np.asarray(row["contacts"], dtype=float)
    if len(spans) != len(centers) or not np.all(
        (spans[:, 0] <= centers) & (centers <= spans[:, 1])
    ):
        raise ValueError("Expected one ordered action window per serve")
    ends = np.minimum(np.maximum(centers + 1.5, spans[:, 1]), edges[-1])
    fault = np.array([any(a <= c <= b for a, b in row["faults"]) for c in centers])
    dt = t[:, None] - centers
    de = t[:, None] - ends
    hit = np.exp(-0.5 * (dt / 0.22) ** 2)
    spread = np.exp(-0.5 * (dt / 0.52) ** 2)
    post = net.fractional(edges, zip(centers, ends))
    finish = np.exp(-0.5 * (de / 0.39) ** 2).max(1)
    # Dense predictions of follow-through during long exchanges, as well as
    # an affirmative reset signal when activity has actually died down.
    late = ((dt >= 1.85) & (de <= 0)).any(1).astype(float)
    idle = ~((dt >= -1.5) & (de <= 0.25)).any(1)
    y = np.column_stack(
        [
            hit.max(1),
            (spread * fault).max(1),
            (spread * ~fault).max(1),
            post,
            finish,
            late,
            idle,
            ((dt >= -1.3) & (dt < 0)).any(1),
        ]
    )
    w = 1 + y * np.array([7, 3, 3, 2, 4, 3, 0, 2])
    w[:, 1:3] *= 1 + 0.7 * spread.max(1)[:, None]
    w[:, 6] = 0.6 + 0.7 * (~idle)
    w[:, 4] *= 1 + 1.5 * late
    w[net.fractional(edges, row["ambiguous"]) > 0] = 0
    return np.column_stack((y, w)).astype("f4")


class Phase(net.Temporal):
    """Learn separate outputs with a common audiovisual representation."""

    def __init__(self, dims):
        super().__init__("joint", dims, width=80)
        self.out = nn.Linear(80, len(OUTPUTS))


@torch.inference_mode()
def infer(model, x):
    model.eval()
    pieces = []
    for idx in range(0, len(x), 12000):
        a = max(0, idx - 140)
        b = min(idx + 12000, len(x))
        chunk = model(x[None, a : b + 140])
        pieces.append(chunk[0, idx - a : b - a].cpu())
    z = torch.cat(pieces, 0).numpy()
    if z.shape != (len(x), len(OUTPUTS)) or not np.isfinite(z).all():
        raise ValueError("Invalid phase scores")
    return z
