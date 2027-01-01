"""Temporal readout on the unmodified v14 model's features.

The readout has no identifiers, labels, match clock, padding indicator or
scoreboard input. Dilated filters can use the reset preceding a repeat.
"""

from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

KEYS = tuple(
    "cue weak audio visual joint vision_any joint_any strike chance phase fault terminal pre post finish late settled style live edit active best track risk early last blocked ball".split()
)
OUTPUTS = ("play", "contact", "stopped", "finish", "live")
BLOCKS = {
    "linear": (),
    "local": (1, 2, 4, 8, 16),
    "context": (1, 2, 4, 8, 16, 32, 64, 128),
}
WIDTH = 96


def inputs(data):
    dense = np.column_stack([data["x_" + k] for k in KEYS])
    h = data["hidden"]
    raw = data["raw"]
    if h.shape != (2, len(dense), 80) or raw.shape != (2, len(dense), 10):
        raise ValueError("Incorrect hidden dimensions")
    x = np.column_stack(
        (
            h.mean(0),
            np.abs(h[1] - h[0]) * 0.5,
            np.clip(dense, -12, 12) / 5,
            np.clip(raw.mean(0), -12, 12) / 5,
            np.abs(raw[1] - raw[0]) / 8,
        )
    )
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite temporal inputs")
    return x.astype("f4")


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.temporal = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
        self.linear = nn.Linear(width, width)
        self.dropout = nn.Dropout(0.12)

    def forward(self, x):
        a = self.norm(x)
        z = self.temporal(a.transpose(1, 2)).transpose(1, 2)
        return x + self.dropout(self.linear(F.silu(z)))


class Readout(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.margin = sum(BLOCKS[mode]) + 1
        d = 180 + len(KEYS)
        self.proj = nn.Linear(d, WIDTH) if mode != "linear" else nn.Identity()
        self.net = nn.Sequential(*(Block(WIDTH, j) for j in BLOCKS[mode]))
        self.norm = nn.LayerNorm(WIDTH) if mode != "linear" else nn.Identity()
        self.out = nn.Linear(WIDTH if mode != "linear" else d, len(OUTPUTS))

    def forward(self, x):
        return self.out(self.norm(self.net(self.proj(x))))


@torch.inference_mode()
def predict(model, x):
    model.eval()
    parts = []
    for i in range(0, len(x), 4096):
        a = max(0, i - model.margin)
        b = min(len(x), i + 4096 + model.margin)
        part = model(x[None, a:b].float())[0]
        parts.append(part[i - a : i - a + min(4096, len(x) - i)].float().cpu())
    result = torch.cat(parts).numpy()
    if not np.isfinite(result).all() or result.shape != (len(x), len(OUTPUTS)):
        raise ValueError("Invalid temporal score")
    return result
