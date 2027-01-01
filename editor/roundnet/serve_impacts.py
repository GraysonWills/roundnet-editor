"""A separate high-rate audio detector for closely spaced hits and weak serves."""

from __future__ import annotations

import json
import numpy as np
import torch
from torch import nn

from .serve_detector import Residual, fractional
from .serve_evidence import FORMAT, relative, shift, running


def impulse_features(sound):
    """Preserve the order and delay of transients within a 100 ms decision cell."""
    if (
        len(sound) % 10
        or sound.ndim != 2
        or sound.shape[1] != 34
        or not np.isfinite(sound).all()
    ):
        raise ValueError("Expected finite 100 Hz spectra")
    x = np.array(sound, "f4")
    spec = np.column_stack((x[:, :32].reshape(-1, 16, 2).mean(2), x[:, -2:]))
    level = relative(spec, 4.0)
    # Local whitening limits domination by crowd noise and changes in microphone gain.
    whitened = (spec - running(spec, 19)) / 8
    attack = (spec - (shift(spec, -2) + shift(spec, -4)) * 0.5) / 10
    decay = (spec - (shift(spec, 2) + shift(spec, 4)) * 0.5) / 10
    narrow = np.minimum(attack, decay)
    # Give the network several possible separations. A pair by itself is not a serve.
    evidence = (level + 1.5 * whitened + attack + narrow) / 4
    envelope = np.column_stack(
        (evidence[:, 3:10].mean(1), evidence[:, 10:16].mean(1), evidence[:, -1])
    )
    local = np.maximum.reduce([shift(envelope, j) for j in range(-2, 3)])
    pairs = [np.minimum(envelope, shift(local, t)) for t in range(6, 32, 5)]
    array = np.column_stack([level, whitened, attack, narrow, *pairs])
    return np.clip(array, -6, 7).reshape(-1, 10, array.shape[1])


def load_sound(path, row):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        if (meta["source_id"], meta["source_sha256"], meta["version"], meta["fps"]) != (
            row["source_id"],
            row["source_sha256"],
            FORMAT,
            10,
        ):
            raise ValueError("Sound and source differ")
        if len(data["audio"]) != meta["frames"] * 10:
            raise ValueError("Mismatched audio clock")
        x = impulse_features(data["audio"])
    return x, float(meta["duration"]), meta["audio_samples"] > 0


def target(row, n):
    edges = np.minimum(row["video_duration"], np.arange(n + 1) / 10)
    t = (edges[1:] + edges[:-1]) * 0.5
    d = np.abs(t[:, None] - np.array(row["contacts"])).min(1)
    # The narrow target learns timing. The broad target tolerates approximate contacts.
    y = np.exp(-0.5 * (d[:, None] / np.array([0.145, 0.38])) ** 2)
    w = (1 + y * np.array([10.0, 3.5])) * (
        1 + 0.5 * fractional(edges, row["faults"])[:, None]
    )
    w[(fractional(edges, row["ambiguous"])[:, None] > 0) & (y < 0.05)] = 0
    return np.column_stack([y, w]).astype("f4")


class Impact(nn.Module):
    """Filter the 100 Hz sequence before pooling to the common editorial clock."""

    def __init__(self, inputs, width=48):
        super().__init__()
        self.project = nn.Sequential(
            nn.Dropout(0.11), nn.Linear(inputs, 32), nn.LayerNorm(32), nn.SiLU()
        )
        self.fast = nn.Sequential(
            nn.Conv1d(32, 32, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(32, 32, 5, padding=8, dilation=4),
            nn.SiLU(),
        )
        self.combine = nn.Linear(96, width)
        self.context = nn.Sequential(*(Residual(width, d) for d in (1, 2, 4, 8, 16)))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))

    def forward(self, x):
        b, n, m, k = x.shape
        h = self.project(x.reshape(b, n * m, k))
        z = self.fast(h.transpose(1, 2)).transpose(1, 2).reshape(b, n, m, -1)
        pooled = torch.cat((z.amax(2), z.mean(2), h.reshape(b, n, m, -1).amax(2)), -1)
        return self.out(self.context(self.combine(pooled)))


@torch.inference_mode()
def infer(model, x, chunk=6000):
    model.eval()
    parts = []
    # Each step uses at most 62 slow ticks plus 10 fast ticks of context.
    for i in range(0, len(x), chunk):
        left = max(i - 70, 0)
        right = min(i + chunk + 70, len(x))
        parts.append(
            model(x[None, left:right])[0, i - left : i - left + chunk].cpu().numpy()
        )
    return np.concatenate(parts)
