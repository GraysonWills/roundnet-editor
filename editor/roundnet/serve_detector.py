"""Temporal service detector and independent editorial mask on frozen dense evidence."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .serve_evidence import PEOPLE


STREAMS = {
    "audio": ("sound",),
    "visual": ("motion", "pose"),
    "joint": ("sound", "motion", "pose"),
    "editor": ("sound", "motion", "pose"),
}
PLAYER_WIDTH = 64


def features(streams, mode):
    return np.column_stack([streams[k] for k in STREAMS[mode]]).astype("f4")


def fractional(edges, intervals):
    y = np.zeros(len(edges) - 1)
    for a, b in intervals:
        if not 0 <= a < b <= edges[-1] + 0.005:
            raise ValueError("Supervision is outside the source")
        y += np.maximum(0.0, np.minimum(edges[1:], b) - np.maximum(edges[:-1], a))
    return np.clip(y / np.diff(edges), 0, 1)


def supervision(row, edges, mode):
    """Training only. Uncertain time cannot supply negative examples."""
    t = 0.5 * (edges[:-1] + edges[1:])
    mask = fractional(edges, row["ambiguous"]) > 0
    if mode == "editor":
        keep, live = (fractional(edges, row[k]) for k in ("target", "play"))
        ys = np.stack([keep, live], -1)
        weights = np.ones_like(ys)
        # Service-only supervision still trains the live branch. No published
        # cut exists for some action reviews, so those have no style loss.
        if not row["paired"]:
            weights[:, 0] = 0
        weights *= 1 + 1.25 * ys
    else:
        centers = np.asarray(row["contacts"])
        distance = np.abs(t[:, None] - centers).min(1)
        close = np.exp(-0.5 * (distance / 0.235) ** 2)
        phase = fractional(edges, row["services"])
        ys = np.stack([close, phase], -1)
        weights = np.column_stack([1 + 5 * close, 0.45 * (1 + 2 * phase)])
        # First faults also need to be detected when they produce no return.
        weights *= (1 + 0.55 * fractional(edges, row["faults"]))[:, None]
    weights[mask[:, None] & (ys < 0.05)] = 0
    return np.column_stack([ys, weights]).astype("f4")


class Residual(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width, 5, padding=2 * dilation, dilation=dilation)
        self.act = nn.Sequential(nn.SiLU(), nn.Dropout(0.13), nn.Linear(width, width))

    def forward(self, x):
        z = self.conv(self.norm(x).transpose(1, 2)).transpose(1, 2)
        return x + self.act(z)


class Temporal(nn.Module):
    """A sequence-to-sequence head. Detector and editor never share trained weights."""

    def __init__(self, mode, dims, width=64):
        super().__init__()
        self.mode = mode
        self.inputs = STREAMS[mode]
        self.sizes = [dims[name] for name in self.inputs]
        self.total = sum(self.sizes)
        self.project = nn.ModuleList()
        for name in self.inputs:
            n = dims[name]
            if name == "pose":
                self.person = nn.Sequential(
                    nn.Linear(PLAYER_WIDTH, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU()
                )
                n += 48 - PLAYER_WIDTH * PEOPLE
            self.project.append(nn.Sequential(nn.Dropout(0.11), nn.Linear(n, 48), nn.LayerNorm(48), nn.SiLU()))
        self.stem = nn.Linear(48 * len(self.sizes), width)
        self.blocks = nn.Sequential(*(Residual(width, d) for d in (1, 2, 4, 8, 16, 32)))
        self.scale = nn.LayerNorm(width)
        self.out = nn.Linear(width, 2)

    def hidden(self, x):
        parts = []
        for name, project, z in zip(self.inputs, self.project, x.split(self.sizes, dim=-1)):
            if name == "pose":
                team, player = z.split([z.shape[-1] - PLAYER_WIDTH * PEOPLE, PLAYER_WIDTH * PEOPLE], dim=-1)
                player = player.reshape(*z.shape[:2], PEOPLE, PLAYER_WIDTH)
                h = self.person(player) * (player[:, :, :, :1] > 0)
                z = torch.cat([team, h.amax(2), h.mean(2)], dim=-1)
            z = project(z)
            if self.training and len(self.sizes) > 1:
                # Simulate intermittent unreliable evidence at the whole-stream level.
                z = z * (torch.rand(len(x), 1, 1, device=x.device) > (0.10 if name == "sound" else 0.06))
            parts.append(z)
        z = self.stem(torch.cat(parts, dim=-1))
        return self.scale(self.blocks(z))

    def forward(self, x):
        return self.out(self.hidden(x))


@torch.inference_mode()
def edit_readout(model, train):
    """Solve a targeted, covariance-regularized edit of each final logit.

    Keep the original readout and all hidden parameters frozen. Positive and
    negative directions are estimated only from this fold's training data.
    """
    model.eval()
    width = model.out.in_features + 1
    xtx = torch.zeros((2, width, width), dtype=torch.float64)
    xtr = torch.zeros((2, width), dtype=torch.float64)
    mass = torch.zeros(2, dtype=torch.float64)
    for x, labels in train:
        z = model.hidden(x[None])[0]
        logits = model.out(z).cpu().double()
        design = torch.cat([z.cpu().double(), torch.ones((len(x), 1), dtype=torch.float64)], 1)
        y, w = labels.cpu().double().split(2, dim=-1)
        for j in (0, 1):
            pos = y[:, j] > 0.73
            neg = y[:, j] < 0.01
            desired = torch.zeros(len(x), dtype=torch.float64)
            desired[pos] = (3.2 - logits[pos, j]).clamp(0, 5)
            desired[neg] = (-3.2 - logits[neg, j]).clamp(-5, 0)
            weights = w[:, j] * (1 + 2 * pos + 1.5 * (desired.abs() > 0.1))
            left = design.T * weights
            xtx[j] += left @ design
            xtr[j] += left @ desired
            mass[j] += weights.sum()
    # Penalize changes in directions poorly observed in the fit set.
    reg = torch.eye(width, dtype=torch.float64)[None] * mass[:, None, None] * 0.045
    delta = torch.linalg.solve(xtx + reg, xtr[:, :, None]).squeeze(2).float()
    return {"out.weight": delta[:, :-1].contiguous(), "out.bias": delta[:, -1].contiguous()}


def edited_state(state, delta, strength):
    if set(delta) != {"out.weight", "out.bias"} or strength not in (0, 0.5, 1):
        raise ValueError("Unregistered readout or strength")
    for k, v in delta.items():
        if v.shape != state[k].shape or not torch.isfinite(v).all():
            raise ValueError("Incompatible edit")
    return {k: t + delta[k] * strength if k in delta else t for k, t in state.items()}


@torch.inference_mode()
def predict(model, x, state, delta, strengths):
    """Run long games in overlapping chunks. Trim the entire convolution halo."""
    model.eval().load_state_dict(state)
    device = next(model.parameters()).device
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    z = []
    for start in range(0, len(x), 12000):
        end = min(start + 12000, len(x))
        left, right = max(0, start - 140), min(len(x), end + 140)
        z.append(model.hidden(x[None, left:right])[0, start - left : end - left])
    z = torch.cat(z, 0)
    results = {}
    for strength in strengths:
        weights = edited_state(state, delta, strength)
        logits = nn.functional.linear(z, weights["out.weight"].to(device), weights["out.bias"].to(device))
        results[strength] = logits.cpu().numpy()
    return results
