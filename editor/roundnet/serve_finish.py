"""Locate the end of one play in a window around a possible serve.

The extra clock is local to a model proposal. Only training knows when a
contact actually occurred. The original temporal heads stay frozen.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .serve_horizon import Horizon
from .serve_windows import confirmed

TICKS = np.arange(-48, 240)
SECONDS = TICKS.astype("f4") / 10
JITTER = 9
DENSITY = ("end", "edit_end", "contact", "edit_start")
AUX = ("survives", "active", "first")
STRENGTHS = (0, 0.5, 1)


def observations(row):
    """Get full action and corrected edit bounds for reviewed strokes only."""
    records = []
    for i in confirmed(row):
        t = row["contacts"][i]
        a, b = row["play"][i]
        pair = next(
            ((u, v) for u, v in row["target"] if u <= a + 1e-5 and v >= b - 1e-5), None
        )
        if pair is None or not 0 <= a <= t <= b <= row["video_duration"] + 1e-5:
            raise ValueError("No enclosing target for this attempt")
        tick = int(t * 10)
        offset = (tick + 0.5) / 10
        labels = [b - offset, pair[1] - offset, t - offset, pair[0] - offset]
        repeat = any(u <= t <= v for u, v in row["faults"])
        records.append([tick, *labels, float(row["paired"]), float(repeat)])
    return np.array(records, "f4").reshape(-1, 7)


def windows(x, positions, jitter=0):
    """Read only within a single source. Replicate edge samples at boundaries."""
    if x.ndim != 2 or not len(x) or jitter not in (0, JITTER):
        raise ValueError("Expected a nonempty game")
    pos = np.asarray(positions)
    if (
        pos.ndim != 1
        or np.any(pos != np.floor(pos))
        or np.any((pos < 0) | (pos >= len(x)))
    ):
        raise ValueError("Invalid proposal positions")
    index = pos.astype("i8")[:, None] + np.arange(
        TICKS[0] - jitter, TICKS[-1] + 1 + jitter
    )
    return x[index.clip(0, len(x) - 1)]


class RelativeProjection(nn.Module):
    """Let even a weakly visible delivery specify which end to follow."""

    def __init__(self, stem):
        super().__init__()
        t = torch.from_numpy(SECONDS)
        basis = torch.stack(
            [
                t / 10,
                torch.tanh(t),
                torch.tanh(t - 2),
                torch.tanh((t - 4) / 2),
                torch.tanh((t - 8) / 3),
                torch.exp(-t.square() / 0.6),
                torch.exp(-(t - 1.7).square() / 1.4),
            ],
            1,
        )
        self.register_buffer("basis", basis, persistent=False)
        self.stem = stem
        self.extra = nn.Linear(basis.shape[-1], stem.out_features, bias=False)

    def forward(self, x):
        return self.stem(x) + self.extra(self.basis)


class Completion(Horizon):
    def __init__(self, dims, width=96):
        super().__init__(dims, width)
        self.stem = RelativeProjection(self.stem)
        self.out = nn.Linear(width, len(DENSITY) + len(AUX))


def supervision(labels, shift, sharpen=False):
    """Censor unavailable edit labels and cutoffs outside the window."""
    offset = labels[:, :4] - shift[:, None] / 10
    eligible = (offset >= SECONDS[0]) & (offset <= SECONDS[-1])
    eligible[:, [1, 3]] &= labels[:, 4:5].bool()
    sd = labels.new_tensor(
        [0.155, 0.19, 0.10, 0.15] if sharpen else [0.23, 0.28, 0.12, 0.22]
    )
    t = torch.as_tensor(SECONDS, device=labels.device)
    error = t[None, :, None] - offset[:, None, :]
    pdf = (-0.5 * (error / sd).square()).softmax(1)
    alive = error[:, :, 0] <= 0
    during = alive & (error[:, :, 2] >= 0)
    repeat = labels[:, 5:6].expand_as(alive)
    aux = torch.stack([alive, during, repeat], -1).float()
    return pdf, eligible.float(), aux, error


def loss(logits, labels, shift):
    pdf, valid, aux, err = supervision(labels, shift)
    loc = -(logits[:, :, :4].float().log_softmax(1) * pdf).sum(1)
    weight = valid * loc.new_tensor([1.65, 0.78, 0.48, 0.58])
    dense = nn.functional.binary_cross_entropy_with_logits(
        logits[:, :, 4:].float(), aux, reduction="none"
    )
    around = 1 + 3 * torch.exp(-0.5 * (err[:, :, 0] / 1.5).square())
    local = (err[:, :, 2].abs() < 1.0).float()
    w = torch.stack([around, around, local * 3], 2)
    return (loc * weight).sum() / weight.sum().clamp_min(1) + 0.8 * (
        dense * w
    ).sum() / w.sum().clamp_min(1)


def shifted(x, shift):
    i = torch.arange(x.shape[0], device=x.device)[:, None]
    t = torch.arange(len(TICKS), device=x.device) + JITTER
    return x[i, t + shift[:, None]]


@torch.inference_mode()
def edit(model, batches, ridge=0.055):
    """Closed-form Fisher-regularized change to two output rows.

    For a softmax over times the Hessian in readout space is the within-
    attempt covariance of features, weighted by predicted probability.
    Fit a sharper peak and move mass from late false ends toward the mark.
    All moments come from training attempts only. A bias cancels exactly.
    """
    model.eval()
    width = model.out.in_features
    gram = torch.zeros(2, width, width, dtype=torch.float64)
    rhs = torch.zeros(2, width, dtype=torch.float64)
    count = torch.zeros(2, dtype=torch.float64)
    for x, y in batches:
        shift = torch.zeros(len(y), dtype=torch.int64, device=y.device)
        z = model.hidden(shifted(x, shift))
        p = model.out(z)[:, :, :2].softmax(1)
        goal, valid, _, err = supervision(y, shift, True)
        for k in range(2):
            prob = p[:, :, k : k + 1]
            target = goal[:, :, k : k + 1]
            w = valid[:, None, k : k + 1]
            mean = (z * prob).sum(1, keepdim=True)
            centered = (z - mean).reshape(-1, width)
            # Linear penalty on probability assigned more than 0.65 s late.
            late = (err[:, :, k : k + 1] > 0.65).float()
            gradient = (target - prob) - 0.65 * prob * (
                late - (late * prob).sum(1, keepdim=True)
            )
            gram[k] += (
                (centered.T @ (centered * (w * prob).reshape(-1, 1))).cpu().double()
            )
            rhs[k] += (centered.T @ (w * gradient).reshape(-1)).cpu().double()
            count[k] += w.sum().item()
    if not torch.all(count > 0) or not ridge > 0:
        raise ValueError("Need paired training targets and positive regularization")
    reg = torch.eye(width, dtype=torch.float64) * ridge * count[:, None, None]
    delta = torch.linalg.solve(gram + reg, rhs[:, :, None]).squeeze(-1).float()
    if not torch.isfinite(delta).all():
        raise ValueError("Invalid finish adjustment")
    limit = 0.75 * model.out.weight[:2].cpu().norm(dim=1, keepdim=True)
    return delta * (limit / delta.norm(dim=1, keepdim=True).clamp_min(1e-8)).clamp_max(
        1
    )


def edited(weight, delta, strength):
    if (
        strength not in STRENGTHS
        or delta.shape != weight[:2].shape
        or not torch.isfinite(delta).all()
    ):
        raise ValueError("Invalid finish adjustment")
    result = weight.clone()
    result[:2] += strength * delta.to(weight)
    return result


@torch.inference_mode()
def predict(model, delta, x, positions):
    """Output logits at the three strengths using one hidden representation."""
    model.eval()
    if x.ndim != 2 or x.shape[1] != model.total or not np.isfinite(x).all():
        raise ValueError("Bad features")
    device = model.out.weight.device
    weights = torch.cat(
        [edited(model.out.weight, delta, s)[:2] for s in STRENGTHS]
        + [model.out.weight[2:4]]
    )
    # All outputs are densities. No bias term can affect a softmax over time.
    out = np.empty((len(positions), len(weights), len(TICKS)), dtype="f4")
    for first in range(0, len(positions), 48):
        frames = windows(x, positions[first : first + 48])
        z = model.hidden(torch.as_tensor(frames, dtype=torch.float32, device=device))
        out[first : first + 48] = (z @ weights.T).transpose(1, 2).cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("Invalid predictions")
    return out


def distributions(raw, strength):
    if (
        strength not in STRENGTHS
        or raw.ndim != 3
        or raw.shape[1:] != (8, len(TICKS))
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Invalid readout")
    j = 2 * STRENGTHS.index(strength)
    y = raw[:, [j, j + 1, 6, 7]].astype("f8")
    p = np.exp(y - y.max(2, keepdims=True))
    return p / p.sum(2, keepdims=True)
