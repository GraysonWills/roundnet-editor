"""Conditional distributions over contact, action end and the human edit boundaries.

The anchor is a *detector proposal* at inference. Training uses noisy contacts.
No point count, match clock or manually selected bounds enter the network.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import serve_detector as net

PRE = 64
POST = 224
OFFSETS = np.arange(-PRE, POST, dtype="i8")
OUTPUTS = ("strike", "end", "in", "out", "fault", "credible", "active")


def examples(row, n):
    """Return rows of contact, action end, reference start/end and fault flag."""
    if len(row["contacts"]) != len(row["play"]):
        raise ValueError("An action interval is required for each attempt")
    labels = []
    for t, (p, q) in zip(row["contacts"], row["play"]):
        if not 0 <= p <= t < q <= n / 10 + 0.001:
            raise ValueError("Invalid play window")
        if any(a <= t <= b for a, b in row["uncertain_attempts"]):
            continue
        i = int(any(a <= t <= b for a, b in row["faults"]))
        a, b, style = p, q, 0
        if row["paired"]:
            a, b = next((a, b) for a, b in row["target"] if a <= t < b)
            # Do not teach a single attempt to consume another attempt.
            style = int(sum(a <= u < b for u in row["contacts"]) == 1)
        labels.append([t, q, a, b, i, style, 1])
    excluded = [(t - 2, t + 2) for t in row["contacts"]]
    excluded += [(a - 0.9, b + 0.9) for a, b in row["ambiguous"]]
    safe = np.ones(n, dtype=bool)
    for a, b in excluded:
        safe[max(0, int(a * 10)) : min(n, int(b * 10) + 1)] = False
    return np.asarray(labels, dtype="f4"), np.flatnonzero(safe)


def position():
    t = OFFSETS / 10.0
    return np.column_stack(
        [np.tanh(t / 1.5), np.tanh(t / 7), np.tanh(t / 16)]
        + [
            np.exp(-0.5 * ((t - u) / d) ** 2)
            for u, d in (
                (-3, 1),
                (-1.25, 0.42),
                (0, 0.24),
                (0, 1),
                (1.6, 0.6),
                (4, 2),
                (8, 4),
                (14, 5),
            )
        ]
    ).astype("f4")


class Outcome(net.Temporal):
    """Condition an independent audiovisual TCN on a relative candidate strike."""

    def __init__(self, dims, width=80):
        super().__init__("joint", dims, width=width)
        relative = torch.from_numpy(position())
        self.register_buffer("relative", relative)
        self.condition = nn.Linear(relative.shape[-1], width, bias=False)
        self.out = nn.Linear(width, len(OUTPUTS))
        t = torch.from_numpy(OFFSETS).float() / 10
        # Only categorical endpoints are constrained to a support.
        support = (t[:, None] >= torch.tensor([-1.0, 0, -6.4, 0])) & (
            t[:, None] <= torch.tensor([1, 22.3, -0.3, 22.3])
        )
        self.register_buffer("bias", (~support).float() * -1.0e4)

    def forward(self, x):
        parts = []
        for name, project, z in zip(
            self.inputs, self.project, x.split(self.sizes, dim=-1)
        ):
            if name == "pose":
                player = z[..., -net.PEOPLE * net.PLAYER_WIDTH :].reshape(
                    *z.shape[:2], net.PEOPLE, net.PLAYER_WIDTH
                )
                h = self.person(player) * (player[:, :, :, :1] > 0)
                z = torch.cat(
                    (z[..., : -net.PEOPLE * net.PLAYER_WIDTH], h.amax(2), h.mean(2)), -1
                )
            h = project(z)
            if self.training:
                keep = torch.rand(len(h), 1, 1, device=h.device) > (
                    0.10 if name == "sound" else 0.05
                )
                h = h * keep
            parts.append(h)
        hidden = (
            self.stem(torch.cat(parts, dim=-1)) + self.condition(self.relative)[None]
        )
        z = self.out(self.scale(self.blocks(hidden))).float()
        flags = z[:, PRE - 4 : PRE + 5, 4:6].mean(1)
        return z[:, :, :4] + self.bias[None], flags, z[:, :, 6]


def objective(prediction, labels):
    logits, flags, live = prediction
    t = torch.arange(-PRE, POST, device=logits.device, dtype=torch.float32) / 10
    # Every endpoint gets a proper distribution. Cross entropy fits local
    # modes and the integrated CDF loss punishes distant erroneous modes.
    centers = labels[:, :4].clamp(-6.2, 22.1)
    sigma = logits.new_tensor([0.085, 0.32, 0.30, 0.45])
    ideal = -0.5 * ((centers[:, None, :] - t[None, :, None]) / sigma) ** 2
    target = torch.softmax(ideal.masked_fill(logits < -1.0e3, -1.0e4), dim=1)
    logp = torch.log_softmax(logits, dim=1)
    err = -(target * logp).sum(1)
    # Triangular matrix multiplication also works with deterministic CUDA enabled.
    cdf = torch.tril(logits.new_ones(len(t), len(t))) @ (logp.exp() - target)
    crps = (cdf**2).sum(1) / 10
    pos, style = labels[:, 6], labels[:, 5]
    w = torch.stack((0.5 * pos, 1.5 * pos, 0.5 * style, 0.55 * style), dim=1)
    main = ((err + 1.25 * crps) * w).sum() / w.sum().clamp_min(1)
    hit = F.binary_cross_entropy_with_logits(flags[:, 1], pos)
    fault = F.binary_cross_entropy_with_logits(
        flags[:, 0], labels[:, 4], reduction="none"
    )
    active = ((t[None, :] >= centers[:, 0:1]) & (t[None, :] <= centers[:, 1:2])).float()
    aux = F.binary_cross_entropy_with_logits(live, active, reduction="none")
    w = (0.35 + 2 * active + 1.5 * ((t[None, :] - centers[:, 1:2]).abs() < 2)) * pos[
        :, None
    ]
    return (
        main
        + 0.4 * hit
        + 0.55 * (fault * pos).sum() / pos.sum().clamp_min(1)
        + 0.8 * (aux * w).sum() / w.sum().clamp_min(1)
    )


def windows(x, indices):
    offsets = torch.as_tensor(OFFSETS, device=x.device)
    at = torch.as_tensor(indices, device=x.device, dtype=torch.long)
    return x[(at[:, None] + offsets).clamp(0, len(x) - 1)]


@torch.inference_mode()
def infer(model, x, indices):
    """Evaluate at proposed strike cells. Times are always relative to the proposal."""
    if not len(indices):
        return np.empty((0, len(OFFSETS), len(OUTPUTS)), dtype="f4")
    if np.min(indices) < 0 or np.max(indices) >= len(x):
        raise ValueError("Proposal outside recording")
    model.eval()
    result = []
    for start in range(0, len(indices), 32):
        logits, flags, live = model(windows(x, indices[start : start + 32]))
        probs = torch.cat(
            (
                logits.softmax(1),
                flags.sigmoid()[:, None].expand(-1, len(OFFSETS), -1),
                live.sigmoid()[:, :, None],
            ),
            -1,
        )
        result.append(probs.cpu().numpy())
    out = np.concatenate(result)
    if not np.isfinite(out).all() or out.shape != (
        len(indices),
        len(OFFSETS),
        len(OUTPUTS),
    ):
        raise ValueError("Invalid outcome distributions")
    return out
