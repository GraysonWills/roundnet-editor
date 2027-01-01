"""Detect quiet, repeated or stopped serves using short-range motion and fine sound.

This head never consumes the parent detector's outputs. Its shared projection
sees each player independently. The temporal network works on the pooled
court signal and a learned 100 Hz sound representation. A post-fit solve changes
only the detection and continuation readouts. The base state remains intact.
"""

from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import serve_rescue_inputs as inp
from .serve_detector import fractional, Residual
from .serve_windows import confirmed

LABELS = (
    "contact",
    "stopped",
    "retry",
    "service",
    "active",
    "style",
    "ending",
    "continues",
    "ready",
    "settled",
)
EDIT = ("contact", "stopped", "retry", "continues")
STRENGTHS = (0, 0.5, 1.0)
MARGIN = 132


def labels(row, n):
    edges = np.minimum(np.arange(n + 1) / 10.0, row["video_duration"])
    if np.any(np.diff(edges) <= 0) or abs(edges[-1] - row["video_duration"]) > 0.002:
        raise ValueError("Misaligned retry labels")
    t = (edges[1:] + edges[:-1]) * 0.5

    def intervals(spans):
        return fractional(edges, spans)

    hits = np.asarray(row["contacts"])
    play = np.asarray(row["play"])
    if not len(hits) or len(hits) != len(play) or not np.all(np.diff(hits) > 0):
        raise ValueError("Expected a time and a window for each delivery")
    selected = confirmed(row)
    events = hits[selected]
    stops = np.array([any(a <= h <= b for a, b in row["faults"]) for h in hits])
    retries = np.r_[False, stops[:-1]]

    def blob(x, sd):
        if not len(x):
            return np.zeros_like(t)
        return np.exp(-0.5 * ((t[:, None] - x) / sd) ** 2).max(1)

    hit = blob(events, 0.22)
    first = blob(hits[stops], 0.30)
    repeat = blob(hits[retries], 0.30)
    active = intervals(row["play"])
    style = intervals(row["target"])
    service = intervals(row["services"])
    end = blob(play[selected, 1], 0.36)
    remain = intervals(
        [
            (max(0.0, h - 0.4), e - 0.43)
            for h, (_, e) in zip(hits, play, strict=True)
            if e > h + 0.52
        ]
    )
    lead = intervals([(max(0.0, v - 2.75), v) for v in hits if v > 0])
    away = (
        intervals([(max(0.0, a - 1.2), min(edges[-1], b + 1.4)) for a, b in play])
    ) < 0.05
    y = np.column_stack(
        [hit, first, repeat, service, active, style, end, remain, lead, away]
    )
    w = np.array([2.0, 0.65, 0.65, 0.7, 0.95, 0.5, 0.5, 1.15, 0.45, 0.28]) * (
        1.0 + y * np.array([6, 8, 8, 2, 1.2, 0.4, 4, 2.0, 1.2, 0.0])
    )
    w[:, 0] *= 1 + 0.4 * np.maximum(first, repeat)
    if not row["paired"]:
        w[:, LABELS.index("style")] = 0
    # Never turn unconfirmed or unobserved motion into a negative.
    uncertain = intervals(row["ambiguous"] + row.get("uncertain_attempts", [])) > 0
    w[uncertain, :] = 0.0
    return np.column_stack([y, w]).astype("f4")


def project(dim, width):
    return nn.Sequential(
        nn.Linear(dim, width), nn.LayerNorm(width), nn.SiLU(), nn.Dropout(0.09)
    )


class RetryNet(nn.Module):
    def __init__(self, dims, width=80):
        super().__init__()
        audio, scene, person = dims
        if audio != inp.SPECTRUM * 10:
            raise ValueError("Expected the high-rate spectra")
        self.sizes = (audio, scene, person * inp.PEOPLE)
        self.sound = nn.Sequential(
            nn.Conv1d(inp.SPECTRUM, 32, 5, padding=2, stride=2),
            nn.SiLU(),
            nn.Conv1d(32, 32, 5, padding=2),
            nn.SiLU(),
        )
        self.acoustic = project(64, 40)
        self.player = nn.Sequential(
            nn.Linear(person, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU()
        )
        self.actors = project(96, 48)
        self.scene = project(scene, 40)
        self.merge = nn.Linear(128, width)
        self.stack = nn.Sequential(*(Residual(width, k) for k in (1, 2, 4, 8, 16, 32)))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, len(LABELS))

    def hidden(self, x):
        batches, n, _ = x.shape
        sound, scene, people = x.split(self.sizes, dim=2)
        # Microphone and camera quality can vary together across a match.
        if self.training:

            def gain(noise, absent):
                shape = (batches, 1, 1)
                return (1 + noise * torch.randn(shape, device=x.device)).clamp(
                    0.25, 1.75
                ) * (torch.rand(shape, device=x.device) >= absent)

            sound = sound * gain(0.19, 0.10)
            scene = scene * gain(0.15, 0.075)
            people = people * gain(0.09, 0.035)
        z = self.sound(sound.reshape(batches, 10 * n, inp.SPECTRUM).transpose(1, 2))
        z = z.reshape(batches, 32, n, 5)
        a = self.acoustic(torch.cat([z.mean(3), z.amax(3)], dim=1).transpose(1, 2))
        actors = people.reshape(batches, n, inp.PEOPLE, -1)
        p = self.player(actors) * (actors[:, :, :, :1] > 0)
        # Max, average and disagreement let a quiet stroke and a stationary
        # receiver coexist without requiring a full-court response.
        v = self.actors(
            torch.cat(
                [
                    p.amax(2),
                    p.mean(2),
                    torch.mean(torch.abs(p - p.mean(2, keepdim=True)), 2),
                ],
                2,
            )
        )
        merged = self.merge(torch.cat((a, self.scene(scene), v), 2))
        return self.norm(self.stack(merged))

    def forward(self, x):
        return self.out(self.hidden(x))


def loss(logits, truth):
    y, w = truth.chunk(2, dim=2)
    return (
        F.binary_cross_entropy_with_logits(logits.float(), y, reduction="none") * w
    ).mean()


def edit(model, batches):
    """Damped Newton step in the final weight space, with bias held fixed.

    Fit stronger positive odds at weak service and ongoing-play examples.
    Preserve the decision surface on typical negatives via an activation
    covariance penalty. No stored labels are needed when applying the edit.
    """
    model.eval()
    ids = [LABELS.index(k) for k in EDIT]
    cols = model.out.weight.shape[1]
    normal = torch.zeros(len(ids), cols, cols, dtype=torch.float64)
    rhs = torch.zeros(len(ids), cols, dtype=torch.float64)
    count = torch.zeros(len(ids), dtype=torch.float64)
    with torch.no_grad():
        for x, truth in batches:
            hidden = model.hidden(x).flatten(0, 1)
            logits = model.out(hidden)[:, ids]
            y, w = truth.flatten(0, 1).chunk(2, dim=1)
            y = y[:, ids]
            valid = w[:, ids] > 0
            p = torch.sigmoid(logits)
            # A centered weak strike has larger cost than a background pulse.
            odds = hidden.new_tensor([14.0, 17.0, 17.0, 7.0])
            target = y * odds
            mass = target + (1 - y)
            residual = valid * (target - p * mass)
            curv = valid * (p * (1 - p) * mass + 0.018)
            h = hidden.float()
            for j in range(len(ids)):
                normal[j] += ((h.T * curv[:, j]) @ h).cpu().double()
            rhs += (residual.T @ h).cpu().double()
            count += valid.sum(0).cpu().double()
        if torch.any(count <= 0):
            raise ValueError("No confirmed observations for the readout edit")
        loaded = (
            normal
            + torch.eye(cols, dtype=torch.float64) * (0.003 * count)[:, None, None]
        )
        correction = torch.linalg.solve(loaded, rhs.unsqueeze(2)).squeeze(2)
        correction /= torch.clamp(
            torch.linalg.norm(correction, dim=1, keepdim=True) / 0.46, min=1.0
        )
        change = torch.zeros_like(model.out.weight, device="cpu")
        change[ids] = correction.float()
        if not torch.isfinite(change).all():
            raise ValueError("Invalid weight correction")
        return change


def edited(weight, delta, strength):
    if (
        strength not in STRENGTHS
        or weight.shape != delta.shape
        or weight.shape[0] != len(LABELS)
        or not torch.isfinite(delta).all()
    ):
        raise ValueError("Unknown readout or strength")
    if torch.count_nonzero(delta[[i for i, k in enumerate(LABELS) if k not in EDIT]]):
        raise ValueError("A frozen output would be changed")
    return weight + strength * delta.to(weight)


@torch.inference_mode()
def predict(model, x, delta):
    """Base and edited logits on the same inputs, with context at chunk edges."""
    model.eval()
    weights = torch.cat([edited(model.out.weight, delta, a) for a in STRENGTHS], 0)
    bias = model.out.bias.repeat(len(STRENGTHS))
    chunks = []
    for start in range(0, len(x), 4000):
        end = min(len(x), start + 4000)
        lo = max(0, start - MARGIN)
        h = model.hidden(x[None, lo : end + MARGIN].float())[0, start - lo : end - lo]
        z = F.linear(h, weights, bias)
        chunks.append(
            z.reshape(len(h), len(STRENGTHS), len(LABELS)).transpose(0, 1).cpu()
        )
    scores = torch.cat(chunks, 1).numpy()
    if (
        scores.shape != (len(STRENGTHS), len(x), len(LABELS))
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid retry scores")
    return scores
