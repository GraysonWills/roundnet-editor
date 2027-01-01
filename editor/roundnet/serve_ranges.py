"""Predict service, whole-play and paired editorial boundaries on an estimated serve.

The network reads source-relative audiovisual signals, prior end distributions
and two independent views of the retry detector. The only time signal is the
offset from an automatically proposed contact. Selections from an editor
enter as supervision and never as observations.
"""

from __future__ import annotations
import numpy as np
import torch
from torch import nn
from . import (
    serve_windows as win,
    serve_finish as end,
    serve_detector as old,
    serve_decisions as dec,
)

TICKS = np.arange(-55, 233)
TIME = (TICKS / 10.0).astype("f4")
COLUMNS = ("contact", "begin", "service", "play", "reset", "cut_in", "cut_out")
DIM = len(win.SIGNALS) + 6 + 3 * 8 + 20 + 4
WIDTH = 64
EDIT = (2, 3, 4, 5, 6)
LEVELS = (0.0, 0.5, 1.0)


def build(x, a, votes, retry):
    if set(votes) != {1, 2} or retry.shape != (2, len(x["cue"]), 10):
        raise ValueError("Expected two aligned image scales")
    points = a["positions"]
    j = points[:, None] + TICKS
    ids = j.clip(0, len(x["cue"]) - 1)
    t = np.broadcast_to(TIME, j.shape)
    cues = np.stack([x[k] for k in win.SIGNALS], 1)
    history = np.tanh(cues[ids] / 4.0)
    ctx = np.stack(
        [
            ((j >= 0) & (j < len(cues))).astype("f4"),
            np.tanh(t / 1.7),
            t / 13,
            np.exp(-0.5 * (t / 0.39) ** 2),
            x["blocked"][ids],
            x["ball"][ids] / 3,
        ],
        2,
    )
    estimates = []

    def append(pdf, index):
        running = np.cumsum(pdf, axis=2)[:, :, index]
        estimates.extend(
            [
                (2 * running - 1).transpose(0, 2, 1),
                np.tanh(pdf[:, :, index] * 10).transpose(0, 2, 1),
            ]
        )

    append(a["pdf"], TICKS + win.PAST)
    for s in (1, 2):
        raw = end.distributions(votes[s], 1)
        # Density order is action end, editorial end, hit and editorial start.
        pad = np.maximum(TICKS - end.TICKS[0], 0)
        append(raw, pad)
    sensors = np.concatenate(
        [np.tanh(retry[0, ids] / 4), np.tanh(retry[1, ids] / 4)], 2
    )
    state = np.stack(
        [
            np.tanh(a["score"] / 4),
            np.tanh(a["repeat"] / 4),
            np.tanh(a["presence"] / 4),
            a["doubt"],
        ],
        1,
    )
    values = np.concatenate(
        [
            history,
            ctx,
            *estimates,
            sensors,
            np.broadcast_to(state[:, None], (*t.shape, 4)),
        ],
        axis=2,
    )
    if values.shape != (len(points), len(TICKS), DIM) or not np.isfinite(values).all():
        raise ValueError("Misaligned clock features")
    return values.astype("f4")


def targets(row, a, supplement):
    """Label only confirmed origins. Never treat an unmatched candidate as edited play."""
    valid = win.confirmed(row)
    h = [row["contacts"][i] for i in valid]
    possible = np.flatnonzero(a["score"] >= -2.2)
    pairs = dec.match(h, a["clocks"][possible], 1.3)
    data = []
    indices = []
    for i, j in pairs:
        k = valid[i]
        peak = possible[j]
        offset = a["clocks"][peak]
        hit = h[i]
        begin, service = row["services"][k]
        play = max(row["play"][k][1], service)
        reset = max(service, supplement.get((row["source_id"], hit), play))
        start, end = next(
            (left, right) for left, right in row["target"] if left <= hit <= right
        )
        if not begin <= hit <= service <= reset <= play or not start <= hit <= end:
            raise ValueError("Invalid supervised ranges")
        indices.append(peak)
        data.append(
            [v - offset for v in (hit, begin, service, play, reset, start, end)]
            + [float(row["paired"])]
        )
    return np.asarray(indices, dtype="i8"), np.array(data, dtype="f4").reshape(-1, 8)


class Boundaries(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(DIM, WIDTH),
            *[old.Residual(WIDTH, d) for d in (1, 2, 4, 8, 16)],
            nn.LayerNorm(WIDTH),
        )
        self.out = nn.Linear(WIDTH, len(COLUMNS), bias=False)

    def hidden(self, features):
        if self.training:
            mask = torch.rand(len(features), 1, DIM, device=features.device) > 0.055
            features = features * mask
        return self.body(features)

    def forward(self, features):
        return self.out(self.hidden(features)).transpose(1, 2)


def target(y, sharp):
    levels = y[:, :-1]
    t = y.new_tensor(TIME)[None, None, :]
    hit = levels[:, :, None]
    d = t - hit
    widths = y.new_tensor([0.085, 0.125, 0.19, 0.235, 0.215, 0.255, 0.255])[
        None, :, None
    ]
    std = widths * (0.65 if sharp else 1.0)
    goals = torch.softmax(-0.5 * (d / std).square(), -1)
    weight = ((levels >= TIME[0] - 0.12) & (levels <= TIME[-1] + 0.12)).float()
    weight[:, 5:] *= y[:, 7:8]
    return goals, weight, d


def loss(logits, y):
    goals, weight, _ = target(y, False)
    z = logits.float()
    ce = -(goals * torch.log_softmax(z, 2)).sum(2)
    # Penalize assigning mass far beyond a boundary even if the peak is correct.
    distance = ((torch.softmax(z, 2) - goals).cumsum(2) ** 2).sum(2) / 10
    return ((ce + distance * 0.85) * weight).sum() / weight.sum().clamp_min(1)


@torch.inference_mode()
def edit(model, batches):
    """Edit the readout with a regularized conditional Fisher metric.

    Move probability out of the very late tail without decreasing the weight
    of a late observed action. Hold the service onset and contact detector fixed.
    """
    model.eval()
    nout = len(EDIT)
    gram = torch.zeros((nout, WIDTH, WIDTH), dtype=torch.float64)
    shift = torch.zeros((nout, WIDTH), dtype=torch.float64)
    count = torch.zeros(nout, dtype=torch.float64)
    for x, y in batches:
        h = model.hidden(x)
        p = model.out(h).transpose(1, 2).softmax(-1)
        goal, weight, d = target(y, True)
        for r, k in enumerate(EDIT):
            prob = p[:, k, :, None]
            w = weight[:, k, None, None]
            centered = (h - (h * prob).sum(1, keepdim=True)).reshape(-1, WIDTH)
            late = d[:, k, :, None]
            away = (late > 0.8 if k != 5 else late < -0.8).float()
            expensive = prob * (away - (away * prob).sum(1, keepdim=True))
            residual = w * (goal[:, k, :, None] - prob - 0.43 * expensive)
            gram[r] += (
                (centered.T @ (centered * (w * prob).reshape(-1, 1))).cpu().double()
            )
            shift[r] += (centered.T @ residual.reshape(-1)).cpu().double()
            count[r] += w.sum().item()
    if torch.any(count < 1):
        raise ValueError("Missing paired supervision")
    corr = (
        torch.linalg.solve(
            gram + 0.065 * count[:, None, None] * torch.eye(WIDTH, dtype=torch.float64),
            shift.unsqueeze(2),
        )
        .squeeze(2)
        .float()
    )
    if not torch.isfinite(corr).all():
        raise ValueError("Invalid readout")
    corr /= torch.clamp(torch.linalg.norm(corr, dim=1, keepdim=True) / 0.6, min=1.0)
    delta = torch.zeros_like(model.out.weight, device="cpu")
    delta[list(EDIT)] = corr
    return delta


def lift(weight, delta, strength):
    if (
        tuple(weight.shape) != (len(COLUMNS), WIDTH)
        or weight.shape != delta.shape
        or strength not in LEVELS
        or not torch.isfinite(delta).all()
        or torch.count_nonzero(delta[:2])
    ):
        raise ValueError("Invalid change to range weights")
    return weight + strength * delta.to(weight)


@torch.inference_mode()
def infer(model, delta, values):
    model.eval()
    device = model.out.weight.device
    changes = torch.cat([lift(model.out.weight, delta, j) for j in LEVELS])
    batch = []
    for start in range(0, len(values), 96):
        item = torch.as_tensor(values[start : start + 96], device=device)
        scores = nn.functional.linear(model.hidden(item), changes)
        batch.append(
            scores.transpose(1, 2)
            .reshape(len(item), len(LEVELS), len(COLUMNS), len(TICKS))
            .cpu()
        )
    if not batch:
        return np.empty((3, 0, len(COLUMNS), len(TICKS)), "f4")
    result = torch.cat(batch, 0).transpose(0, 1).numpy()
    if not np.isfinite(result).all():
        raise ValueError("Invalid range prediction")
    return result


def probability(logits):
    if (
        logits.ndim != 3
        or logits.shape[1:] != (len(COLUMNS), len(TICKS))
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Expected seven time distributions")
    values = np.exp(logits - logits.max(2, keepdims=True))
    return values / values.sum(2, keepdims=True)


def quantile(pdf, level):
    if (
        pdf.ndim != 2
        or pdf.shape[1] != len(TICKS)
        or not 0 < level < 1
        or np.any(pdf < 0)
        or not np.allclose(pdf.sum(1), 1, atol=1e-6)
    ):
        raise ValueError("Need normalized timing probabilities")
    cdf = pdf.cumsum(1, dtype="f8")
    pos = (cdf < level).sum(1).clip(0, len(TICKS) - 1)
    ix = np.arange(len(pos))
    amount = np.clip((cdf[ix, pos] - level) / np.maximum(pdf[ix, pos], 1.0e-12), 0, 1)
    return TIME[pos] + 0.05 - amount * 0.1
