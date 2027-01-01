"""Predict a distribution of start and end times for every possible delivery.

The temporal readouts are fixed before fitting this layer. All times here are
relative to detected peaks in the source, never to a time supplied by an editor.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import serve_decisions as dec, serve_horizon as hz
from .serve_detector import Residual

PAST, FUTURE = 65, 245
TICKS = np.arange(-PAST, FUTURE + 1)
T = TICKS.astype("f4") / 10
EDGES = ("action_start", "action_end", "edit_start", "edit_end")
SIGNALS = (
    "cue",
    "weak",
    "audio",
    "visual",
    "joint",
    "vision_any",
    "joint_any",
    "strike",
    "chance",
    "phase",
    "fault",
    "terminal",
    "pre",
    "post",
    "finish",
    "late",
    "settled",
    "style",
    "live",
    "edit",
    "active",
    "best",
    "track",
    "risk",
    "early",
    "last",
)
SEPARATION = 1.8
PROPOSAL = -4.8


def signals(raw, strength=1, vision=False, no_ball=False):
    """Combine evidence from different inputs. Keep strong minority signals.

    The visual-only variant also requires sound to have been zeroed in the
    separately run duration networks. The caller builds those counterfactuals.
    """
    if strength not in (0, 1, 2):
        raise ValueError("Expected a readout index")

    def score(k):
        return dec.serve_score(raw[k][strength])

    av = score("plain_joint")
    sight = score("plain_visual")
    visual = sight if no_ball else score("flight_visual")
    combined = av if no_ball else score("flight_joint")
    audio = score("plain_audio")
    if vision:
        av, combined = sight, visual
        audio = np.full_like(av, -8.0)
    p = raw["plain_editor"][strength]
    q = p if no_ball else raw["flight_editor"][strength]
    if vision:
        p = q = raw["silent_editor"][strength]
    ed = (p + q) / 2
    a, b = [hz.decode(raw[k]) for k in ("near", "far")]
    m = {k: (a[k] + b[k]) / 2 for k in a}
    v = (visual + sight) / 2
    j = (av + combined) / 2
    sight_max = np.maximum(visual, sight)
    joint_max = np.maximum(av, combined)
    strike = m["hit"]
    chance = np.maximum(m["fault"], m["terminal"])
    # Sigmoid heads have different positive weights. Avoid a single extreme
    # negative logit suppressing a visible strike on the other image scale.
    phase = 0.68 * strike + 0.32 * chance
    cue = 0.26 * v + 0.37 * j + 0.37 * phase
    view = np.maximum.reduce(
        (
            0.66 * joint_max + 0.34 * sight_max,
            0.66 * sight_max + 0.34 * joint_max,
            a["hit"],
            b["hit"],
        )
    )
    block = raw["blocked"]
    occluded = np.lib.stride_tricks.sliding_window_view(
        np.pad(block, 12, mode="edge"), 25
    ).max(1)
    ball = raw["ball"] if not no_ball else np.zeros_like(v)
    # An impact and flight roughly together can rescue a fault without
    # a conspicuous full-body swing. Keep this out of the strict detector.
    travel = np.lib.stride_tricks.sliding_window_view(
        np.pad(ball, (1, 5), mode="edge"), 7
    ).max(1)
    danger = np.maximum.reduce(
        (
            cue,
            0.64 * view + 0.36 * cue - 0.48,
            0.50 * audio + 0.25 * view + 0.25 * cue - 1.15,
            0.60 * audio + 0.12 * view + 0.13 * cue + 0.50 * travel - 3.45,
            audio - 7.0 + 4.0 * np.minimum(1, occluded * 2.5),
        )
    )
    joint_live = m["live"]
    active = ed[:, 1]
    live = 0.30 * joint_live + 0.19 * m["vote"] + 0.31 * active - 0.20 * m["settled"]
    last = np.maximum.reduce(
        (a["late"], b["late"], m["post"] * 0.62 + 0.38 * m["late"])
    )
    style = 0.57 * ed[:, 0] + 0.43 * m["style"]
    best = np.maximum.reduce((a["live"], b["live"], p[:, 1], q[:, 1]))
    early = np.maximum(a["pre"], b["pre"])
    out = dict(
        cue=cue,
        weak=danger,
        audio=audio,
        visual=v,
        joint=j,
        vision_any=sight_max,
        joint_any=joint_max,
        strike=strike,
        chance=chance,
        phase=phase,
        fault=m["fault"],
        terminal=m["terminal"],
        pre=m["pre"],
        post=m["post"],
        finish=m["end"],
        late=m["late"],
        settled=m["settled"],
        style=style,
        live=live,
        edit=ed[:, 0],
        active=active,
        best=best,
        track=m["vote"],
        risk=np.maximum(a["risk"], b["risk"]),
        early=early,
        last=last,
        survival=m["survival"],
        blocked=block,
        ball=raw["ball"] if not no_ball else np.zeros_like(v),
    )
    if any(out[k].shape != cue.shape for k in SIGNALS) or any(
        not np.isfinite(z).all() for z in out.values()
    ):
        raise ValueError("Non-finite or inconsistent input signals")
    return out


def anchors(x):
    """Generate a superset of proposed contacts without using a game clock or count."""
    mix = 0.68 * x["cue"] + 0.32 * x["weak"]
    steps = [int(t * 10) for t, v in dec.peaks(mix, SEPARATION) if v >= PROPOSAL]
    return np.array(steps, dtype=int)


def tiled_survival(grid, at):
    """The estimated remaining time is relative to the tick which predicted it."""
    offsets = np.arange(-2, 3)
    times = np.asarray(hz.FUTURE)
    out = np.zeros((len(at), len(T)), "f4")
    for lag, alpha in zip(offsets, [0.09, 0.20, 0.42, 0.20, 0.09], strict=True):
        dt = T - lag / 10
        right = np.searchsorted(times, dt).clip(1, len(times) - 1)
        f = ((dt - times[right - 1]) / (times[right] - times[right - 1])).clip(0, 1)
        r = np.tanh(grid[(at + lag).clip(0, len(grid) - 1)] / 4)
        p = (1 - f) * r[:, right - 1] + f * r[:, right]
        out += alpha * np.where((dt >= 0) & (dt < times[-1] + 0.5), p, 0)
    return out


def around(x, at):
    """Express evidence in the neighborhood of a hypothesis on the same video."""
    n = len(x["cue"])
    if np.any(at < 0) or np.any(at >= n):
        raise ValueError("Proposed service outside source")
    ix = at[:, None] + TICKS
    k = ix.clip(0, n - 1)
    own = ((ix >= 0) & (ix < n)).astype("f4")
    series = np.tanh(np.column_stack([x[name] for name in SIGNALS]) / 4).astype("f4")[k]
    rel = np.broadcast_to(T, k.shape)
    inside = np.abs(rel) < 1.0
    ahead = np.where(inside, -1.0, np.tanh(x["cue"][k] / 4))
    # Direction of the next strong serve prevents a late movement from a
    # different point becoming the apparent end of a short first attempt.
    earlier = np.maximum.accumulate(ahead[:, :PAST][:, ::-1], 1)[:, ::-1]
    later = np.maximum.accumulate(ahead[:, PAST:], 1)
    boundary = np.column_stack([earlier, later])
    score = np.tanh(x["cue"][at, None] / 4) + rel * 0
    trajectory = tiled_survival(x["survival"], at)
    details = np.stack(
        [
            own,
            x["ball"][k] / 3,
            x["blocked"][k],
            trajectory,
            boundary,
            score,
            np.tanh(rel / 1.8),
            rel / 12,
            np.exp(-0.5 * (rel / 0.35) ** 2),
            np.exp(-0.5 * ((rel + 1.25) / 0.55) ** 2),
        ],
        axis=-1,
    )
    return np.concatenate([series, details], 2).astype("f4")


def confirmed(row):
    """Keep the legacy protected-but-uncertain windows out of the calibration score."""
    uncertain = row.get("uncertain_attempts", [])
    return [
        i
        for i, h in enumerate(row["contacts"])
        if not any(a <= h <= b for a, b in uncertain)
    ]


def labels(row, at):
    """Out-of-fold training targets. No score loss on ambiguous or unpaired style."""
    anchors = (at + 0.5) / 10
    ids = confirmed(row)
    hits = [row["contacts"][i] for i in ids]
    pairs = dec.match(hits, anchors, 1.4)
    coords = np.zeros((len(at), len(EDGES)))
    weights = np.zeros_like(coords)
    flags = np.zeros((len(at), 2), "f4")
    valid = np.array(
        [not any(a - 0.6 <= t <= b + 0.6 for a, b in row["ambiguous"]) for t in anchors]
    )
    fw = np.column_stack([valid.astype("f4"), np.zeros(len(at), "f4")])
    for i, j in pairs:
        pos = ids[i]
        t = hits[i]
        u, v = row["play"][pos]
        target = next(
            ((a, b) for a, b in row["target"] if a <= u + 1e-5 and b >= v - 1e-5), None
        )
        if target is None:
            raise ValueError("Training cut failed to include a full marked attempt")
        coords[j] = np.array([u, v, *target]) - anchors[j]
        weights[j] = [1.1, 1.3, row["paired"], row["paired"]]
        flags[j] = [1, any(a <= t <= b for a, b in row["faults"])]
        fw[j] = [1, 1]
    # Soften the edges by about two video ticks. Truncated target times have
    # no location loss. Unknown negatives never count as definite errors.
    weights[(coords < T[0]) | (coords > T[-1])] = 0
    sd = np.array([0.115, 0.21, 0.20, 0.245])
    log = -0.5 * ((T[None, None] - coords[:, :, None]) / sd[None, :, None]) ** 2
    values = np.exp(log - log.max(2, keepdims=True))
    pdf = values / values.sum(2, keepdims=True)
    return tuple(z.astype("f4") for z in (pdf, weights, flags, fw))


class Edges(nn.Module):
    """Learn action and editorial timing separately on a shared local timeline."""

    def __init__(self, dim, width=48):
        super().__init__()
        self.stem = nn.Linear(dim, width)
        self.blocks = nn.Sequential(*(Residual(width, d) for d in (1, 2, 4, 8, 16, 32)))
        self.norm = nn.LayerNorm(width)
        self.edges = nn.Linear(width, len(EDGES))
        self.flags = nn.Linear(width, 2)
        # Location priors are relative to the proposed stroke, never to
        # match time. In particular a late action can support the finish
        # but is very unlikely to be the wind-up of this same delivery.
        t = torch.from_numpy(T)
        after = torch.relu(t + 0.05)
        before = torch.relu(0.15 - t)
        self.register_buffer(
            "prior",
            torch.stack(
                (
                    -0.34 * (t + 1.25) ** 2 - 8 * after,
                    -0.08 * torch.relu(t - 3) - 9 * before,
                    -0.075 * (t + 2.0) ** 2 - 8 * after,
                    -0.065 * torch.relu(t - 3) - 9 * before,
                )
            ),
        )

    def forward(self, x):
        if self.training:
            shape = (len(x), 1, len(SIGNALS))
            gain = 1 + 0.08 * torch.randn(shape, device=x.device)
            bias = 0.04 * torch.randn(shape, device=x.device)
            z = (gain * x[:, :, : len(SIGNALS)] + bias) * (
                torch.rand(shape, device=x.device) > 0.04
            )
            x = torch.cat((z, x[:, :, len(SIGNALS) :]), 2)
        z = self.norm(self.blocks(self.stem(x)))
        return self.edges(z).transpose(1, 2) + self.prior, self.flags(
            z[:, PAST - 1 : PAST + 2].mean(1)
        )


@torch.inference_mode()
def predict(models, x, at):
    """Mixture over seeds. An empty proposal set is an explicit fallback."""
    if not len(at):
        return np.empty((0, 4, len(T)), "f4"), np.empty((0, 2), "f4")
    if not models:
        raise ValueError("Missing boundary models")
    data = around(x, at)
    heads = []
    for model in models:
        model.eval()
        device = next(model.parameters()).device
        parts = []
        for first in range(0, len(at), 96):
            e, f = model(torch.as_tensor(data[first : first + 96], device=device))
            parts.append((e.softmax(-1).cpu().numpy(), f.cpu().numpy()))
        heads.append(tuple(np.concatenate(a) for a in zip(*parts, strict=True)))
    return tuple(np.mean(a, axis=0) for a in zip(*heads, strict=True))


def quantile(pdf, q):
    """Interpolate within 100 ms bins to avoid systematic edge rounding."""
    if (
        pdf.ndim != 2
        or pdf.shape[1] != len(T)
        or not 0 < q < 1
        or np.any(pdf < 0)
        or not np.isfinite(pdf).all()
    ):
        raise ValueError("Invalid endpoint distribution")
    cdf = np.cumsum(pdf, dtype="f8", axis=1)
    if not np.allclose(cdf[:, -1], 1, atol=1e-4):
        raise ValueError("Unnormalized endpoint distribution")
    i = np.sum(cdf < q, axis=1).clip(0, len(T) - 1)
    p = np.arange(len(i))
    fraction = np.clip((cdf[p, i] - q) / np.maximum(pdf[p, i], 1e-8), 0, 1)
    return T[i] + 0.05 - 0.1 * fraction
