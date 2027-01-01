"""Resolve service attempts, retries and the last visible action on a shared media clock."""

from __future__ import annotations

import numpy as np

from . import serve_decisions as dec, serve_pairs as pairs
from .serve_outcomes import OFFSETS, PRE


def anchors(x):
    # Keep permissive proposals. A later classifier scores false alarms. The
    # separate safety branch may still preserve time for an uncertain proposal.
    score = np.maximum.reduce(
        [
            x["cue"],
            0.52 * x["phase"] + 0.28 * x["strike"] + 0.2 * x["vision"],
            0.5 * x["cue"] + 0.25 * x["vision"] + 0.25 * x["mic"],
        ]
    )
    peaks = dec.peaks(score, 1.9)
    return np.asarray([int(10 * t) for t, v in peaks if v >= -4.25], dtype=int)


def candidate_links(x, indices, pose):
    """Compare to the nearest plausible successor and predecessor on the same court."""
    # A high score is allowed to win over a spurious weaker peak in between.
    scores = x["cue"][indices]
    formations = pairs.formation(pose, indices)
    data = []
    ids = np.arange(len(indices))
    for direction in (1, -1):
        gap = direction * (indices[None, :] - indices[:, None]) / 10
        costs = gap + 0.95 * np.maximum(0, 1.6 - scores)[None, :] ** 2
        allowed = (gap >= 4.5) & (gap < 52)
        costs = np.where(allowed, costs, np.inf)
        nxt = np.argmin(costs, axis=1) if len(ids) else ids
        ok = allowed[ids, nxt]
        comp = pairs.compare(formations, ids, nxt)
        data.extend(
            (
                np.log(np.where(ok, gap[ids, nxt], 52) / 15),
                np.where(ok, scores[nxt], -4.0),
                comp * ok[:, None],
            )
        )
    return np.column_stack(data).astype("f4")


def quantile(z, column, level):
    cdf = np.cumsum(z[:, :, column], axis=1, dtype="f8")
    return OFFSETS[np.argmax(cdf >= level * cdf[:, -1:], axis=1)] / 10


def pooled(x, indices, names, a, b):
    at = np.clip(indices[:, None] + np.arange(a, b), 0, len(x["cue"]) - 1)
    return np.column_stack([x[k][at].mean(1) for k in names])


def local(x, indices, probs):
    """Local attack, flight and finish signals for contact and repeat classification."""
    values = [
        pooled(
            x,
            indices,
            (
                "cue",
                "strike",
                "vision",
                "mic",
                "approach",
                "phase",
                "fault",
                "active",
                "live",
                "editor",
            ),
            -2,
            3,
        )
    ]
    for a, b in [(-24, -15), (5, 15), (16, 25), (26, 42)]:
        values.append(
            pooled(
                x,
                indices,
                ("live", "late", "style", "finish", "reset", "active", "flight"),
                a,
                b,
            )
        )
    values.extend(
        (
            probs[:, PRE, 4:6],
            np.log1p(quantile(probs, 1, 0.50)),
            np.log1p(quantile(probs, 1, 0.90)),
            np.clip(quantile(probs, 2, 0.50), -6, 0),
            probs[:, PRE + 21, 6],
            probs[:, PRE + 35, 6],
        )
    )
    return np.column_stack(values)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def infer_readout(model, x):
    norm = (x - np.array(model["center"])) / np.array(model["scale"])
    return np.clip(norm, -5, 5) @ np.array(model["weights"]) + model["bias"]


def features(x, indices, z, links):
    if not np.all(np.isfinite(z)) or not np.all(np.isfinite(links)):
        raise ValueError("Nonfinite candidate evidence")
    if (
        z.shape != (len(indices), len(OFFSETS), 7)
        or links.shape != (len(indices), 28)
        or np.any(np.diff(indices) <= 0)
        or not np.issubdtype(indices.dtype, np.integer)
        or np.any(indices < 0)
        or np.any(indices >= len(x["cue"]))
        or not np.allclose(z[:, :, :4].sum(1), 1, atol=0.0001)
    ):
        raise ValueError("Inconsistent proposal evidence")
    loc = local(x, indices, z)
    return {"attack": loc, "repeat": np.column_stack((loc, links)), "local": loc}


def proposals(x, indices, z, links, models):
    f = features(x, indices, z, links)
    strength = infer_readout(models["attack"], f["attack"])
    repeat = sigmoid(infer_readout(models["repeat"], f["repeat"]))
    solo = sigmoid(infer_readout(models["local"], f["local"]))
    # The conditional modes refine a detected peak by at most 400 ms.
    shift = np.clip(quantile(z, 0, 0.5), -0.4, 0.4)
    center = (indices + 0.5) / 10 + shift
    return dict(
        indices=indices, z=z, center=center, strength=strength, repeat=repeat, solo=solo
    )
