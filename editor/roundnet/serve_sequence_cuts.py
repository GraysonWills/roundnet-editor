"""Place an edit around a delivery using conditional timing and independent court evidence."""

from __future__ import annotations

import numpy as np

from . import serve_decisions as dec, serve_sequence as seq
from .serve_outcomes import POST, PRE


def edge(evidence, indices, threshold, minimum, reverse=False):
    """First sustained reset, measured out from the strike. Bridge up to 600 ms."""
    offsets = np.arange(1, 62) if reverse else np.arange(POST - 4)
    ids = indices[:, None] + (-offsets if reverse else offsets)
    active = evidence[np.clip(ids, 0, len(evidence) - 1)] >= threshold
    active[:, :minimum] = True
    extended = np.pad(active, ((0, 0), (0, 7)))
    reset = ~np.lib.stride_tricks.sliding_window_view(extended, 7, axis=1).any(2)
    return (np.argmax(reset, axis=1) + (0.5 if reverse else -0.5)) / 10


def basis(x, c, current_only=False):
    """One feature vector per proposal, with no absolute time or recording identifier."""
    indices = c["indices"]
    n = len(x["cue"])
    z = c["z"]
    p = c["solo" if current_only else "repeat"]
    q50, q90 = seq.quantile(z, 1, 0.5), seq.quantile(z, 1, 0.9)
    out = seq.quantile(z, 3, 0.5)
    lead = -seq.quantile(z, 2, 0.4)

    def end(k, level=0.5, minimum=15):
        return edge(x[k], indices, level, minimum)

    live = end("live")
    active = end("active")
    style = end("style")
    # Recenter around the end rather than forcing short faults and long
    # rallies to use the same post-roll.
    anchor = (0.55 * live + 0.30 * q50 + 0.15 * active).clip(1.5, 22.0)
    ids = np.clip(np.rint(indices + anchor * 10).astype(int), 0, n - 1)
    core = np.column_stack(
        [
            p,
            p * p,
            z[:, PRE, 4],
            np.clip(c["strength"] / 4, -1, 1),
            np.clip((anchor - 1) / 1.2, 0, 1),
            np.clip((anchor - 1.8) / 1.5, 0, 1),
            np.tanh(anchor / 6),
            np.clip((anchor - 4) / 4, 0, 1),
            np.clip(q90 - q50, 0, 2),
            x["fault"][indices] / 4,
            np.clip((x["cue"][indices] - 2) / 3, -1, 1),
        ]
    )
    votes = [
        live,
        active,
        style,
        end("flight"),
        end("extension", -0.5, 24),
        end("late", -0.5, 24),
        end("editor", -0.5),
        end("court", -0.5),
        end("style", -1.5),
        end("style", 1.5),
        end("history", -0.5, 24),
        q50,
        q90,
        seq.quantile(z, 1, 0.975),
        out,
        seq.quantile(z, 3, 0.9),
        seq.quantile(z, 1, 0.25),
    ]
    differences = np.tanh((np.column_stack(votes) - anchor[:, None]) / 1.25)
    bins = [-29, -17, -7, 0, 8, 17, 28, 42]
    names = (
        "live",
        "style",
        "late",
        "ending",
        "extension",
        "active",
        "flight",
        "finish",
        "editor",
    )
    context = np.column_stack(
        [np.tanh(seq.pooled(x, ids, names, a, b) / 3.5) for a, b in zip(bins, bins[1:])]
    )
    design = np.column_stack([core, differences, context, np.ones(len(ids))])
    # A fitted repeat is likely to be a restored first attempt. The original
    # editor usually selected a longer setup for the delivery ending a point.
    approach = edge(x["style"], indices, 0, 12, reverse=True)
    setup = 0.68 * ((1 - p) * 3.12 + p * 1.25) + 0.32 * (0.55 * lead + 0.45 * approach)
    return dict(
        anchor=anchor,
        matrix=design,
        center=c["center"],
        indices=indices,
        setup=setup,
        live=live,
        out=out,
        style=style,
        strength=c["strength"],
        upper=seq.quantile(z, 1, 0.8),
        q90=q90,
        repeat=p,
    )


def intervals(x, record, config):
    i = record["indices"]
    t = (i + 0.5) / 10
    keep = (record["strength"] >= config["logit"]) | (x["cue"][i] >= config["cue"])
    lead = np.clip(record["setup"], config["lead"], 5.25)
    left = record["center"] - lead
    end = 0.7 * record["out"] + 0.3 * (record["style"] + 0.2)
    right = np.maximum(end, config["minimum"])
    if "allowance" in config:
        w = np.asarray(config["allowance"]["weights"])
        if not np.isfinite(w).all() or w.shape != (record["matrix"].shape[1],):
            raise ValueError("Unexpected outcome readout")
        offset = record["matrix"] @ w + config["extra"]
        predicted = record["anchor"] + np.maximum(config["floor"], offset)
        right = np.maximum.reduce(
            [right, predicted, record["upper"], record["live"] + 0.24]
        )
    if "risk" in config:
        # High-risk endings have delayed movement or an extended response.
        risk = config["risk"]
        clip = np.clip((record["live"] - 1.7) / 1.8, 0, 1)
        right = np.maximum.reduce(
            [
                right,
                record["q90"] + risk["q"],
                record["live"] + risk["end"] + clip * risk["long"],
            ]
        )
    return left, t + right, keep


def bits(x, record, config):
    n = len(x["cue"])
    a, b, keep = intervals(x, record, config)
    mask = dec.window_bits(list(zip(a[keep], b[keep])), n)
    for k, threshold, lead, tail in config.get("preserve", []):
        mask |= dec.above(x[k], threshold, lead, tail)
    return dec.close_gaps(mask, n, config["gap"])


def decide(x, record, config, duration, decline):
    if decline or not len(record["indices"]):
        return [(0.0, duration)]
    return dec.spans(bits(x, record, config), len(x["cue"]), duration) or [
        (0.0, duration)
    ]
