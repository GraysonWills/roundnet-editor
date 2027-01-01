"""Occlusion-aware timing using only frozen source evidence and relative delivery order."""

from __future__ import annotations

import numpy as np

from . import (
    serve_decisions as dec,
    serve_precision as pr,
    serve_sequence as seq,
    serve_sequence_cuts as cuts,
    serve_phases as phases,
)


def nearby(x, before, after):
    return pr.recent(pr.recent(x, 0, before)[::-1], 0, after)[::-1]


def signals(x, context, blocked):
    """Keep a narrow sound-only path independent of the joint classifier."""
    n = len(x["cue"])
    if (
        context.shape != (n, len(phases.OUTPUTS))
        or blocked.shape != (n,)
        or not np.isfinite(context).all()
        or not np.isfinite(blocked).all()
        or np.any((blocked < 0) | (blocked > 1))
    ):
        raise ValueError("Invalid visibility or action clock")
    strike, fault, terminal, flight, finish, late, reset, approach = context.T
    occ = nearby(blocked, 20, 20)
    view = 0.60 * strike + 0.20 * np.maximum(fault, terminal) + 0.20 * x["vision"]
    sound = x["mic"]
    # Foreground motion can defeat both pose scales. Give credible microphone
    # evidence more influence when there are large occlusions near a strike.
    main = 0.65 * x["cue"] + 0.35 * strike
    joint = np.maximum.reduce(
        [
            main,
            0.6 * strike + 0.4 * x["phase"] - 0.45,
            0.55 * x["signal"] + 0.45 * view - 0.35,
            sound - 4.8 + 3.1 * np.clip(occ / 0.6, 0, 1),
        ]
    )
    # A possible interruption followed by a return to the same formation
    # gets a separate short safeguard. No fixed attempt or point count.
    delivery = pr.peak_curve(joint)
    before = pr.recent(np.maximum(x["cue"], strike)[::-1], 42, 240)[::-1]
    retry = np.minimum(np.maximum(view, 0.44 * sound + 0.56 * x["phase"]), before + 0.4)
    return dict(
        x,
        visibility=blocked,
        obstruction=occ,
        second_view=strike,
        context=flight,
        context_finish=finish,
        context_late=late,
        context_approach=approach,
        context_reset=-reset,
        recovery=joint,
        recovery_peak=delivery,
        sound_peak=pr.peak_curve(sound),
        retry_peak=pr.peak_curve(retry),
        shadow_peak=pr.peak_curve(sound - 3 + 4 * np.clip(occ / 0.55, 0, 1)),
        ongoing=np.maximum.reduce((late, x["late"], x["extension"])),
        continuation=np.maximum(
            0.50 * (x["live"] + x["active"]), 0.45 * late + 0.55 * flight
        ),
        last_motion=np.maximum(x["late"], 0.45 * late + 0.55 * x["extension"]),
    )


def basis(x, c):
    """Design matrices for both edges, with the strike time as local origin."""
    r = cuts.basis(x, c)
    i = r["indices"]
    z = c["z"]
    p = r["repeat"]
    peak = (i + 0.5) / 10
    center = r["center"]
    offset = center - peak
    lead = r["setup"]
    short = np.clip((r["anchor"] - 1.5) / 2, 0, 1)
    # A first fault often has only the corrected service window as its
    # target. A terminal attempt usually includes additional setup.
    group = np.column_stack(
        [
            1 - p,
            p * (1 - p),
            p > 0.5,
            p > 0.8,
            c["solo"],
            np.clip(r["strength"] / 4, -1, 1),
            np.clip(x["cue"][i] / 3, -1, 1),
            np.clip(x["mic"][i] / 3, -1, 1),
            x["obstruction"][i],
            short,
            offset,
            seq.quantile(z, 0, 0.9) - seq.quantile(z, 0, 0.1),
            np.clip(seq.quantile(z, 2, 0.1) + 2, -4, 2) / 3,
            np.clip(seq.quantile(z, 2, 0.9) + 2, -3, 3) / 3,
            np.clip(lead - 2, -1, 2),
            np.clip(cuts.edge(x["style"], i, 0.5, 10, True) - 2, -1, 2.5),
            np.clip(cuts.edge(x["editor"], i, 0, 10, True) - 2, -1, 2.5),
        ]
    )
    poses = (
        "style",
        "editor",
        "live",
        "approach",
        "context_approach",
        "context_reset",
        "recovery",
    )
    spans = [
        (-49, -38),
        (-38, -30),
        (-30, -23),
        (-23, -17),
        (-17, -10),
        (-9, -4),
        (-4, 3),
    ]
    setup = np.column_stack(
        [
            group,
            *[np.tanh(seq.pooled(x, i, poses, a, b) / 4) for a, b in spans],
            np.ones(len(i)),
        ]
    )
    last = np.clip(np.rint(i + 10 * r["anchor"]).astype(int), 0, len(x["cue"]) - 1)
    ending = (
        "context",
        "context_late",
        "context_finish",
        "context_reset",
        "continuation",
    )
    extra = np.column_stack(
        [
            np.tanh(seq.pooled(x, last, ending, a, b) / 4)
            for a, b in [(-17, -6), (-6, 3), (3, 11), (11, 22), (22, 35)]
        ]
    )
    vt = np.column_stack(
        [
            (cuts.edge(x[k], i, v, 15) - r["anchor"]) / 1.4
            for k, v in (
                ("context", 0),
                ("continuation", 0),
                ("context_late", -1),
                ("last_motion", 0.5),
            )
        ]
    )
    tail = np.column_stack(
        [r["matrix"][:, :-1], group, extra, np.tanh(vt), np.ones(len(i))]
    )
    return dict(
        r,
        peak=peak,
        left=setup,
        right=tail,
        occluded=x["obstruction"][i],
        support=x["recovery"][i],
    )


def prediction(record, key, weights):
    f = record[key]
    w = np.asarray(weights["weights"])
    if w.shape != (f.shape[1],) or not np.isfinite(w).all():
        raise ValueError("Incompatible boundary readout")
    return f @ w


def intervals(x, r, params):
    indices = r["indices"]
    accept = (r["strength"] >= params["attack"]) | (x["cue"][indices] >= params["cue"])
    accept |= r["support"] >= params["support"]
    lead = np.maximum(
        params["lead"], r["setup"] + prediction(r, "left", params["left"])
    )
    left = r["center"] - np.minimum(lead, 6.5)
    offset = prediction(r, "right", params["right"])
    right = np.maximum.reduce(
        [
            r["anchor"] + np.maximum(params["floor"], offset),
            r["upper"] + params["upper"],
            r["live"] + params["live"],
            np.full(len(indices), params["minimum"]),
            0.65 * r["out"] + 0.35 * r["style"],
        ]
    )
    # Never force an early exit on a long exchange just because the next
    # turn is hard to see. Extend the tail when the ball is still in play.
    long = np.clip((r["anchor"] - 2) / 2, 0, 1)
    right = np.maximum(right, r["q90"] + params["long"] * long + params["tail"])
    return left - params["pre"], r["peak"] + right + params["post"], accept


def base_bits(x, r, params):
    a, b, accepted = intervals(x, r, params)
    return dec.window_bits(list(zip(a[accepted], b[accepted])), len(x["cue"]))


def guard(x, params):
    n = len(x["cue"])
    mask = 0
    for k, v, b, a in params["include"]:
        mask |= dec.above(x[k], v, b, a)
    if "block" in params:
        v, b, a = params["block"]
        covered = dec.above(x["visibility"], v, b, a)
        # Never let a clipped person entering or leaving the shot create
        # minutes of disconnected pregame or postgame footage.
        inside = dec.above(np.maximum(x["recovery"], x["phase"]), -1.8, 520, 520)
        mask |= covered & inside
    return mask & ((1 << n) - 1)


def bits(x, r, params):
    n = len(x["cue"])
    kept = base_bits(x, r, params) | guard(x, params)
    return dec.close_gaps(kept, n, params["gap"])


def decide(x, r, params, duration, decline):
    if decline or not len(r["indices"]):
        return [(0.0, duration)]
    return dec.spans(bits(x, r, params), len(x["cue"]), duration) or [(0.0, duration)]
