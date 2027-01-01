"""Learn low-excess lead and tail allowances subject to complete training coverage."""

from __future__ import annotations

import numpy as np

from roundnet import (
    serve_alignment as align,
    serve_boundaries as edge,
    serve_precision as pr,
)


def training(games, base, reverse, margin):
    samples = []
    for g in games:
        r = g["row"]
        dur = g["n"] / 10
        intervals = pr.decide(g["x"], base, dur, False)
        anchors, values = edge.design(g["x"], intervals, reverse)
        play = [
            w
            for w, (a, b) in zip(align.normalized_play(r), r["play"])
            if not any(
                u <= a + 0.001 and v >= b - 0.001 for u, v in r["uncertain_attempts"]
            )
        ]

        def bound(windows):
            sub = [(p, q) for p, q in windows if a < q and b > p]
            if not sub:
                return None
            return anchor - sub[0][0] if reverse else sub[-1][1] - anchor

        for i, (j, anchor) in enumerate(anchors):
            a, b = intervals[j]
            minimum = bound(play)
            if minimum is None:
                continue
            # An original segment endpoint already at the video edge cannot
            # supply arbitrary padding, but the label still constrains it.
            style = bound(r["target"]) if r["paired"] else None
            ideal = np.clip(style if style is not None else 0.5, 0.15, 2.2)
            samples.append((g["fold"], values[i], minimum + margin, ideal))
    return samples


def fit(samples, ridge=0.1, exclude=None):
    """Constrained ridge regression. Every observed action is a hard inequality."""
    from scipy.optimize import minimize, LinearConstraint

    selected = [s for s in samples if s[0] != exclude]
    x = np.stack([r[1] for r in selected])
    bound = np.array([r[2] for r in selected])
    y = np.array([r[3] for r in selected])
    k = x.shape[1]
    h = x.T @ x / len(x)
    h[np.diag_indices(k)] += np.r_[np.full(k - 1, ridge), 0.0]
    v = x.T @ y / len(x)
    # An unrestricted constant allowance establishes primal feasibility.
    w = np.zeros(k)
    w[-1] = max(bound) + 0.1
    result = minimize(
        lambda b: 0.5 * b @ h @ b - v @ b,
        w,
        jac=lambda b: h @ b - v,
        constraints=[LinearConstraint(x, bound, np.inf)],
        method="SLSQP",
        options=dict(ftol=1.0e-8, maxiter=500),
    )
    beta = result.x
    if (
        not result.success
        or not np.isfinite(beta).all()
        or np.min(x @ beta - bound) < -1.0e-5
    ):
        raise ValueError("Unresolved action constraint: " + result.message)
    beta[-1] += 1e-5
    return dict(
        weights=beta.tolist(),
        floor=0.35,
        samples=len(x),
        ridge=ridge,
        residual_min=float((x @ beta - bound).min()),
        mean_allowance=float(np.maximum(0.35, x @ beta).mean()),
    )
