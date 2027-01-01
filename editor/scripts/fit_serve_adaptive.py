"""Fit a human-style readout and a minimum-change weight update under action constraints."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from roundnet import serve_adaptive as bounds
from roundnet.intervals import sha256
from scripts import train_serve_protection as calibration


def code():
    return {
        **calibration.code(),
        Path(bounds.__file__).name: sha256(bounds.__file__),
        Path(__file__).name: sha256(__file__),
    }


def samples(games, side):
    # Reuse the same contact matching, lower bounds and paired-target masks.
    layout = []
    for g in games:
        r = dict(g["r"], **{side: bounds.design(g["r"], side)})
        layout.append(dict(g, r=r))
    return calibration.fit.observations(layout, side, True)


def safety_edit(x, residual, metric):
    """Project under a positive definite metric via the nonnegative dual.

    Minimize 1/2 * delta' metric delta subject to X delta >= residual.
    The intercept can always restore feasibility. Verify the original
    constraints, independently of the optimizer's termination criterion.
    """
    from scipy.linalg import cho_factor, cho_solve
    from scipy.optimize import minimize

    if (
        x.ndim != 2
        or x.shape[0] == 0
        or residual.shape != (len(x),)
        or x.shape[1] != len(metric)
        or metric.shape != (len(metric), len(metric))
        or np.any(x[:, -1] != 1)
        or not all(np.isfinite(v).all() for v in (x, residual, metric))
        or not np.allclose(metric, metric.T)
    ):
        raise ValueError("Ill-formed constrained readout")
    solve = cho_factor(metric, lower=True)
    outside = residual > -0.08
    delta = np.zeros(x.shape[1])
    if residual.max() <= 0:
        return delta, 0
    for _ in range(10):
        rows = x[outside]
        aim = residual[outside]
        w = cho_solve(solve, rows.T)
        gram = rows @ w
        # Normalize the constraint normals before optimization.
        scale = np.sqrt(np.diag(gram))
        q = gram / scale[:, None] / scale[None, :]
        y = aim / scale

        def f(alpha):
            z = q @ alpha
            return float(alpha @ (0.5 * z - y)), z - y

        result = minimize(
            f,
            np.zeros(len(rows)),
            method="L-BFGS-B",
            jac=True,
            bounds=[(0, None)] * len(rows),
            options=dict(maxiter=2000, ftol=1e-14, gtol=1e-9, maxls=64),
        )
        delta = w @ (result.x / scale)
        error = residual - x @ delta
        if not np.isfinite(delta).all():
            raise ValueError("Non-finite edit")
        if error.max() <= 0.0005:
            delta[-1] += max(0.0, float(error.max())) + 1e-6
            return delta, int((result.x > 1e-6).sum())
        if result.success and np.all(outside[error > 0.0005]):
            raise ValueError("Unable to meet hard constraints")
        outside |= error > -0.01
    raise ValueError("Safety projection did not converge")


def fit(rows, width, bandwidth, margin, exclude=None):
    data = [r for r in rows if r[0] != exclude]
    if not data:
        raise ValueError("No training observations")
    x = np.stack([r[1] for r in data]).astype("f8")
    floors = np.array([r[2] for r in data], dtype="f8") + margin
    style = np.array([r[4] for r in data], dtype=bool)
    targets = np.array([r[3] for r in data])[style]
    if not len(targets) or not np.isfinite(targets).all():
        raise ValueError("A human timing target is required")
    params = dict(
        seed=93015,
        width=width,
        bandwidth=bandwidth,
        margin=margin,
        mean=x.mean(0).tolist(),
        scale=np.maximum(x.std(0), 0.15).tolist(),
    )
    d = bounds.expand(x, params)
    z = d[style]
    # Robust ridge on corrected human edits. The style objective excludes
    # multi-serve highlights, but their safety constraints are still active.
    ridge = np.full(z.shape[1], 0.055 * len(z))
    ridge[-1] = 0.001
    ridge[x.shape[1] : -1] *= 2.5
    w = np.zeros(z.shape[1])
    for _ in range(8):
        weight = 1 / np.sqrt(1 + ((z @ w - targets) / 0.45) ** 2)
        normal = (z.T * weight) @ z + np.diag(ridge)
        w = np.linalg.solve(normal, z.T @ (weight * targets))
    # The metric penalizes movement on other training examples, plus a ridge
    # term. No test observations enter the covariance or the hard bounds.
    metric = (z.T @ z) / len(z) + 0.25 * np.eye(z.shape[1])
    delta, active = safety_edit(d, floors - d @ w, metric)
    slack = d @ (w + delta) - floors
    if min(slack) < -1e-7:
        raise ValueError("Uncovered training action")
    return dict(
        **params,
        base=w.tolist(),
        delta=delta.tolist(),
        before=float(np.linalg.norm(w)),
        change=float(np.linalg.norm(delta)),
        moved_seconds_rms=float(np.sqrt(np.mean((z @ delta) ** 2))),
        active=active,
        examples=len(data),
        styled=len(z),
        minimum_slack=float(np.min(slack)),
    )


def train(rows, config, exclude=None):
    return {edge: fit(data, exclude=exclude, **config) for edge, data in rows.items()}
