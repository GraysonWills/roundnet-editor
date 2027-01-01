"""Fit contact-relative starts and ends with hard bounds on supervised actions."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from roundnet import serve_protection as protect, serve_decisions as dec
from roundnet.intervals import read_json, sha256
from scripts import train_serve_context as context, train_serve_sequence as previous
from scripts.prepare_serve_editor import OUT
from scripts.score_fault_pairs import check_file


def code():
    return {
        **previous.code(),
        **context.code(),
        Path(protect.__file__).name: sha256(protect.__file__),
        Path(__file__).name: sha256(__file__),
    }


def context_folds(folder):
    path = folder / "recipe.json"
    marker = read_json(folder / "complete.json")
    check_file(path, marker["recipe"])
    check_file(folder / "blocked.npz", marker["blocked"])
    recipe = read_json(path)
    check_file(OUT / "train.json", recipe["train"])
    check_file(OUT / "blind.json", recipe["blind"])
    rows = read_json(OUT / "train.json")["games"]
    if (
        recipe["smoke"]
        or recipe["code"] != context.code()
        or recipe["epochs"] != context.EPOCHS
        or recipe["seed"] != context.SEED
        or recipe["outputs"] != list(context.phase.OUTPUTS)
        or recipe["folds"] != {r["source_id"]: r["fold"] for r in rows}
    ):
        raise ValueError("Mismatched independent context fit")
    files = {}
    scores = {}
    for fold in sorted(set(recipe["folds"].values())) + ["all"]:
        file = folder / f"context-{fold}-{context.SEED}.pt"
        r = context.verify(file, recipe, fold)
        files[fold] = file
        if r["test"]:
            with np.load(file.with_suffix(".npz"), allow_pickle=False) as z:
                if set(z.files) != set(r["test"]):
                    raise ValueError("Wrong held-out recordings")
                for s in r["test"]:
                    scores[s] = z[s]
    with np.load(folder / "blocked.npz", allow_pickle=False) as z:
        if set(z.files) != set(scores):
            raise ValueError("Mismatched visibility recordings")
        rows = {sid: (v, z[sid]) for sid, v in scores.items()}
    return rows, files["all"], recipe


def development(experiment, pilot=False, refresh=False, cache=None):
    fit = previous.fit
    folder = experiment / ("pilot-pairs" if pilot else "seq-dev")
    if refresh or not folder.exists():
        if cache is None:
            raise ValueError("Supply the original feature location")
        games, _ = fit.data(experiment, cache, pilot, folder if pilot else None)
    else:
        games, _ = fit.timing.get_games(experiment, pilot)
        for g in games:
            with np.load(folder / (g["sid"] + ".npz"), allow_pickle=False) as f:
                g["evidence"] = f["indices"], f["z"], f["links"]
    previous.repair.corrected(games)
    models, metrics = fit.stack(games)
    if not pilot:
        lock = read_json(experiment / "sequence/lock.json")
        if (
            lock["models"] != models
            or lock["classification"] != metrics
            or lock["code"] != previous.code()
            or lock["held_out"] != {g["sid"]: g["fold"] for g in games}
        ):
            raise ValueError("Cross-fitted sequence proposals changed")
    data, file, recipe = context_folds(experiment / "context-fit")
    check_file(
        experiment / "phase-fit/recipe.json",
        read_json(experiment / "phase-fit/complete.json")["recipe"],
    )
    if (
        read_json(experiment / "phase-fit/recipe.json")["cache"]["detailed"]
        != recipe["cache"]
    ):
        raise ValueError(
            "Context model must reuse the same visual and acoustic evidence"
        )
    for g in games:
        sid = g["sid"]
        x = protect.signals(g["x"], *data[sid])
        g["x"] = x
        g["r"] = protect.basis(x, g["cand"])
        confirmed = list(previous.learnable(g["row"]))
        # Original legacy windows can begin earlier than the standard 1.25 s.
        # Apply the stricter of the two here, without changing the edit target.
        play = [(min(a, t - 1.25), b) for t, a, b in confirmed]
        g.update(
            confirmed=dec.window_bits(play, g["n"]),
            safety=dec.window_bits(play, g["n"], 0.15),
            standard=dec.window_bits(
                [(t - 1.25, b) for t, _, b in confirmed], g["n"], 0.1
            ),
        )
    return games, file


def observations(games, side, legacy):
    """Use only defensible contact matches. The guard must cover all others."""
    out = []
    for g in games:
        row, r = g["row"], g["r"]
        if not len(r["center"]):
            continue
        used = set()
        for t, a, b in previous.learnable(row):
            j = int(np.argmin(abs(r["center"] - t)))
            if abs(r["center"][j] - t) > 1.0:
                continue
            if j in used:
                raise ValueError("Two supervised actions at one proposal")
            used.add(j)
            start, end = next((u, v) for u, v in row["target"] if u <= t < v)
            # Suppress the style loss when one human segment spans several
            # attempts. Every reliable action still constrains the safety fit.
            paired = (
                row["paired"] and sum(start <= q < end for q in row["contacts"]) == 1
            )
            if side == "left":
                bound = min(a, t - 1.25) if legacy else t - 1.25
                ref = r["center"][j] - r["setup"][j]
                floor = ref - bound
                target = ref - max(t - 5.4, start)
            elif side == "right":
                ref = r["peak"][j] + r["anchor"][j]
                floor = b - ref
                target = end - ref
            else:
                raise ValueError("Unknown edge")
            out.append((g["fold"], r[side][j], floor, target, paired))
    return out


def train(samples, ridge, margin, exclude=None):
    """Constrained regression with robust loss on human timestamps.

    The intercept is an unpenalized allowance. No stratum, recording ID or
    target time is retained in the learned readout.
    """
    from scipy.optimize import LinearConstraint, minimize

    rows = [s for s in samples if s[0] != exclude]
    x = np.stack([v[1] for v in rows])
    y = np.array([v[3] for v in rows])
    scale = np.asarray([v[4] for v in rows], dtype=float)
    scale /= scale.sum()
    lower = np.array([v[2] for v in rows]) + (margin or 0)
    w = np.zeros(x.shape[1])
    ridge_vector = np.r_[np.full(len(w) - 1, ridge), 0.0]
    constraints = []
    if margin is not None:
        w[-1] = max(lower) + 0.05
        constraints = [LinearConstraint(x, lower, np.inf)]

    def objective(w):
        diff = x @ w - y
        cost = np.sqrt(0.25 + diff**2)
        reg = ridge_vector * w
        return float(cost @ scale + 0.5 * reg @ w), x.T @ (diff * scale / cost) + reg

    options = dict(ftol=1.0e-8, maxiter=600)
    result = minimize(
        objective, w, jac=True, method="SLSQP", constraints=constraints, options=options
    )
    w = result.x
    if (
        not result.success
        or not np.isfinite(w).all()
        or (constraints and np.min(x @ w - lower) < -1e-5)
    ):
        raise ValueError("Failed edge optimization " + result.message)
    w[-1] += 0.00001
    return dict(
        weights=w.tolist(),
        ridge=ridge,
        margin=margin,
        examples=len(y),
        styled=sum(int(s[4]) for s in rows),
        min_residual=float(np.min(x @ w - lower)),
    )


def both(games, legacy, ridge, margin, exclude=None):
    return {
        side: train(observations(games, side, legacy), ridge, margin, exclude)
        for side in ("left", "right")
    }
