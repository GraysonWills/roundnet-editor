"""Fit a human editing style, then tilt its weights against early exits and late starts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from roundnet import (
    serve_adaptive as basis,
    serve_quantile as q,
    serve_decisions as dec,
)
from roundnet.intervals import read_json, sha256
from roundnet.point_editor import span, subtract
from scripts import train_serve_local as local
from scripts.prepare_serve_editor import OUT, write
from scripts.score_fault_pairs import check_file
from scripts.score_serve_editor import compare, pooled_overlap

fit = local.original.fit


def code():
    return {
        **local.code(),
        Path(__file__).name: sha256(__file__),
        Path(q.__file__).name: sha256(q.__file__),
    }


def policies():
    a = local.trials()["focus_style"]["policy"]
    source = {
        "brief": dict(
            policy=dict(
                a,
                lead=1.62,
                minimum=1.87,
                response=0.10,
                follow=0.39,
                tail=-0.33,
                upper=-0.11,
            )
        ),
        "standard": dict(
            policy=dict(
                a,
                lead=1.94,
                minimum=2.03,
                response=0.14,
                follow=0.69,
                tail=-0.18,
                upper=-0.10,
            )
        ),
        "court": dict(
            policy=dict(
                a,
                lead=1.79,
                minimum=1.97,
                response=0.12,
                follow=0.57,
                tail=-0.15,
                upper=-0.03,
            )
        ),
        "late": dict(
            policy=dict(
                a,
                lead=1.81,
                minimum=2.0,
                response=0.14,
                follow=0.68,
                tail=-0.04,
                upper=0.00,
            ),
            reach=[0.22, 9, 8],
        ),
        "margin": dict(
            policy=dict(
                a,
                lead=1.92,
                minimum=2.15,
                response=0.26,
                follow=0.92,
                tail=0.14,
                upper=0.08,
            ),
            reach=[-0.18, 12, 10],
        ),
        "wide": dict(
            policy=dict(
                a,
                lead=1.98,
                minimum=2.18,
                response=0.48,
                follow=1.05,
                tail=0.27,
                upper=0.16,
                post=0.22,
            ),
            reach=[-0.4, 14, 14],
        ),
    }

    # Independent visual confirmation of an obstructed court and a
    # second estimate of late action are alternatives to uniform padding.
    for key in ("court", "standard", "margin"):
        for j, reach in enumerate(([0.5, 11, 9], [0.1, 12, 11], [-0.45, 12, 13])):
            source[f"context_{key}_{j}"] = dict(
                source[key], contextual=True, reach=reach
            )
    return source


def grid():
    return [
        dict(quantile=qv, ridge=r, margin=0.15, width=256, left=a, right=b)
        for qv, r, a, b in (
            (0.94, 0.03, 0.12, 0.12),
            (0.975, 0.06, 0.16, 0.22),
            (0.99, 0.12, 0.27, 0.32),
            (0.995, 0.18, 0.38, 0.47),
            (0.997, 0.18, 0.37, 0.63),
            (0.998, 0.12, 0.27, 0.67),
            (0.999, 0.12, 0.18, 0.43),
            (0.999, 0.12, 0.25, 0.53),
            (0.999, 0.12, 0.33, 0.63),
            (0.999, 0.12, 0.55, 0.78),
        )
    ]


def observations(games):
    result = {}
    for side in ("left", "right"):
        rows = []
        for g in games:
            r = g["r"]
            z = q.design(g["x"], r, side)
            g.setdefault("design", {})[side] = z
            rows.extend(
                fit.calibration.fit.observations(
                    [dict(g, r=dict(r, **{side: z}))], side, True
                )
            )
        result[side] = rows
    return result


def tilt(d, y, base, quantile, ridge):
    """Huber-smoothed quantile loss on the obligatory window, with shrinkage to style."""
    from scipy.optimize import minimize

    if not 0.5 < quantile < 1 or ridge <= 0:
        raise ValueError("Invalid quantile penalty")
    reg = np.full(d.shape[1], ridge)
    reg[-1] = 0

    # Train on the regularized linear part. Reserve the Fourier expansion
    # for the final correction so rare constraints do not stretch every clip.
    def cost(change):
        diff = d @ (base + change) - y
        mag = np.sqrt(diff * diff + 0.03**2)
        loss = 0.5 * mag + (0.5 - quantile) * diff
        grad = 0.5 * (diff / mag) + (0.5 - quantile)
        return float(loss.mean() + 0.5 * change @ (reg * change)), d.T @ grad / len(
            diff
        ) + reg * change

    res = minimize(
        cost,
        np.zeros_like(base),
        method="L-BFGS-B",
        jac=True,
        options=dict(ftol=1e-12, gtol=1e-8, maxiter=1200, maxls=50),
    )
    if not res.success or not np.isfinite(res.x).all():
        raise ValueError("Timing tilt failed " + res.message)
    return res.x


def solve(samples, quantile, ridge, margin, width, scale, held=None):
    rows = [r for r in samples if r[0] != held]
    x = np.stack([r[1] for r in rows]).astype("f8")
    style = np.array([r[4] for r in rows], bool)
    y = np.asarray([r[3] for r in rows])[style]
    floor = np.asarray([r[2] for r in rows])
    if not len(y) or not np.isfinite(y).all() or not np.isfinite(floor).all():
        raise ValueError("Need finite reference and action timings")
    params = dict(
        mean=x.mean(0).tolist(),
        scale=np.maximum(x.std(0), 0.16).tolist(),
        seed=73301,
        bandwidth=2.6,
        width=width,
        quantile=quantile,
        ridge=ridge,
        margin=margin,
    )
    f = basis.expand(x, params)
    short = np.r_[np.arange(x.shape[1]), f.shape[1] - 1]
    d = f[:, short]
    z = d[style]
    reg = np.eye(z.shape[1]) * 0.08 * len(z)
    reg[-1, -1] = 1e-5
    base = np.zeros(f.shape[1])
    change = np.zeros_like(base)
    w = np.zeros(z.shape[1])
    for _ in range(9):
        weights = 1 / np.sqrt(1 + ((z @ w - y) / 0.48) ** 2)
        w = np.linalg.solve((z.T * weights) @ z + reg, z.T @ (weights * y))
    base[short] = w
    change[short] = scale * tilt(d, floor, w, quantile, ridge)
    # The quantile is an estimate. Project the remaining exceptions onto a
    # feasible half-space for each action with an explicit margin.
    metric = f.T @ f / len(f) + np.eye(f.shape[1]) * 0.22
    lift, n = fit.safety_edit(f, floor + margin - f @ (base + change), metric)
    slack = f @ (base + change + lift) - floor - margin
    if np.min(slack) < -1e-7:
        raise ValueError("Action constraint not met")
    return dict(
        **params,
        style=base.tolist(),
        change=change.tolist(),
        projection=lift.tolist(),
        examples=len(x),
        paired=int(style.sum()),
        active=n,
        slack=float(slack.min()),
        changed_rms=float(np.sqrt(np.mean((f @ change) ** 2))),
        projection_rms=float(np.sqrt(np.mean((f @ lift) ** 2))),
    )


def train_pair(rows, options, held=None):
    params = {k: v for k, v in options.items() if k not in rows}
    return {
        s: solve(data, **params, scale=options[s], held=held)
        for s, data in rows.items()
    }


def predictions(games, weights, level):
    return {
        g["sid"]: {s: q.predict(z, weights[s], level) for s, z in g["design"].items()}
        for g in games
    }


def inspect_training(games):
    data = read_json(OUT / "quantile-inspection.json")
    check_file(OUT / "train.json", data["training"])
    index = {g["sid"]: g for g in games}
    for row in data["cases"]:
        g = index[row["source_id"]]
        t = row["contact"]
        start, b = g["row"]["play"][g["row"]["contacts"].index(t)]
        hand = row["approx_last_motion"] + 0.4
        if (
            abs(b - row["original_end"]) > 1e-5
            or not start <= t <= hand - 0.4 <= b - 0.4
        ):
            raise ValueError("Unexpected development window")
        g.setdefault("last", {})[t] = hand


def assess(games, pred, setting):
    lost = contacts = missing = attempts = 0
    pre = after = standard = inspected = 0
    leading = trailing = 0.0
    seconds = 0.0
    paired = []
    missed = set()
    for g in games:
        row = g["row"]
        mask = q.bits(g["x"], g["r"], pred[g["sid"]], setting) or g["full"]
        missing += (g["safety"] & ~mask).bit_count()
        duration = row["video_duration"]
        cuts = dec.spans(mask, g["n"], duration)
        for t, a, b in fit.calibration.fit.previous.learnable(row):
            attempts += 1
            contacts += int(not any(u <= t < v for u, v in cuts))
            loss = span(subtract([(a, b)], cuts))
            seconds += loss
            start = span(subtract([(a, t)], cuts))
            end = span(subtract([(t, b)], cuts))
            leading += start
            trailing += end
            pre += int(start > 1e-6)
            after += int(end > 1e-6)
            standard += int(span(subtract([(t - 1.25, b)], cuts)) > 1e-6)
            observed = g.get("last", {}).get(t, b)
            inspected += int(span(subtract([(t - 1.25, observed)], cuts)) > 1e-6)
            if loss > 1e-6:
                missed.add(g["sid"])
                lost += 1
        if g["paired"]:

            def doc(spans):
                return dict(
                    duration=duration,
                    source_sha256=row["source_sha256"],
                    kept=[dict(start=a, end=b) for a, b in spans],
                )

            paired.append(compare(doc(row["target"]), doc(cuts)))
    return dict(
        contacts_lost=contacts,
        starts_lost=pre,
        endings_lost=after,
        standard_lost=standard,
        inspected_lost=inspected,
        leading_seconds=round(leading, 4),
        trailing_seconds=round(trailing, 4),
        windows_lost=lost,
        games_lost=len(missed),
        lost_seconds=round(seconds, 4),
        attempts=attempts,
        missing_with_margin=missing / 10,
        paired=pooled_overlap(paired),
    )


def variants(lock):
    a, b = lock["selected"]["coverage"], lock["selected"]["agreement"]
    return {
        "quantile": (a, 2),
        "quantile_soft": (a, 1),
        "quantile_plain": (a, 0),
        "quantile_close": (b, 2),
        "quantile_play": (lock["selected"]["play"], 2),
        "quantile_play_plain": (lock["selected"]["play"], 0),
        "quantile_close_plain": (b, 0),
    }


def choose(trials):
    eligible = [t for t in trials if not t["fit"]["missing_with_margin"]]
    if not eligible:
        raise ValueError("No feasible conditional edits")

    def agreement(t):
        r = t["fit"]["paired"]
        return 0.7 * r["kept_time_iou"] + 0.15 * (
            r["clip_precision"] + r["clip_recall"]
        )

    def rank(t):
        v = t["withheld"]
        return (
            v["contacts_lost"],
            v["standard_lost"],
            v["windows_lost"],
            round(v["lost_seconds"], 2),
            -agreement(t),
        )

    first = min(eligible, key=rank)
    # A second estimate trades the frequency of late/early boundaries against
    # overlap while still observing every calibration margin.
    valid = [r for r in eligible if r["withheld"]["contacts_lost"] == 0]
    close = max(
        valid or eligible,
        key=lambda t: agreement(t) - t["withheld"]["lost_seconds"] / 500,
    )
    # The additional audit can be optimistic. Preserve both original
    # rankings and separate this supplemental model from those settings.
    play = min(
        eligible,
        key=lambda t: (
            t["withheld"]["contacts_lost"],
            t["withheld"]["inspected_lost"],
            -agreement(t) + t["withheld"]["lost_seconds"] / 500,
        ),
    )
    return {"coverage": first, "agreement": close, "play": play}


def main(root, destination, pilot=False):
    if OUT.name != "serve-editor-v7" or (destination / "lock.json").exists():
        raise ValueError("Expected unused field development destination")
    prior = root / "local/lock.json"
    previous = read_json(prior)
    check_file(OUT / "train.json", previous["training"])
    check_file(OUT / "blind.json", previous["blind"])
    if previous["implementation"] != local.code():
        raise ValueError("Different parent model")
    games, _ = fit.calibration.fit.development(root)
    inspect_training(games)
    rows = observations(games)
    folds = sorted(set(g["fold"] for g in games))
    trials = []
    for i, opt in enumerate(grid()):
        full = predictions(games, train_pair(rows, opt), 2)
        held = {}
        for k in folds:
            subset = [g for g in games if g["fold"] == k]
            held.update(predictions(subset, train_pair(rows, opt, k), 2))
        for name, setting in policies().items():
            a = assess(games, full, setting)
            b = assess(games, held, setting)
            print(
                "Fit",
                i,
                name,
                round(a["paired"]["kept_time_iou"], 4),
                round(a["paired"]["clip_recall"], 4),
                a["missing_with_margin"],
                "withheld",
                b["contacts_lost"],
                b["windows_lost"],
                b["standard_lost"],
                b["endings_lost"],
                b["inspected_lost"],
                b["lost_seconds"],
                round(b["paired"]["kept_time_iou"], 4),
                flush=True,
            )
            trials.append(dict(option=i, policy=name, fit=a, withheld=b))
    selected = {}
    for k, t in choose(trials).items():
        opt = grid()[t["option"]]
        print("Selected", k, t["option"], t["policy"], flush=True)
        selected[k] = dict(
            weights=train_pair(rows, opt), recipe=opt, setting=policies()[t["policy"]]
        )
    ablation = {}
    for mode, (cfg, level) in variants(dict(selected=selected)).items():
        a = assess(games, predictions(games, cfg["weights"], level), cfg["setting"])
        local.display(mode, a)
        ablation[mode] = a
    if pilot:
        return
    dev = destination / "development.json"
    write(
        dev,
        dict(
            scope="Development data only. Withheld means that one fold was omitted from timing calibration. Earlier stacking, feature design and selection still use the development set.",
            trials=trials,
            results=ablation,
        ),
    )
    write(
        destination / "lock.json",
        dict(
            created=datetime.now(timezone.utc).isoformat(),
            training=previous["training"],
            blind=previous["blind"],
            local=sha256(prior),
            implementation=code(),
            selected=selected,
            development=sha256(dev),
            plan=sha256(OUT / "quantile-plan.json"),
            inspection=sha256(OUT / "quantile-inspection.json"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--pilot", action="store_true")
    main(**vars(p.parse_args()))
