"""Cross-fitted formation, contact and end-of-play models for the unmarked source."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from roundnet import serve_detector as net, serve_sequence as seq, serve_pairs as pairs
from roundnet.intervals import read_json, sha256
from scripts import train_serve_precision as timing
from scripts import train_serve_outcomes as oc
from scripts.prepare_serve_editor import OUT
from scripts.score_fault_pairs import check_file


def implementation():
    return {
        **timing.code(),
        **oc.code(),
        **{
            Path(f).name: sha256(f)
            for f in (
                __file__,
                seq.__file__,
                pairs.__file__,
            )
        },
    }


def read_recipe(experiment, pilot):
    folder = experiment / "outcome-fit"
    p = folder / "recipe.json"
    check_file(p, read_json(folder / "complete.json")["recipe"])
    rec = read_json(p)
    check_file(OUT / "train.json", rec["train"])
    check_file(OUT / "blind.json", rec["blind"])
    if (
        rec["code"] != oc.code()
        or rec["smoke"]
        or rec["epochs"] != oc.EPOCHS
        or rec["seeds"] != list(oc.SEEDS.values())
        or rec["outputs"] != list(oc.outcome.OUTPUTS)
    ):
        raise ValueError("Incompatible outcome models")
    fold_ids = {
        g["source_id"]: g["fold"] for g in read_json(OUT / "train.json")["games"]
    }
    if fold_ids != rec["folds"]:
        raise ValueError("Inconsistent outcome split")
    fits = {}
    for fold in sorted(set(fold_ids.values())) + ["all"]:
        for scale, seed in oc.SEEDS.items():
            dest = folder / f"outcome-{fold}-{seed}.pt"
            item = read_json(dest.with_suffix(".json"))
            check_file(dest, item["weights"])
            if (
                item["test"] != [s for s, k in fold_ids.items() if k == fold]
                or item["train"] != [s for s, k in fold_ids.items() if k != fold]
                or item["scale"] != scale
                or item["seed"] != seed
            ):
                raise ValueError("Invalid outcome model fold")
            fits[fold, scale] = dest
    return rec, fits


def load_model(path, device, scale):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if weights["scale"] != scale:
        raise ValueError("Unexpected pose resolution")
    model = oc.outcome.Outcome(weights["dims"]).to(device)
    model.load_state_dict(weights["state"])
    return model.eval()


def evidence(row, cache, expected, device):
    raw = {}
    for scale, directory in oc.phase.DIRS.items():
        root = cache / directory
        g = oc.phase.base.load(row, root)
        if (
            g["scale"] != scale
            or g["cache_sha256"] != expected[str(scale)]
            or not g["audio"]
        ):
            raise ValueError("Mismatched proposal evidence")
        if scale == 2:
            with np.load(root / (row["source_id"] + ".npz"), allow_pickle=False) as z:
                pose = z["pose"]
        raw[scale] = torch.from_numpy(net.features(g["streams"], "joint")).to(device)
    if any(len(a) != len(pose) for a in raw.values()):
        raise ValueError("Inconsistent recording lengths")
    return raw, pose


def trace(x, streams, pose, models):
    if len(x["cue"]) != len(pose):
        raise ValueError("Wrong feature clock")
    indices = seq.anchors(x)
    links = seq.candidate_links(x, indices, pose)
    probs = np.mean(
        [oc.outcome.infer(models[k], streams[k], indices) for k in oc.SEEDS], axis=0
    )
    return indices, probs, links


def calibration_rows(g):
    # Only these training-only targets use source observations.
    indices, z, links = g["evidence"]
    features = seq.features(g["x"], indices, z, links)
    row = g["row"]
    t = np.array(row["contacts"])
    delta = np.abs((indices[:, None] + 0.5) / 10 - t[None, :])
    mid = np.argmin(delta, axis=1)
    distance = delta.min(1)
    fault = np.asarray([any(a <= u <= b for a, b in row["faults"]) for u in t])
    valid = np.array(
        [not any(a <= u <= b for a, b in row["uncertain_attempts"]) for u in t]
    )
    sure = np.array(
        [
            not any(a - 0.6 <= (i + 0.5) / 10 <= b + 0.6 for a, b in row["ambiguous"])
            for i in indices
        ],
        dtype=bool,
    )
    keep = (distance <= 0.80) & valid[mid]
    control = (distance > 1.5) & sure
    return {
        k: (x[keep | control], keep[keep | control])
        if k == "attack"
        else (x[keep], fault[mid[keep]])
        for k, x in features.items()
    }


def fit(x, y, penalty):
    from scipy.optimize import minimize
    from scipy.special import expit

    center = x.mean(0, dtype="f8")
    scale = np.maximum(x.std(0, dtype="f8"), 0.025)
    f = np.column_stack([np.clip((x - center) / scale, -5, 5), np.ones(len(x))])
    ridge = np.r_[np.full(x.shape[1], penalty), 0.0]

    def loss(w):
        z = f @ w
        return (np.logaddexp(0, z) - z * y).sum() + 0.5 * (
            (w**2) * ridge
        ).sum(), f.T @ (expit(z) - y) + w * ridge

    result = minimize(
        loss,
        np.zeros(f.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1e-11, maxiter=600),
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Readout did not converge")
    return dict(
        center=center.tolist(),
        scale=scale.tolist(),
        weights=result.x[:-1].tolist(),
        bias=float(result.x[-1]),
        penalty=penalty,
        training=len(x),
        positive=int(y.sum()),
    )


def stack(data, penalty=9):
    grouped = [calibration_rows(g) for g in data]
    final = {}
    metrics = {}
    for key in ("attack", "repeat", "local"):
        x = np.vstack([r[key][0] for r in grouped])
        y = np.concatenate([r[key][1] for r in grouped])
        folds = np.concatenate(
            [np.full(len(r[key][0]), g["fold"]) for r, g in zip(grouped, data)]
        )
        final[key] = fit(x, y, penalty)
        p = np.zeros(len(y), dtype="f8")
        for fold in sorted(set(folds)):
            train = folds != fold
            model = fit(x[train], y[train], penalty)
            p[~train] = seq.sigmoid(seq.infer_readout(model, x[~train]))
            for g in data:
                if g["fold"] == fold:
                    g.setdefault("readout", {})[key] = model
        metrics[key] = classification(y, p)
    for g in data:
        g["cand"] = seq.proposals(g["x"], *g["evidence"], g["readout"])
    return final, metrics


def classification(y, p):
    positive = p >= 0.5
    return dict(
        n=len(y),
        positives=int(np.sum(y)),
        matched=int(np.sum(positive & y)),
        alarms=int(positive.sum()),
        accuracy=float(np.mean(y == positive)),
        cross_entropy=float(
            -np.mean(
                np.where(
                    y, np.log(np.maximum(p, 1e-9)), np.log(np.maximum(1 - p, 1e-9))
                )
            )
        ),
    )


def data(experiment, cache, pilot, store=None):
    device = oc.phase.base.setup()
    recipe, paths = read_recipe(experiment, pilot)
    games, align = timing.get_games(experiment, pilot)
    if store:
        store.mkdir(parents=True, exist_ok=True)
    # Select the fold-specific network before reading each recording.
    for fold in sorted({g["fold"] for g in games}):
        models = {k: load_model(paths[fold, k], device, k) for k in oc.SEEDS}
        for g in games:
            if g["fold"] != fold:
                continue
            s = g["sid"]
            if align["folds"][s] != recipe["folds"][s]:
                raise ValueError("Inconsistent fold assignments")
            expected = {str(k): recipe["cache"][d][s] for k, d in oc.phase.DIRS.items()}
            streams, pose = evidence(g["row"], cache, expected, device)
            g["evidence"] = trace(g["x"], streams, pose, models)
            if store:
                i, z, a = g["evidence"]
                np.savez_compressed(store / (s + ".npz"), indices=i, z=z, links=a)
        print("Development", fold, flush=True)
    return games, paths
