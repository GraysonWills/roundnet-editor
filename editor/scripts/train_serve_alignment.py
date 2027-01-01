"""Cross-fit learned timing on out-of-fold detector, editor, phase and sound scores."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from roundnet import serve_alignment as align
from roundnet import serve_decisions as dec
from roundnet.intervals import read_json, sha256
from scripts import train_serve_phases as phase
from scripts import train_serve_fusion as fusion
from scripts.calibrate_serve_editor import GATE
from scripts.prepare_serve_editor import OUT, write
from scripts.score_fault_pairs import check_file

MODELS = {
    48711: dict(width=40, layers=[1, 2, 4, 8, 16], epochs=16),
    48712: dict(width=48, layers=[1, 2, 4, 8, 16, 32], epochs=19),
    48713: dict(width=40, layers=[1, 2, 3, 6, 10, 15, 25], epochs=14),
}


def implementation():
    return {
        **phase.implementation(),
        **fusion.code(),
        Path(align.__file__).name: sha256(align.__file__),
        Path(__file__).name: sha256(__file__),
    }


def phase_scores(folder, rows):
    p = folder / "recipe.json"
    check_file(p, read_json(folder / "complete.json")["recipe"])
    recipe = read_json(p)
    check_file(OUT / "train.json", recipe["train"])
    check_file(OUT / "blind.json", recipe["blind"])
    if (
        recipe["smoke"]
        or recipe["code"] != phase.implementation()
        or recipe["seeds"] != list(phase.SEEDS.values())
        or recipe["epochs"] != phase.EPOCHS
    ):
        raise ValueError("Expected completed matching phase models")
    by_id = {g["source_id"]: [] for g in rows}
    for fold in sorted({g["fold"] for g in rows}):
        test = {g["source_id"] for g in rows if g["fold"] == fold}
        for scale, seed in phase.SEEDS.items():
            path = folder / f"phase-{fold}-{seed}.npz"
            r = read_json(path.with_suffix(".json"))
            check_file(path, r["scores"])
            if (
                set(r["test"]) != test
                or set(r["train"]) != set(by_id) - test
                or r["scale"] != scale
            ):
                raise ValueError("Imprecise phase partition")
            with np.load(path, allow_pickle=False) as scores:
                if set(scores.files) != test:
                    raise ValueError("Change in the validation set")
                for sid in test:
                    by_id[sid].append(scores[sid])
    return by_id


def train_data(experiment, pilot):
    rows = read_json(OUT / "train.json")["games"]
    proof = None
    if pilot:
        folders = [experiment / "fit-standard"]
        gate = dict(confidence_gate=GATE)
        i = 2
    else:
        model = experiment / "checkpoint"
        _, choice, lock = fusion.open_model(model)
        check_file(OUT / "train.json", lock["training"])
        check_file(OUT / "blind.json", lock["blind"])
        proof = sha256(model / "lock.json")
        folders = [experiment / f["folder"] for f in choice["inputs"]]
        for f, path in zip(choice["inputs"], folders):
            check_file(path / "recipe.json", f["sha256"])
        gate, strength, _ = fusion.variants(choice)["court"]
        i = fusion.STRENGTHS.index(strength)
    raw = fusion.out_of_fold(folders, rows)
    acoustic = fusion.acoustic_scores(experiment / "impact-fit", rows)
    phases = phase_scores(experiment / "phase-fit", rows)
    data = {}
    for row in rows:
        sid = row["source_id"]
        score = dec.editorial_score(raw[sid]["editor"][i])
        data[sid] = dict(
            row=row,
            raw=raw[sid],
            impact=acoustic[sid],
            phases=phases[sid],
            fold=row["fold"],
            decline=dec.unreliable(score, gate),
        )
    return data, proof


def fit(data, folds, folder, fold, seed, device):
    f = folder / f"align-{fold}-{seed}.pt"
    test = [s for s, k in folds.items() if k == fold]
    train = [s for s in data if s not in test]
    if f.with_suffix(".json").exists():
        r = read_json(f.with_suffix(".json"))
        check_file(f, r["weights"])
        if test:
            check_file(f.with_suffix(".npz"), r["scores"])
        if r["train"] != train or r["test"] != test:
            raise ValueError("Moved games between folds")
        return
    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    args = dict(MODELS[seed], dim=data[train[0]][0].shape[-1])
    epochs = args.pop("epochs")
    model = align.Alignment(**args).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0016, weight_decay=0.07)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=0.00012
    )
    losses = []
    for _ in range(epochs):
        losses.append(phase.epoch(model, [data[s] for s in train], opt, rng, device))
        sched.step()
    if not np.isfinite(losses).all():
        raise ValueError("Unstable alignment training")
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(dict(kwargs=args, state=state), f)
    if test:
        np.savez_compressed(
            f.with_suffix(".npz"), **{s: align.infer(model, data[s][0]) for s in test}
        )
    seconds = time.perf_counter() - started
    write(
        f.with_suffix(".json"),
        dict(
            train=train,
            test=test,
            weights=sha256(f),
            scores=sha256(f.with_suffix(".npz")) if test else None,
            seed=seed,
            fold=fold,
            losses=losses,
            seconds=seconds,
        ),
    )
    print(f.stem, round(losses[-1], 5), round(seconds, 2), "s", flush=True)


def run(experiment, folder, pilot):
    device = phase.base.setup()
    games, proof = train_data(experiment, pilot)
    data, folds = {}, {}
    for sid, row in games.items():
        if row["decline"]:
            continue
        x = align.inputs(row["raw"], row["impact"], row["phases"])
        labels = align.targets(row["row"], len(x))
        data[sid] = (
            torch.from_numpy(x).to(device),
            torch.from_numpy(labels).to(device),
        )
        folds[sid] = row["fold"]
    recipe = dict(
        pilot=pilot,
        base=proof,
        train=sha256(OUT / "train.json"),
        blind=sha256(OUT / "blind.json"),
        code=implementation(),
        seeds=list(MODELS),
        phase=sha256(experiment / "phase-fit/recipe.json"),
        impact=sha256(experiment / "impact-fit/recipe.json"),
        declined=[s for s in games if s not in folds],
        folds=folds,
        outputs=list(align.OUTPUTS),
        torch=str(torch.__version__),
        device=device,
    )
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / "recipe.json"
    if p.exists() and read_json(p) != recipe:
        raise ValueError("Use a fresh alignment directory")
    write(p, recipe)
    print(
        "Training timing readout on",
        len(data),
        "recordings. Declined",
        recipe["declined"],
        flush=True,
    )
    for fold in sorted(set(folds.values())) + ([] if pilot else ["all"]):
        for seed in MODELS:
            fit(data, folds, folder, fold, seed, device)
    write(folder / "complete.json", dict(recipe=sha256(p)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
