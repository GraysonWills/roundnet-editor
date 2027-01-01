"""Train a supplemental microphone model on the locked training split only."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from roundnet import serve_impacts as hit, serve_detector as net, serve_evidence as ev
from roundnet.intervals import read_json, sha256
from scripts import train_serve_editor as base
from scripts.prepare_serve_editor import OUT, write
from scripts.score_fault_pairs import check_file


SEEDS = (31596, 31597)


def implementation():
    return {
        Path(k).name: sha256(k)
        for k in (__file__, hit.__file__, net.__file__, ev.__file__, base.__file__)
    }


def fold_train(games, folds, seed, fold, folder, epochs, device):
    name = f"impact-{fold}-{seed}"
    path = folder / (name + ".pt")
    record = path.with_suffix(".json")
    test = [s for s, k in folds.items() if k == fold]
    train = [s for s in games if s not in test]
    if record.exists():
        r = read_json(record)
        check_file(path, r["weights"])
        if test:
            check_file(path.with_suffix(".npz"), r["scores"])
        if r["train"] != train or r["test"] != test:
            raise ValueError("Fold mismatch")
        return
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    t = time.perf_counter()
    width = games[train[0]][0].shape[-1]
    model = hit.Impact(width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0019, weight_decay=0.04)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=0.00015
    )
    losses = []
    for _ in range(epochs):
        losses.append(
            base.train_epoch(model, [games[k] for k in train], opt, rng, device)
        )
        sched.step()
    if not np.isfinite(losses).all():
        raise ValueError("Unstable impact fit")
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(dict(state=state, inputs=width), path)
    if test:
        scores = {s: hit.infer(model, games[s][0]) for s in test}
        np.savez_compressed(path.with_suffix(".npz"), **scores)
    elapsed = time.perf_counter() - t
    write(
        record,
        dict(
            train=train,
            test=test,
            seed=seed,
            fold=fold,
            losses=losses,
            seconds=elapsed,
            weights=sha256(path),
            scores=sha256(path.with_suffix(".npz")) if test else None,
        ),
    )
    print(name, round(losses[-1], 5), round(elapsed, 2), "s", flush=True)


def main(cache, folder, smoke):
    device = base.setup()
    rows = read_json(OUT / "train.json")["games"]
    base.verify_split(
        rows,
        read_json(OUT / "blind.json")["games"],
        read_json(OUT / "catalog.json")["games"],
    )
    games, folds, inputs = {}, {}, {}
    for r in rows[:3] if smoke else rows:
        sid = r["source_id"]
        path = cache / (sid + ".npz")
        inputs[sid] = sha256(path)
        x, dur, present = hit.load_sound(path, r)
        if not present or abs(dur - r["video_duration"]) > 0.005:
            raise ValueError("Expected recorded sound on source clock")
        y = hit.target(r, len(x))
        games[sid] = (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device))
        folds[sid] = r["fold"]
        print("loaded", sid, flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    recipe = dict(
        cache=inputs,
        seeds=list(SEEDS),
        epochs=20 if not smoke else 2,
        device=device,
        torch=str(torch.__version__),
        code=implementation(),
        smoke=smoke,
        train=sha256(OUT / "train.json"),
        blind=sha256(OUT / "blind.json"),
        folds=folds,
    )
    recipe_path = folder / "recipe.json"
    if recipe_path.exists() and read_json(recipe_path) != recipe:
        raise ValueError("Choose a fresh impact directory")
    write(recipe_path, recipe)
    for fold in sorted(set(folds.values())) + ["all"]:
        for seed in SEEDS:
            fold_train(games, folds, seed, fold, folder, recipe["epochs"], device)
    write(folder / "complete.json", dict(recipe=sha256(recipe_path)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--smoke", action="store_true")
    main(**vars(p.parse_args()))
