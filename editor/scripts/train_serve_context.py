"""Train an independent audiovisual head with temporary occlusion and sound dropout."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from roundnet import serve_context as ctx, serve_phases as phase
from roundnet.intervals import read_json, sha256
from scripts import train_serve_phases as phases
from scripts.prepare_serve_editor import OUT, write
from scripts.score_fault_pairs import check_file

SEED = 69589
EPOCHS = 23


def code():
    return {
        **phases.implementation(),
        Path(ctx.__file__).name: sha256(ctx.__file__),
        Path(__file__).name: sha256(__file__),
    }


def verify(path, recipe, fold):
    r = read_json(path.with_suffix(".json"))
    check_file(path, r["weights"])
    test = [s for s, k in recipe["folds"].items() if k == fold]
    train = [s for s, k in recipe["folds"].items() if k != fold]
    if (
        test != r["test"]
        or train != r["train"]
        or r["seed"] != SEED
        or len(r["losses"]) != recipe["epochs"]
        or r["fold"] != fold
    ):
        raise ValueError("Changed context training scheme")
    if test:
        check_file(path.with_suffix(".npz"), r["scores"])
    return r


def train(games, dims, recipe, fold, folder, device):
    path = folder / f"context-{fold}-{SEED}.pt"
    record = path.with_suffix(".json")
    if record.exists():
        verify(path, recipe, fold)
        return
    test = [s for s, k in recipe["folds"].items() if k == fold]
    fit = [s for s in games if s not in test]
    start = time.perf_counter()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = ctx.Context(dims).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.04)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=recipe["epochs"], eta_min=0.00012
    )
    losses = []
    for _ in range(recipe["epochs"]):
        losses.append(phases.epoch(model, [games[s] for s in fit], opt, rng, device))
        sched.step()
    if not np.isfinite(losses).all():
        raise ValueError("Unstable context training")
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(dict(dims=dims, state=state), path)
    if test:
        scores = {s: phase.infer(model, games[s][0]) for s in test}
        np.savez_compressed(path.with_suffix(".npz"), **scores)
    elapsed = time.perf_counter() - start
    write(
        record,
        dict(
            train=fit,
            test=test,
            seed=SEED,
            fold=fold,
            losses=losses,
            seconds=elapsed,
            parameters=sum(p.numel() for p in model.parameters()),
            weights=sha256(path),
            scores=sha256(path.with_suffix(".npz")) if test else None,
        ),
    )
    print(path.stem, round(losses[-1], 5), round(elapsed, 2), "s", flush=True)


def run(cache, folder, smoke):
    start = time.perf_counter()
    device = phases.base.setup()
    rows = read_json(OUT / "train.json")["games"]
    phases.base.verify_split(
        rows,
        read_json(OUT / "blind.json")["games"],
        read_json(OUT / "catalog.json")["games"],
    )
    if smoke:
        rows = rows[:4]
    folder.mkdir(parents=True, exist_ok=True)
    folds = {r["source_id"]: r["fold"] for r in rows}
    files = {s: cache / "detailed" / (s + ".npz") for s in folds}
    recipe = dict(
        cache={s: sha256(p) for s, p in files.items()},
        seed=SEED,
        epochs=1 if smoke else EPOCHS,
        device=device,
        torch=str(torch.__version__),
        code=code(),
        smoke=smoke,
        train=sha256(OUT / "train.json"),
        blind=sha256(OUT / "blind.json"),
        folds=folds,
        outputs=list(phase.OUTPUTS),
    )
    path = folder / "recipe.json"
    if path.exists() and read_json(path) != recipe:
        raise ValueError("Choose a fresh folder for a changed fit")
    write(path, recipe)
    games = {}
    quality = {}
    for row in rows:
        sid = row["source_id"]
        data, edges = ctx.load(files[sid], row)
        check_file(files[sid], recipe["cache"][sid])
        x = ctx.features(data)
        y = phase.labels(row, edges)
        dims = {k: a.shape[-1] for k, a in data.items()}
        games[sid] = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
        quality[sid] = data["blocked"].ravel()
    np.savez_compressed(folder / "blocked.npz", **quality)
    print("Loaded", len(games), "recordings", device, flush=True)
    for k in ["all"] if smoke else sorted(set(folds.values())) + ["all"]:
        train(games, dims, recipe, k, folder, device)
    write(
        folder / "complete.json",
        dict(
            recipe=sha256(path),
            elapsed_seconds=time.perf_counter() - start,
            peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
            blocked=sha256(folder / "blocked.npz"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--smoke", action="store_true")
    run(**vars(p.parse_args()))
