"""Train directional action heads at two pose resolutions on cached uncut recordings."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from roundnet import serve_phases as phase, serve_detector as net, serve_evidence as ev
from roundnet.intervals import read_json, sha256
from scripts import train_serve_editor as base
from scripts.prepare_serve_editor import OUT, write
from scripts.score_fault_pairs import check_file

SEEDS = {1: 20297, 2: 20298}
DIRS = {1: "features", 2: "detailed"}
EPOCHS = 24


def implementation():
    return {
        Path(k).name: sha256(k)
        for k in (__file__, phase.__file__, net.__file__, ev.__file__, base.__file__)
    }


def epoch(model, data, opt, rng, device):
    model.train()
    samples = []
    width = base.BLOCK
    for i, (x, _) in enumerate(data):
        if len(x) < width:
            raise ValueError("Training games must support full blocks")
        offset = rng.integers(width - 64)
        starts = np.arange(offset, len(x) - width + 1, width - 64)
        samples.extend((i, int(s)) for s in np.unique(np.r_[0, starts, len(x) - width]))
    rng.shuffle(samples)
    losses = []
    for start in range(0, len(samples), base.BATCH):
        entries = samples[start : start + base.BATCH]
        x, labels = [
            torch.stack([data[i][j][a : a + width] for i, a in entries])
            for j in range(2)
        ]
        y, weights = labels.chunk(2, dim=-1)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            errors = F.binary_cross_entropy_with_logits(model(x), y, reduction="none")
            loss = (errors * weights).sum() / weights.sum().clamp_min(1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        losses.append(loss.detach())
    return torch.stack(losses).mean().item()


def fit(games, dims, recipe, fold, folder, scale, device):
    seed = SEEDS[scale]
    path = folder / f"phase-{fold}-{seed}.pt"
    test = [s for s, k in recipe["folds"].items() if k == fold]
    train = [s for s in games if s not in test]
    record = path.with_suffix(".json")
    if record.is_file():
        r = read_json(record)
        check_file(path, r["weights"])
        if test:
            check_file(path.with_suffix(".npz"), r["scores"])
        if r["train"] != train or r["test"] != test or r["scale"] != scale:
            raise ValueError("Changed phase fold")
        return
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = phase.Phase(dims).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0016, weight_decay=0.04)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=recipe["epochs"], eta_min=0.00012
    )
    losses = []
    for _ in range(recipe["epochs"]):
        losses.append(epoch(model, [games[s] for s in train], opt, rng, device))
        sched.step()
    if not np.isfinite(losses).all():
        raise ValueError("Unstable phase training")
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(dict(dims=dims, scale=scale, state=state), path)
    if test:
        scores = {s: phase.infer(model, games[s][0]) for s in test}
        np.savez_compressed(path.with_suffix(".npz"), **scores)
    elapsed = time.perf_counter() - start
    write(
        record,
        dict(
            train=train,
            test=test,
            seed=seed,
            scale=scale,
            fold=fold,
            losses=losses,
            seconds=elapsed,
            weights=sha256(path),
            scores=sha256(path.with_suffix(".npz")) if test else None,
        ),
    )
    print(path.stem, round(losses[-1], 5), round(elapsed, 2), "s", flush=True)


def run(cache, folder, smoke):
    device = base.setup()
    rows = read_json(OUT / "train.json")["games"]
    base.verify_split(
        rows,
        read_json(OUT / "blind.json")["games"],
        read_json(OUT / "catalog.json")["games"],
    )
    if smoke:
        rows = rows[:3]
    folder.mkdir(parents=True, exist_ok=True)
    folds = {r["source_id"]: r["fold"] for r in rows}
    inputs = {
        d: {s: sha256(cache / d / (s + ".npz")) for s in folds} for d in DIRS.values()
    }
    recipe = dict(
        cache=inputs,
        seeds=list(SEEDS.values()),
        epochs=2 if smoke else EPOCHS,
        device=device,
        torch=str(torch.__version__),
        code=implementation(),
        smoke=smoke,
        train=sha256(OUT / "train.json"),
        blind=sha256(OUT / "blind.json"),
        folds=folds,
        outputs=list(phase.OUTPUTS),
    )
    recipe_path = folder / "recipe.json"
    if recipe_path.exists() and read_json(recipe_path) != recipe:
        raise ValueError("Choose a fresh directory for a changed phase recipe")
    write(recipe_path, recipe)
    for scale, directory in DIRS.items():
        games = {}
        for row in rows:
            g = base.load(row, cache / directory)
            sid = row["source_id"]
            if (
                g["scale"] != scale
                or g["cache_sha256"] != inputs[directory][sid]
                or not g["audio"]
            ):
                raise ValueError("Expected matching images and microphone tracks")
            x = net.features(g["streams"], "joint")
            y = phase.labels(row, g["edges"])
            dims = {name: a.shape[-1] for name, a in g["streams"].items()}
            games[sid] = (
                torch.from_numpy(x).to(device),
                torch.from_numpy(y).to(device),
            )
        print("Loaded", len(games), "recordings at scale", scale, flush=True)
        for fold in sorted(set(folds.values())) + ["all"]:
            fit(games, dims, recipe, fold, folder, scale, device)
    write(folder / "complete.json", dict(recipe=sha256(recipe_path)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--smoke", action="store_true")
    run(**vars(p.parse_args()))
