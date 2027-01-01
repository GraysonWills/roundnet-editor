"""Fit source-only conditional action-end models and store fold-specific weights."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from roundnet import serve_outcomes as outcome, serve_detector as net
from roundnet.intervals import read_json, sha256
from scripts.prepare_serve_editor import OUT, write
from scripts import train_serve_phases as phase
from scripts.score_fault_pairs import check_file

SEEDS = {1: 37590, 2: 37591}
EPOCHS = 30
BATCH = 24


def code():
    return {
        **phase.implementation(),
        Path(__file__).name: sha256(__file__),
        Path(outcome.__file__).name: sha256(outcome.__file__),
    }


def epoch(model, data, opt, rng, device):
    model.train()
    patches = []
    labels = []
    for x, truth, negatives in data:
        # Error in the detector proposal is expected. Randomize anchor positions
        # before constructing relative targets, including a few poorer proposals.
        offsets = np.clip(rng.normal(0, 0.20, len(truth)), -0.6, 0.6)
        pos = np.clip(np.floor((truth[:, 0] + offsets) * 10).astype(int), 0, len(x) - 1)
        neg = rng.choice(negatives, len(pos) // 3, replace=False)
        indices = np.r_[pos, neg]
        local = truth.copy()
        local[:, :4] -= (pos[:, None] + 0.5) / 10
        patches.append(outcome.windows(x, indices))
        labels.append(np.vstack((local, np.zeros((len(neg), 7), dtype="f4"))))
    values = torch.cat(patches)
    y = torch.as_tensor(np.vstack(labels), device=device)
    order = torch.as_tensor(rng.permutation(len(y)), device=device)
    losses = []
    for indices in order.split(BATCH):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            prediction = model(values[indices])
        loss = outcome.objective(prediction, y[indices])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        losses.append(loss.detach())
    return torch.stack(losses).mean().item()


def fit(games, dims, recipe, folder, fold, scale, device):
    seed = SEEDS[scale]
    dest = folder / f"outcome-{fold}-{seed}.pt"
    train = [s for s, k in recipe["folds"].items() if k != fold]
    test = [s for s in games if s not in train]
    record = dest.with_suffix(".json")
    if record.is_file():
        r = read_json(record)
        check_file(dest, r["weights"])
        if r["train"] != train or r["test"] != test or r["scale"] != scale:
            raise ValueError("Changed outcome partition")
        return
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = outcome.Outcome(dims).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00155, weight_decay=0.055)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=recipe["epochs"], eta_min=0.00009
    )
    losses = []
    for _ in range(recipe["epochs"]):
        losses.append(epoch(model, [games[s] for s in train], opt, rng, device))
        sched.step()
    if not np.isfinite(losses).all():
        raise ValueError("Unstable outcome fit")
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(dict(dims=dims, scale=scale, state=state), dest)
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
            weights=sha256(dest),
        ),
    )
    print(dest.stem, round(losses[-1], 4), round(elapsed, 2), "s", flush=True)


def train(cache, folder, smoke):
    device = phase.base.setup()
    rows = read_json(OUT / "train.json")["games"]
    phase.base.verify_split(
        rows,
        read_json(OUT / "blind.json")["games"],
        read_json(OUT / "catalog.json")["games"],
    )
    if smoke:
        rows = rows[:3]
    folder.mkdir(parents=True, exist_ok=True)
    folds = {r["source_id"]: r["fold"] for r in rows}
    inputs = {
        d: {s: sha256(cache / d / (s + ".npz")) for s in folds}
        for d in phase.DIRS.values()
    }
    recipe = dict(
        cache=inputs,
        seeds=list(SEEDS.values()),
        epochs=2 if smoke else EPOCHS,
        device=device,
        torch=str(torch.__version__),
        code=code(),
        smoke=smoke,
        train=sha256(OUT / "train.json"),
        blind=sha256(OUT / "blind.json"),
        folds=folds,
        outputs=list(outcome.OUTPUTS),
    )
    rec = folder / "recipe.json"
    if rec.exists() and read_json(rec) != recipe:
        raise ValueError("Use a fresh outcome directory")
    write(rec, recipe)
    for scale, directory in phase.DIRS.items():
        games = {}
        for row in rows:
            g = phase.base.load(row, cache / directory)
            sid = row["source_id"]
            if (
                g["scale"] != scale
                or g["cache_sha256"] != inputs[directory][sid]
                or not g["audio"]
            ):
                raise ValueError("Expected cached evidence from matching source")
            x = net.features(g["streams"], "joint")
            dims = {name: a.shape[-1] for name, a in g["streams"].items()}
            games[sid] = (
                torch.from_numpy(x).to(device),
                *outcome.examples(row, len(x)),
            )
        print("Loaded", len(games), "at scale", scale, flush=True)
        for fold in ["all"] if smoke else sorted(set(folds.values())) + ["all"]:
            fit(games, dims, recipe, folder, fold, scale, device)
    write(folder / "complete.json", dict(recipe=sha256(rec)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--smoke", action="store_true")
    train(**vars(p.parse_args()))
