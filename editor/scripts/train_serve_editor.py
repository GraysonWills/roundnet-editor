"""Learn independent sound, sight, audiovisual service heads and an editorial TCN."""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import os
import socket
import time

import numpy as np
import torch
from torch.nn import functional as F

from roundnet import serve_detector as net
from roundnet import serve_evidence as evidence
from roundnet.intervals import sha256, read_json
from scripts.prepare_fault_pairs import write
from scripts.prepare_serve_editor import OUT


STRENGTHS = (0.0, 0.5, 1.0)
EPOCHS = 24
SEED = 67236
BLOCK = 384
BATCH = 16


def load(row, cache, mode=None):
    path = cache / (row["source_id"] + ".npz")
    meta, streams = evidence.load_evidence(path, row)
    edges = np.minimum(meta["duration"], np.arange(meta["frames"] + 1) / evidence.HZ)
    if not np.all(np.diff(edges) > 0) or edges[-1] != meta["duration"]:
        raise ValueError("Full source clock required")
    return dict(
        row=row,
        streams=streams,
        edges=edges,
        cache_sha256=sha256(path),
        audio=meta["audio_samples"] > 0,
        scale=meta.get("scale", 1),
    )


def tensor_game(game, mode, device):
    x = net.features(game["streams"], mode)
    y = net.supervision(game["row"], game["edges"], mode)
    return (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device))


def train_epoch(model, train, opt, rng, device):
    model.train()
    chunks = []
    # Windows never straddle games and the grid shifts every epoch.
    for i, (x, _) in enumerate(train):
        starts = np.arange(rng.integers(0, BLOCK - 64), len(x) - BLOCK + 1, BLOCK - 64)
        chunks += [(i, int(t)) for t in np.unique(np.r_[0, starts, len(x) - BLOCK])]
    rng.shuffle(chunks)
    losses = []
    for j in range(0, len(chunks), BATCH):
        batch = chunks[j : j + BATCH]
        x, labels = [torch.stack([train[i][k][start : start + BLOCK] for i, start in batch]) for k in (0, 1)]
        y, w = labels.split(2, dim=-1)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(x)
            error = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
            loss = (error * w).sum() / w.sum().clamp_min(1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        losses.append(loss.detach())
    return torch.stack(losses).mean().item()


def train_head(games, mode, dims, seed, epochs, device):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = net.Temporal(mode, dims).to(device)
    data = [tensor_game(g, mode, device) for g in games]
    opt = torch.optim.AdamW(model.parameters(), lr=0.0016, weight_decay=0.04)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.00012)
    losses = []
    for _ in range(epochs):
        losses.append(train_epoch(model, data, opt, rng, device))
        sched.step()
    if not np.isfinite(losses).all():
        raise ValueError("Unstable training")
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    delta = net.edit_readout(model, data)
    return model, dict(mode=mode, dims=dims, state=state, delta=delta, seed=seed, losses=losses)


def learn(games, mode, folder, fold, seed, epochs, device):
    file = folder / (mode + "-" + str(fold) + "-" + str(seed) + ".pt")
    score_file = file.with_suffix(".npz")
    record = file.with_suffix(".json")
    if record.exists():
        receipt = read_json(record)
        if sha256(file) != receipt["weights"] or (fold != "all" and sha256(score_file) != receipt["scores"]):
            raise ValueError("Partial or modified fitted head")
        print("reused", file.name, flush=True)
        return
    t = time.perf_counter()
    fit = [g for g in games if g["row"]["fold"] != fold]
    valid = [g for g in games if g["row"]["fold"] == fold]
    dims = {k: v.shape[-1] for k, v in games[0]["streams"].items()}
    model, result = train_head(fit, mode, dims, seed, epochs, device)
    torch.save(result, file)
    outputs = {}
    for g in valid:
        x = net.features(g["streams"], mode)
        pred = net.predict(model, x, result["state"], result["delta"], STRENGTHS)
        outputs[g["row"]["source_id"]] = np.stack([pred[a] for a in STRENGTHS])
    if outputs:
        np.savez_compressed(score_file, **outputs)
    elapsed = time.perf_counter() - t

    def ids(data):
        return [g["row"]["source_id"] for g in data]

    receipt = dict(
        weights=sha256(file),
        scores=sha256(score_file) if outputs else None,
        fit=ids(fit),
        validation=ids(valid),
        mode=mode,
        seed=seed,
        epochs=epochs,
        elapsed_seconds=round(elapsed, 3),
        losses=result["losses"],
        parameters=sum(p.numel() for p in model.parameters()),
        delta_norm=float(sum((d * d).sum() for d in result["delta"].values()).sqrt()),
    )
    write(record, receipt)
    print(file.name, round(elapsed, 2), "s", round(receipt["losses"][-1], 4), flush=True)


def verify_split(rows, blind, sources):
    if any(set(r) != {"source_id", "source_sha256"} for r in blind):
        raise ValueError("Unexpected information in test roster")
    for field in ("source_id", "source_sha256", "fixture_id"):
        joined = rows + sources
        if len({r[field] for r in joined}) != len(joined):
            raise ValueError(f"Overlapping {field}")
    if blind != [{k: r[k] for k in ("source_id", "source_sha256")} for r in sources]:
        raise ValueError("Test identities disagree")


def code_hashes():
    return {Path(file).name: sha256(file) for file in (__file__, net.__file__, evidence.__file__)}


def setup():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    return "cuda" if torch.cuda.is_available() else "cpu"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--modes", choices=list(net.STREAMS), nargs="+", default=list(net.STREAMS))
    parser.add_argument("--smoke", type=int, help="Short development-only fit on this many cached games")
    args = parser.parse_args()
    device = setup()
    rows = read_json(OUT / "train.json")["games"]
    blind = read_json(OUT / "blind.json")["games"]
    verify_split(rows, blind, read_json(OUT / "catalog.json")["games"])
    if args.smoke:
        rows = rows[: args.smoke]
    start = time.perf_counter()
    games = [load(r, args.cache) for r in rows]
    if len({g["scale"] for g in games}) != 1:
        raise ValueError("Mixed feature scale")
    args.out.mkdir(parents=True, exist_ok=True)
    run = dict(
        host=socket.gethostname(),
        torch=str(torch.__version__),
        device=device,
        gpu=torch.cuda.get_device_name() if device == "cuda" else None,
        code=code_hashes(),
        protocol=sha256(OUT / "protocol.json"),
        train=sha256(OUT / "train.json"),
        blind=sha256(OUT / "blind.json"),
        scale=games[0]["scale"],
        seed=args.seed,
        epochs=args.epochs,
        cache={g["row"]["source_id"]: g["cache_sha256"] for g in games},
        modes=args.modes,
        strengths=STRENGTHS,
        smoke=args.smoke,
    )
    recipe = args.out / "recipe.json"
    if recipe.exists() and read_json(recipe) != json.loads(json.dumps(run)):
        raise ValueError("Use a different directory for a new experiment")
    write(recipe, run)
    print("ready", len(games), device, time.perf_counter() - start, flush=True)
    folds = sorted(set(r["fold"] for r in rows))
    for fold in folds[:1] if args.smoke else folds + ["all"]:
        for mode in args.modes:
            learn(games, mode, args.out, fold, args.seed, args.epochs, device)
    write(
        args.out / "complete.json",
        dict(
            recipe=sha256(recipe),
            elapsed_seconds=time.perf_counter() - start,
            peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
        ),
    )


if __name__ == "__main__":
    main()
