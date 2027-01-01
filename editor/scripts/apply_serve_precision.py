"""Run the frozen timing model on unmarked original media and save source-clock decisions."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from roundnet import (
    serve_precision as pr,
    serve_phases as phase,
    serve_alignment as alg,
)
from roundnet import serve_detector as net, serve_decisions as dec
from roundnet.intervals import read_json, sha256, edl_parts
from scripts import train_serve_precision as train
from scripts import apply_serve_fusion as fusion
from scripts import train_serve_editor as base
from scripts.prepare_serve_editor import write
from scripts.score_fault_pairs import check_file


def load(experiment):
    model = experiment / "precision"
    lock = read_json(model / "lock.json")
    check_file(experiment / "checkpoint" / "lock.json", lock["base"])
    check_file(experiment / "fusion" / "lock.json", lock["fusion"])
    if lock["code"] != train.code():
        raise ValueError("Changed timing implementation")
    for name, digest in lock["files"].items():
        if Path(name).name != name:
            raise ValueError("Unexpected file in timing model")
        check_file(model / name, digest)
    return lock


def sequences(model, cache_root, row, device):
    channels = []
    digests = {}
    for scale, seed in train.align.phase.SEEDS.items():
        directory = cache_root / train.align.phase.DIRS[scale]
        g = base.load(row, directory)
        if (
            g["scale"] != scale
            or not g["audio"]
            or abs(g["edges"][-1] - row["duration"]) > 0.001
        ):
            raise ValueError("Clock, sound or resolution mismatch")
        digests[str(scale)] = g["cache_sha256"]
        file = model / f"phase-all-{seed}.pt"
        weights = torch.load(file, map_location="cpu", weights_only=True)
        if weights["scale"] != scale:
            raise ValueError("Wrong pose scale")
        head = phase.Phase(weights["dims"]).to(device)
        head.load_state_dict(weights["state"])
        x = net.features(g["streams"], "joint")
        channels.append(phase.infer(head, torch.from_numpy(x).to(device)))
    if any(digests[k] != v for k, v in row["cache_sha256"].items()):
        raise ValueError("Disagreement on raw source evidence")
    return np.stack(channels), digests


def align(model, raw, sound, channels, device):
    x = torch.from_numpy(alg.inputs(raw, sound, channels)).to(device)
    out = []
    for seed in train.align.MODELS:
        file = model / f"align-all-{seed}.pt"
        weights = torch.load(file, map_location="cpu", weights_only=True)
        head = alg.Alignment(**weights["kwargs"]).to(device)
        head.load_state_dict(weights["state"])
        out.append(alg.infer(head, x))
    return np.stack(out)


def unmodified(raw):
    """At fixed policy and learned readout, remove just the numerical edit inputs."""
    return {key: np.repeat(z[:1], len(z), axis=0) for key, z in raw.items()}


def outputs(lock, raw, sound, channels, aligned, plain, duration, fallback):
    features = pr.signals(raw, sound, channels, aligned)
    ablated = pr.signals(unmodified(raw), sound, channels, plain)
    detector = lock["contacts"]
    times = [
        t for t, v in dec.peaks(features[detector["name"]]) if v >= detector["logit"]
    ]
    modes = {}
    for mode, record in lock["selected"].items():
        setting = record["setting"]
        modes[mode] = (setting, pr.decide(features, setting, duration, fallback))
        if mode in ("precision", "precision_short"):
            modes[mode + "_plain"] = (
                setting,
                pr.decide(ablated, setting, duration, fallback),
            )
    return times, modes, features[detector["name"]]


def apply(experiment, cache_root, source):
    lock = load(experiment)
    model = experiment / "precision"
    digest = sha256(model / "lock.json")
    device = base.setup()
    for file in sorted((source / "receipts").glob("*.json")):
        row = read_json(file)
        sid = row["source_id"]
        if sid != file.stem or row["checkpoint_lock_sha256"] != lock["base"]:
            raise ValueError("Incorrect original or base model")
        if not row["audio_present"]:
            raise ValueError(
                "Timing experiment requires sound. Keep the original for review."
            )
        supplemental = source / "fusion-receipts" / file.name
        r = read_json(supplemental)
        check_file(file, r["receipt"])
        if r["lock"] != lock["fusion"] or r["implementation"] != sha256(
            fusion.__file__
        ):
            raise ValueError("Missing matching fine sound scores")
        check_file(
            source / "predictions" / "court" / file.name, row["outputs"]["court"]
        )
        doc = read_json(source / "predictions" / "court" / file.name)
        duration, _ = edl_parts(doc)
        trace = source / "signals" / (sid + ".npz")
        audio = trace.with_name(sid + "-fusion.npz")
        check_file(trace, row["signals_sha256"])
        check_file(audio, r["trace"])
        with np.load(trace, allow_pickle=False) as z:
            raw = {k: z[k] for k in z.files}
        with np.load(audio, allow_pickle=False) as z:
            sound = z["impact"]
        channels, hashes = sequences(model, cache_root, row, device)
        aligned = align(model, raw, sound, channels, device)
        plain = align(model, unmodified(raw), sound, channels, device)
        decline = doc["fallback_full_source"]
        hits, cuts, curve = outputs(
            lock, raw, sound, channels, aligned, plain, duration, decline
        )
        hashes_out = {}
        for mode, (setting, intervals) in cuts.items():
            dest = source / "predictions" / mode / file.name
            edl = dict(
                doc,
                mode=mode,
                detector="precision",
                setting=setting,
                strength=0 if mode.endswith("_plain") else None,
                use_weight_changes=not mode.endswith("_plain"),
                precision_lock_sha256=digest,
                cache_sha256=hashes,
                fallback_full_source=decline or intervals == [(0.0, duration)],
                kept=[dict(start=a, end=b) for a, b in intervals],
            )
            write(dest, edl)
            hashes_out[mode] = sha256(dest)
        record = trace.with_name(sid + "-precision.npz")
        np.savez_compressed(
            record, phases=channels, aligned=aligned, plain=plain, contact=curve
        )
        write(
            source / "precision-receipts" / file.name,
            dict(
                source_id=sid,
                source_sha256=row["source_sha256"],
                lock=digest,
                created=datetime.now(timezone.utc).isoformat(),
                implementation=sha256(__file__),
                receipt=sha256(file),
                fusion=sha256(supplemental),
                cache_sha256=hashes,
                contacts={"precision": hits},
                outputs=hashes_out,
                trace=sha256(record),
            ),
        )
        print("Applied learned timing", sid, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", type=Path)
    p.add_argument("cache_root", type=Path)
    p.add_argument("source", type=Path)
    apply(**vars(p.parse_args()))
