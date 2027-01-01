"""Apply the frozen supplemental sound experiment to unlabelled original-clock evidence."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from roundnet import (
    serve_decisions as dec,
    serve_fusion as fusion,
    serve_impacts as hit,
)
from roundnet.intervals import read_json, sha256, edl_parts
from scripts.train_serve_fusion import code, STRENGTHS, SEEDS
from scripts.prepare_serve_editor import write
from scripts.score_fault_pairs import check_file
from scripts.train_serve_editor import setup


def load(model, checkpoint):
    lock = read_json(model / "lock.json")
    check_file(checkpoint / "lock.json", lock["base"])
    if lock["code"] != code():
        raise ValueError("Different supplemental model code")
    for name, digest in lock["files"].items():
        if Path(name).name != name:
            raise ValueError("Unexpected supplemental path")
        check_file(model / name, digest)
    return lock, np.load(model / "fusion.npy", allow_pickle=False)


def microphone(model, x, device):
    inputs = torch.from_numpy(x).to(device)
    outputs = []
    for seed in SEEDS:
        state = torch.load(
            model / f"impact-all-{seed}.pt", map_location="cpu", weights_only=True
        )
        net = hit.Impact(state["inputs"]).to(device)
        net.load_state_dict(state["state"])
        outputs.append(hit.infer(net, inputs))
    return np.mean(outputs, axis=0)


def apply(experiment, cache_root, source, coarse=False):
    name = "coarse" if coarse else "fusion"
    model = experiment / name
    lock, weights = load(model, experiment / "checkpoint")
    if lock["coarse"] != coarse:
        raise ValueError("Unexpected microphone variant")
    device = setup()
    digest = sha256(model / "lock.json")
    for receipt in sorted((source / "receipts").glob("*.json")):
        rec = read_json(receipt)
        sid = rec["source_id"]
        if sid != receipt.stem or rec["checkpoint_lock_sha256"] != lock["base"]:
            raise ValueError("Incorrect prediction source")
        base = source / "predictions" / "court" / receipt.name
        check_file(base, rec["outputs"]["court"])
        doc = read_json(base)
        duration, keep = edl_parts(doc)
        signals = source / "signals" / (sid + ".npz")
        check_file(signals, rec["signals_sha256"])
        with np.load(signals, allow_pickle=False) as z:
            raw = {key: z[key] for key in z.files}
        impact = np.zeros_like(raw["audio"][0])
        if not coarse and rec["audio_present"]:
            scale, checksum = next(iter(rec["cache_sha256"].items()))
            cache = (
                cache_root / {"1": "features", "2": "detailed"}[scale] / (sid + ".npz")
            )
            check_file(cache, checksum)
            x, seconds, audio = hit.load_sound(cache, rec)
            if abs(seconds - duration) > 0.001 or not audio or len(x) != len(impact):
                raise ValueError("Misaligned evidence")
            impact = microphone(model, x, device)
        x = fusion.features(raw, impact, STRENGTHS.index(lock["strength"]))
        logits = x @ weights
        scores = {"fusion": logits[:, 0], "impact": fusion.acoustic(impact)}
        absent = not rec["audio_present"]
        fallback = doc["fallback_full_source"] or absent
        times = {}
        for key, spec in lock["contacts"].items():
            array = scores[key]
            times[name if key == "fusion" else key] = (
                [t for t, s in dec.peaks(array) if s >= spec["logit"]]
                if not absent
                else []
            )
        outputs = {}
        for key, config in lock["selected"].items():
            target = key.replace("fusion", name)
            spans = fusion.decide(
                dict(logits=logits), config["setting"], duration, fallback, keep
            )
            data = dict(
                doc,
                mode=target,
                setting=config["setting"],
                detector=name,
                fusion_lock_sha256=digest,
                fallback_full_source=fallback or spans == [(0.0, duration)],
                kept=[dict(start=a, end=b) for a, b in spans],
            )
            path = source / "predictions" / target / receipt.name
            write(path, data)
            outputs[target] = sha256(path)
        trace = source / "signals" / (sid + "-" + name + ".npz")
        np.savez_compressed(trace, impact=impact, logits=logits)
        write(
            source / (name + "-receipts") / receipt.name,
            dict(
                created=datetime.now(timezone.utc).isoformat(),
                source_id=sid,
                lock=digest,
                receipt=sha256(receipt),
                outputs=outputs,
                contacts=times,
                implementation=sha256(__file__),
                trace=sha256(trace),
            ),
        )
        print("Computed", name, sid, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", type=Path)
    p.add_argument("cache_root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--coarse", action="store_true")
    apply(**vars(p.parse_args()))
