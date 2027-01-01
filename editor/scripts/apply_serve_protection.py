"""Run the visibility-aware policy or replay its decisions from locked score traces."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from roundnet import (
    serve_context as ctx,
    serve_decisions as dec,
    serve_phases as phase,
    serve_protection as p,
    serve_sequence as seq,
)
from roundnet.intervals import read_json, sha256, edl_parts
from scripts import train_serve_protection as train, apply_serve_sequence as previous
from scripts.prepare_serve_editor import write
from scripts.score_fault_pairs import check_file

CONTROLS = ("protected", "protected_short")


def load(experiment):
    upstream = previous.load(experiment)
    folder = experiment / "protection"
    lock = read_json(folder / "lock.json")
    check_file(experiment / "sequence/lock.json", lock["sequence"])
    check_file(folder / "development.json", lock["development"])
    if (
        lock["code"] != train.code()
        or lock["train"] != upstream["train"]
        or lock["blind"] != upstream["blind"]
        or set(lock["files"]) != {f"context-all-{train.fit.context.SEED}.pt"}
    ):
        raise ValueError("Different protection weights or code")
    for name, digest in lock["files"].items():
        check_file(folder / name, digest)
    return lock, upstream


def load_model(path, device):
    params = torch.load(path, map_location="cpu", weights_only=True)
    model = ctx.Context(params["dims"]).to(device)
    model.load_state_dict(params["state"])
    return model.eval()


def evidence(source, store, sid, lock, upstream):
    file = sid + ".json"
    item = source / "sequence-receipts" / file
    proof = read_json(item)
    doc, decline, x = previous.evidence(source, store, sid, upstream)
    check_file(previous.__file__, proof["implementation"])
    check_file(source / "precision-receipts" / file, proof["precision"])
    check_file(source / "predictions/sequence" / file, proof["outputs"]["sequence"])
    if (
        proof["lock"] != lock["sequence"]
        or proof["source_id"] != sid
        or proof["source_sha256"] != doc["source_sha256"]
        or proof["cache_sha256"] != doc["cache_sha256"]
    ):
        raise ValueError("Incorrect source or underlying sequence model")
    path = store / (sid + "-sequence.npz")
    check_file(path, proof["trace"])
    candidates = {}
    with np.load(path, allow_pickle=False) as f:
        for name, signals in x.items():
            args = [f[name + "_" + k] for k in previous.PARTS]
            if not np.array_equal(args[0], seq.anchors(signals)):
                raise ValueError("Changed delivery anchors")
            candidates[name] = seq.proposals(signals, *args, upstream["models"])
    return doc, decline, x, candidates


def outputs(lock, features, candidates, context, blocked, duration, decline):
    inputs = {}
    for key in ("full", "plain"):
        x = p.signals(features[key], context, blocked)
        inputs[key] = x, p.basis(x, candidates[key])
    curves = {}
    times = {}
    for key, spec in lock["contacts"].items():
        values = inputs["full"][0][spec["curve"]]
        times[key] = [t for t, s in dec.peaks(values, 1.8) if s >= spec["level"]]
        curves[key] = values - spec["level"]
    modes = {}
    for mode, record in lock["selected"].items():
        setting = record["setting"]
        modes[mode] = setting, p.decide(*inputs["full"], setting, duration, decline)
        if mode in CONTROLS:
            modes[mode + "_plain"] = (
                setting,
                p.decide(*inputs["plain"], setting, duration, decline),
            )
    return times, modes, curves


def apply(experiment, cache_root, source):
    lock, upstream = load(experiment)
    model = experiment / "protection"
    digest = sha256(model / "lock.json")
    device = train.fit.context.phases.base.setup()
    head = load_model(model / next(iter(lock["files"])), device)
    for file in sorted((source / "receipts").glob("*.json")):
        sid = file.stem
        doc, decline, x, candidates = evidence(
            source, source / "signals", sid, lock, upstream
        )
        duration, _ = edl_parts(doc)
        cache = cache_root / "detailed" / (sid + ".npz")
        check_file(cache, doc["cache_sha256"]["2"])
        data, edges = ctx.load(cache, doc)
        if abs(duration - edges[-1]) > 0.001:
            raise ValueError("Wrong source duration")
        context = phase.infer(head, torch.from_numpy(ctx.features(data)).to(device))
        blocked = data["blocked"].ravel()
        contacts, modes, curves = outputs(
            lock, x, candidates, context, blocked, duration, decline
        )
        trace = source / "signals" / (sid + "-protection.npz")
        np.savez_compressed(trace, context=context, blocked=blocked, **curves)
        out = {}
        for mode, (setting, spans) in modes.items():
            dest = source / "predictions" / mode / file.name
            write(
                dest,
                dict(
                    doc,
                    mode=mode,
                    setting=setting,
                    detector="recovery",
                    sequence_lock_sha256=lock["sequence"],
                    protection_lock_sha256=digest,
                    use_weight_changes=not mode.endswith("_plain"),
                    strength=0 if mode.endswith("_plain") else None,
                    fallback_full_source=decline or spans == [(0.0, duration)],
                    kept=[dict(start=a, end=b) for a, b in spans],
                ),
            )
            out[mode] = sha256(dest)
        write(
            source / "protection-receipts" / file.name,
            dict(
                source_id=sid,
                source_sha256=doc["source_sha256"],
                cache_sha256=doc["cache_sha256"],
                created=datetime.now(timezone.utc).isoformat(),
                implementation=sha256(__file__),
                lock=digest,
                sequence=sha256(source / "sequence-receipts" / file.name),
                trace=sha256(trace),
                contacts=contacts,
                outputs=out,
            ),
        )
        print("Protective trial ready", sid, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("experiment", "cache_root", "source"):
        parser.add_argument(key, type=Path)
    apply(**vars(parser.parse_args()))
