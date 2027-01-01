"""Predict the supplementary local timing edits exclusively from locked source signals."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

from roundnet import (
    serve_adaptive as adaptive,
    serve_local as local,
    serve_protection as p,
)
from roundnet.intervals import read_json, edl_parts, sha256
from scripts import train_serve_local as train, apply_serve_adaptive as parent
from scripts.prepare_serve_editor import write
from scripts.score_fault_pairs import check_file


def load(experiment):
    timing, editor, sequence = parent.load(experiment)
    lock = read_json(experiment / "local/lock.json")
    check_file(experiment / "boundaries/lock.json", lock["boundaries"])
    check_file(experiment / "local/development.json", lock["development"])
    if (
        lock["training"] != timing["train"]
        or lock["blind"] != timing["blind"]
        or lock["implementation"] != train.code()
        or lock["settings"] != train.trials()
    ):
        raise ValueError("Unexpected local calibration")
    return lock, timing, editor, sequence


def outputs(experiment, source, store, sid, models):
    lock, timing, editor, sequence = models
    name = sid + ".json"
    proof = read_json(source / "boundary-receipts" / name)
    check_file(parent.__file__, proof["implementation"])
    check_file(source / "protection-receipts" / name, proof["protection"])
    prior = read_json(source / "protection-receipts" / name)
    src, decline, x, candidates = parent.previous.evidence(
        source, store, sid, editor, sequence
    )
    if (
        proof["source_id"] != sid
        or proof["source_sha256"] != src["source_sha256"]
        or prior["source_id"] != sid
        or prior["source_sha256"] != src["source_sha256"]
        or prior["cache_sha256"] != src["cache_sha256"]
        or proof["lock"] != lock["boundaries"]
        or prior["lock"] != timing["protection"]
    ):
        raise ValueError("Different proposal evidence")
    signal = store / (sid + "-protection.npz")
    check_file(signal, prior["trace"])
    with np.load(signal, allow_pickle=False) as z:
        x = p.signals(x["full"], z["context"], z["blocked"])
    r = p.basis(x, candidates["full"])
    duration, _ = edl_parts(src)
    estimates = {
        w: adaptive.decision_features(r, timing["weights"], w) for w in (0.0, 1.0)
    }
    digest = sha256(experiment / "local/lock.json")
    results = {}
    for mode, (key, w, scale) in train.variants().items():
        cfg = lock["settings"][key]
        keep = local.decide(
            x, r, estimates[w], cfg, lock["adjustment"], scale, duration, decline
        )
        results[mode] = dict(
            src,
            mode=mode,
            setting=cfg,
            detector="recovery",
            boundary_update_scale=w,
            local_update_scale=scale,
            sequence_lock_sha256=editor["sequence"],
            protection_lock_sha256=timing["protection"],
            boundary_lock_sha256=lock["boundaries"],
            local_lock_sha256=digest,
            fallback_full_source=decline or keep == [(0.0, duration)],
            kept=[dict(start=a, end=b) for a, b in keep],
        )
    return results


def apply(experiment, source):
    models = load(experiment)
    for file in sorted((source / "boundary-receipts").glob("*.json")):
        proof = source / "local-receipts" / file.name
        docs = outputs(experiment, source, source / "signals", file.stem, models)
        hashes = {}
        for mode, doc in docs.items():
            path = source / "predictions" / mode / file.name
            edl_parts(doc)
            if path.exists():
                if read_json(path) != doc:
                    raise ValueError("Conflicting timing decisions")
            else:
                write(path, doc)
            hashes[mode] = sha256(path)
        expected = dict(
            source_id=file.stem,
            source_sha256=docs["focus"]["source_sha256"],
            lock=sha256(experiment / "local/lock.json"),
            implementation=sha256(__file__),
            boundaries=sha256(file),
            outputs=hashes,
        )
        if proof.exists():
            prev = read_json(proof)
            prev.pop("created")
            if prev != expected:
                raise ValueError("Changed replay")
        else:
            write(
                proof, dict(created=datetime.now(timezone.utc).isoformat(), **expected)
            )
        print("Local edit ready", file.stem, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("source", type=Path)
    apply(**vars(parser.parse_args()))
