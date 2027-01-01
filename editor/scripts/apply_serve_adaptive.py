"""Apply a frozen contact-relative weight edit without any reference timing."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from roundnet import serve_adaptive as b, serve_protection as guard
from roundnet.intervals import read_json, sha256, edl_parts
from scripts import apply_serve_protection as previous, train_serve_adaptive as train
from scripts.prepare_serve_editor import write
from scripts.score_fault_pairs import check_file


def load(experiment):
    folder = experiment / "boundaries"
    lock = read_json(folder / "lock.json")
    base, seq = previous.load(experiment)
    check_file(experiment / "protection/lock.json", lock["protection"])
    check_file(folder / "development.json", lock["development"])
    if (
        lock["implementation"] != train.code()
        or lock["train"] != base["train"]
        or lock["blind"] != base["blind"]
        or lock["source"] != base["source"]
        or lock["selected"]["fault_trim"]["reference"]
        != base["selected"]["protected"]["setting"]
    ):
        raise ValueError("Incorrect adaptive weight edit")
    return lock, base, seq


def outputs(experiment, source, store, sid, loaded):
    lock, base, seq = loaded
    file = sid + ".json"
    proof = read_json(source / "protection-receipts" / file)
    check_file(previous.__file__, proof["implementation"])
    check_file(source / "sequence-receipts" / file, proof["sequence"])
    src, decline, features, proposals = previous.evidence(source, store, sid, base, seq)
    if (
        proof["lock"] != lock["protection"]
        or proof["source_id"] != sid
        or proof["source_sha256"] != src["source_sha256"]
        or proof["cache_sha256"] != src["cache_sha256"]
    ):
        raise ValueError("Different court evidence")
    duration, _ = edl_parts(src)
    path = store / (sid + "-protection.npz")
    check_file(path, proof["trace"])
    with np.load(path, allow_pickle=False) as z:
        x = guard.signals(features["full"], z["context"], z["blocked"])
    r = guard.basis(x, proposals["full"])
    digest = sha256(experiment / "boundaries/lock.json")
    values = {
        strength: b.decision_features(r, lock["weights"], strength)
        for strength in (0.0, 0.5, 1.0)
    }
    result = {}
    for mode, (cfg, strength) in train.variants(lock).items():
        spans = b.decide(x, r, values[strength], cfg, duration, decline)
        result[mode] = dict(
            src,
            mode=mode,
            setting=cfg,
            detector="recovery",
            sequence_lock_sha256=base["sequence"],
            protection_lock_sha256=lock["protection"],
            boundary_lock_sha256=digest,
            use_weight_changes=True,
            strength=None,
            boundary_update_scale=strength,
            fallback_full_source=decline or spans == [(0.0, duration)],
            kept=[dict(start=a, end=c) for a, c in spans],
        )
    return result


def apply(experiment, source):
    loaded = load(experiment)
    for file in sorted((source / "protection-receipts").glob("*.json")):
        sid = file.stem
        docs = outputs(experiment, source, source / "signals", sid, loaded)
        files = {}
        for name, doc in docs.items():
            path = source / "predictions" / name / file.name
            write(path, doc)
            files[name] = sha256(path)
        write(
            source / "boundary-receipts" / file.name,
            dict(
                source_id=sid,
                source_sha256=docs["adaptive"]["source_sha256"],
                lock=sha256(experiment / "boundaries/lock.json"),
                protection=sha256(file),
                created=datetime.now(timezone.utc).isoformat(),
                implementation=sha256(__file__),
                outputs=files,
            ),
        )
        print("Adaptive predictions ready", sid, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("experiment", "source"):
        p.add_argument(key, type=Path)
    apply(**vars(p.parse_args()))
