"""Decode the supplemental audiovisual quantile comparison on source evidence alone."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from roundnet import serve_protection as guard, serve_quantile as q
from roundnet.intervals import edl_parts, read_json, sha256
from scripts import apply_serve_local as parent, train_serve_quantile as train
from scripts.prepare_serve_editor import write
from scripts.score_fault_pairs import check_file


def load(experiment):
    local, timing, editor, sequence = parent.load(experiment)
    lock = read_json(experiment / "quantile/lock.json")
    check_file(experiment / "local/lock.json", lock["local"])
    check_file(experiment / "quantile/development.json", lock["development"])
    if (
        lock["training"] != local["training"]
        or lock["blind"] != local["blind"]
        or lock["implementation"] != train.code()
    ):
        raise ValueError("Unexpected quantile calibration")
    return lock, local, timing, editor, sequence


def outputs(experiment, source, store, sid, models):
    lock, local, timing, editor, sequence = models
    name = sid + ".json"
    prior = read_json(source / "local-receipts" / name)
    check_file(parent.__file__, prior["implementation"])
    check_file(source / "boundary-receipts" / name, prior["boundaries"])
    b = read_json(source / "boundary-receipts" / name)
    check_file(source / "protection-receipts" / name, b["protection"])
    info = read_json(source / "protection-receipts" / name)
    src, decline, features, candidates = parent.parent.previous.evidence(
        source, store, sid, editor, sequence
    )
    if (
        any(
            doc["source_id"] != sid or doc["source_sha256"] != src["source_sha256"]
            for doc in (prior, b, info)
        )
        or prior["lock"] != lock["local"]
        or b["lock"] != local["boundaries"]
        or info["cache_sha256"] != src["cache_sha256"]
        or info["lock"] != timing["protection"]
    ):
        raise ValueError("Changed action evidence")
    path = store / (sid + "-protection.npz")
    check_file(path, info["trace"])
    with np.load(path, allow_pickle=False) as z:
        x = guard.signals(features["full"], z["context"], z["blocked"])
    r = guard.basis(x, candidates["full"])
    duration, _ = edl_parts(src)
    digest = sha256(experiment / "quantile/lock.json")
    decisions = {}
    for mode, (cfg, level) in train.variants(lock).items():
        offsets = q.ends(x, r, cfg["weights"], level) if len(r["indices"]) else {}
        kept = q.decide(x, r, offsets, cfg["setting"], duration, decline)
        decisions[mode] = dict(
            src,
            mode=mode,
            setting=cfg["setting"],
            detector="recovery",
            sequence_lock_sha256=editor["sequence"],
            protection_lock_sha256=timing["protection"],
            quantile_lock_sha256=digest,
            quantile_level=level,
            fallback_full_source=decline or kept == [(0.0, duration)],
            kept=[dict(start=a, end=b) for a, b in kept],
        )
    return decisions


def apply(experiment, source):
    models = load(experiment)
    for path in sorted((source / "local-receipts").glob("*.json")):
        name = path.name
        docs = outputs(experiment, source, source / "signals", path.stem, models)
        hashes = {}
        for mode, doc in docs.items():
            file = source / "predictions" / mode / name
            edl_parts(doc)
            if file.is_file():
                if read_json(file) != doc:
                    raise ValueError("Conflicting quantile cuts")
            else:
                write(file, doc)
            hashes[mode] = sha256(file)
        proof = source / "quantile-receipts" / name
        receipt = dict(
            source_id=path.stem,
            source_sha256=docs["quantile"]["source_sha256"],
            lock=sha256(experiment / "quantile/lock.json"),
            local=sha256(path),
            implementation=sha256(__file__),
            outputs=hashes,
        )
        if proof.is_file():
            saved = read_json(proof)
            saved.pop("created")
            if saved != receipt:
                raise ValueError("Changed quantile decisions")
        else:
            write(
                proof, dict(created=datetime.now(timezone.utc).isoformat(), **receipt)
            )
        print("Quantile edit ready", path.stem, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", type=Path)
    p.add_argument("source", type=Path)
    apply(**vars(p.parse_args()))
