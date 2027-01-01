"""Apply the locked sequence model to uncut recordings. No labels or event metadata."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from roundnet import (
    serve_sequence as seq,
    serve_sequence_cuts as cuts,
    serve_precision as pr,
)
from roundnet.intervals import read_json, sha256, edl_parts
from scripts import train_serve_sequence as train, apply_serve_precision as timing
from scripts.prepare_serve_editor import write
from scripts.score_fault_pairs import check_file

PARTS = ("indices", "probs", "links")


def load(experiment):
    timing.load(experiment)
    model = experiment / "sequence"
    lock = read_json(model / "lock.json")
    for folder in ("precision", "fusion", "checkpoint"):
        check_file(
            experiment / folder / "lock.json",
            lock["base" if folder == "checkpoint" else folder],
        )
    if lock["code"] != train.code() or set(lock["files"]) != {
        f"outcome-all-{s}.pt" for s in train.fit.oc.SEEDS.values()
    }:
        raise ValueError("Sequence code or weight set changed")
    for name, digest in lock["files"].items():
        check_file(model / name, digest)
    return lock


def evidence(source, store, sid, lock):
    file = sid + ".json"
    item = source / "precision-receipts" / file
    proof = read_json(item)
    check_file(timing.__file__, proof["implementation"])
    check_file(source / "receipts" / file, proof["receipt"])
    check_file(source / "fusion-receipts" / file, proof["fusion"])
    base = read_json(source / "receipts" / file)
    mic = read_json(source / "fusion-receipts" / file)
    if (
        proof["lock"] != lock["precision"]
        or base["checkpoint_lock_sha256"] != lock["base"]
        or mic["lock"] != lock["fusion"]
        or mic["source_id"] != sid
        or mic["receipt"] != proof["receipt"]
        or not base["audio_present"]
        or any(
            r["source_id"] != sid or r["source_sha256"] != proof["source_sha256"]
            for r in (proof, base)
        )
    ):
        raise ValueError("Mismatched source or model")
    path = source / "predictions" / "precision_short" / file
    check_file(path, proof["outputs"]["precision_short"])
    court = source / "predictions/court" / file
    check_file(court, base["outputs"]["court"])
    decline = read_json(court)["fallback_full_source"]
    doc = read_json(path)
    duration, _ = edl_parts(doc)
    if (
        doc["source_sha256"] != proof["source_sha256"]
        or doc["source_id"] != sid
        or doc["cache_sha256"] != proof["cache_sha256"]
        or abs(duration - base["duration"]) > 0.001
    ):
        raise ValueError("Inconsistent evidence and clock")
    trace = store / (sid + ".npz")
    sound = store / (sid + "-fusion.npz")
    scores = store / (sid + "-precision.npz")
    check_file(trace, base["signals_sha256"])
    check_file(sound, mic["trace"])
    check_file(scores, proof["trace"])
    with np.load(trace, allow_pickle=False) as f:
        raw = {k: f[k] for k in f.files}
    with np.load(sound, allow_pickle=False) as f:
        impact = f["impact"]
    with np.load(scores, allow_pickle=False) as f:
        features = {
            "full": pr.signals(raw, impact, f["phases"], f["aligned"]),
            "plain": pr.signals(
                timing.unmodified(raw), impact, f["phases"], f["plain"]
            ),
        }
    return doc, decline, features


def outputs(lock, x, traces, duration, decline):
    records = {}
    proposals = {}
    for name in ("full", "plain"):
        row = x[name]
        inputs = [traces[name + "_" + k] for k in PARTS]
        if not np.array_equal(inputs[0], seq.anchors(row)):
            raise ValueError("Incorrect detector proposals")
        proposals[name] = seq.proposals(row, *inputs, lock["models"])
        records[name] = cuts.basis(row, proposals[name])
    records["local"] = cuts.basis(x["full"], proposals["full"], True)
    contacts = {}
    curves = {}
    guesses = {}
    prop = proposals["full"]
    for key, spec in lock["contacts"].items():
        indices = prop["indices"]
        score = prop["strength"] - spec["logit"]
        if "cue" in spec:
            score = np.maximum(score, x["full"]["cue"][indices] - spec["cue"])
        take = score >= 0
        contacts[key] = prop["center"][take].tolist()
        guesses[key] = {
            kind: np.round(prop[kind][take], 6).tolist() for kind in ("repeat", "solo")
        }
        curve = np.full(len(x["full"]["cue"]), -8, dtype="f4")
        curve[indices] = score
        curves[key] = curve
    modes = {}
    for key, record in lock["selected"].items():
        cfg = record["setting"]
        typ = "local" if cfg.get("current_only") else "full"
        modes[key] = (cfg, cuts.decide(x["full"], records[typ], cfg, duration, decline))
        if key in ("sequence", "sequence_short"):
            modes[key + "_plain"] = (
                cfg,
                cuts.decide(x["plain"], records["plain"], cfg, duration, decline),
            )
    return contacts, guesses, modes, curves


def apply(experiment, cache_root, source):
    lock = load(experiment)
    model = experiment / "sequence"
    proof = sha256(model / "lock.json")
    device = train.fit.oc.phase.base.setup()
    models = {
        k: train.fit.load_model(model / f"outcome-all-{s}.pt", device, k)
        for k, s in train.fit.oc.SEEDS.items()
    }
    for file in sorted((source / "receipts").glob("*.json")):
        sid = file.stem
        doc, decline, x = evidence(source, source / "signals", sid, lock)
        streams, pose = train.fit.evidence(doc, cache_root, doc["cache_sha256"], device)
        traces = {}
        for name, values in x.items():
            signals = train.fit.trace(values, streams, pose, models)
            traces.update(
                {name + "_" + k: v for k, v in zip(PARTS, signals, strict=True)}
            )
        duration, _ = edl_parts(doc)
        contacts, guesses, modes, curves = outputs(lock, x, traces, duration, decline)
        trace = source / "signals" / (sid + "-sequence.npz")
        np.savez_compressed(trace, **traces, **curves)
        out = {}
        for mode, (spec, kept) in modes.items():
            dest = source / "predictions" / mode / file.name
            write(
                dest,
                dict(
                    doc,
                    mode=mode,
                    setting=spec,
                    detector="sequence",
                    sequence_lock_sha256=proof,
                    use_weight_changes=not mode.endswith("_plain"),
                    strength=0 if mode.endswith("_plain") else None,
                    fallback_full_source=decline or kept == [(0.0, duration)],
                    kept=[dict(start=a, end=b) for a, b in kept],
                ),
            )
            out[mode] = sha256(dest)
        write(
            source / "sequence-receipts" / file.name,
            dict(
                source_id=sid,
                source_sha256=doc["source_sha256"],
                lock=proof,
                created=datetime.now(timezone.utc).isoformat(),
                implementation=sha256(__file__),
                precision=sha256(source / "precision-receipts" / file.name),
                cache_sha256=doc["cache_sha256"],
                contacts=contacts,
                first_fault_scores=guesses,
                trace=sha256(trace),
                outputs=out,
            ),
        )
        print("Sequence predictions complete", sid, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("experiment", "cache_root", "source"):
        p.add_argument(k, type=Path)
    apply(**vars(p.parse_args()))
