"""Fit the final proposal and continuation rules using development recordings only."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import time

import numpy as np

from roundnet import serve_decisions as dec, serve_sequence_cuts as cuts
from roundnet.intervals import read_json, sha256
from scripts import fit_serve_boundaries as bounds, fit_serve_sequence as fit
from scripts import refine_serve_contacts as repair
from scripts.prepare_serve_editor import OUT, write
from scripts.score_fault_pairs import check_file


def code():
    return {
        **fit.implementation(),
        **{
            Path(f).name: sha256(f)
            for f in (
                __file__,
                repair.__file__,
                cuts.__file__,
            )
        },
    }


def learnable(row):
    for t, (a, b) in zip(row["contacts"], row["play"], strict=True):
        if not any(u <= t <= v for u, v in row["uncertain_attempts"]):
            yield t, a, b


def examples(games, margin):
    samples = []
    for g in games:
        r = g["basis"]
        peaks = (r["indices"] + 0.5) / 10
        for t, _, b in learnable(g["row"]):
            if not len(peaks):
                continue
            j = int(np.argmin(abs(peaks - t)))
            if abs(peaks[j] - t) > 1:
                continue
            anchor = peaks[j] + r["anchor"][j]
            target = next(b1 for a1, b1 in g["row"]["target"] if a1 <= t < b1)
            y = np.clip(target - anchor if g["paired"] else 0.4, 0.1, 1.8)
            samples.append((g["fold"], r["matrix"][j], b - anchor + margin, y))
    return samples


def measure(games, config, key="basis"):
    common = total = keep = lost = miss = 0
    scores = []
    for g in games:
        spec = config if "lead" in config else config[g["fold"]]
        mask = cuts.bits(g["x"], g[key], spec) or g["full"]
        missing = g["must"] & ~mask
        keep += mask.bit_count()
        lost += missing.bit_count()
        miss += len(dec.spans(missing, g["n"], g["n"] / 10))
        if g["paired"]:
            a = (mask & g["goal"]).bit_count()
            b = (mask | g["goal"]).bit_count()
            common += a
            total += b
            scores.append(a / b)
    return dict(
        iou=common / total,
        mean_iou=float(np.mean(scores)),
        seconds=keep / 10,
        uncovered_seconds=lost / 10,
        uncovered_regions=miss,
    )


def detector(games):
    best = None
    for threshold in np.arange(-3, 3.01, 0.125):
        scores = []
        for g in games:
            r = g["cand"]
            times = r["center"][r["strength"] >= threshold]
            scores.append(
                dec.detector_score(g["row"]["contacts"], g["row"]["faults"], times)
            )
        s = dec.combine_detection(scores)
        rank = (s["f1"], s["recall"], s["faults_matched"])
        if best is None or rank > best[0]:
            best = (rank, dict(logit=float(threshold), **s))
    recall = []
    for g in games:
        r = g["cand"]
        keep = (r["strength"] >= -3.0) | (g["x"]["cue"][r["indices"]] >= -2.2)
        recall.append(
            dec.detector_score(
                g["row"]["contacts"], g["row"]["faults"], r["center"][keep]
            )
        )
    return dict(
        sequence=best[1],
        sequence_high=dict(logit=-3.0, cue=-2.2, **dec.combine_detection(recall)),
    )


def choose(games):
    for g in games:
        g["basis"] = cuts.basis(g["x"], g["cand"])
        g["local"] = cuts.basis(g["x"], g["cand"], True)
    selected = {}

    def add(mode, spec, key="basis", validation=None):
        report = measure(games, spec, key)
        print(
            mode,
            round(report["iou"], 4),
            report["uncovered_seconds"],
            validation,
            flush=True,
        )
        selected[mode] = dict(setting=spec, **report)
        if validation:
            selected[mode]["leave_group"] = validation

    best = detector(games)
    add(
        "sequence_style",
        dict(logit=best["sequence"]["logit"], cue=0, lead=1.35, minimum=1.85, gap=11),
    )
    narrow = dict(logit=-3.0, cue=-2.2, lead=1.9, minimum=2.20, gap=12)
    folds = sorted({g["fold"] for g in games})
    for mode, ridge, margin, floor, bonus, guard in (
        ("sequence_short", 0.003, 0.10, 0.26, 0.0, False),
        ("sequence", 0.025, 0.35, 0.48, 0.10, True),
    ):
        base = dict(narrow, floor=floor, extra=bonus)
        if guard:
            base.update(
                lead=2.12,
                minimum=2.50,
                risk=dict(q=0.30, end=0.90, long=0.72),
                preserve=[
                    ("live", 1, 3, 5),
                    ("phase_peak", -1.5, 19, 23),
                    ("contact_peak", -2.0, 19, 23),
                    ("late", 0.25, 3, 14),
                ],
            )
        samples = examples(games, margin)
        # Diagnostic only. The other temporal heads have already been
        # cross-fitted, so full independence only holds for the final test.
        leave = {k: dict(base, allowance=bounds.fit(samples, ridge, k)) for k in folds}
        valid = measure(games, leave)
        spec = dict(base, allowance=bounds.fit(samples, ridge))
        add(mode, spec, validation=valid)
        if mode == "sequence_short":
            add("sequence_local", dict(spec, current_only=True), "local")
            # Fixed ablations re-evaluate using the same weights and changed inputs.
            fast = dict(
                spec,
                lead=1.65,
                minimum=2.12,
                extra=-0.38,
                floor=0.2,
                logit=-1.6,
                cue=-1.5,
            )
            add("sequence_fast", fast)
        else:
            # Additional, higher-sensitivity guard for ambiguous exits.
            extra = dict(
                spec,
                lead=2.35,
                minimum=2.65,
                extra=0.35,
                risk=dict(q=0.50, end=1.40, long=0.95),
                preserve=spec["preserve"]
                + [("style", 0.5, 1, 2), ("history", 0, 3, 18)],
            )
            add("sequence_guard", extra)
    return selected, best


def train(experiment, cache, destination, pilot=False):
    start = time.perf_counter()
    if not pilot and (destination / "lock.json").exists():
        raise FileExistsError("Use a fresh sequence directory")
    games, paths = fit.data(
        experiment, cache, pilot, experiment / ("seq-pilot" if pilot else "seq-dev")
    )
    repair.corrected(games)
    models, metrics = fit.stack(games)
    selected, detect = choose(games)
    print("Cross-fitted readouts", metrics, "Detector", detect, flush=True)
    if pilot:
        return
    upstream = experiment / "precision/lock.json"
    recipe = read_json(upstream)
    check_file(OUT / "train.json", recipe["train"])
    check_file(OUT / "blind.json", recipe["blind"])
    check_file(experiment / "align-fit/recipe.json", recipe["recipe"])
    if recipe["held_out"] != {g["sid"]: g["fold"] for g in games}:
        raise ValueError("Inconsistent recording folds")
    destination.mkdir(parents=True, exist_ok=True)
    proofs = {}
    for scale in fit.oc.SEEDS:
        path = paths["all", scale]
        target = destination / path.name
        shutil.copyfile(path, target)
        proofs[path.name] = sha256(target)
    write(
        destination / "lock.json",
        dict(
            created=datetime.now(timezone.utc).isoformat(),
            base=recipe["base"],
            fusion=recipe["fusion"],
            precision=sha256(upstream),
            train=recipe["train"],
            blind=recipe["blind"],
            audit=sha256(repair.AUDIT),
            code=code(),
            recipe=sha256(experiment / "outcome-fit/recipe.json"),
            models=models,
            classification=metrics,
            selected=selected,
            contacts=detect,
            files=proofs,
            held_out=recipe["held_out"],
            declined=recipe["declined"],
            elapsed_seconds=time.perf_counter() - start,
            scope="Additional calibration with high-rate training corrections. The delivery score uses local sound and sight. Comparing adjacent player formations and the gap between predicted attempts informs the estimated probability of a first fault. The conditional models estimate action and edit ends separately. Cross-fitted diagnostics on development data may be optimistic. All unmarked test recordings are reserved for scoring after lock.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("experiment", "cache", "destination"):
        p.add_argument(name, type=Path)
    p.add_argument("--pilot", action="store_true")
    train(**vars(p.parse_args()))
