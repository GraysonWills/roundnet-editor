"""Freeze high-rate audio and a second, late audiovisual readout before source review."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import time

import numpy as np

from roundnet import (
    serve_fusion as fusion,
    serve_refinement as ref,
    serve_decisions as dec,
)
from roundnet.intervals import read_json, sha256
from scripts.calibrate_serve_editor import out_of_fold, STRENGTHS
from scripts.deploy_serve_editor import open_model, variants
from scripts.prepare_serve_editor import OUT, write
from scripts.score_fault_pairs import check_file
from scripts.train_serve_impacts import implementation, SEEDS


def code():
    return {
        **implementation(),
        **{
            Path(p).name: sha256(p)
            for p in (__file__, fusion.__file__, ref.__file__, dec.__file__)
        },
    }


def acoustic_scores(folder, rows):
    recipe = read_json(folder / "recipe.json")
    check_file(folder / "recipe.json", read_json(folder / "complete.json")["recipe"])
    check_file(OUT / "train.json", recipe["train"])
    check_file(OUT / "blind.json", recipe["blind"])
    if (
        recipe["smoke"]
        or recipe["code"] != implementation()
        or recipe["seeds"] != list(SEEDS)
    ):
        raise ValueError("Not a complete impact run")
    inputs = {g["source_id"]: [] for g in rows}
    for fold in sorted({r["fold"] for r in rows}):
        test = {g["source_id"] for g in rows if g["fold"] == fold}
        for seed in SEEDS:
            path = folder / f"impact-{fold}-{seed}.npz"
            r = read_json(path.with_suffix(".json"))
            check_file(path, r["scores"])
            if set(r["test"]) != test or set(r["train"]) != set(inputs) - test:
                raise ValueError("Overlapping impact folds")
            with np.load(path, allow_pickle=False) as z:
                if set(z.files) != test:
                    raise ValueError("Impact fold scores changed")
                for sid in test:
                    inputs[sid].append(z[sid])
    return {s: np.mean(a, axis=0) for s, a in inputs.items()}


def game(row, raw, impact, choice):
    cfg, strength, mode = variants(choice)["court"]
    i = STRENGTHS.index(strength)
    editor = dec.editorial_score(raw["editor"][i])
    guard = dec.detector_score_curve(raw, mode, i)
    n = len(editor)
    main = dec.decision(editor, guard, cfg, row["video_duration"])
    required = [
        (a, b)
        for a, b in row["play"]
        if not any(
            u <= a + 0.001 and v >= b - 0.001 for u, v in row["uncertain_attempts"]
        )
    ]
    return dict(
        row=row,
        fold=row["fold"],
        paired=row["paired"],
        n=n,
        x=fusion.features(raw, impact, i),
        y=fusion.labels(row, n),
        impact=fusion.acoustic(impact),
        decline=dec.unreliable(editor, cfg),
        original=dec.window_bits(main, n),
        goal=dec.window_bits(row["target"], n),
        must=dec.window_bits(required, n),
        margin=dec.window_bits(required, n, 0.25),
        all=dec.window_bits(row["play"], n),
    )


def tune_contacts(games, mode):
    peaks = [
        dec.peaks(g["impact"] if mode == "impact" else g["logits"][:, 0]) for g in games
    ]
    best = None
    for level in np.arange(-7, 4.1, 0.125):
        metrics = dec.combine_detection(
            [
                dec.detector_score(
                    g["row"]["contacts"],
                    g["row"]["faults"],
                    [t for t, s in pulses if s >= level],
                )
                for g, pulses in zip(games, peaks)
            ]
        )
        if not best or (metrics["f1"], metrics["recall"]) > (
            best["f1"],
            best["recall"],
        ):
            best = dict(logit=float(level), **metrics)
    return best


def policies(games):
    # Fit compactness under multiple pre-declared coverage constraints.
    # The original decoder remains the study's primary analysis.
    styles = [
        (a, b, c)
        for a in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
        for b, c in ((0, 0), (3, 3), (4, 8))
    ]
    services = [
        (a, b, c)
        for a in (
            -7.0,
            -6.0,
            -5.0,
            -4.5,
            -4.0,
            -3.5,
            -3.0,
            -2.5,
            -2.0,
            -1.0,
            0.0,
            1.0,
            3.0,
        )
        for b, c in ((10, 10), (13, 14), (15, 17), (18, 23), (23, 27))
    ]
    lives = [
        (a, b, c)
        for a in (
            -6.0,
            -5.0,
            -4.0,
            -3.0,
            -2.0,
            -1.5,
            -1.0,
            -0.5,
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
        )
        for b, c in (
            (0, 0),
            (0, 5),
            (3, 7),
            (4, 11),
            (8, 12),
            (8, 17),
            (12, 19),
            (16, 23),
            (20, 28),
        )
    ]
    lives.append((-1.0e4, 0, 0))
    games = sorted(
        games, key=lambda g: (g["decline"], not g["paired"], -g["must"].bit_count())
    )
    npaired = sum(g["paired"] for g in games)
    for g in games:
        for i, name, levels in (
            (0, "service", services),
            (1, "style", styles),
            (2, "live", lives),
        ):
            g[name] = {k: dec.above(g["logits"][:, i], *k) for k in levels}
    best = {}
    for style in styles:
        for live in lives:
            pref = [g["style"][style] | g["live"][live] for g in games]
            for service in services:
                score = 0.0
                lost = margin = extra = uncertain = fallback = 0
                for g, base in zip(games, pref):
                    cut = (
                        0
                        if g["decline"]
                        else dec.close_gaps(base | g["service"][service], g["n"], 12)
                    )
                    if not cut:
                        cut = (1 << g["n"]) - 1
                        fallback += 1
                    lost += (g["must"] & ~cut).bit_count()
                    margin += (g["margin"] & ~cut).bit_count()
                    uncertain += (g["all"] & ~cut).bit_count()
                    extra += (cut & ~g["goal"]).bit_count()
                    if g["paired"]:
                        score += (
                            (cut & g["goal"]).bit_count()
                            / (cut | g["goal"]).bit_count()
                            / npaired
                        )
                rank = score, -lost, -margin, -uncertain, -extra
                for mode, valid in (
                    ("fusion", margin == 0),
                    ("fusion_short", lost == 0),
                    ("fusion_style", True),
                ):
                    if valid and (mode not in best or rank > best[mode][0]):
                        spec = dict(style=style, live=live, service=service, gap=12)
                        best[mode] = (
                            rank,
                            dict(
                                setting=spec,
                                mean_iou=score,
                                lost_seconds=lost / 10,
                                margin_lost_seconds=margin / 10,
                                including_uncertain_lost_seconds=uncertain / 10,
                                extra_seconds=extra / 10,
                                abstentions=fallback,
                            ),
                        )
    if set(best) != {"fusion", "fusion_short", "fusion_style"}:
        raise ValueError("No conservative setting")
    data = {k: r for k, (_, r) in best.items()}
    data["fusion_guard"] = dict(
        setting=dict(data["fusion"]["setting"], include_original=True)
    )
    return data


def train(experiment, destination, coarse=False):
    if (destination / "lock.json").exists():
        raise FileExistsError("Keep existing locks intact")
    start = time.perf_counter()
    checkpoint = experiment / "checkpoint"
    _, choice, lock = open_model(checkpoint)
    check_file(OUT / "train.json", lock["training"])
    check_file(OUT / "blind.json", lock["blind"])
    rows = read_json(OUT / "train.json")["games"]
    folders = [experiment / f["folder"] for f in choice["inputs"]]
    for f, path in zip(choice["inputs"], folders):
        check_file(path / "recipe.json", f["sha256"])
    acoustic = experiment / "impact-fit"
    scores = out_of_fold(folders, rows)
    audio = acoustic_scores(acoustic, rows)
    if coarse:
        # Retrain the same late readout without the high-rate microphone scores.
        # The ordinary 10 Hz audio features remain in the editor and detector.
        audio = {sid: np.zeros_like(z) for sid, z in audio.items()}
    data = [
        game(r, scores[r["source_id"]], audio[r["source_id"]], choice) for r in rows
    ]
    folds = {}
    for fold in sorted({g["fold"] for g in data}):
        w = fusion.fit(data, fold)
        ids = []
        for g in data:
            if g["fold"] == fold:
                g["logits"] = g["x"] @ w
                ids.append(g["row"]["source_id"])
        folds[fold] = ids
        print("Fusion fold", fold, round(time.perf_counter() - start, 2), flush=True)
    contacts = {
        k: tune_contacts(data, k)
        for k in (("fusion",) if coarse else ("impact", "fusion"))
    }
    print("Cross-fitted contacts", contacts, flush=True)
    selected = policies(data)
    print("Calibration", selected, flush=True)
    weight = fusion.fit(data, "all")
    destination.mkdir(parents=True, exist_ok=True)
    np.save(destination / "fusion.npy", weight)
    proofs = {"fusion.npy": sha256(destination / "fusion.npy")}
    for seed in () if coarse else SEEDS:
        name = f"impact-all-{seed}.pt"
        proof = read_json((acoustic / name).with_suffix(".json"))
        check_file(acoustic / name, proof["weights"])
        if proof["test"] or set(proof["train"]) != set(scores):
            raise ValueError("Invalid impact refit")
        shutil.copyfile(acoustic / name, destination / name)
        proofs[name] = sha256(destination / name)
    write(
        destination / "lock.json",
        dict(
            created=datetime.now(timezone.utc).isoformat(),
            code=code(),
            base=sha256(checkpoint / "lock.json"),
            train=lock["training"],
            blind=lock["blind"],
            held_out=folds,
            files=proofs,
            coarse=coarse,
            selected=selected,
            contacts=contacts,
            strength=choice["selected"]["court"]["strength"],
            impact_recipe=sha256(acoustic / "recipe.json"),
            declined=[g["row"]["source_id"] for g in data if g["decline"]],
            elapsed_seconds=time.perf_counter() - start,
            scope="Supplemental comparison proposed after the six-game study and before reviewing the five confirmation games. Cross-fit composite timing on training-fold predictions. Compare inclusion and exclusion of the 100 Hz microphone head. The main editor is unchanged.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--coarse", action="store_true")
    train(**vars(p.parse_args()))
