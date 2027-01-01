"""Calibrate the boundary and safety tradeoff using only cross-fitted training scores."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import time

import numpy as np

from roundnet import (
    serve_decisions as dec,
    serve_precision as pr,
    serve_alignment as alg,
)
from roundnet.intervals import read_json, sha256
from scripts import train_serve_alignment as align
from scripts import fit_serve_boundaries as bounds
from scripts.prepare_serve_editor import OUT, write
from scripts.score_fault_pairs import check_file


def code():
    return {
        **align.implementation(),
        Path(pr.__file__).name: sha256(pr.__file__),
        Path(bounds.__file__).name: sha256(bounds.__file__),
        Path(bounds.edge.__file__).name: sha256(bounds.edge.__file__),
        Path(__file__).name: sha256(__file__),
    }


def get_games(experiment, pilot):
    data, base = align.train_data(experiment, pilot)
    folder = experiment / ("align-pilot" if pilot else "align-fit")
    rec = folder / "recipe.json"
    check_file(rec, read_json(folder / "complete.json")["recipe"])
    recipe = read_json(rec)
    check_file(OUT / "train.json", recipe["train"])
    check_file(OUT / "blind.json", recipe["blind"])
    check_file(experiment / "phase-fit" / "recipe.json", recipe["phase"])
    check_file(experiment / "impact-fit" / "recipe.json", recipe["impact"])
    if (
        recipe["pilot"] != pilot
        or recipe["base"] != base
        or recipe["code"] != align.implementation()
        or recipe["seeds"] != list(align.MODELS)
    ):
        raise ValueError("Inconsistent phase alignment")
    active = {s: g["fold"] for s, g in data.items() if not g["decline"]}
    if active != recipe["folds"]:
        raise ValueError("Declined recordings have changed")
    for s, g in data.items():
        g["aligned"] = []
    for fold in sorted(set(active.values())):
        test = {s for s, k in active.items() if k == fold}
        for seed in align.MODELS:
            path = folder / f"align-{fold}-{seed}.npz"
            r = read_json(path.with_suffix(".json"))
            check_file(path, r["scores"])
            if set(r["test"]) != test or set(r["train"]) != set(active) - test:
                raise ValueError("Wrong held-out predictions")
            with np.load(path, allow_pickle=False) as z:
                if set(z.files) != test:
                    raise ValueError("Missing validation games")
                for sid in test:
                    data[sid]["aligned"].append(z[sid])
    games = []
    for sid in active:
        g = data[sid]
        x = pr.signals(g["raw"], g["impact"], g["phases"], g["aligned"])
        row = g["row"]
        n = len(x["strike"])
        guards = row["uncertain_attempts"]
        confirm = [
            not any(u <= a + 0.001 and v >= b - 0.001 for u, v in guards)
            for a, b in row["play"]
        ]
        windows = alg.normalized_play(row)
        must = [w for ok, w in zip(confirm, windows) if ok]
        legacy = [w for ok, w in zip(confirm, row["play"]) if ok]
        games.append(
            dict(
                sid=sid,
                n=n,
                x=x,
                fold=g["fold"],
                row=row,
                must=dec.window_bits(must, n),
                margin=dec.window_bits(must, n, 0.25),
                original=dec.window_bits(legacy, n),
                all=dec.window_bits(row["play"], n),
                goal=dec.window_bits(row["target"], n),
                paired=row["paired"],
                full=(1 << n) - 1,
            )
        )
    return games, recipe


def tune_contacts(games):
    best = None
    for k in ("cue", "strike", "either", "phase"):
        peaks = [dec.peaks(g["x"][k]) for g in games]
        for threshold in np.arange(-5, 2.25, 0.125):
            results = [
                dec.detector_score(
                    g["row"]["contacts"],
                    g["row"]["faults"],
                    [t for t, v in hits if v >= threshold],
                )
                for g, hits in zip(games, peaks)
            ]
            r = dec.combine_detection(results)
            rank = (r["f1"], r["recall"], r["faults_matched"], -r["median_abs_seconds"])
            if best is None or rank > best[0]:
                best = (rank, dict(name=k, logit=float(threshold), **r))
    return best[1]


def candidates():
    for k in (
        "soft_strike",
        "soft_serve",
        "soft_lead",
        "soft_play",
        "signal",
        "reposition",
        "prepare",
    ):
        for v in (-3, -2, -1, 0, 1, 2):
            for a, b in (
                (4, 5),
                (8, 3),
                (13, 8),
                (18, 20),
                (21, 21),
                (25, 23),
                (29, 8),
            ):
                yield (k, v, a, b)
    for k in (
        "soft_return",
        "soft_exchange",
        "soft_finish",
        "soft_end",
        "weak_reset",
        "slow_exit",
        "unclear_exit",
        "after_return",
        "tail",
        "boundary",
        "active_tail",
        "fading",
        "late_motion",
        "last_hit",
    ):
        for v in (-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5):
            for b in (3, 6, 9, 12, 15, 18, 22, 25, 29, 32):
                yield (k, v, 5, b)
    # Local impact hypotheses can be protected with short, directional windows.
    for k in ("contact_peak", "aligned_peak", "phase_peak", "flight_peak"):
        for v in (-4, -3.5, -3, -2.5, -2, -1.5, -1, -0.5, 0, 1):
            for a, b in (
                (16, 21),
                (19, 23),
                (22, 21),
                (26, 25),
                (32, 28),
                (42, 20),
                (15, 30),
            ):
                yield (k, v, a, b)
    for k in ("strike", "vision", "phase", "cue", "either", "mic"):
        for v in (-2, -1, 0, 1, 2, 2.5, 3):
            for a, b in ((12, 16), (15, 16), (18, 19), (23, 23), (28, 17)):
                yield (k, v, a, b)
    # Extension decisions do not have to be symmetric with the toss.
    for k in (
        "late",
        "risk",
        "follow",
        "extension",
        "late_peak",
        "finish",
        "ending",
        "flight",
    ):
        for v in (-3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3):
            for b in (5, 8, 11, 14, 17, 20, 23, 26, 29, 32):
                yield (k, v, 3, b)
    for k in (
        "style",
        "live",
        "reset",
        "court",
        "editor",
        "active",
        "history",
        "approach",
    ):
        for v in (-2, -1, 0, 1, 2, 3, 4):
            for a, b in (
                (2, 2),
                (4, 8),
                (4, 13),
                (3, 17),
                (3, 20),
                (2, 24),
                (8, 3),
                (13, 4),
                (19, 3),
                (26, 3),
                (32, 2),
            ):
                yield (k, v, a, b)


def quality(games, setting):
    totals = {k: 0 for k in ("must", "margin", "original", "all")}
    m = []
    intersection = union = duration = paired_keep = 0
    for g in games:
        b = pr.assemble(g["x"], setting)
        if not b:
            b = g["full"]
        for key in totals:
            totals[key] += (g[key] & ~b).bit_count()
        duration += b.bit_count()
        if g["paired"]:
            i = (g["goal"] & b).bit_count()
            u = (g["goal"] | b).bit_count()
            m.append(i / u)
            intersection += i
            union += u
            paired_keep += b.bit_count()
    return dict(
        mean_iou=float(np.mean(m)),
        iou=intersection / union,
        uncovered_seconds={k: t / 10 for k, t in totals.items()},
        seconds=duration / 10,
        paired_seconds=paired_keep / 10,
    )


def pack(masks):
    value = 0
    for bits, n in masks:
        value = (value << n) | bits
    return value


def compile_guards(games):
    table = {}
    for spec in candidates():
        table[spec] = pack((pr.vote(g["x"], *spec), g["n"]) for g in games)
    return table


def core(games):
    best = None
    for v in (-0.5, 0, 0.25, 0.5, 0.75, 1, 1.5):
        for u in (-1, 0, 1, 2):
            for a, b in ((12, 14), (13, 16), (15, 17)):
                spec = dict(
                    include=[("style", v, 0, 0), ("contact_peak", u, a, b)], gap=12
                )
                report = quality(games, spec)
                if not best or report["iou"] > best[0]:
                    best = report["iou"], spec
    return best[1]


def protect(games, table, base, key, subset=None):
    """Greedy set cover, charging for out-of-target time, then eliminate redundancy.

    Selection is over a common menu of global guards. No per-game threshold
    or stored identity is used in the resulting decision rule.
    """

    def bits(k):
        return pack(
            (g[k] if (subset is None or g["fold"] in subset) else 0, g["n"])
            for g in games
        )

    paired = pack((g["full"] if g["paired"] else 0, g["n"]) for g in games)
    scope = bits("full")
    goal = bits("goal")
    wanted = bits(key)
    cost = scope & ~goal
    extra = cost & paired
    seed = pack((pr.assemble(g["x"], base), g["n"]) for g in games)
    keep = seed
    selected = []
    while wanted & ~keep:
        gap = wanted & ~keep
        best = None
        for spec, m in table.items():
            cover = (gap & m).bit_count()
            if not cover:
                continue
            add = m & ~keep
            price = (
                (extra & add).bit_count()
                + 0.15 * (cost & add).bit_count()
                + 0.015 * (scope & add).bit_count()
            )
            rank = ((price + 50) / cover, -cover, spec)
            if best is None or rank < best[0]:
                best = rank, spec
        if best is None:
            raise ValueError(f"No combination protects {gap.bit_count()} ticks")
        selected.append(best[1])
        keep |= table[best[1]]
    for spec in list(selected):
        keep = seed
        for other in selected:
            if spec != other:
                keep |= table[other]
        if not wanted & ~keep:
            selected.remove(spec)
    return dict(include=base["include"] + selected, gap=base["gap"])


def choose(games):
    start = time.perf_counter()
    base = core(games)

    def show(name, setting):
        r = quality(games, setting)
        print(
            name,
            round(r["iou"], 4),
            r["uncovered_seconds"],
            setting["include"],
            flush=True,
        )
        return dict(setting=setting, **r)

    selected = {"precision_style": show("precision_style", base)}
    table = compile_guards(games)
    print("Menu", len(table), round(time.perf_counter() - start, 2), flush=True)
    for mode, key in (
        ("precision_short", "must"),
        ("precision", "margin"),
        ("precision_strict", "original"),
    ):
        spec = protect(games, table, base, key)
        selected[mode] = show(mode, spec)
        if selected[mode]["uncovered_seconds"][key] != 0:
            raise ValueError("Coverage mismatch")
    source = selected["precision"]["setting"]
    for mode, ridge, margin, trim_lead in (
        ("precision_tail", 0.05, 0.45, False),
        ("precision_edge", 0.0025, 0.25, True),
    ):
        preserve = [
            ("contact_peak", -2, 16, 21),
            ("live", 0.5, 3, 5),
            ("extension", 1, 2, 8),
        ]
        config = dict(preserve=preserve, min_seconds=2.8)
        for name, reverse in (("right", False), ("left", True)):
            if reverse and not trim_lead:
                continue
            samples = bounds.training(games, source, reverse, margin)
            config[name] = bounds.fit(samples, ridge)
        spec = dict(source, edge=config)
        selected[mode] = show(mode, spec)
        if selected[mode]["uncovered_seconds"]["margin"] != 0:
            raise ValueError("Trimming lost a protected training cell")
    return selected


def train(experiment, destination, pilot):
    if (destination / "lock.json").exists():
        raise FileExistsError("Use a new destination")
    start = time.perf_counter()
    games, recipe = get_games(experiment, pilot)
    selected = choose(games)
    contacts = tune_contacts(games)
    print("Aligned contact detection", contacts, flush=True)
    if pilot:
        return
    destination.mkdir(parents=True, exist_ok=True)
    proofs = {}
    for directory, prefix, seeds, expected in (
        (
            "phase-fit",
            "phase",
            align.phase.SEEDS.values(),
            set(recipe["folds"]) | set(recipe["declined"]),
        ),
        ("align-fit", "align", align.MODELS, set(recipe["folds"])),
    ):
        for seed in seeds:
            path = experiment / directory / f"{prefix}-all-{seed}.pt"
            r = read_json(path.with_suffix(".json"))
            check_file(path, r["weights"])
            if r["test"] or set(r["train"]) != expected or r["seed"] != seed:
                raise ValueError("Incomplete final weights")
            target = destination / path.name
            shutil.copyfile(path, target)
            proofs[path.name] = sha256(target)
    lock = experiment / "fusion/lock.json"
    supplemental = read_json(lock)
    if (
        supplemental["base"] != recipe["base"]
        or supplemental["impact_recipe"] != recipe["impact"]
        or supplemental["coarse"]
    ):
        raise ValueError("Expected matching sound model")
    write(
        destination / "lock.json",
        dict(
            created=datetime.now(timezone.utc).isoformat(),
            base=recipe["base"],
            fusion=sha256(lock),
            train=recipe["train"],
            blind=recipe["blind"],
            code=code(),
            files=proofs,
            selected=selected,
            contacts=contacts,
            held_out=recipe["folds"],
            declined=recipe["declined"],
            recipe=sha256(experiment / "align-fit/recipe.json"),
            elapsed_seconds=time.perf_counter() - start,
            scope="Development only. Combine out-of-fold scores from the frozen editorial and serve heads with two directional models and high-rate microphone evidence. Learn timing on other groups, use pooled training folds to set global safety thresholds. Single-source test predictions use no timing hints. Stacking and model selection can make the internal estimate optimistic.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--pilot", action="store_true")
    train(**vars(p.parse_args()))
