"""Select the protective automatic editor and independent controls from development games."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import time

import numpy as np

from roundnet import serve_protection as p, serve_decisions as dec
from roundnet.compare_edits import compare
from roundnet.intervals import read_json, sha256
from roundnet.point_editor import subtract, span
from scripts import fit_serve_protection as fit
from scripts.prepare_serve_editor import OUT, write
from scripts.score_fault_pairs import check_file
from scripts.score_serve_editor import pooled_overlap


def code():
    return {**fit.code(), Path(__file__).name: sha256(__file__)}


def setting(**kwargs):
    base = dict(
        attack=-2.7,
        cue=-2,
        support=-1.2,
        lead=1.65,
        minimum=2.08,
        upper=-0.10,
        live=0.1,
        floor=0.1,
        long=0.15,
        tail=-0.25,
        pre=0,
        post=0,
        gap=13,
        include=[],
        block=(0.30, 23, 42),
    )
    return dict(base, **kwargs)


def measure(games, config, detail=True):
    rows = []
    common = total = keep = 0
    missing = {k: 0 for k in ("must", "confirmed", "standard", "safety", "all")}
    windows = contacts = miss_contacts = lost_windows = lost_time = 0
    per_game = {}
    for g in games:
        row = g["row"]
        cfg = config if "attack" in config else config[g["fold"]]
        mask = p.bits(g["x"], g["r"], cfg) or g["full"]
        for key in missing:
            missing[key] += (g[key] & ~mask).bit_count()
        keep += mask.bit_count()
        if g["paired"]:
            common += (mask & g["goal"]).bit_count()
            total += (mask | g["goal"]).bit_count()
        if not detail:
            continue
        kept = dec.spans(mask, g["n"], row["video_duration"])
        record = {}
        if g["paired"]:

            def doc(spans):
                return dict(
                    duration=row["video_duration"],
                    source_sha256=row["source_sha256"],
                    kept=[dict(start=a, end=b) for a, b in spans],
                )

            result = compare(doc(row["target"]), doc(kept))
            record["corrected"] = result
            rows.append(result)
        gaps = []
        clipped = []
        for t, a, b in fit.previous.learnable(row):
            windows += 1
            contacts += 1
            if not any(u <= t < v for u, v in kept):
                miss_contacts += 1
                clipped.append(t)
            z = subtract([(a, b)], kept)
            if z:
                gaps += z
                lost_windows += 1
                lost_time += span(z)
        per_game[g["sid"]] = dict(
            record, missed_contacts=clipped, lost=gaps, kept=kept, fold=g["fold"]
        )
    result = dict(
        iou=common / total,
        seconds=keep / 10,
        uncovered_seconds={k: v / 10 for k, v in missing.items()},
    )
    if detail:
        result.update(
            paired=pooled_overlap(rows),
            contacts=contacts,
            contacts_cut=miss_contacts,
            windows=windows,
            windows_lost=lost_windows,
            seconds_lost=lost_time,
            games=per_game,
        )
    return result


def detector(games):
    best = {}
    for key in ("second_view", "recovery"):
        curves = [dec.peaks(g["x"][key], 1.8) for g in games]
        score = None
        for v in np.arange(-3, 3.01, 0.125):
            checks = []
            for g, peaks in zip(games, curves, strict=True):
                checks.append(
                    dec.detector_score(
                        g["row"]["contacts"],
                        g["row"]["faults"],
                        [t for t, z in peaks if z >= v],
                    )
                )
            r = dec.combine_detection(checks)
            rank = (r["f1"], r["recall"], r["faults_matched"])
            if score is None or rank > score:
                score = rank
                best[key] = dict(curve=key, level=float(v), **r)
    return best


def select(games, configs, key):
    options = []
    for spec in configs:
        result = measure(games, spec, False)
        if result["uncovered_seconds"][key] > 0:
            continue
        options.append((result["iou"], -result["seconds"], spec))
    if not options:
        raise ValueError("Unable to cover the development actions with " + key)
    return max(options, key=lambda a: a[:2])[-1]


def preset(name):
    if name == "protected":
        return dict(
            lead=1.88,
            minimum=2.35,
            live=0.40,
            upper=0.16,
            tail=0.05,
            long=0.65,
            floor=0.27,
            block=(0.30, 24, 42),
            include=[
                ("recovery_peak", -0.85, 19, 24),
                ("shadow_peak", 0.55, 21, 32),
                ("retry_peak", -0.15, 19, 24),
                ("last_motion", 0.15, 3, 14),
                ("live", 1.0, 2, 5),
            ],
        )
    if name == "protected_short":
        return dict(
            attack=-2.0,
            cue=-1.6,
            support=-0.8,
            lead=1.7,
            minimum=2.12,
            live=0.2,
            long=0.35,
            tail=-0.15,
            block=(0.39, 19, 32),
            include=[
                ("recovery_peak", -0.65, 17, 21),
                ("shadow_peak", 0.9, 19, 27),
                ("last_motion", 1.0, 2, 8),
            ],
        )
    if name == "protected_guard":
        return dict(
            lead=2.15,
            minimum=2.58,
            live=0.68,
            upper=0.2,
            tail=0.44,
            long=0.85,
            floor=0.52,
            post=0.10,
            block=(0.20, 35, 58),
            include=[
                ("recovery_peak", -1.65, 21, 30),
                ("shadow_peak", 0.05, 24, 38),
                ("retry_peak", -0.8, 21, 26),
                ("ongoing", -0.45, 5, 17),
                ("live", 0.3, 3, 7),
                ("active", 0.3, 3, 5),
                ("phase_peak", -1.35, 20, 24),
            ],
        )
    if name == "protected_style":
        return dict(
            attack=-0.25,
            cue=0.1,
            support=0.55,
            lead=1.28,
            minimum=1.65,
            upper=-0.75,
            live=-0.2,
            floor=-0.65,
            long=0.12,
            tail=-0.83,
            block=(0.55, 10, 25),
            include=[],
        )
    raise ValueError("Unknown protection profile")


def choose(games):
    selected = {}
    details = {}
    metrics = detector(games)
    print("Detector calibration", metrics, flush=True)
    folds = sorted({g["fold"] for g in games})
    for key, legacy, margin, need in (
        ("protected", True, 0.15, "safety"),
        ("protected_short", False, 0.10, "standard"),
        ("protected_style", False, None, None),
    ):
        configs = []
        for ridge in (0.0025, 0.006, 0.016):
            edges = fit.both(games, legacy, ridge, margin)
            base = setting(**preset(key), **edges)
            if need:
                # If any supervised contact lacked a good proposal, allow
                # successively more sensitive evidence to protect it.
                for extra in (
                    [],
                    [("phase_peak", -1.4, 21, 26), ("ongoing", -0.2, 4, 16)],
                    [
                        ("phase_peak", -2.5, 25, 32),
                        ("ongoing", -1.0, 5, 24),
                        ("recovery_peak", -2.5, 24, 31),
                        ("style", 0.2, 2, 3),
                    ],
                    [
                        ("mic", -1.5, 30, 54),
                        ("style", -1.6, 9, 25),
                        ("active", -1, 15, 22),
                    ],
                ):
                    spec = dict(base, include=base["include"] + extra)
                    configs.append(spec)
                    if measure(games, spec, False)["uncovered_seconds"][need] == 0:
                        break
            else:
                configs.append(base)
        if need:
            config = select(games, configs, need)
        else:
            config = max(configs, key=lambda c: measure(games, c, False)["iou"])
        selected[key] = dict(setting=config, **measure(games, config, False))
        report = measure(games, config)
        details[key] = dict(calibrated=report)
        print(
            key,
            "calibrated",
            round(report["paired"]["kept_time_iou"], 4),
            "both edges",
            round(report["paired"]["clip_recall"], 4),
            "lost",
            report["seconds_lost"],
            "s",
            flush=True,
        )
        if need and report["uncovered_seconds"][need] != 0:
            raise ValueError("Incomplete protection of training actions")
        # Refit both edge models without this group. Earlier temporal
        # representations are cross-fitted, though the calibration menu
        # and stacking choices have still seen this development sample.
        ridge = config["left"]["ridge"]
        leave = {
            k: dict(config, **fit.both(games, legacy, ridge, margin, k)) for k in folds
        }
        report = measure(games, leave)
        details[key]["leave_group"] = report
        print(
            key,
            "leave group",
            round(report["paired"]["kept_time_iou"], 4),
            "both edges",
            round(report["paired"]["clip_recall"], 4),
            "lost",
            round(report["seconds_lost"], 2),
            "s",
            flush=True,
        )
        if key == "protected":
            for name, params in (
                (
                    "protected_no_block",
                    {k: v for k, v in config.items() if k != "block"},
                ),
                (
                    "protected_no_guards",
                    dict({k: v for k, v in config.items() if k != "block"}, include=[]),
                ),
                ("protected_guard", dict(config, **preset("protected_guard"))),
            ):
                if name == "protected_guard":
                    params["include"] = config["include"] + params["include"]
                selected[name] = dict(setting=params, **measure(games, params, False))
                if name == "protected_guard":
                    guarded = {
                        k: dict(params, left=cfg["left"], right=cfg["right"])
                        for k, cfg in leave.items()
                    }
                    details[name] = dict(
                        calibrated=measure(games, params),
                        leave_group=measure(games, guarded),
                    )
    return selected, metrics, details


def train(experiment, cache, destination, pilot=False):
    start = time.perf_counter()
    if not pilot and (destination / "lock.json").exists():
        raise FileExistsError("Choose a fresh calibration folder")
    # Reconstruct fold predictions from verified input streams and the
    # held-out outcome networks even if a local diagnostic cache exists.
    if not pilot:
        upstream = experiment / "sequence/lock.json"
        seq = read_json(upstream)
        check_file(OUT / "train.json", seq["train"])
        check_file(OUT / "blind.json", seq["blind"])
        check_file(fit.previous.repair.AUDIT, seq["audit"])
        check_file(experiment / "outcome-fit/recipe.json", seq["recipe"])
    games, file = fit.development(experiment, pilot, refresh=True, cache=cache)
    selected, detectors, details = choose(games)
    if pilot:
        return
    destination.mkdir(parents=True, exist_ok=True)
    wt = destination / file.name
    shutil.copyfile(file, wt)
    check_file(wt, read_json(file.with_suffix(".json"))["weights"])
    path = destination / "development.json"
    write(
        path,
        dict(
            scope="Development data only. Leave-group results refit both boundary readouts after withholding one group. Earlier stacked layers and operating choices can make this diagnostic optimistic.",
            groups=seq["held_out"],
            declined=seq["declined"],
            metrics=details,
        ),
    )
    write(
        destination / "lock.json",
        dict(
            created=datetime.now(timezone.utc).isoformat(),
            code=code(),
            sequence=sha256(upstream),
            train=seq["train"],
            blind=seq["blind"],
            source=OUT.name,
            context=sha256(experiment / "context-fit/recipe.json"),
            files={file.name: sha256(wt)},
            development=sha256(path),
            held_out=seq["held_out"],
            declined=seq["declined"],
            selected=selected,
            contacts=detectors,
            elapsed_seconds=time.perf_counter() - start,
            scope="The protected setting requires every confirmed development window plus 150 ms on both ends at the 10 Hz grid. Short uses 100 ms with standardized leads. Style has no such requirement. Coverage on future games is not guaranteed.",
        ),
    )
    print("Ready", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("experiment", "cache", "destination"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--pilot", action="store_true")
    train(**vars(parser.parse_args()))
