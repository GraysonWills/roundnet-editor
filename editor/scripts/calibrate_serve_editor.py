"""Choose all operating points on source-disjoint training folds, never on test action."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from roundnet import serve_decisions as dec
from roundnet.intervals import sha256, read_json
from scripts.prepare_serve_editor import OUT
from scripts.prepare_fault_pairs import write
from scripts.train_serve_editor import STRENGTHS, code_hashes


MODES = ("audio", "visual", "joint", "editor")
DETECTORS = (*MODES[:-1], "blend")
EDITOR_LEVELS = (
    -50.0,
    -6.0,
    -5.0,
    -4.0,
    -3.5,
    -3.0,
    -2.5,
    -2.0,
    -1.5,
    -1.0,
    -0.5,
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    2.5,
    3.0,
)
SERVICE_LEVELS = (
    -7.0,
    -6.0,
    -5.0,
    -4.5,
    -4.0,
    -3.5,
    -3.0,
    -2.5,
    -2.0,
    -1.5,
    -1.0,
    -0.5,
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    2.5,
    3.0,
    50.0,
)
PADS = (0, 3, 6, 9, 13, 17, 23, 30)
GUARDS = ((12, 8), (16, 12), (20, 16), (25, 20), (32, 28))
GATE = dict(logit=3.0, min_fraction=0.075)


def verify_fit(folder):
    r = read_json(folder / "recipe.json")
    if (
        r["smoke"]
        or r["code"] != code_hashes()
        or r["protocol"] != sha256(OUT / "protocol.json")
        or r["train"] != sha256(OUT / "train.json")
        or r["blind"] != sha256(OUT / "blind.json")
        or read_json(folder / "complete.json")["recipe"] != sha256(folder / "recipe.json")
    ):
        raise ValueError(f"Not a complete matching run: {folder}")
    return r


def out_of_fold(folders, rows):
    preds = {r["source_id"]: {k: [] for k in MODES} for r in rows}
    for folder in folders:
        recipe = verify_fit(folder)
        for mode in recipe["modes"]:
            for fold in sorted({r["fold"] for r in rows}):
                name = f"{mode}-{fold}-{recipe['seed']}"
                receipt = read_json(folder / (name + ".json"))
                path = folder / (name + ".npz")
                validation = {row["source_id"] for row in rows if row["fold"] == fold}
                if (
                    set(receipt["fit"]) != set(preds) - validation
                    or set(receipt["validation"]) != validation
                    or sha256(path) != receipt["scores"]
                ):
                    raise ValueError(f"Overlapping or changed fold {name}")
                with np.load(path, allow_pickle=False) as file:
                    if set(file.files) != validation:
                        raise ValueError("Incorrect fold outputs")
                    for sid in validation:
                        preds[sid][mode].append(file[sid])
    return {
        sid: {mode: np.mean(values, axis=0) for mode, values in item.items()} for sid, item in preds.items()
    }


def tune_contacts(rows, scores, mode, strength):
    # A separate operating threshold per detector prevents a logit scale shift
    # from being mistaken for better temporal localization.
    curves = [dec.peaks(dec.detector_score_curve(scores[row["source_id"]], mode, strength)) for row in rows]
    best = None
    for threshold in np.linspace(-6, 4, 81):
        result = dec.combine_detection(
            [
                dec.detector_score(r["contacts"], r["faults"], [t for t, p in curve if p >= threshold])
                for r, curve in zip(rows, curves)
            ]
        )
        if best is None or (result["f1"], result["recall"]) > (best["f1"], best["recall"]):
            best = dict(logit=float(threshold), **result)
    return best


def editor_candidates(signal):
    return {
        (level, pad): dec.above(signal, level, pad, pad)
        for level in EDITOR_LEVELS
        for pad in PADS
        if level != -50.0 or pad == 0
    }


def service_candidates(signal):
    return {
        (level, a, b): dec.above(signal, level, a, b)
        for level in SERVICE_LEVELS
        for a, b in GUARDS
        if level != 50.0 or a == 12
    }


def masks(rows, scores, strength, service_mode):
    games = []
    for row in rows:
        data = scores[row["source_id"]]
        editor = dec.editorial_score(data["editor"][strength])
        service = dec.serve_score(data[service_mode][strength])
        n = len(editor)
        goals = [dec.window_bits(row["play"], n, margin) for margin in (0, 0.35)]
        games.append(
            (
                n,
                editor_candidates(editor),
                service_candidates(service),
                dec.window_bits(row["target"], n),
                row["paired"],
                *goals,
            )
        )
    return games


def grid(rows, scores, strength, service_mode="joint"):
    games = masks(rows, scores, strength, service_mode)
    best = {}
    pairs = sum(r["paired"] for r in rows)
    for eh in games[0][1]:
        for sh in games[0][2]:
            quality = extra = lost = padded = paired_lost = 0
            for n, e, s, ref, paired, required, room in games:
                cut = dec.close_gaps(e[eh] | s[sh], n)
                missing = (required & ~cut).bit_count()
                lost += missing
                padded += (room & ~cut).bit_count()
                extra += (cut & ~ref).bit_count()
                if paired:
                    quality += (ref & cut).bit_count() / (ref | cut).bit_count()
                    paired_lost += missing
            # The first three require complete OOF protection on paired targets.
            # "tight" and "style" are trade-offs, never called lossless.
            utility = quality / pairs
            criteria = {
                "safe": padded == 0,
                "complete": lost == 0,
                "paired": paired_lost == 0,
                "tight": lost <= 50 and paired_lost <= 25,
                "style": True,
            }
            for mode, eligible in criteria.items():
                if not eligible:
                    continue
                key = (utility, -lost, -padded, -extra)
                if mode not in best or key > best[mode][0]:
                    config = dict(
                        editor_logit=eh[0],
                        pad=eh[1],
                        service_logit=sh[0],
                        before=sh[1],
                        after=sh[2],
                        min_cut=12,
                    )
                    best[mode] = (
                        key,
                        dict(
                            setting=config,
                            mean_iou=utility,
                            lost_seconds=lost / 10,
                            paired_lost_seconds=paired_lost / 10,
                            with_margin_lost_seconds=padded / 10,
                            extra_seconds=extra / 10,
                            strength=STRENGTHS[strength],
                        ),
                    )
    return {mode: value for mode, (_, value) in best.items()}


def court_grid(rows, scores, strength, detector="joint"):
    """Let the model keep an unreliable game in full and pad rally endings independently.

    Include only observed deliveries in the hard constraint, keeping unconfirmed
    motions in the training targets and in the original all-window grid above.
    Use the same service branch and logit in all comparisons for a given setting.
    """
    games = []
    fallback = []
    for row in rows:
        data = scores[row["source_id"]]
        editor = dec.editorial_score(data["editor"][strength])
        service = dec.detector_score_curve(data, detector, strength)
        n = len(editor)
        required = [
            (a, b)
            for a, b in row["play"]
            if not any(i <= a + 0.001 and j >= b - 0.001 for i, j in row["uncertain_attempts"])
        ]
        ref = dec.window_bits(row["target"], n)
        must = dec.window_bits(required, n)
        room = dec.window_bits(required, n, 0.35)
        decline = dec.unreliable(editor, dict(confidence_gate=GATE))
        if decline:
            fallback.append(row["source_id"])
        # Asymmetric heads and tails. Longer tails cover obscured final dives.
        edits = {
            (level, start, end): dec.above(editor, level, start, end)
            for level in (-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
            for start in (0, 4, 8, 12, 16, 21)
            for end in (3, 7, 11, 15, 19, 23, 27, 31, 36)
            if start <= end + 4
        }
        guards = service_candidates(service)
        games.append((n, edits, guards, ref, must, room, row["paired"], decline))
    pairs = sum(r["paired"] for r in rows)
    best = {}
    for eh in games[0][1]:
        for sh in games[0][2]:
            if sh[0] == 50.0:
                continue
            extra = lost = padded = 0
            quality = 0.0
            for n, edits, guards, ref, must, room, paired, decline in games:
                mask = (1 << n) - 1 if decline else dec.close_gaps(edits[eh] | guards[sh], n)
                missing = (must & ~mask).bit_count()
                lost += missing
                if lost > 50 or (paired and missing > 0):
                    break
                padded += (room & ~mask).bit_count()
                extra += (mask & ~ref).bit_count()
                if paired:
                    quality += (ref & mask).bit_count() / (ref | mask).bit_count()
            else:
                criteria = {"court_buffer": padded == 0, "court": lost == 0, "court_lean": True}
                for key, eligible in criteria.items():
                    utility = quality / pairs
                    rank = (utility, -lost, -padded, -extra)
                    if eligible and (key not in best or rank > best[key][0]):
                        config = dict(
                            editor_logit=eh[0],
                            pad=eh[1],
                            end_pad=eh[2],
                            service_logit=sh[0],
                            before=sh[1],
                            after=sh[2],
                            min_cut=12,
                            confidence_gate=GATE,
                        )
                        best[key] = (
                            rank,
                            dict(
                                setting=config,
                                mean_iou=utility,
                                lost_seconds=lost / 10,
                                paired_lost_seconds=0.0,
                                with_margin_lost_seconds=padded / 10,
                                extra_seconds=extra / 10,
                                strength=STRENGTHS[strength],
                                detector=detector,
                                kept_in_full=fallback,
                            ),
                        )
    return {mode: value for mode, (_, value) in best.items()}


def calibrate(folders, rows):
    scores = out_of_fold(folders, rows)
    results = []
    for i, alpha in enumerate(STRENGTHS):
        start = time.perf_counter()
        events = {m: tune_contacts(rows, scores, m, i) for m in DETECTORS}
        decoders = grid(rows, scores, i)
        policies = {d: court_grid(rows, scores, i, d) for d in ("joint", "blend", "visual")}
        for options in policies.values():
            for key, spec in options.items():
                if key not in decoders or spec["mean_iou"] > decoders[key]["mean_iou"]:
                    decoders[key] = spec
        results.append(dict(strength=alpha, events=events, decoders=decoders, guard_candidates=policies))
        print(
            alpha,
            "F1",
            {m: round(e["f1"], 3) for m, e in events.items()},
            "overlap",
            {m: round(d["mean_iou"], 3) for m, d in decoders.items()},
            round(time.perf_counter() - start, 1),
            "s",
            flush=True,
        )
    selected = {}
    for mode in sorted(set().union(*(r["decoders"] for r in results))):
        selected[mode] = max(
            (r["decoders"][mode] for r in results if mode in r["decoders"]),
            key=lambda d: (d["mean_iou"], -d["lost_seconds"], -d["strength"]),
        )
    operating = {
        m: max([dict(r["events"][m], strength=r["strength"]) for r in results], key=lambda r: r["f1"])
        for m in DETECTORS
    }
    return dict(
        operating=operating,
        selected=selected,
        trials=results,
        primary="court",
        inputs=[dict(folder=f.name, sha256=sha256(f / "recipe.json")) for f in folders],
        calibration_code=sha256(__file__),
        decoder_code=sha256(dec.__file__),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    args = p.parse_args()
    write(args.output, calibrate(args.folders, read_json(OUT / "train.json")["games"]))
