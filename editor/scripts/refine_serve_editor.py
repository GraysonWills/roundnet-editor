"""Optional second-stage duration calibration on cross-fitted service, motion and style evidence."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np

from roundnet import serve_decisions as dec, serve_refinement as ref
from roundnet.intervals import read_json, sha256, edl_parts
from roundnet.serve_detector import fractional
from scripts.calibrate_serve_editor import out_of_fold, OUT, STRENGTHS
from scripts.prepare_fault_pairs import write
from scripts.deploy_serve_editor import open_model, variants
from scripts.score_fault_pairs import check_file


def dataset(g, scores, settings):
    cfg, strength, mode = variants(settings)["court"]
    i = STRENGTHS.index(strength)
    editor = dec.editorial_score(scores["editor"][i])
    service = dec.detector_score_curve(scores, mode, i)
    decline = dec.unreliable(editor, cfg)
    keep = dec.decision(editor, service, cfg, g["video_duration"])
    n = len(editor)
    edges = np.minimum(np.arange(n + 1) / 10, g["video_duration"])
    live = fractional(edges, g["play"])
    required = [
        (a, b)
        for a, b in g["play"]
        if not any(i <= a + 0.001 and j >= b - 0.001 for i, j in g["uncertain_attempts"])
    ]
    targets = np.column_stack(
        (
            fractional(edges, g["target"]),
            live,
            np.full(n, float(g["paired"])),
            (fractional(edges, g["ambiguous"]) == 0) | (live > 0),
        )
    )
    return dict(
        source=g["source_id"],
        n=n,
        features=ref.local_features(scores),
        targets=targets,
        fold=g["fold"],
        raw=scores,
        paired=g["paired"],
        decline=decline,
        base=dec.window_bits(keep, n),
        reference=dec.window_bits(g["target"], n),
        required=dec.window_bits(required, n),
        margin=dec.window_bits(required, n, 0.35),
        all_play=dec.window_bits(g["play"], n),
    )


def grids(scores):
    style = {
        (t, lead, r): dec.above(scores[:, 0], t, lead, r)
        for t in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
        for lead in (0, 3, 6, 9)
        for r in (0, 4, 9, 13)
    }
    live = {
        (t, lead, r): dec.above(scores[:, 1], t, lead, r)
        for t in (-7.0, -6.0, -5.0, -4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
        for lead in (0, 4, 8, 12, 18, 25)
        for r in (2, 5, 9, 13, 17, 21, 25, 30, 36)
    }
    live[(-1e4, 0, 0)] = (1 << len(scores)) - 1
    return style, live


def evaluate(games):
    npaired = sum(g["paired"] for g in games)
    best = {}
    for g in games:
        g["style"], g["live"] = grids(g["logits"])
        g["required"] &= g["base"]
    for key in games[0]["style"]:
        for k in games[0]["live"]:
            lost = plost = all_lost = extra = 0
            utility = 0.0
            for g in games:
                cut = (
                    g["base"]
                    if g["decline"]
                    else dec.close_gaps(g["base"] & (g["style"][key] | g["live"][k]), g["n"], 12)
                )
                if not cut:
                    cut = g["base"]
                miss = (g["required"] & ~cut).bit_count()
                lost += miss
                all_lost += (g["all_play"] & ~cut).bit_count()
                extra += (cut & ~g["reference"]).bit_count()
                if g["paired"]:
                    utility += (cut & g["reference"]).bit_count() / (cut | g["reference"]).bit_count() / npaired
                    plost += miss
            for kind, eligible in (
                ("trim", lost == 0),
                ("trim_lean", plost == 0 and lost <= 50),
                ("trim_style", True),
            ):
                value = (utility, -lost, -all_lost, -extra)
                if eligible and (kind not in best or value > best[kind][0]):
                    config = dict(style=key, live=k, gap=12)
                    best[kind] = (
                        value,
                        dict(
                            setting=config,
                            mean_iou=utility,
                            extra_confirmed_loss_seconds=lost / 10,
                            paired_loss_seconds=plost / 10,
                            total_loss_including_uncertain_seconds=all_lost / 10,
                        ),
                    )
    return {k: v for k, (_, v) in best.items()}


def reset_grid(games):
    permitted = [
        (t, gap, active)
        for t in (-1.0, 0.5, 1.5)
        for gap in (14, 17, 21, 27)
        for active in (0.0, 2.5, 4.0, 8.0)
    ] + [(t, 0, 0) for t in (-1.0, 0.5, 1.5)]
    best = {}
    for g in games:
        g["scope"] = {q: ref.scope(g["raw"], q) if not g["decline"] else 0 for q in permitted}
        g["protect"] = {
            (t, b, p): ref.protection(g["logits"], (t, b, p), g["raw"])
            for t in (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0)
            for b in (0, 5, 10, 15)
            for p in (12, 16, 21)
        }
        g["protect"][(-1.0e4, 0, 12)] = (1 << g["n"]) - 1
    npaired = sum(g["paired"] for g in games)
    for scope in permitted:
        for style in (
            (0.0, 3, 0),
            (0.5, 3, 0),
            (1.0, 3, 0),
            (1.5, 3, 0),
            (2.0, 3, 0),
            (2.5, 0, 0),
            (4.0, 0, 0),
        ):
            for protect in games[0]["protect"]:
                quality = 0.0
                extra = lost = padded = 0
                for g in games:
                    mask = (~g["scope"][scope] | g["style"][style] | g["protect"][protect]) & g["base"]
                    cut = dec.close_gaps(mask, g["n"], 12) or g["base"]
                    if g["required"] & ~cut:
                        break
                    padded += (g["base"] & g["margin"] & ~cut).bit_count()
                    extra += (cut & ~g["reference"]).bit_count()
                    lost += (g["all_play"] & ~cut).bit_count()
                    if g["paired"]:
                        quality += (
                            (cut & g["reference"]).bit_count() / (cut | g["reference"]).bit_count() / npaired
                        )
                else:
                    for kind, eligible in (("reset", True), ("reset_buffer", padded == 0)):
                        value = (quality, -padded, -lost, -extra)
                        if eligible and (kind not in best or value > best[kind][0]):
                            cfg = dict(zones=scope, style=style, detector=protect, gap=12)
                            best[kind] = (
                                value,
                                dict(
                                    setting=cfg,
                                    mean_iou=quality,
                                    extra_confirmed_loss_seconds=0.0,
                                    extra_loss_with_margin_seconds=padded / 10,
                                    paired_loss_seconds=0.0,
                                    total_loss_including_uncertain_seconds=lost / 10,
                                ),
                            )
    return {k: v for k, (_, v) in best.items()}


def train(args):
    if (args.model / "lock.json").exists():
        raise FileExistsError("Choose an unused folder")
    _, settings, lock = open_model(args.checkpoint)
    check_file(OUT / "train.json", lock["training"])
    rows = read_json(OUT / "train.json")["games"]
    folders = [args.folder / p["folder"] for p in settings["inputs"]]
    for p, f in zip(settings["inputs"], folders):
        check_file(f / "recipe.json", p["sha256"])
    scores = out_of_fold(folders, rows)
    data = [dataset(g, scores[g["source_id"]], settings) for g in rows]
    held = {}
    start = time.perf_counter()
    for fold in sorted({d["fold"] for d in data}):
        fit = ref.fit(data, fold)
        for d in data:
            if d["fold"] == fold:
                d["logits"] = d["features"] @ fit
        held[fold] = [d["source"] for d in data if d["fold"] == fold]
        print("Boundary fold", fold, round(time.perf_counter() - start, 1), flush=True)
    selected = evaluate(data)
    selected.update(reset_grid(data))
    if not set(ref.PRESETS) <= set(selected):
        raise ValueError("Insufficient coverage in out-of-fold calibration")
    model = ref.fit(data, "all")
    args.model.mkdir(parents=True, exist_ok=True)
    np.save(args.model / "timing.npy", model)
    write(
        args.model / "lock.json",
        dict(
            created=datetime.now(timezone.utc).isoformat(),
            source=sha256(args.checkpoint / "lock.json"),
            weights=sha256(args.model / "timing.npy"),
            implementation=sha256(ref.__file__),
            runner=sha256(__file__),
            settings=selected,
            validation=held,
            elapsed_seconds=time.perf_counter() - start,
        ),
    )
    print(selected, flush=True)


def apply(args):
    lock = read_json(args.model / "lock.json")
    check_file(args.model / "timing.npy", lock["weights"])
    check_file(ref.__file__, lock["implementation"])
    check_file(__file__, lock["runner"])
    model = np.load(args.model / "timing.npy", allow_pickle=False)
    for receipt in sorted((args.input / "receipts").glob("*.json")):
        doc = read_json(receipt)
        if doc["checkpoint_lock_sha256"] != lock["source"]:
            raise ValueError("Unexpected base checkpoint")
        name = receipt.name
        path = args.input / "predictions" / "court" / name
        check_file(path, doc["outputs"]["court"])
        edl = read_json(path)
        duration, base = edl_parts(edl)
        signals = args.input / "signals" / (receipt.stem + ".npz")
        check_file(signals, doc["signals_sha256"])
        with np.load(signals, allow_pickle=False) as z:
            raw = {k: z[k] for k in z.files}
        outputs = {}
        for mode, spec in lock["settings"].items():
            cuts = ref.refine(raw, base, model, spec["setting"], duration, edl["fallback_full_source"])
            result = dict(
                edl,
                mode=mode,
                underlying_sha256=sha256(path),
                timing=spec["setting"],
                refinement_lock_sha256=sha256(args.model / "lock.json"),
                kept=[dict(start=a, end=b) for a, b in cuts],
            )
            target = args.input / "predictions" / mode / name
            write(target, result)
            outputs[mode] = sha256(target)
        write(
            args.input / "timing-receipts" / name,
            dict(
                created=datetime.now(timezone.utc).isoformat(),
                source_id=doc["source_id"],
                base=sha256(receipt),
                lock=sha256(args.model / "lock.json"),
                outputs=outputs,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    opts = p.add_subparsers(dest="command", required=True)
    for cmd in ("train", "apply"):
        sub = opts.add_parser(cmd)
        for name in ("checkpoint", "folder", "model") if cmd == "train" else ("model", "input"):
            sub.add_argument(name, type=Path)
    args = p.parse_args()
    (train if args.command == "train" else apply)(args)
