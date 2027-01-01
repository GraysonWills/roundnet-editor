"""Condense a new recording using only the source and frozen weights.

Example: python -m scripts.condense_finish original.mp4 shorter.mp4 --mode reset
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import tempfile
import time

from roundnet import (
    serve_completion as model,
    serve_inference as inference,
    serve_pacing as pace,
    serve_splices as sp,
)
from roundnet.intervals import edl_parts, read_json, sha256
from roundnet.media import first_stream, probe
from roundnet.point_editor import span
from roundnet.review import create_review
from scripts.condense_retest import obtain
from scripts.prepare_fault_pairs import write
from scripts.prepare_serve_retest import OUT
from scripts.render_serve_editor import render_checked
from scripts.train_serve_editor import setup


def load(study, device):
    parent = study / "checkpoint"
    folder = study / "finish"
    bundle = model.load(folder / "field" / "checkpoint", parent, device)
    settings = read_json(folder / "pacing.json")
    if (
        settings["code"] != sha256(pace.__file__)
        or settings["settings"] != sha256(parent / "settings.json")
        or settings["threshold"]
        != bundle["upstream"]["settings"]["thresholds"]["consensus"]
    ):
        raise ValueError("This pacing screen needs the matching release")
    classifier = read_json(folder / "splices.json")
    if classifier["code"] != sha256(sp.__file__) or classifier["pace"] != sha256(
        folder / "pacing.json"
    ):
        raise ValueError("This splice screen needs the matching release")
    return bundle, settings, classifier


def render(source, output, edl, cut, workspace):
    if sha256(source) != cut["source_sha256"]:
        raise ValueError("Input changed before export")
    if cut["fallback_full_source"] and source.suffix.lower() == ".mp4":
        with tempfile.TemporaryDirectory(dir=output.parent) as folder:
            part = Path(folder) / "original.mp4"
            shutil.copyfile(source, part)
            if sha256(part) != cut["source_sha256"]:
                raise ValueError("Incomplete original copy")
            os.link(part, output)
        return
    facts = probe(source)
    zero = all(
        abs(float(s.get("start_time", 0))) <= 0.001
        for s in (facts["format"], first_stream(facts, "video"))
    )
    render_checked(source, edl, output, workspace, continuous=zero)


def condense(
    source,
    output,
    study,
    cache_root,
    ball_root,
    weights,
    mode,
    review_only,
    allow_recut,
):
    edl = output.with_suffix(".edl.json")
    report = output.with_suffix(".serves.json")
    html = output.with_suffix(".review.html")
    mode = "tail_" + mode
    if mode not in model.modes():
        raise ValueError("Unknown variant")
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.suffix.lower() != ".mp4" or any(
        p.exists() for p in (output, html, report, edl)
    ):
        raise ValueError("Provide a new MP4 output and unused sidecar paths")
    device = setup()
    bundle, settings, classifier = load(study, device)
    ball = ball_root or cache_root / "ball"
    start = time.perf_counter()
    row = obtain(source, weights, cache_root, ball, device)
    evidence = inference.read_evidence(row, cache_root, ball, bundle["pose_sha256"])
    ready = time.perf_counter()
    results, peaks, _ = model.choose(bundle, evidence, [mode])
    measured = pace.classify(peaks, settings)
    selected = results[mode]
    pose = cache_root / "detailed" / (row["source_id"] + ".npz")
    b = sp.read(pose, row)
    visual = sp.screen(
        sp.score(sp.features(b), classifier["coef"]), classifier["settings"]
    )
    decision = sp.combine(measured, visual)
    cut = selected if allow_recut else sp.apply(selected, measured, visual)
    peaks.update(
        pacing=measured,
        splices=visual,
        input_status=decision["status"],
        splice_sha256=sha256(study / "finish" / "splices.json"),
        pacing_override=allow_recut,
        finish_lock_sha256=bundle["hash"],
        pacing_sha256=sha256(study / "finish" / "pacing.json"),
    )
    duration, keep = edl_parts(cut)
    print(
        "Evidence",
        round(ready - start, 2),
        "s, inference",
        round(time.perf_counter() - ready, 2),
        "s",
    )
    print(
        "Pace",
        measured["status"],
        "visual",
        visual["status"],
        "policy",
        cut["mode"],
        flush=True,
    )
    if cut["fallback_full_source"]:
        print(
            "Kept the complete input. It may already be condensed or have too few reliable detections."
        )
    if evidence["audio"] != "present":
        print("No usable microphone track. Used the original visual protection policy.")
    if mode in {"tail_match", "tail_lean"} or mode.startswith(
        ("tail_lean_", "tail_match_")
    ):
        print("Experimental comparison. Inspect every ending before using this cut.")
    write(edl, cut)
    write(report, peaks)
    create_review(edl, html, source)
    if not review_only:
        render(source, output, edl, cut, cache_root / "render-cache")
    print(f"{duration:.2f}s input, {span(keep):.2f}s kept in {len(keep)} intervals")
    print(edl, report, html, sep="\n")
    return cut


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--study", type=Path, default=OUT)
    p.add_argument("--cache-root", type=Path, default=Path("artifacts/serve-cache"))
    p.add_argument("--ball-root", type=Path)
    p.add_argument("--weights", type=Path, default=Path("../weights/yolo26m-pose.pt"))
    p.add_argument(
        "--mode",
        choices=[k.removeprefix("tail_") for k in model.modes()],
        default="strict",
        help="Strict preserves more setup. Reset is shorter. Base or half changes only the end readout. Match and lean can clip play.",
    )
    p.add_argument(
        "--review-only",
        action="store_true",
        help="Emit the EDL and local review page without rendering.",
    )
    p.add_argument(
        "--allow-recut",
        action="store_true",
        help="Override the recommended full-source copy on dense, previously edited or short recordings.",
    )
    condense(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
