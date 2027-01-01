"""Condense one uncut match with v14 recovery protection and v12 field weights."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from roundnet import serve_ground, serve_recovery, serve_retry_editor as model
from roundnet.intervals import edl_parts, sha256
from roundnet.point_editor import span
from roundnet.review import create_review
from scripts.cache_serve_expansion import OUT
from scripts.condense_finish import render
from scripts.condense_retest import obtain
from scripts.prepare_fault_pairs import write
from scripts.prepare_serve_retest import OUT as OLD
from scripts.train_serve_editor import setup


def episodes(cache, evidence):
    """Use the original 10 Hz poses on exactly the clocks used for editing."""
    summaries = []
    for scale, folder in model.infer.SCALES.items():
        path = cache / folder / (evidence["source_id"] + ".npz")
        if sha256(path) != evidence["hashes"][folder]:
            raise ValueError("Pose evidence changed after serve detection")
        with np.load(path, allow_pickle=False) as data:
            pose = data["pose"]
        if len(pose) != len(evidence["streams"][scale]["sound"]):
            raise ValueError("Pose and sound clocks differ")
        summaries.append(serve_ground.summarize(pose))
    return serve_ground.episodes(*summaries)


@torch.inference_mode()
def choose(bundle, cache, row, evidence):
    """Run both aligned timing policies together, retaining the v12 input screens."""
    if row != {k: evidence[k] for k in ("source_id", "source_sha256")}:
        raise ValueError("Expected only the source identity and fingerprint")
    if evidence["audio"] != "present":
        cuts, calls, _ = model.choose(bundle, cache, row, evidence)
        return cuts[model.PRIMARY], calls

    parent = bundle["system"]["upstream"]
    _, calls, _ = model.infer.choose(parent, evidence, requested=["protected"])
    pacing, alarm = model.screen(bundle, cache, row, calls)
    views = model.fine_inputs(cache, row, evidence, bundle["device"])
    cuts, peaks, _, _ = model.retained(
        bundle, evidence, (model.PRIMARY, "trim_full"), "aligned", views
    )
    if peaks["half"]["consensus"] != calls["contacts"]["aligned"]["consensus"]:
        raise ValueError("Detector moved a parent contact")
    calls.update(supplement={"aligned": peaks}, pacing_override=False)
    safe = model.splice.apply(cuts[model.PRIMARY], pacing, alarm)
    trim = model.splice.apply(cuts["trim_full"], pacing, alarm)
    if safe["fallback_full_source"] or trim["fallback_full_source"]:
        calls.update(requested_mode=model.PRIMARY, recovery_applied=False)
        return safe, calls

    windows = episodes(cache, evidence)
    cut = serve_recovery.refine(safe, trim, windows)
    calls.update(
        requested_mode=cut["mode"],
        recovery_applied=True,
        posture_episodes=len(windows),
    )
    return cut, calls


def condense(
    source, output, study, parent, cache_root, ball_root, weights, review_only
):
    edl = output.with_suffix(".edl.json")
    report = output.with_suffix(".serves.json")
    html = output.with_suffix(".review.html")
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.suffix.lower() != ".mp4" or any(
        p.exists() for p in (edl, report, output, html)
    ):
        raise ValueError("Use an unused MP4 name and new sidecar files")
    device = setup()
    bundle = model.load(study, parent, "field", device)
    ball = ball_root or cache_root / "ball"
    start = time.perf_counter()
    row = obtain(source, weights, cache_root, ball, device)
    evidence = model.infer.read_evidence(row, cache_root, ball, bundle["pose_sha256"])
    ready = time.perf_counter()
    cut, calls = choose(bundle, cache_root, row, evidence)
    duration, kept = edl_parts(cut)
    print(
        f"Evidence {ready - start:.2f}s, inference {time.perf_counter() - ready:.2f}s"
    )
    print(
        "Input",
        calls["input_status"],
        "audio",
        evidence["audio"],
        "decision",
        cut["mode"],
    )
    if cut["fallback_full_source"]:
        print("Retained the whole input. Check for prior edits or sparse contacts.")
    elif evidence["audio"] != "present":
        print("Missing or silent microphone track. Used the v12 visual fallback.")
    print(
        f"{duration:.2f}s input, {span(kept):.2f}s kept, "
        f"{duration - span(kept):.2f}s removed, {len(kept)} clips",
        flush=True,
    )
    write(edl, cut)
    write(report, calls)
    create_review(edl, html, source)
    if not review_only:
        render(source, output, edl, cut, cache_root / "render-cache")
    print(edl, report, html, sep="\n")
    return cut


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--study", type=Path, default=OUT, help="v12 field study directory")
    p.add_argument(
        "--parent", type=Path, default=OLD, help="v10 parent study directory"
    )
    p.add_argument("--cache-root", type=Path, default=Path("artifacts/serve-cache"))
    p.add_argument("--ball-root", type=Path)
    p.add_argument("--weights", type=Path, default=Path("../weights/yolo26m-pose.pt"))
    p.add_argument(
        "--review-only",
        action="store_true",
        help="Write the EDL and review without rendering.",
    )
    condense(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
