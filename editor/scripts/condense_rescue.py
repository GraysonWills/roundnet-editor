"""Make a retry-aware condensed match from one original, without an edit list."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from roundnet import serve_retry_editor as model
from roundnet.intervals import edl_parts
from roundnet.point_editor import span
from roundnet.review import create_review
from scripts.condense_retest import obtain
from scripts.condense_finish import render
from scripts.prepare_fault_pairs import write
from scripts.cache_serve_expansion import OUT
from scripts.prepare_serve_retest import OUT as OLD
from scripts.train_serve_editor import setup


def condense(
    source,
    output,
    study,
    parent,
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
    if mode not in model.MODES:
        raise ValueError("Unknown edit policy")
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
    edits, calls, _ = model.choose(
        bundle, cache_root, row, evidence, mode=mode, allow_recut=allow_recut
    )
    cut = edits[mode]
    duration, kept = edl_parts(cut)
    output.parent.mkdir(parents=True, exist_ok=True)
    write(edl, cut)
    write(report, calls)
    create_review(edl, html, source)
    print(
        "Evidence",
        round(ready - start, 2),
        "s. Inference",
        round(time.perf_counter() - ready, 2),
        "s.",
    )
    print(
        "Input",
        calls["input_status"],
        "audio",
        evidence["audio"],
        "decision",
        cut["mode"],
    )
    if evidence["audio"] != "present":
        print("The microphone track is absent or silent. Used the visual fallback.")
    if cut["fallback_full_source"]:
        print(
            "Retained the whole input. Check for prior editing or too few reliable contacts."
        )
    if allow_recut and calls["input_status"] != "ordinary":
        print(
            "Bypassed the prior-edit warning. Check the cut for lost service or rally footage."
        )
    print(
        f"{duration:.2f}s input, {span(kept):.2f}s kept, {duration - span(kept):.2f}s removed, {len(kept)} clips",
        flush=True,
    )
    if not review_only:
        render(source, output, edl, cut, cache_root / "render-cache")
    print(edl, report, html, sep="\n")
    return cut


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--study", type=Path, default=OUT)
    p.add_argument("--parent", type=Path, default=OLD)
    p.add_argument("--cache-root", type=Path, default=Path("artifacts/serve-cache"))
    p.add_argument("--ball-root", type=Path)
    p.add_argument("--weights", type=Path, default=Path("../weights/yolo26m-pose.pt"))
    p.add_argument(
        "--mode",
        choices=model.MODES,
        default=model.PRIMARY,
        help="The preselected policy uses half-strength adjustments. Cover includes both timing policies. Inspect all experimental cuts.",
    )
    p.add_argument(
        "--review-only",
        action="store_true",
        help="Write the EDL and review files only.",
    )
    p.add_argument(
        "--allow-recut",
        action="store_true",
        help="Allow shortening recordings with signs of prior condensation or too few contacts.",
    )
    condense(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
