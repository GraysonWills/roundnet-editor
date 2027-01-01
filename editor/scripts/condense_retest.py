"""Condense a match with the frozen detector, editor and rally timing models."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from roundnet import serve_inference as model
from roundnet.intervals import edl_parts, sha256
from roundnet.media import probe, first_stream
from roundnet.point_editor import span
from roundnet.review import create_review
from scripts import cache_serve_ball as ball, cache_serve_evidence as cache
from scripts.condense_serve import existing_source_id
from scripts.prepare_fault_pairs import write
from scripts.prepare_serve_retest import OUT
from scripts.render_serve_editor import render_checked
from scripts.train_serve_editor import setup


def obtain(source, weights, cache_root, ball_root, device):
    paths = {k: cache_root / v for k, v in model.SCALES.items()}
    digest = sha256(source)
    sid = existing_source_id(paths, digest)
    identity = dict(source_id=sid, source_sha256=digest)
    row = dict(**identity, source_path=str(source.resolve()))
    encoder = None
    for scale, path in paths.items():
        path.mkdir(exist_ok=True, parents=True)
        if not (path / (sid + ".npz")).exists() and encoder is None:
            encoder = cache.encoder(weights, device)
        cache.extract(row, path, encoder, device, 32 // scale, scale)
    del encoder
    ball_root.mkdir(exist_ok=True, parents=True)
    ball.cache(row, ball_root)
    return identity


def condense(
    source, output, checkpoint, cache_root, ball_root, weights, mode, review_only
):
    edl = output.with_suffix(".edl.json")
    report = output.with_suffix(".serves.json")
    html = output.with_suffix(".review.html")
    if output.suffix.lower() != ".mp4" or any(
        p.exists() for p in (edl, report, html, output)
    ):
        raise ValueError("Provide an unused .mp4 output and sidecar filenames")
    if not source.is_file():
        raise FileNotFoundError(source)
    device = setup()
    heads = model.load(checkpoint, device)
    options = model.modes(heads["settings"])
    if mode not in options or (mode in model.CONTROLS and mode != "vision"):
        raise ValueError("Choose an installed edit or vision-only mode")
    start = time.perf_counter()
    row = obtain(source, weights, cache_root, ball_root or cache_root / "ball", device)
    original = model.read_evidence(
        row, cache_root, ball_root or cache_root / "ball", heads["pose_sha256"]
    )
    ready = time.perf_counter()
    outputs, peaks, _ = model.choose(heads, original, requested=[mode])
    predicted = time.perf_counter()
    result = outputs[mode]
    duration, kept = edl_parts(result)
    print(
        "Evidence",
        round(ready - start, 2),
        "s, inference",
        round(predicted - ready, 2),
        "s",
        flush=True,
    )
    if result["fallback_full_source"]:
        print("Preserved the whole recording. Review the source before shortening it.")
    if result["audio"] != "present":
        print(
            "No usable microphone track. Applied the visual-only detector and editor."
        )
    write(edl, result)
    write(report, peaks)
    create_review(edl, html, source)
    if not review_only:
        facts = probe(source)
        zero = all(
            abs(float(z.get("start_time", 0))) <= 0.001
            for z in (facts["format"], first_stream(facts, "video"))
        )
        render_checked(
            source, edl, output, cache_root / "render-cache", continuous=zero
        )
    print(f"{duration:.1f}s input, {span(kept):.1f}s kept in {len(kept)} clips")
    print(edl, report, html, sep="\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--checkpoint", type=Path, default=OUT / "checkpoint")
    p.add_argument("--cache-root", type=Path, default=Path("artifacts/serve-cache"))
    p.add_argument("--ball-root", type=Path)
    p.add_argument("--weights", type=Path, default=Path("../weights/yolo26m-pose.pt"))
    p.add_argument(
        "--mode",
        default="protected",
        help="Use protected for full action, buffer for extra context, or vision for a silent court.",
    )
    p.add_argument("--review-only", action="store_true")
    condense(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
