"""Propose a serve-aware EDL, local review and optional MP4 for one unmarked match."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile

import numpy as np
import torch

from roundnet.intervals import edl_parts, read_json, sha256
from roundnet.point_editor import span
from roundnet.review import create_review
from scripts import apply_serve_adaptive as adaptive
from scripts import apply_serve_local as local
from scripts import apply_serve_quantile as quantile
from scripts import apply_serve_fusion as fusion
from scripts import apply_serve_precision as precision
from scripts import apply_serve_protection as protection
from scripts import apply_serve_sequence as sequence
from scripts import (
    cache_serve_evidence as cache,
    deploy_serve_editor as editor,
    refine_serve_editor as timing,
)
from scripts.prepare_serve_editor import EXPERIMENT, RESULTS, write
from scripts.render_serve_editor import render_checked


def default_experiment():
    if os.getenv("ROUNDNET_SERVE_STUDY"):
        return EXPERIMENT
    return RESULTS / "serve-editor-v7"


def audio_problem(cache_file):
    """Distinguish a present but digitally silent track from an absent one."""
    with np.load(cache_file, allow_pickle=False) as item:
        metadata = json.loads(str(item["metadata"]))
        if not metadata["audio_samples"]:
            return "missing_audio"
        # The stored peak column is the approximate dBFS in each 20 ms window.
        # The encoder's numeric floor on decoded all-zero samples is -120 dBFS.
        peaks = item["audio"][:, 32]
        if not len(peaks) or not np.isfinite(peaks).all():
            raise ValueError("Invalid source audio evidence")
        if peaks.max() <= -110:
            return "silent_audio"
    return None


def existing_source_id(paths, digest):
    """A renamed input can still reuse cached evidence by content, without using labels."""
    for scale, path in paths.items():
        for file in sorted(path.glob("*.npz")):
            with np.load(file, allow_pickle=False) as item:
                if "metadata" not in item.files:
                    continue
                meta = json.loads(str(item["metadata"]))
                if (
                    meta.get("source_sha256") == digest
                    and meta.get("source_id") == file.stem
                    and meta.get("version") == cache.VERSION
                    and meta.get("weights_sha256") == cache.POSE_SHA
                    and meta.get("scale", 1) == scale
                    and meta.get("control") is None
                ):
                    return file.stem
    return "game-" + digest[:20]


def condense(source, output, experiment, weights, cache_root, mode, review_only=False):
    edl = output.with_suffix(".edl.json")
    html = output.with_suffix(".review.html")
    peaks = output.with_suffix(".serves.json")
    if output.suffix.lower() != ".mp4" or any(
        p.exists() for p in (edl, html, peaks, output)
    ):
        raise ValueError("Choose a new .mp4 output and sidecar filenames")
    checkpoint = experiment / "checkpoint"
    models, settings, _ = editor.open_model(checkpoint)
    kind = mode.split("_")[0]
    asymmetric = kind == "quantile"
    focus = kind == "focus" or asymmetric
    boundary = focus or kind == "adaptive" or mode in {"fault_trim", "fault_trim_base"}
    if boundary:
        kind = "protected"
    supplemental = (
        kind
        if kind in {"fusion", "coarse", "precision", "sequence", "protected"}
        else None
    )
    if supplemental == "protected":
        config, _ = protection.load(experiment)
        if asymmetric:
            qlock, *_ = quantile.load(experiment)
            if mode not in quantile.train.variants(qlock):
                raise ValueError("Unknown quantile timing setting")
        elif focus:
            local.load(experiment)
            if mode not in local.train.variants():
                raise ValueError("Unknown local timing setting")
        elif boundary:
            timing_weights, _, _ = adaptive.load(experiment)
            if mode not in adaptive.train.variants(timing_weights):
                raise ValueError("Unknown boundary setting")
        elif mode not in config["selected"] and mode not in {
            k + "_plain" for k in protection.CONTROLS
        }:
            raise ValueError("Unknown protection setting")
    elif supplemental == "sequence":
        config = sequence.load(experiment)
        if mode not in config["selected"] and mode not in {
            "sequence_plain",
            "sequence_short_plain",
        }:
            raise ValueError("Unknown outcome setting")
    elif supplemental == "precision":
        config = precision.load(experiment)
        if mode not in config["selected"] and mode not in {
            "precision_plain",
            "precision_short_plain",
        }:
            raise ValueError("Unknown learned timing setting")
    elif supplemental:
        model = experiment / supplemental
        if not (model / "lock.json").exists():
            raise ValueError(
                "Choose a checkpoint with the supplemental microphone experiment"
            )
        config, _ = fusion.load(model, checkpoint)
        if mode.replace(supplemental, "fusion") not in config["selected"]:
            raise ValueError("Unknown supplemental setting")
    elif mode not in editor.variants(settings) and mode not in timing.ref.PRESETS:
        raise ValueError("Unknown editor setting")
    digest = sha256(source)
    scales = sorted({s for s, _ in models})
    if supplemental in ("precision", "sequence", "protected"):
        scales = [1, 2]
    paths = {s: cache_root / {1: "features", 2: "detailed"}[s] for s in scales}
    sid = existing_source_id(paths, digest)
    row = dict(source_id=sid, source_sha256=digest, source_path=str(source.resolve()))
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = None
    for s, path in paths.items():
        path.mkdir(exist_ok=True, parents=True)
        if not (path / (sid + ".npz")).exists() and encoder is None:
            encoder = cache.encoder(weights, device)
        cache.extract(row, path, encoder, device, 32 // s, s)
        with np.load(path / (sid + ".npz"), allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            if meta.get("control") is not None or meta["source_id"] != sid:
                raise ValueError("Use the original, unmodified evidence cache")
    del encoder
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        scratch = Path(temporary)
        editor.predict(
            SimpleNamespace(
                command="predict",
                checkpoint=checkpoint,
                cache=paths[scales[0]] / (sid + ".npz"),
                low=paths.get(1),
                high=paths.get(2),
                output=scratch,
            )
        )
        if mode in timing.ref.PRESETS:
            timing.apply(SimpleNamespace(input=scratch, model=experiment / "timing"))
        detected = read_json(scratch / "detected" / (sid + ".json"))
        issue = (
            audio_problem(paths[scales[0]] / (sid + ".npz")) if supplemental else None
        )
        if supplemental and (issue or not detected["audio_present"]):
            # The contact and cut thresholds of the combined system
            # were calibrated with both sensors. Keep all footage for review.
            base = read_json(scratch / "predictions/court" / (sid + ".json"))
            print("Audio missing or silent. Kept all footage for review.")
            proposal = dict(
                base,
                mode=mode,
                detector=None,
                strength=None,
                setting=None,
                fallback_reason=issue or "missing_audio",
                fallback_full_source=True,
                kept=[dict(start=0.0, end=base["duration"])],
            )
            detected["contacts"] = {"visual": detected["contacts"]["visual"]}
            detected["fallback_reason"] = proposal["fallback_reason"]
            write(scratch / "predictions" / mode / (sid + ".json"), proposal)
        elif supplemental:
            fusion.apply(
                experiment, cache_root, scratch, coarse=supplemental == "coarse"
            )
            name = "coarse" if supplemental == "coarse" else "fusion"
            proof = read_json(scratch / (name + "-receipts") / (sid + ".json"))
            detected["contacts"].update(proof["contacts"])
            detected["fusion_lock_sha256"] = proof["lock"]
            if supplemental in ("precision", "sequence", "protected"):
                precision.apply(experiment, cache_root, scratch)
                proof = read_json(scratch / "precision-receipts" / (sid + ".json"))
                detected["contacts"].update(proof["contacts"])
                detected["precision_lock_sha256"] = proof["lock"]
            if supplemental in ("sequence", "protected"):
                sequence.apply(experiment, cache_root, scratch)
                proof = read_json(scratch / "sequence-receipts" / (sid + ".json"))
                detected["contacts"].update(proof["contacts"])
                detected["first_fault_scores"] = proof["first_fault_scores"]
                detected["sequence_lock_sha256"] = proof["lock"]
            if supplemental == "protected":
                protection.apply(experiment, cache_root, scratch)
                proof = read_json(scratch / "protection-receipts" / (sid + ".json"))
                detected["contacts"].update(proof["contacts"])
                detected["protection_lock_sha256"] = proof["lock"]
                if boundary:
                    adaptive.apply(experiment, scratch)
                    proof = read_json(scratch / "boundary-receipts" / (sid + ".json"))
                    detected["boundary_lock_sha256"] = proof["lock"]
                    if focus:
                        local.apply(experiment, scratch)
                        receipt = read_json(
                            scratch / "local-receipts" / (sid + ".json")
                        )
                        detected["local_lock_sha256"] = receipt["lock"]
                        if asymmetric:
                            quantile.apply(experiment, scratch)
                            qproof = read_json(
                                scratch / "quantile-receipts" / (sid + ".json")
                            )
                            detected["quantile_lock_sha256"] = qproof["lock"]
        proposal = read_json(scratch / "predictions" / mode / (sid + ".json"))
        duration, kept = edl_parts(proposal)
        if proposal["fallback_full_source"]:
            print(
                "Insufficient confident action. Preserved the entire source for review."
            )
        write(edl, proposal)
        write(peaks, detected)
    create_review(edl, html, source)
    if not review_only:
        render_checked(
            source,
            edl,
            output,
            work=cache_root / "render-cache",
            continuous=supplemental == "protected",
        )
    print(f"{duration:.1f}s input, {span(kept):.1f}s kept in {len(kept)} clips")
    print(edl)
    print(peaks)
    print(html)
    return proposal


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--experiment", type=Path, default=default_experiment())
    p.add_argument("--weights", type=Path, default=Path("../weights/yolo26m-pose.pt"))
    p.add_argument("--cache-root", type=Path, default=Path("artifacts/serve-cache"))
    p.add_argument(
        "--mode",
        help="Default is protected for the v7 release. Use court for older studies.",
    )
    p.add_argument("--review-only", action="store_true")
    args = p.parse_args()
    if args.mode is None:
        args.mode = (
            "protected" if args.experiment.name == "serve-editor-v7" else "court"
        )
    condense(**vars(args))


if __name__ == "__main__":
    main()
