"""Hold weights, thresholds and video fixed. Compare correct, silent and mismatched sound."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from roundnet import serve_decisions as dec, serve_detector as net
from roundnet.intervals import read_json, sha256, edl_parts
from roundnet.serve_evidence import HZ
from scripts.deploy_serve_editor import open_model, variants
from scripts.prepare_serve_editor import OUT, write
from scripts.score_fault_pairs import check_file
from scripts.train_serve_editor import load, setup, STRENGTHS


CONTROLS = ("muted", "shifted")


def control_streams(streams, key):
    x = streams["sound"]
    if key == "muted":
        replacement = np.zeros_like(x)
    elif key == "shifted":
        # Wrap whole spectral feature blocks to preserve the background distribution.
        replacement = np.roll(x, 8 * HZ, axis=0)
    else:
        raise ValueError("Unknown control")
    return dict(streams, sound=replacement)


def compare_sound(row, args, models, settings, device):
    sid = row["source_id"]
    receipt = args.input / "receipts" / (sid + ".json")
    info = read_json(receipt)
    check_file(args.checkpoint / "lock.json", info["checkpoint_lock_sha256"])
    if info["source_sha256"] != row["source_sha256"] or not info["audio_present"]:
        raise ValueError("Expected the same source with audio")
    signal_path = args.input / "signals" / (sid + ".npz")
    check_file(signal_path, info["signals_sha256"])
    with np.load(signal_path, allow_pickle=False) as z:
        aligned = {k: z[k] for k in z.files}
    all_scores = {key: {k: [] for k in ("joint", "editor")} for key in CONTROLS}
    for scale in sorted({s for s, _ in models}):
        game = load(row, {1: args.low, 2: args.high}[scale])
        if game["cache_sha256"] != info["cache_sha256"][str(scale)]:
            raise ValueError("Changed cache")
        for s, params in models:
            mode = params["mode"]
            if s != scale or mode not in ("joint", "editor"):
                continue
            model = net.Temporal(mode, params["dims"]).to(device)
            for key in CONTROLS:
                x = net.features(control_streams(game["streams"], key), mode)
                pred = net.predict(model, x, params["state"], params["delta"], STRENGTHS)
                all_scores[key][mode].append(np.stack([pred[a] for a in STRENGTHS]))
    curves = {}
    files = {}
    for key in ("aligned", *CONTROLS):
        # Reuse the exact visual branch. Rerun both heads that consume sound.
        raw = dict(aligned)
        if key != "aligned":
            raw.update({k: np.mean(v, axis=0) for k, v in all_scores[key].items()})
        op = settings["operating"]["joint"]
        curve = dec.detector_score_curve(raw, "joint", STRENGTHS.index(op["strength"]))
        curves[key] = [t for t, x in dec.peaks(curve) if x >= op["logit"]]
        if key == "aligned":
            original = read_json(args.input / "detected" / (sid + ".json"))["contacts"]["joint"]
            if curves[key] != original:
                raise ValueError("Cannot reproduce fitted contact peaks")
        for mode in ("court", "editor_only", "style"):
            cfg, alpha, guard = variants(settings)[mode]
            i = STRENGTHS.index(alpha)
            editor = dec.editorial_score(raw["editor"][i])
            if guard == "audio":
                raise ValueError("Standalone audio guard is not defined for this test")
            service = dec.detector_score_curve(raw, guard, i) if guard is not None else None
            duration = info["duration"]
            keep = dec.decision(editor, service, cfg, duration)
            fallback = not keep or dec.unreliable(editor, cfg)
            if fallback:
                keep = [(0.0, duration)]
            if key == "aligned":
                path = args.input / "predictions" / mode / (sid + ".json")
                check_file(path, info["outputs"][mode])
                if edl_parts(read_json(path))[1] != keep:
                    raise ValueError("Cannot reproduce aligned cut")
            else:
                edl = dict(
                    row,
                    game_start=0.0,
                    game_end=duration,
                    duration=duration,
                    mode=mode,
                    control=key,
                    fallback_full_source=fallback,
                    kept=[dict(start=a, end=b) for a, b in keep],
                )
                path = args.input / "audio-controls" / key / mode / (sid + ".json")
                write(path, edl)
                files[key + "/" + mode] = sha256(path)
    write(
        args.input / "audio-controls" / (sid + ".json"),
        dict(
            row,
            created=datetime.now(timezone.utc).isoformat(),
            implementation=sha256(__file__),
            source=sha256(receipt),
            times=curves,
            files=files,
        ),
    )
    print("Verified and reran controls", sid, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "input", "low", "high"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    models, settings, lock = open_model(args.checkpoint)
    check_file(OUT / "blind.json", lock["blind"])
    device = setup()
    for row in read_json(OUT / "blind.json")["games"]:
        compare_sound(row, args, models, settings, device)


if __name__ == "__main__":
    main()
