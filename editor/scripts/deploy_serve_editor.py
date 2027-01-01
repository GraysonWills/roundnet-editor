"""Freeze the selected weights, predict from an unmarked source, or apply to the blind roster."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from roundnet import serve_detector as net, serve_decisions as dec
from roundnet.intervals import read_json, sha256
from scripts.calibrate_serve_editor import verify_fit, MODES, DETECTORS
from scripts.prepare_fault_pairs import write
from scripts.prepare_serve_editor import OUT
from scripts.train_serve_editor import STRENGTHS, code_hashes, load, setup


def freeze(calibration, folder, destination):
    if (destination / "lock.json").exists():
        raise FileExistsError("Refusing to overwrite the frozen editor")
    choice = read_json(calibration)
    if choice["decoder_code"] != sha256(dec.__file__):
        raise ValueError("Decoding code changed")
    destination.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(calibration, destination / "settings.json")
    weights, heads = {}, []
    for group in choice["inputs"]:
        base = folder / group["folder"]
        if group["sha256"] != sha256(base / "recipe.json"):
            raise ValueError("Training run changed")
        recipe = verify_fit(base)
        for mode in recipe["modes"]:
            name = f"{mode}-all-{recipe['seed']}"
            path = base / (name + ".pt")
            proof = read_json(path.with_suffix(".json"))
            if (
                sha256(path) != proof["weights"]
                or set(proof["fit"]) != set(recipe["cache"])
                or proof["validation"]
            ):
                raise ValueError(f"Incomplete refit for {path}")
            key = base.name + "-" + path.name
            if key in weights:
                raise ValueError("Repeated checkpoint")
            weights[key] = proof["weights"]
            heads.append(
                dict(
                    mode=mode,
                    path=key,
                    scale=recipe["scale"],
                    delta_norm=proof["delta_norm"],
                    parameters=proof["parameters"],
                    fit_seconds=proof["elapsed_seconds"],
                )
            )
            shutil.copyfile(path, destination / key)
    weights["settings.json"] = sha256(destination / "settings.json")
    write(
        destination / "lock.json",
        dict(
            created=datetime.now(timezone.utc).isoformat(),
            files=weights,
            heads=heads,
            code=code_hashes(),
            decoder=sha256(dec.__file__),
            deploy=sha256(__file__),
            blind=sha256(OUT / "blind.json"),
            training=sha256(OUT / "train.json"),
            protocol=sha256(OUT / "protocol.json"),
        ),
    )


def open_model(folder):
    lock = read_json(folder / "lock.json")
    if (
        lock["code"] != code_hashes()
        or lock["decoder"] != sha256(dec.__file__)
        or lock["deploy"] != sha256(__file__)
    ):
        raise ValueError("Code differs from the locked implementation")
    for name, digest in lock["files"].items():
        if Path(name).name != name or sha256(folder / name) != digest:
            raise ValueError("Changed checkpoint contents")
    settings = read_json(folder / "settings.json")
    models = []
    for h in lock["heads"]:
        params = torch.load(folder / h["path"], map_location="cpu", weights_only=True)
        if params["mode"] != h["mode"]:
            raise ValueError("Head type mismatch")
        models.append((h["scale"], params))
    return models, settings, lock


def inference(row, features, models, device):
    t = time.perf_counter()
    raw = {k: [] for k in MODES}
    hashes = {}
    duration = None
    audio_present = True
    for scale in sorted({s for s, _ in models}):
        game = load(row, features[scale])
        if game["scale"] != scale:
            raise ValueError("Wrong pose cache size")
        audio_present &= game["audio"]
        hashes[str(scale)] = game["cache_sha256"]
        if duration is not None and duration != game["edges"][-1]:
            raise ValueError("Disagreement between source clocks")
        duration = float(game["edges"][-1])
        for level, params in models:
            if level != scale:
                continue
            mode = params["mode"]
            x = net.features(game["streams"], mode)
            m = net.Temporal(mode, params["dims"]).to(device)
            z = net.predict(m, x, params["state"], params["delta"], STRENGTHS)
            raw[mode].append(np.stack([z[k] for k in STRENGTHS]))
    result = {k: np.mean(v, axis=0) for k, v in raw.items()}
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Invalid model output")
    return (
        result,
        dict(
            row,
            duration=duration,
            game_start=0.0,
            game_end=duration,
            audio_present=audio_present,
            cache_sha256=hashes,
        ),
        time.perf_counter() - t,
    )


def variants(setting):
    outputs = {
        mode: (spec["setting"], spec["strength"], spec.get("detector", "joint"))
        for mode, spec in setting["selected"].items()
    }
    primary = setting["selected"][setting["primary"]]
    for key, detector in (
        ("editor_only", None),
        ("audio_guard", "audio"),
        ("visual_guard", "visual"),
        ("joint_guard", "joint"),
        ("blend_guard", "blend"),
    ):
        outputs[key] = primary["setting"], primary["strength"], detector
    for key, alpha in zip(("unmodified", "half_delta", "full_delta"), STRENGTHS):
        outputs[key] = primary["setting"], alpha, primary["detector"]
    for key in ("paired", "style"):
        alt = setting["selected"][key]
        outputs[key + "_editor_only"] = alt["setting"], alt["strength"], None
    return outputs


def emit(raw, identity, settings, dest):
    sid = identity["source_id"]
    fingerprints = {}
    for mode, (spec, strength, detector) in variants(settings).items():
        i = STRENGTHS.index(strength)
        editor = dec.editorial_score(raw["editor"][i])
        if detector in ("joint", "blend") and not identity["audio_present"]:
            detector = "visual"
        service = dec.detector_score_curve(raw, detector, i) if detector else None
        keep = dec.decision(editor, service, spec, identity["duration"])
        fallback = not keep or dec.unreliable(editor, spec)
        if fallback:
            keep = [(0.0, identity["duration"])]
        data = dict(
            identity,
            mode=mode,
            detector=detector,
            strength=strength,
            setting=spec,
            fallback_full_source=fallback,
            kept=[dict(start=a, end=b) for a, b in keep],
        )
        path = dest / "predictions" / mode / (sid + ".json")
        write(path, data)
        fingerprints[mode] = sha256(path)
    contacts = {}
    for mode in DETECTORS:
        op = settings["operating"][mode]
        score = dec.detector_score_curve(raw, mode, STRENGTHS.index(op["strength"]))
        contacts[mode] = [t for t, s in dec.peaks(score) if s >= op["logit"]]
    path = dest / "detected" / (sid + ".json")
    write(path, dict(identity, contacts=contacts))
    fingerprints["contacts"] = sha256(path)
    return fingerprints


def predict(args):
    device = setup()
    models, settings, lock = open_model(args.checkpoint)
    if args.command == "apply":
        if sha256(args.blind) != lock["blind"]:
            raise ValueError("Wrong test roster")
        rows = read_json(args.blind)["games"]
    else:
        with np.load(args.cache, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
        rows = [dict(source_id=meta["source_id"], source_sha256=meta["source_sha256"])]
    for row in rows:
        sid = row["source_id"]
        if set(row) != {"source_id", "source_sha256"} or Path(sid).name != sid:
            raise ValueError("Source identity only")
        if args.command == "predict" and args.cache.name != sid + ".npz":
            raise ValueError("Expected SOURCE_ID.npz")
        dirs = {1: args.low, 2: args.high}
        if args.command == "predict":
            dirs[meta.get("scale", 1)] = args.cache.parent
        if any(not dirs[s] for s, _ in models):
            raise ValueError("Provide the cache folders listed in the checkpoint")
        raw, identity, elapsed = inference(row, dirs, models, device)
        identity["checkpoint_lock_sha256"] = sha256(args.checkpoint / "lock.json")
        outputs = emit(raw, identity, settings, args.output)
        path = args.output / "signals" / (sid + ".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **raw)
        write(
            args.output / "receipts" / (sid + ".json"),
            dict(
                identity,
                signals_sha256=sha256(path),
                outputs=outputs,
                device=device,
                elapsed_seconds=elapsed,
                created=datetime.now(timezone.utc).isoformat(),
            ),
        )
        print("Complete", sid, round(elapsed, 2), "seconds", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="command", required=True)
    save = commands.add_parser("freeze")
    for field in ("calibration", "folder", "checkpoint"):
        save.add_argument(field, type=Path)
    for cmd in ("apply", "predict"):
        run = commands.add_parser(cmd)
        run.add_argument("checkpoint", type=Path)
        run.add_argument("blind" if cmd == "apply" else "cache", type=Path)
        run.add_argument("output", type=Path)
        run.add_argument("--low", type=Path)
        run.add_argument("--high", type=Path)
    args = ap.parse_args()
    if args.command == "freeze":
        freeze(args.calibration, args.folder, args.checkpoint)
    else:
        predict(args)
