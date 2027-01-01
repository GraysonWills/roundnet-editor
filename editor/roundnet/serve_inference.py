"""Deploy the frozen audiovisual study on the source clock. Inference has no label inputs."""

from __future__ import annotations

from pathlib import Path
import json
import math

import numpy as np
import torch

from . import serve_detector as net, serve_horizon as hz, serve_windows as win
from . import serve_context, serve_evidence, serve_flight, serve_retest as policy
from . import serve_decisions as dec
from .intervals import read_json, sha256, edl_parts

SCHEMA = "roundnet-serve-windows-v1"
STRENGTHS = (0.0, 0.5, 1.0)
CONTROLS = ("vision", "muted", "delayed", "no_ball")
SCALES = {1: "features", 2: "detailed"}
STEMS = {
    "plain": ("audio", "visual", "joint", "editor"),
    "flight": ("visual", "joint", "editor"),
    "silent": ("editor",),
}
PEAKS = {
    "audio": "plain_audio",
    "visual_plain": "plain_visual",
    "joint_plain": "plain_joint",
    "visual": "flight_visual",
    "joint": "flight_joint",
}


def implementation():
    return {
        Path(k).name: sha256(k)
        for k in (
            __file__,
            net.__file__,
            hz.__file__,
            win.__file__,
            serve_context.__file__,
            serve_evidence.__file__,
            serve_flight.__file__,
            policy.__file__,
            dec.__file__,
        )
    }


def check(folder, name, expected):
    path = folder / name
    if Path(name).name != name or not path.is_file() or sha256(path) != expected:
        raise ValueError(f"Missing or changed model file {name}")
    return path


def load(folder, device):
    path = Path(folder) / "lock.json"
    stamp = read_json(path)
    if stamp["schema"] != SCHEMA or stamp["implementation"] != implementation():
        raise ValueError("Mismatched inference code or checkpoint")
    files = stamp["files"]
    config = read_json(check(path.parent, "settings.json", files["settings.json"]))
    if not all(v["strength_index"] in (0, 1, 2) for v in config["selected"].values()):
        raise ValueError("Unregistered readout strength")
    base, duration, edges = {}, {}, []
    for name, digest in files.items():
        if name == "settings.json":
            continue
        file = check(path.parent, name, digest)
        saved = torch.load(file, weights_only=True, map_location="cpu")
        key = file.stem
        if key in ("near", "far"):
            if saved["scale"] != {"near": 2, "far": 1}[key]:
                raise ValueError("Wrong duration head")
            model = hz.Horizon(saved["dims"])
            model.load_state_dict(saved["state"])
            duration[key] = model.eval().to(device)
        elif key.startswith("edges-"):
            model = win.Edges(saved["dim"])
            model.load_state_dict(saved["state"])
            edges.append(model.eval().to(device))
        else:
            arm, mode = key.split("_")
            if mode not in STEMS[arm] or saved["mode"] != mode:
                raise ValueError("Incompatible readout")
            model = net.Temporal(mode, saved["dims"]).eval().to(device)
            net.edited_state(saved["state"], saved["delta"], 1)
            base[key] = (model, saved["state"], saved["delta"])
    expected = {a + "_" + k for a, keys in STEMS.items() for k in keys}
    if set(base) != expected or set(duration) != {"far", "near"} or len(edges) != 3:
        raise ValueError("Incomplete model bundle")
    return dict(
        heads=base,
        temporal=duration,
        edges=edges,
        hash=sha256(path),
        settings=config,
        pose_sha256=stamp["pose_sha256"],
    )


def read_evidence(row, cache, ball, pose_hash):
    if (
        set(row) != {"source_id", "source_sha256"}
        or Path(row["source_id"]).name != row["source_id"]
    ):
        raise ValueError("Provide only source identity and content digest")
    name = row["source_id"] + ".npz"
    data, hashes = {}, {}
    clocks = set()
    for scale, sub in SCALES.items():
        p = Path(cache) / sub / name
        m, s = serve_evidence.load_evidence(p, row)
        if (
            m.get("control") is not None
            or m.get("scale", 1) != scale
            or m["weights_sha256"] != pose_hash
        ):
            raise ValueError("Expected original streams from frozen pose model")
        clocks.add((m["frames"], m["duration"], m["audio_samples"]))
        data[scale] = s
        hashes[sub] = sha256(p)
    if len(clocks) != 1 or not np.array_equal(data[1]["sound"], data[2]["sound"]):
        raise ValueError("The audio and visual clocks must agree")
    n, duration, audio = clocks.pop()
    if n != math.ceil(duration * 10 - 1e-7):
        raise ValueError("Wrong frame clock")
    with np.load(Path(cache) / "detailed" / name, allow_pickle=False) as f:
        blocked = serve_context.visibility(f["pose"])[0]
        db = float(f["audio"][:, 32].max())
        if not np.isfinite(db):
            raise ValueError("Non-finite audio")
    path = Path(ball) / name
    hashes["ball"] = sha256(path)
    b = serve_flight.load(path, row, n)
    with np.load(path, allow_pickle=False) as f:
        if abs(float(json.loads(str(f["metadata"]))["duration"]) - duration) > 0.001:
            raise ValueError("Different timeline in flight data")
    for s in data.values():
        s["ball"] = b
    state = "missing" if not audio else ("silent" if db <= -110 else "present")
    return dict(
        **row,
        streams=data,
        hashes=hashes,
        duration=duration,
        audio=state,
        blocked=blocked,
    )


def change(streams, condition):
    """Run controlled changes on a copy without editing the source or any cache."""
    if condition not in ("aligned", *CONTROLS):
        raise ValueError("Unsupported stream control")
    data = dict(streams)
    if condition in ("vision", "muted"):
        data["sound"] = np.zeros_like(data["sound"])
    if condition == "delayed":
        data["sound"] = np.roll(data["sound"], 80, axis=0)
    if condition == "no_ball":
        data["ball"] = np.zeros_like(data["ball"])
    return data


@torch.inference_mode()
def predict(models, evidence, condition):
    data = {scale: change(s, condition) for scale, s in evidence["streams"].items()}
    ball = data[2]["ball"]
    raw = dict(ball=ball[:, [13, 26]].max(1), blocked=evidence["blocked"])
    av = data[2]
    fused = dict(av, motion=np.column_stack((av["motion"], ball)))
    silent = dict(fused, sound=np.zeros_like(fused["sound"]))
    variants = {"flight": fused, "plain": av, "silent": silent}
    for key, (head, state, edit) in models["heads"].items():
        arm, mode = key.split("_")
        x = net.features(variants[arm], mode)
        z = net.predict(head, x, state, edit, STRENGTHS)
        raw[key] = np.stack([z[h] for h in STRENGTHS])
    for k, scale in (("near", 2), ("far", 1)):
        raw[k] = hz.predict(models["temporal"][k], hz.features(data[scale]))
    return raw


def analyze(models, raw, condition, index):
    x = win.signals(
        raw, index, vision=condition == "vision", no_ball=condition == "no_ball"
    )
    at = win.anchors(x)
    pdf, flags = win.predict(models["edges"], x, at)
    return x, policy.proposal(x, at, pdf, flags)


def contacts(settings, raw, a, index):
    limits = settings["thresholds"]
    z = {
        key: dec.peaks(dec.serve_score(raw[name][index]), win.SEPARATION)
        for key, name in PEAKS.items()
    }
    z["consensus"] = list(zip(a["clocks"], a["score"], strict=True))
    return {
        k: [round(float(t), 4) for t, p in pairs if p >= limits[k]]
        for k, pairs in z.items()
    }


def modes(config):
    options = {}
    for key, item in config["selected"].items():
        st = item["strength_index"]
        options[key] = ("aligned", st, item["setting"])
        if key in ("protected", "close"):
            for i, name in enumerate(("base", "half", "full")):
                if st != i:
                    options[f"{key}_{name}"] = ("aligned", i, item["setting"])
    _, st, setting = options["protected"]
    options["buffer"] = ("aligned", st, config["buffer"])
    for c in CONTROLS:
        options[c] = (c, st, setting)
    options["editor_only"] = ("aligned", st, None)
    return options


def make_edl(evidence, model_hash, name, condition, index, kept, fallback):
    document = dict(
        schema="roundnet-serve-source-v1",
        source_id=evidence["source_id"],
        source_sha256=evidence["source_sha256"],
        duration=evidence["duration"],
        game_start=0.0,
        game_end=evidence["duration"],
        mode=name,
        condition=condition,
        audio=evidence["audio"],
        strength=STRENGTHS[index],
        checkpoint_lock_sha256=model_hash,
        cache_sha256=evidence["hashes"],
        fallback_full_source=fallback,
        kept=[dict(start=u, end=v) for u, v in kept],
    )
    edl_parts(document)
    return document


def editorial_only(raw, index, duration):
    z = dec.editorial_score(raw["flight_editor"][index])
    bits = dec.close_gaps(dec.above(z, 0, 5, 6), len(z), 12)
    spans = dec.spans(bits, len(z), duration)
    return spans or [(0.0, duration)], not spans or spans == [(0.0, duration)]


def choose(models, evidence, requested=None, controls=False):
    """Apply one or several settings. Cache by sensor condition and edit strength."""
    options = modes(models["settings"])
    wanted = list(options) if controls else (requested or ["protected"])
    if not wanted or set(wanted) - set(options):
        raise ValueError("Unknown editing mode")
    if not controls and any(k in CONTROLS and k != "vision" for k in wanted):
        raise ValueError("Sensor perturbations are only for diagnostics")
    quiet = evidence["audio"] != "present"
    if quiet and (controls or "editor_only" in wanted):
        raise ValueError("Comparative audio controls require an audible source")
    if quiet:
        options = {k: ("vision", i, q) for k, (_, i, q) in options.items()}
    raw_bank = {}
    analyses = {}
    decisions = {}
    peak_lists = {}
    traces = {}
    main = models["settings"]["selected"]["protected"]["strength_index"]
    for name in wanted:
        condition, index, cfg = options[name]
        # An intentional zero on every sound feature is shared by the
        # dropout test and the model trained independently for silent video.
        intervention = "muted" if condition == "vision" else condition
        if intervention not in raw_bank:
            raw_bank[intervention] = predict(models, evidence, intervention)
        raw = raw_bank[intervention]
        k = condition, index
        if k not in analyses:
            analyses[k] = analyze(models, raw, condition, index)
        x, a = analyses[k]
        if cfg is None:
            kept, decline = editorial_only(raw, index, evidence["duration"])
        else:
            kept, decline = policy.decide(x, a, cfg, evidence["duration"])
        decisions[name] = make_edl(
            evidence, models["hash"], name, condition, index, kept, decline
        )
        if (controls and index == main) or not controls:
            found = contacts(models["settings"], raw, a, index)
            if condition == "vision":
                found = {k: found[k] for k in ("visual", "visual_plain", "consensus")}
            elif condition == "no_ball":
                found = {
                    k: found[k]
                    for k in ("audio", "visual_plain", "joint_plain", "consensus")
                }
            peak_lists[condition] = found
            if condition == ("vision" if quiet else "aligned") or not controls:
                traces = {
                    k: x[k]
                    for k in (
                        "audio",
                        "visual",
                        "joint",
                        "live",
                        "style",
                        "weak",
                        "blocked",
                        "ball",
                        "cue",
                    )
                }
                # Plot the exact detector that supplied each contact list.
                # Blended timing evidence has a different score distribution.
                traces.update(
                    {
                        key: dec.serve_score(raw[mode][index])
                        for key, mode in PEAKS.items()
                    }
                )
                traces["consensus"] = np.full_like(x["cue"], -9.0)
                traces["consensus"][a["positions"]] = a["score"]
                traces["candidates"] = np.column_stack(
                    (a["clocks"], a["score"], a["doubt"])
                )
    peaks = dict(
        source_id=evidence["source_id"],
        source_sha256=evidence["source_sha256"],
        duration=evidence["duration"],
        checkpoint_lock_sha256=models["hash"],
        audio=evidence["audio"],
        contacts=peak_lists,
    )
    return decisions, peaks, traces
