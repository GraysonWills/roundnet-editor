"""Serve recovery and clip timing from a frozen audiovisual cache.

The input to inference is the identity of an original and its three evidence
files. References, game boundaries and target cut lengths are never read.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from . import (
    serve_completion as finish,
    serve_decisions as dec,
    serve_finish as end,
    serve_guarded_timing as guard,
    serve_horizon as hz,
    serve_inference as infer,
    serve_margins as margin,
    serve_pacing as pace,
    serve_range_timing as edge,
    serve_ranges as ranges,
    serve_rescue as retry,
    serve_rescue_inputs as fine,
    serve_splices as splice,
    serve_timing as timing,
)
from .intervals import read_json, sha256

SCHEMA = "roundnet-retry-range-v1"
PRIMARY = "safe_half"
BRANCHES = ("field", "transfer")
LEVELS = ("base", "half", "full")
RETRY = {
    f"{key}_{label}": (key, i, i)
    for key in ("safe", "trim")
    for i, label in enumerate(LEVELS)
}
RETRY.update(safe_timing_only=("safe", 0, 1), safe_retry_only=("safe", 1, 0))
RANGES = {
    "range_" + goal + suffix: (goal, j)
    for goal in ("complete", "close", "style")
    for j, suffix in enumerate(("_base", "_half", ""))
}
PREVIOUS = (
    "protected",
    "vision",
    "muted",
    "delayed",
    "no_ball",
    "editor_only",
    "style",
    "compact",
)
ORIGINAL = {
    "tail_reset": ("reset", 1.0),
    "tail_reset_base": ("reset", 0.0),
    "tail_strict": ("strict", 1.0),
}
CHANGES = ("muted", "delayed", "no_ball")
MODES = (*RETRY, *RANGES, "cover")
ALL = (*MODES, "auto", *PREVIOUS, *ORIGINAL, *("safe_" + k for k in CHANGES))


def implementation():
    paths = [
        __file__,
        guard.__file__,
        edge.__file__,
        ranges.__file__,
        retry.__file__,
        fine.__file__,
        pace.__file__,
        splice.__file__,
        hz.__file__,
        dec.__file__,
    ]
    return {Path(p).name: sha256(p) for p in paths} | fine.version()


def load(study, parent, branch, device):
    if branch not in BRANCHES:
        raise ValueError("Unknown checkpoint type")
    folder = (study if branch == "field" else study / branch) / "checkpoint"
    path = folder / "lock.json"
    seal = read_json(path)
    if (
        seal["schema"] != SCHEMA
        or seal["implementation"] != implementation()
        or seal["branch"] != branch
        or seal["primary"] != PRIMARY
        or seal["modes"] != list(ALL)
    ):
        raise ValueError("Mismatched rescue release")
    upstream = (parent if branch == "field" else parent / branch) / "checkpoint"
    system = finish.load(parent / "finish" / branch / "checkpoint", upstream, device)
    if system["hash"] != seal["parent"] or system["pose_sha256"] != fine.POSE:
        raise ValueError("Different detector or pose weights")

    def file(k):
        return infer.check(folder, k, seal["files"][k])

    policy = read_json(file("settings.json"))
    selection = read_json(file("ranges.json"))
    pacing = read_json(file("pacing.json"))
    splices = read_json(file("splices.json"))
    if (
        policy["columns"] != list(guard.PARAMETERS)
        or policy["primary"] != PRIMARY
        or pacing["code"] != sha256(pace.__file__)
        or pacing["settings"] != sha256(upstream / "settings.json")
        or pacing["threshold"]
        != system["upstream"]["settings"]["thresholds"]["consensus"]
        or pacing["threshold"] != policy["thresholds"]["consensus"]
        or splices["code"] != sha256(splice.__file__)
        or splices["pace"] != seal["files"]["pacing.json"]
        or not set(splices["cache"]) <= set(seal["fit"])
    ):
        raise ValueError("Incompatible screen or detector settings")
    for cfg in policy["settings"].values():
        guard.weights(cfg["initial"], cfg["delta"], 1.0)
    blob = torch.load(file("retry.pt"), weights_only=True, map_location="cpu")
    detector = retry.RetryNet(blob["dimensions"])
    detector.load_state_dict(blob["state"])
    retry.edited(detector.out.weight, blob["delta"], 1.0)
    heads = []
    for j in (1, 2):
        state = torch.load(
            file(f"ranges-{j}.pt"), weights_only=True, map_location="cpu"
        )
        m = ranges.Boundaries()
        m.load_state_dict(state["state"])
        ranges.lift(m.out.weight, state["delta"], 1.0)
        heads.append((m.to(device).eval(), state["delta"]))
    return dict(
        system=system,
        policy=policy,
        ranges=selection,
        pacing=pacing,
        splices=splices,
        retry=(detector.to(device).eval(), blob["delta"]),
        heads=heads,
        device=device,
        pose_sha256=fine.POSE,
        hash=sha256(path),
    )


def fine_inputs(cache, row, ev, device):
    views = []
    for scale, name in fine.SCALES.items():
        x, meta = fine.prepare(cache, row, scale)
        if (
            meta["cache"] != ev["hashes"][name]
            or meta["duration"] != ev["duration"]
            or meta["frames"] != len(ev["streams"][scale]["sound"])
        ):
            raise ValueError("Inconsistent retry clock or cache")
        views.append(torch.as_tensor(x, device=device))
    if not torch.equal(
        views[0][:, : fine.SPECTRUM * 10], views[1][:, : fine.SPECTRUM * 10]
    ):
        raise ValueError("Unsynchronized microphones")
    return views


def intervention(view, condition):
    if condition in ("aligned", "no_ball"):
        return view
    if condition not in CHANGES:
        raise ValueError("Unknown sensor condition")
    result = view.clone()
    audio = result[:, : fine.SPECTRUM * 10]
    if condition == "muted":
        audio.zero_()
    else:
        audio.copy_(torch.roll(audio, 80, 0))
    return result


def proposals(bundle, ev, condition):
    system = bundle["system"]
    parent = system["upstream"]
    # Apply the same intervention to both scales of the completion model.
    # Leave the voting rule fixed, including when the ball channel is zeroed.
    streams = {k: infer.change(v, condition) for k, v in ev["streams"].items()}
    raw = infer.predict(parent, dict(ev, streams=streams), "aligned")
    x, a = infer.analyze(parent, raw, "aligned", 0)
    votes = {
        s: end.predict(*m, hz.features(streams[s]), a["positions"])
        for s, m in system["models"].items()
    }
    return x, a, votes


def retained(bundle, ev, wanted, condition, views, prior_scores=None):
    x, a, votes = proposals(bundle, ev, condition)
    z = timing.estimate(votes, 1.0)
    detector, delta = bundle["retry"]
    raw = (
        prior_scores
        if prior_scores is not None
        else np.stack(
            [retry.predict(detector, intervention(v, condition), delta) for v in views]
        )
    )
    levels = [guard.detector(raw[:, j]) for j in range(3)]
    policy = bundle["policy"]
    peaks = {
        k: guard.contact_times(a, view, policy["thresholds"])
        for k, view in zip(LEVELS, levels, strict=True)
    }
    masks = {}
    info = {}
    for name, (goal, strength) in ORIGINAL.items():
        if name in wanted:
            cfg = bundle["system"]["settings"][goal]["setting"]
            masks[name] = margin.mask(
                x, a, z if strength == 1.0 else timing.estimate(votes, strength), cfg
            )
            info[name] = dict(finish_strength=strength)
    if "cover" in wanted:
        wanted = set(wanted) | {PRIMARY, "range_complete"}
    for name, (key, j, h) in RETRY.items():
        if name in wanted:
            value = retry.STRENGTHS[h]
            masks[name] = guard.timing_mask(
                x, a, z, levels[j], policy["settings"][key], value
            )
            info[name] = dict(
                finish_strength=1.0,
                retry_strength=retry.STRENGTHS[j],
                timing_strength=value,
            )
    if set(wanted).intersection(RANGES):
        features = ranges.build(x, a, votes, raw[:, 2])
        r = [ranges.infer(*head, features) for head in bundle["heads"]]
        estimates = {}
        for name, (key, j) in RANGES.items():
            if name not in wanted:
                continue
            if j not in estimates:
                estimates[j] = edge.estimates(r, j)
            cfg = bundle["ranges"][key]["settings"]
            masks[name] = edge.mask(x, a, z, levels[2], estimates[j], cfg)
            info[name] = dict(
                finish_strength=1.0, retry_strength=1.0, range_strength=ranges.LEVELS[j]
            )
    n = len(x["cue"])
    if "cover" in wanted:
        masks["cover"] = dec.close_gaps(masks[PRIMARY] | masks["range_complete"], n, 12)
        info["cover"] = dict(union=[PRIMARY, "range_complete"])
    cuts = {}
    for name, bits in masks.items():
        kept = dec.spans(bits, n, ev["duration"])
        doc = infer.make_edl(
            ev, bundle["hash"], name, condition, 0, kept, bits == (1 << n) - 1
        )
        doc.update(parent_lock_sha256=bundle["system"]["hash"], **info[name])
        cuts[name] = doc
    return cuts, peaks, raw, levels[1]["peak"]


def screen(bundle, cache, row, calls):
    timing = pace.classify(calls, bundle["pacing"])
    raw = splice.read(cache / "detailed" / (row["source_id"] + ".npz"), row)
    cfg = bundle["splices"]
    alarm = splice.screen(
        splice.score(splice.features(raw), cfg["coef"]), cfg["settings"]
    )
    calls.update(
        pacing=timing,
        splices=alarm,
        input_status=splice.combine(timing, alarm)["status"],
        retry_lock_sha256=bundle["hash"],
    )
    return timing, alarm


@torch.inference_mode()
def choose(bundle, cache, row, ev, mode=PRIMARY, controls=False, allow_recut=False):
    """Return edit lists, detector readouts and traces. Only diagnostics bypass the screen."""
    if mode not in MODES or (controls and (allow_recut or mode != PRIMARY)):
        raise ValueError("Unknown or incompatible mode")
    if row != {k: ev[k] for k in ("source_id", "source_sha256")}:
        raise ValueError("Expected the two fields of a source identity")
    parent = bundle["system"]["upstream"]
    old, calls, traces = infer.choose(
        parent, ev, requested=["protected"], controls=controls
    )
    pacing, alarm = screen(bundle, cache, row, calls)
    if ev["audio"] != "present":
        keep = dict(
            old["protected"], requested_mode=mode, fallback_reason="silent_vision"
        )
        cuts = {mode: keep}
    else:
        views = fine_inputs(cache, row, ev, bundle["device"])
        wanted = (*MODES, *ORIGINAL) if controls else (mode,)
        cuts, new, raw, trace = retained(bundle, ev, wanted, "aligned", views)
        if new["half"]["consensus"] != calls["contacts"]["aligned"]["consensus"]:
            raise ValueError("Detector moved a parent contact")
        calls["supplement"] = {"aligned": new}
        traces["retry"] = trace
        if controls:
            cuts.update({k: old[k] for k in PREVIOUS})
            for kind in CHANGES:
                out, extra, _, _ = retained(
                    bundle,
                    ev,
                    (PRIMARY,),
                    kind,
                    views,
                    raw if kind == "no_ball" else None,
                )
                if (
                    kind != "no_ball"
                    and extra["half"]["consensus"]
                    != calls["contacts"][kind]["consensus"]
                ):
                    raise ValueError("Different sensor perturbations")
                calls["supplement"][kind] = extra
                name = "safe_" + kind
                cuts[name] = dict(out[PRIMARY], mode=name)
    auto = cuts[mode] if allow_recut else splice.apply(cuts[mode], pacing, alarm)
    calls.update(pacing_override=allow_recut, requested_mode=mode)
    if controls:
        cuts["auto"] = auto
        if set(cuts) != set(ALL):
            raise ValueError("A comparison is missing")
        return cuts, calls, traces
    return {mode: auto}, calls, traces
