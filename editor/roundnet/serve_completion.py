"""Compute conditional timing without loading any source observations."""

from __future__ import annotations

from pathlib import Path
import torch

from . import (
    serve_inference as inference,
    serve_decisions as dec,
    serve_retest as prior,
    serve_finish as end,
    serve_timing as timing,
    serve_margins as margin,
    serve_horizon as hz,
)
from .intervals import read_json, sha256

SCHEMA = "roundnet-conditioned-ends-v1"
GOALS = ("strict", "action", "reset", "match", "lean")
SUFFIX = {"": 1, "_base": 0, "_half": 0.5, "_prior": None}
DEFAULT = "tail_strict"


def modes():
    return {"tail_" + k + s: (k, v) for k in GOALS for s, v in SUFFIX.items()}


def implementation():
    return {
        Path(p).name: sha256(p)
        for p in (__file__, end.__file__, timing.__file__, margin.__file__)
    }


def load(folder, parent, device):
    file = Path(folder) / "lock.json"
    seal = read_json(file)
    if (
        seal["schema"] != SCHEMA
        or seal["implementation"] != implementation()
        or seal["modes"] != list(modes())
        or seal["primary"] != DEFAULT
    ):
        raise ValueError("Changed end-model release")
    system = inference.load(parent, device)
    if (
        system["hash"] != seal["parent"]
        or system["settings"]["selected"]["protected"]["strength_index"] != 0
    ):
        raise ValueError("Incompatible serve checkpoint")
    models = {}
    for scale in (1, 2):
        name = f"finish-{scale}.pt"
        path = inference.check(file.parent, name, seal["files"][name])
        blob = torch.load(path, map_location="cpu", weights_only=True)
        m = end.Completion(blob["dims"])
        m.load_state_dict(blob["state"])
        end.edited(m.out.weight, blob["delta"], 1)
        models[scale] = (m.to(device).eval(), blob["delta"])
    settings = read_json(
        inference.check(file.parent, "settings.json", seal["files"]["settings.json"])
    )
    if set(settings) != set(GOALS):
        raise ValueError("Unknown timing settings")
    return dict(
        upstream=system,
        models=models,
        hash=sha256(file),
        settings=settings,
        pose_sha256=system["pose_sha256"],
    )


def choose(bundle, evidence, requested=None):
    """One unaltered contact grid for all variants. Fall back to the original
    vision policy on a silent or missing track. Never invent audio observations.
    """
    choices = modes()
    keys = list(choices) if requested is None else requested
    if not keys or not set(keys) <= set(choices):
        raise ValueError("Unknown end timing policy")
    system = bundle["upstream"]
    if evidence["audio"] != "present":
        fallback, peaks, _ = inference.choose(system, evidence, requested=["protected"])
        baseline = fallback["protected"]
        return (
            {
                k: dict(baseline, requested_mode=k, fallback_reason="silent_vision")
                for k in keys
            },
            peaks,
            baseline,
        )
    raw = inference.predict(system, evidence, "aligned")
    x, a = inference.analyze(system, raw, "aligned", 0)
    cfg = system["settings"]["selected"]["protected"]["setting"]
    duration = evidence["duration"]
    old = prior.decide(x, a, cfg, duration)
    parent = inference.make_edl(
        evidence, system["hash"], "protected", "aligned", 0, *old
    )
    detection = inference.contacts(system["settings"], raw, a, 0)
    peaks = dict(
        source_id=evidence["source_id"],
        source_sha256=evidence["source_sha256"],
        checkpoint_lock_sha256=system["hash"],
        duration=duration,
        audio=evidence["audio"],
        contacts={"aligned": detection},
    )
    votes = {
        s: end.predict(*models, hz.features(evidence["streams"][s]), a["positions"])
        for s, models in bundle["models"].items()
    }
    cached = {}
    outputs = {}
    n = len(x["cue"])
    for k in keys:
        goal, strength = choices[k]
        if strength not in cached:
            cached[strength] = (
                timing.without_completion(prior.limits(a))
                if strength is None
                else timing.estimate(votes, strength)
            )
        use = "refit" if strength is None else "setting"
        recipe = bundle["settings"][goal][use]
        mask = margin.mask(x, a, cached[strength], recipe)
        kept = dec.spans(mask, n, duration)
        doc = inference.make_edl(
            evidence, bundle["hash"], k, "aligned", 0, kept, mask == (1 << n) - 1
        )
        doc.update(
            parent_lock_sha256=system["hash"],
            finish_strength=strength,
            conditional=strength is not None,
        )
        outputs[k] = doc
    return outputs, peaks, parent
