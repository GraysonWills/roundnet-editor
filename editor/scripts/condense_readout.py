"""Run v14 first, then use a separate trained temporal readout on eligible matches."""

from __future__ import annotations
import json
import time
import numpy as np
import torch
from roundnet import serve_readout as edit, serve_temporal_edit as temporal
from roundnet.intervals import edl_parts, read_json, sha256
from roundnet.exports import ExportPlan
from roundnet.render import render
from roundnet.point_editor import span
from scripts import condense_recovery as previous
from scripts.cache_serve_readout import features
from roundnet import serve_tail, serve_tail_runtime

model = previous.model
setup = previous.setup


def load(folder, device):
    config = read_json(folder / "settings.json")
    if config["version"] != 1:
        raise ValueError("Unknown temporal editor")
    networks = []
    for row in config["checkpoints"]:
        path = folder / row["name"]
        if (
            not path.resolve().is_relative_to(folder.resolve())
            or sha256(path) != row["sha256"]
        ):
            raise ValueError("Invalid temporal checkpoint")
        blob = torch.load(path, weights_only=True, map_location="cpu")
        if blob["mode"] != row["mode"]:
            raise ValueError("Inconsistent temporal network")
        net = temporal.Readout(blob["mode"])
        net.load_state_dict(blob["state"], strict=True)
        networks.append(net.eval().to(device))
    if not networks:
        raise ValueError("No trained readouts")
    config["_tail"] = serve_tail.load(folder, device, sha256(folder / "settings.json"))
    return config, networks, sha256(folder / "settings.json")


def timelines(settings, networks, x, supplement):
    policy = settings["temporal"]
    secondary = None
    if "secondary" in policy:
        if policy["mode"] != "context" or len(networks) != len(policy["members"]) + 1:
            raise ValueError("Missing secondary model")
        if supplement:
            secondary = temporal.predict(networks[-1], x)
        networks = networks[:-1]
    scores = np.mean([temporal.predict(net, x) for net in networks], axis=0)
    return scores, secondary


@torch.inference_mode()
def choose(extras, bundle, cache, row, ev):
    context = []
    baseline, calls = parent_choose(extras, bundle, cache, row, ev, context)
    return serve_tail_runtime.finish(extras[0]["_tail"], baseline, calls, context, ev["streams"])


def parent_choose(extras, bundle, cache, row, ev, context):
    config, networks, digest = extras
    baseline, calls = previous.choose(bundle, cache, row, ev)
    if config["parent"] != bundle["hash"]:
        raise ValueError("Incompatible parent editor")
    settings = config["parameters"]
    silent = False
    if "silent" in settings:
        from roundnet import serve_silent_reserve

        silent = serve_silent_reserve.eligible(baseline)
    reserve = False
    if "visual" in settings:
        from roundnet import serve_visual_reserve as visual

        reserve = visual.screen(baseline, calls)
    if not (reserve or silent) and (
        baseline["mode"] != "recovery_v14"
        or baseline["fallback_full_source"]
        or ev["audio"] != "present"
        or baseline["condition"] != "aligned"
    ):
        calls.update(readout_applied=False)
        return baseline, calls
    bank = features(bundle, cache, row, ev, "muted" if silent else "aligned")
    bank["episodes"] = previous.episodes(cache, ev)
    x = torch.as_tensor(temporal.inputs(bank), device=bundle["device"])
    scores, secondary = timelines(settings, networks, x, not (reserve or silent))
    if silent:
        proposed = serve_silent_reserve.restore(
            baseline, scores, settings["silent"], bank["episodes"]
        )
        if proposed["kept"] == baseline["kept"]:
            calls.update(readout_applied=False)
            return baseline, calls
    elif reserve:
        proposed = visual.recheck(bank, baseline, calls, scores, settings["visual"])
        if proposed["kept"] == baseline["kept"]:
            calls.update(readout_applied=False)
            return baseline, calls
    else:
        proposed = edit.revise(bank, baseline, settings, scores, secondary=secondary)
        context.extend((bank, x, scores, secondary))
    proposed.update(mode=config["name"], readout_sha256=digest)
    calls.update(
        readout_applied=True, readout_sha256=digest, requested_mode=config["name"]
    )
    return proposed, calls


def condense(
    source, output, study, parent, cache_root, ball_root, weights, review_only, *, plan=None
):
    if plan is None:
        plan = ExportPlan(output, video=not review_only, clips=None)
    plan.check()
    edl = output.with_suffix(".edl.json")
    report = output.with_suffix(".serves.json")
    html = output.with_suffix(".review.html")
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.suffix.lower() != ".mp4" or any(
        p.exists() or p.is_symlink() for p in (edl, report, html)
    ):
        raise ValueError("Choose a new MP4 and sidecar filenames")
    device = setup()
    bundle = model.load(study, parent, "field", device)
    extras = load(study.parent / "serve-readout", device)
    ball = ball_root or cache_root / "ball"
    start = time.perf_counter()
    row = previous.obtain(source, weights, cache_root, ball, device)
    ev = model.infer.read_evidence(row, cache_root, ball, bundle["pose_sha256"])
    ready = time.perf_counter()
    cut, calls = choose(extras, bundle, cache_root, row, ev)
    duration, kept = edl_parts(cut)
    print(
        f"Evidence {ready - start:.2f}s, inference {time.perf_counter() - ready:.2f}s"
    )
    print("Input", calls["input_status"], "audio", ev["audio"], "decision", cut["mode"])
    if cut["fallback_full_source"]:
        print("Kept the full source. Check for earlier edits or sparse activity.")
    elif cut.get("readout", {}).get("silent_recovery"):
        print(
            "Silent or missing microphone. Preserved v14 visual cuts and added possible play."
        )
    elif not calls.get("readout_applied"):
        print("Used v14 fallback. Inspect the source audio.")
    print(f"{duration:.2f}s original, {span(kept):.2f}s kept, {len(kept)} clips")
    ticks = [c["ticks"] for c in cut["tail_edit"]["changes"]]
    shorter = sum(t for t in ticks if t > 0) / 10
    longer = -sum(t for t in ticks if t < 0) / 10
    longer += cut["tail_edit"].get("closure",{}).get("seconds",0)
    print(f"Compared with v16s, removed {shorter:.1f}s and reinstated {longer:.1f}s.")
    output.parent.mkdir(parents=True, exist_ok=True)
    for path, data in ((edl, cut), (report, calls)):
        with path.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    previous.create_review(edl, html, source)
    print(edl, report, html, sep="\n")
    if not review_only:
        with plan.stage() as (movie, clips):
            if movie:
                previous.render(source, movie, edl, cut, cache_root / "render-cache")
            if clips:
                print(f"Exporting {len(kept)} individual clips...", flush=True)
                render(source, edl, None, crf=19, clip_dir=clips)
    return cut
