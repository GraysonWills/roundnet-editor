"""Verify sealed original-clock audits and compare predictions, detector peaks and reference edits."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from roundnet import serve_decisions as dec, serve_refinement as ref
from roundnet.compare_edits import compare
from roundnet.intervals import edl_parts, overlap, read_json, sha256
from roundnet.point_editor import subtract
from scripts.compile_serve_reviews import build
from scripts.legacy_serve_reviews import build as build_legacy
from scripts.deploy_serve_editor import open_model, variants, DETECTORS
from scripts.prepare_serve_editor import EXPERIMENT, OUT, PRIOR, STUDY, reviewed_play, write, with_play, intervals
from scripts.score_first_serve_edits import score_game
from scripts.score_fault_pairs import check_file
from scripts.score_marker_free_games import score_windows
from scripts.train_serve_editor import verify_split
from scripts.serve_audio_controls import CONTROLS


def detection(audit, detected):
    contacts = [i["approx_contact"] for i in audit["all_serve_attempts"]]
    faults = intervals(audit["first_faults_before_repeat"])
    result = dec.detector_score(contacts, faults, detected)
    pairs = dec.match(contacts, detected)
    matched = {j for i, j in pairs}
    result.update(
        matched_pairs=pairs, unmatched_detections=[t for j, t in enumerate(detected) if j not in matched]
    )
    return result


def check_receipt(root, source, lock_digest, modes):
    sid = source["source_id"]
    name = sid + ".json"
    rec = read_json(root / "receipts" / name)
    if (
        rec["checkpoint_lock_sha256"] != lock_digest
        or rec["source_id"] != sid
        or rec["source_sha256"] != source["source_sha256"]
        or set(rec["outputs"]) != set(modes) | {"contacts"}
    ):
        raise ValueError("Mismatched prediction receipt")
    for mode, digest in rec["outputs"].items():
        path = (root / "detected" if mode == "contacts" else root / "predictions" / mode) / name
        check_file(path, digest)
        edl = read_json(path)
        for key in ("source_id", "source_sha256", "duration", "cache_sha256", "checkpoint_lock_sha256"):
            if rec[key] != edl[key]:
                raise ValueError(f"{key} changed on {path}")
        if mode != "contacts":
            spec, strength, detector = modes[mode]
            if (
                edl["mode"] != mode
                or edl["setting"] != spec
                or edl["strength"] != strength
                or (rec["audio_present"] and edl["detector"] != detector)
            ):
                raise ValueError(f"Not the frozen decoder in {path}")
    timing = read_json(root / "timing-receipts" / name)
    timing_lock = EXPERIMENT / "timing" / "lock.json"
    if timing["source_id"] != sid or set(timing["outputs"]) != set(ref.PRESETS):
        raise ValueError("Missing timing results")
    check_file(root / "receipts" / name, timing["base"])
    check_file(timing_lock, timing["lock"])
    timing_spec = read_json(timing_lock)
    if timing_spec["source"] != lock_digest:
        raise ValueError("Incorrect timing checkpoint")
    check_file(timing_lock.parent / "timing.npy", timing_spec["weights"])
    check_file(ref.__file__, timing_spec["implementation"])
    check_file(Path(__file__).with_name("refine_serve_editor.py"), timing_spec["runner"])
    for mode, digest in timing["outputs"].items():
        path = root / "predictions" / mode / name
        check_file(path, digest)
        edl = read_json(path)
        if (
            edl["refinement_lock_sha256"] != timing["lock"]
            or edl["mode"] != mode
            or edl["underlying_sha256"] != rec["outputs"]["court"]
            or edl["timing"] != timing_spec["settings"][mode]["setting"]
        ):
            raise ValueError(f"Incorrect timing metadata in {path}")
    return rec


def score_cut(audit, edl, fps):
    result = score_game(audit, edl, fps)
    cut = result.pop("removed")
    for key, kind in (("exchanges", "exchange"), ("short_endings", "short")):
        items = [x for x in audit["rallies"] if x["kind"] == kind]
        result["events"][key] = score_windows(items, intervals(items), cut, 1 / fps + 0.001)
    result["action_lost_seconds"] = round(overlap(reviewed_play(audit), cut), 5)
    result["missed_contacts"] = [
        i["approx_contact"]
        for i in audit["all_serve_attempts"]
        if any(a <= i["approx_contact"] < b for a, b in cut)
    ]
    result["fallback"] = edl.get("fallback_full_source", False)
    return result


def score_one(game, seal, lock, modes):
    sid = game["source_id"]
    name = sid + ".json"
    targets = OUT / "predictions"
    audit_path = OUT / "reviews" / name
    check_file(audit_path, seal["audit"])
    check_file(OUT / "receipts" / name, seal["prediction_receipt"])
    check_file(OUT / "timing-receipts" / name, seal["timing_receipt"])
    check_file(targets / "previous" / name, seal["previous"])
    check_receipt(OUT, game, lock, modes)
    audit = read_json(audit_path)
    builder = build_legacy if STUDY in LEGACY_REVIEWS else build
    if audit != builder(game, OUT):
        raise ValueError("Source notes and compiled review differ")
    previous = read_json(targets / "previous" / name)
    prior, previous_mode = {
        "serve-editor-v3": (PRIOR, "compact"),
        "serve-editor-v4": (OUT.parent / "serve-editor-v3", "court"),
        "serve-editor-v5": (OUT.parent / "serve-editor-v4", "court"),
        "serve-editor-v6": (OUT.parent / "serve-editor-v5", "court"),
        "serve-editor-v7": (OUT.parent / "serve-editor-v6", "court"),
        "serve-editor-v8": (OUT.parent / "serve-editor-v6", "court"),
        "serve-editor-v9": (OUT.parent / "serve-editor-v6", "court"),
    }[STUDY]
    if previous["mode"] != previous_mode or previous["checkpoint_lock_sha256"] != sha256(
        prior / "checkpoint" / "lock.json"
    ):
        raise ValueError("Different comparator")
    fps = float(Fraction(game["fps"]))
    results = {}
    references = {}
    if "reference_sha256" in game:
        path = OUT / "published" / name
        check_file(path, game["reference_sha256"])
        original = read_json(path)
        restored = with_play(original, reviewed_play(audit))
        restored.update(
            mode="reviewed",
            target_kind="published_plus_visible_play",
            published_sha256=sha256(path),
            audit_sha256=sha256(audit_path),
        )
        write(targets / "reviewed" / name, restored)
        references = dict(published=original, reviewed=restored)
    peaks = read_json(OUT / "detected" / name)["contacts"]
    if set(peaks) != set(DETECTORS):
        raise ValueError("Missing detection results")
    detectors = {k: detection(audit, peaks[k]) for k in DETECTORS}
    check_file(OUT / "audio-controls" / name, seal["sound_receipt"])
    controls = read_json(OUT / "audio-controls" / name)
    check_file(Path(__file__).with_name("serve_audio_controls.py"), controls["implementation"])
    if controls["source"] != seal["prediction_receipt"] or controls["times"]["aligned"] != peaks["joint"]:
        raise ValueError("Audio controls do not match the aligned test")
    for control in CONTROLS:
        detectors["joint_" + control] = detection(audit, controls["times"][control])
        for mode in ("court", "editor_only", "style"):
            path = OUT / "audio-controls" / control / mode / name
            check_file(path, controls["files"][control + "/" + mode])
            edl = read_json(path)
            if edl["mode"] != mode or edl["control"] != control:
                raise ValueError("Changed sound control")
            results[mode + "_" + control] = dict(
                edl_sha256=sha256(path),
                **score_cut(audit, edl, fps),
                **{k: compare(v, edl) for k, v in references.items()},
            )
    for mode in (*modes, *ref.PRESETS, "previous", *references):
        path = (OUT / "published" if mode == "published" else targets / mode) / name
        edl = read_json(path)
        result = score_cut(audit, edl, fps)
        if mode == "reviewed" and result["action_lost_seconds"] > 1e-6:
            raise ValueError("Incomplete restored edit")
        if mode in ("editor_only", "audio_guard", "visual_guard") and not edl["audio_present"]:
            raise ValueError("Audio ablation requires a sound track")
        result.update(edl_sha256=sha256(path), **{k: compare(v, edl) for k, v in references.items()})
        results[mode] = result
    return dict(source_id=sid, cohort=game["cohort"], review=seal["audit"], detectors=detectors, arms=results)


def pooled_overlap(rows):
    totals = {
        key: sum(r[key] for r in rows)
        for key in (
            "reference_kept_seconds",
            "predicted_kept_seconds",
            "common_kept_seconds",
            "reference_clips",
            "predicted_clips",
            "clips_matched_both_ends",
            "near_exact",
        )
    }
    ref, pred, hit = (totals[k + "_kept_seconds"] for k in ("reference", "predicted", "common"))
    matched = totals["clips_matched_both_ends"]
    totals.update(
        kept_time_iou=hit / (ref + pred - hit),
        keep_precision=hit / pred if pred else 0.0,
        keep_recall=hit / ref,
        missed_seconds=ref - hit,
        extra_seconds=pred - hit,
        clip_precision=matched / max(1, totals["predicted_clips"]),
        clip_recall=matched / totals["reference_clips"],
    )
    return totals


def pool(rows):
    totals = {
        k: round(sum(r[k] for r in rows), 5)
        for k in (
            "duration_seconds",
            "total_removed_seconds",
            "in_play_removed_seconds",
            "verified_in_play_downtime_removed_seconds",
            "total_independently_labeled_downtime_seconds",
            "all_observed_serves_and_rallies_kept",
            "action_lost_seconds",
            "verified_minutes_and_all_observed_play",
            "fallback",
        )
    }
    totals["contacts_cut"] = sum(len(r["missed_contacts"]) for r in rows)
    totals["kept_seconds"] = round(totals["duration_seconds"] - totals["total_removed_seconds"], 3)
    totals["events"] = {
        kind: {
            key: round(sum(row["events"][kind][key] for row in rows), 4)
            for key in ("count", "kept_complete", "lost_seconds")
        }
        for kind in rows[0]["events"]
    }
    for key in ("published", "reviewed"):
        if all(key in r for r in rows):
            totals[key] = pooled_overlap([r[key] for r in rows])
    return totals


def aggregate(rows):
    common = set.intersection(*(set(r["arms"]) for r in rows))
    return dict(
        games=[r["source_id"] for r in rows],
        detectors={k: dec.combine_detection([r["detectors"][k] for r in rows]) for k in rows[0]["detectors"]},
        arms={k: pool([r["arms"][k] for r in rows]) for k in sorted(common)},
    )


def semifinal(lock, modes):
    source = read_json(OUT / "legacy.json")["games"][0]
    root = OUT / "regression"
    check_receipt(root, source, lock, modes)
    results = {}
    for mode in (*modes, *ref.PRESETS):
        edl = read_json(root / "predictions" / mode / (source["source_id"] + ".json"))
        keep = edl_parts(edl)[1]
        results[mode] = dict(
            dive_kept=not subtract([(41.25, 46.75)], keep),
            full_context=not subtract([(40.25, 47.5)], keep),
            surrounding=[p for p in keep if p[1] > 40.25 and p[0] < 47.5],
            fallback=edl["fallback_full_source"],
        )
    return results


LEGACY_REVIEWS = {"serve-editor-v3", "serve-editor-v4", "serve-editor-v5"}


def main():
    root = EXPERIMENT / "checkpoint"
    _, settings, lock = open_model(root)
    digest = sha256(root / "lock.json")
    for name, file in (("blind", "blind"), ("training", "train"), ("protocol", "protocol")):
        check_file(EXPERIMENT / (file + ".json"), lock[name])
    if EXPERIMENT != OUT:
        proof = read_json(OUT / "transfer.json")
        for name in ("blind", "catalog", "protocol"):
            check_file(OUT / (name + ".json"), proof[name])
        check_file(root / "lock.json", proof["checkpoint"])
    seal = read_json(OUT / "reviews" / "seal.json")
    compiler = "legacy_serve_reviews.py" if STUDY in LEGACY_REVIEWS else "compile_serve_reviews.py"
    check_file(Path(__file__).with_name(compiler), seal["compiler"])
    check_file(OUT / "catalog.json", seal["catalog"])
    games = read_json(OUT / "catalog.json")["games"]
    verify_split(read_json(EXPERIMENT / "train.json")["games"], read_json(OUT / "blind.json")["games"], games)
    modes = variants(settings)
    score = [score_one(g, seal["sources"][g["source_id"]], digest, modes) for g in games]
    groups = {
        "all": score,
        "new": [s for s in score if s["cohort"].startswith("new")],
        "paired": [s for s in score if s["cohort"].endswith("paired")],
    }
    for kind in sorted({s["cohort"] for s in score}):
        groups[kind] = [s for s in score if s["cohort"] == kind]
    summary = {k: aggregate(v) for k, v in groups.items() if v}
    for s in score:
        write(OUT / "scores" / (s["source_id"] + ".json"), s)
    write(
        OUT / "summary.json",
        dict(
            checkpoint=digest,
            timing=sha256(EXPERIMENT / "timing" / "lock.json"),
            primary=settings["primary"],
            reviews=sha256(OUT / "reviews" / "seal.json"),
            semifinal=semifinal(digest, modes),
            groups=summary,
        ),
    )
    for k, data in summary["all"]["detectors"].items():
        print(k, data)
    for k, arm in summary["all"]["arms"].items():
        print(
            k,
            *(
                arm["events"][c]["kept_complete"]
                for c in ("all_serve_attempts", "first_faults_before_repeat", "rallies", "exchanges")
            ),
            round(arm["in_play_removed_seconds"], 1),
            round(summary["paired"]["arms"][k]["reviewed"]["kept_time_iou"], 4)
            if "paired" in summary else "no published cut",
        )


if __name__ == "__main__":
    main()
