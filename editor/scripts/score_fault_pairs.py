"""Audit frozen uncut-game decisions. Human + reviewed play is an evaluation target only."""
from fractions import Fraction
from pathlib import Path

from roundnet.compare_edits import compare
from roundnet.intervals import edl_parts, read_json, sha256
from scripts.prepare_fault_pairs import OUT, reviewed_play, with_play, write
from scripts.score_first_serve_edits import score_game


MODES = ("previous", "control", "half", "full", "previous_protected", "control_protected",
         "protected", "compact", "buffered", "fidelity", "guard")
LABELS = {"i6TCITVUQd0": "a", "Rw-cBoOxIMc": "b", "jZC-bmEY8Lc": "c", "0XCDvefAP-0": "d"}


def check_file(path, digest):
    if sha256(path) != digest:
        raise ValueError(f"Changed input: {path}")


def check_roster(catalog, blind, seen):
    for key in ("source_id", "fixture_id", "source_sha256"):
        if len(set(g[key] for g in catalog)) != len(catalog):
            raise ValueError(f"Duplicate {key}")
    if {g["source_id"] for g in catalog} != LABELS.keys() or len(blind) != len(catalog):
        raise ValueError("Changed evaluation set")
    for row, game in zip(blind, catalog):
        if (row["source_id"] in seen or row["role"] != "test"
                or any(game.get(k) != v for k, v in row.items())):
            raise ValueError("Test sources must be unseen and match the locked roster")


def score_one(game, lock, guard):
    sid = game["source_id"]
    name = sid + ".json"
    ref_file = OUT / "references" / name
    check_file(ref_file, game["reference_sha256"])
    audit_file = OUT / ("review-" + LABELS[sid]) / "reference.json"
    ref, audit = read_json(ref_file), read_json(audit_file)
    if sid != audit["source_id"] or game["source_sha256"] != audit["source_sha256"]:
        raise ValueError("Review source mismatch")
    fps = float(Fraction(game["fps"]))
    original = score_game(audit, ref, fps)
    role = "calibration" if sid in guard["calibration"] else "test"
    if role == "calibration":
        check_file(audit_file, guard["calibration"][sid]["audit_sha256"])
        check_file(ref_file, guard["calibration"][sid]["target_sha256"])
    elif sid not in guard["evaluation"]:
        raise ValueError("Unexpected supplemental test game")
    targets = OUT / "predictions"
    reviewed = with_play(ref, reviewed_play(audit))
    reviewed.update(mode="reviewed", target_kind="published_plus_independent_review",
                    reference_sha256=sha256(ref_file), review_sha256=sha256(audit_file))
    write(targets / "reviewed" / name, reviewed)
    arms = {}
    cache = None
    for mode in (*MODES, "published", "reviewed"):
        path = ref_file if mode == "published" else targets / mode / name
        edl = read_json(path)
        if mode in MODES:
            if edl["mode"] != mode or edl["checkpoint_lock_sha256"] != lock:
                raise ValueError(f"Changed model: {path}")
            if cache and edl["cache_sha256"] != cache:
                raise ValueError(f"Changed source features: {path}")
            cache = edl["cache_sha256"]
        if mode == "guard" and (edl["role"] != role or edl["guard_lock_sha256"] != sha256(OUT / "guard-lock.json")):
            raise ValueError("Changed supplemental model")
        result = original if mode == "published" else score_game(audit, edl, fps)
        if mode == "reviewed" and not result["all_observed_serves_and_rallies_kept"]:
            raise ValueError("Incomplete reviewed cut")
        result.pop("removed")  # Exact decisions are stored alongside these scores.
        arms[mode] = dict(edl_sha256=sha256(path), published=compare(ref, edl),
                          reviewed=compare(reviewed, edl), **result)
    return dict(review_sha256=sha256(audit_file), guard_role=role, arms=arms)


def pooled(rows):
    output = {}
    for key in ("published", "reviewed"):
        totals = {field: sum(r[key][field] for r in rows)
                  for field in ("reference_kept_seconds", "predicted_kept_seconds", "common_kept_seconds",
                                "clips_matched_both_ends", "reference_clips", "predicted_clips", "near_exact")}
        common = totals["common_kept_seconds"]
        totals["kept_time_iou"] = common / (totals["reference_kept_seconds"] + totals["predicted_kept_seconds"] - common)
        output[key] = totals
    output["events"] = {kind: {k: sum(r["events"][kind][k] for r in rows)
                               for k in ("count", "kept_complete", "lost_seconds")} for kind in rows[0]["events"]}
    for k in ("total_removed_seconds", "in_play_removed_seconds", "verified_in_play_downtime_removed_seconds",
              "all_observed_serves_and_rallies_kept", "duration_seconds"):
        output[k] = sum(row[k] for row in rows)
    return output


def main():
    checkpoint = OUT / "checkpoint"
    lock = read_json(checkpoint / "lock.json")
    digest = sha256(checkpoint / "lock.json")
    for name, value in lock["files"].items():
        check_file(checkpoint / name, value)
    check_file(OUT / "fit-dev.json", lock["fit_dev_sha256"])
    check_file(OUT / "protocol.json", read_json(OUT / "fit-dev.json")["protocol_sha256"])
    check_file(OUT / "fresh-all-blind.json", lock["blind_sha256"])
    check_file(Path(__file__).with_name("fault_pair_editor.py"), lock["code_sha256"])
    guard = read_json(OUT / "guard-lock.json")
    check_file(Path(__file__).with_name("fault_pair_guard.py"), guard["code_sha256"])
    check_file(checkpoint / "lock.json", guard["paired_lock"])
    games = read_json(OUT / "fresh-all-catalog.json")["games"]
    check_roster(games, read_json(OUT / "fresh-all-blind.json")["games"], lock["input_ids"])
    scores = {g["source_id"]: score_one(g, digest, guard) for g in games}
    totals = {mode: pooled([s["arms"][mode] for s in scores.values()])
              for mode in (*MODES, "published", "reviewed") if mode != "guard"}
    for role in ("calibration", "test"):
        for mode in ("guard", "protected", "compact"):
            totals[mode + "_" + role] = pooled([s["arms"][mode] for s in scores.values() if s["guard_role"] == role])
    semifinal = {}
    for mode in MODES:
        if mode == "guard":
            continue
        decision = read_json(OUT / "semifinal" / mode / "ida-bros-legacy.json")
        if decision["checkpoint_lock_sha256"] != digest or decision["mode"] != mode:
            raise ValueError("Wrong regression checkpoint")
        semifinal[mode] = [s for s in edl_parts(decision)[1] if s[0] <= 40.25 and s[1] >= 47.5]
    for sid, data in scores.items():
        write(OUT / "scores" / (sid + ".json"), data)
    write(OUT / "summary.json", dict(checkpoint=digest, guard=sha256(OUT / "guard-lock.json"),
                                     semifinal_context=semifinal, totals=totals))
    for key, data in totals.items():
        print(key, *(data["events"][k]["kept_complete"] for k in
                     ("all_serve_attempts", "first_faults_before_repeat", "rallies")),
              *(round(data[k]["kept_time_iou"], 4) for k in ("published", "reviewed")),
              round(data["in_play_removed_seconds"], 1))


if __name__ == "__main__":
    main()
