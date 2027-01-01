"""Restore visually reviewed first attempts and full live play to published training cuts."""
from __future__ import annotations

import json
from pathlib import Path

from roundnet.intervals import edl_parts, read_json, sha256
from roundnet.point_editor import record_interval, span, subtract, union


RESULTS = Path(__file__).resolve().parents[1] / "docs/results"
OLD = RESULTS / "paired-editor-v1"
OUT = RESULTS / "fault-pairs-v2"
TRAIN = {
    "LndyzQ6b7oY": RESULTS / "marker-free-tournament-edit/cohort-b/reference.json",
    "uiUw5wmRiDI": RESULTS / "first-serve-weight-edit/cohort-b/reference.json",
    "JdyzPtrU490": OUT / "atlanta-training-review.json",
    "C3X_xOD8C2o": RESULTS / "marker-free-tournament-edit/cohort-c/reference.json",
}
ACTION_DEV = {
    "FcOTfXfvDZU": RESULTS / "first-serve-weight-edit/cohort-a/reference.json",
    "-x-EeBNz_b4": RESULTS / "marker-free-tournament-edit/cohort-a/asl-2026-blind.json",
}
EXTRA_CACHE = {
    "C3X_xOD8C2o": "roundnet-no-markers-v1/features/1512da7aea27210c8152c6c468b16eea60a19474216f388c94e4ebd62176c9ca",
    "FcOTfXfvDZU": "first-serve-weight-edit-v2/features/34bbc18f09e0870e7ace07d36c4d6f17d4b443f02b06cafd7c18bc92659e12ed",
    "-x-EeBNz_b4": "roundnet-no-markers-v1/features/1a9310695408c2b9ba354e6cb939f37a37d5152375229d7d7507c133a0719f74",
}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def intervals(rows):
    return [record_interval(r) for r in rows]


def reviewed_play(audit):
    attempts = audit.get("all_serve_attempts", audit.get("all_observed_attempts", []))
    rows = (attempts + audit.get("first_serves", []) + audit.get("first_faults_before_repeat", [])
            + audit.get("rallies", []) + audit.get("other_short_terminal_serves", []))
    return union(intervals(rows))


def with_play(edl, play, margin=0.0):
    duration, human = edl_parts(edl)
    if any(not 0 <= a < b <= duration + .001 for a, b in play):
        raise ValueError("Action outside the source recording")
    required = [(max(0, a-margin), min(duration, b+margin)) for a, b in play]
    combined = union(human + required)
    return dict(edl, kept=[dict(start=a, end=b) for a, b in combined])


def training_cut(audit, original):
    sid = audit["source_id"]
    if audit["source_sha256"] != original["source_sha256"] or original["source_id"] != sid:
        raise ValueError("Training review identifies a different source")
    human = intervals(original["kept"])
    faults = audit.get("first_faults_before_repeat", [])
    if sid == "LndyzQ6b7oY":
        faults = [x for x in audit["first_serves"] if x.get("disposition") == "reset_then_repeat"]
    play = reviewed_play(audit)
    uncertain = intervals(audit["ambiguous"]) if sid in ("JdyzPtrU490", "C3X_xOD8C2o") else []
    corrected = with_play(original, play + uncertain, margin=.5)
    kept = intervals(corrected["kept"])
    if subtract(human + play, kept):
        raise ValueError("A published clip or reviewed play was lost")
    additions = subtract(kept, human)
    corrected.update(known_faults=intervals(faults), reviewed_play=play,
                     uncertain_protected=uncertain, additions=additions,
                     original_seconds=span(human), corrected_seconds=span(kept),
                     added_seconds=span(additions), original_kept=original["kept"])
    return corrected


def main():
    old_rows = read_json(OLD / "fit-dev.json")["games"] + read_json(OLD / "blind.json")["games"]
    ids = {x["source_id"]: x for x in old_rows}
    refs = {r["source_id"]: r for r in read_json(OLD / "reference-edits.json")["games"]}
    rows = [dict(g, role="edit_dev") for g in old_rows if g["role"] == "development"]
    for sid, review_file in {**TRAIN, **ACTION_DEV}.items():
        audit = read_json(review_file)
        if audit["source_id"] != sid:
            raise ValueError(sid)
        if sid in ids:
            base = {k: v for k, v in ids[sid].items() if k != "kept"}
        else:
            base = dict(source_id=sid, game_id=sid, source_sha256=audit["source_sha256"],
                        fixture_id=audit["game_id"], cache_file="../artifacts/" + EXTRA_CACHE[sid] + ".npz")
        base.update(review_sha256=sha256(review_file), review_file=review_file.relative_to(RESULTS).as_posix())
        if sid in ACTION_DEV:
            rows.append(dict(base, role="action_dev", reviewed_play=reviewed_play(audit)))
            continue
        if sid in refs:
            ref = refs[sid]
            original = dict(duration=ref["duration"], source_sha256=ref["source_sha256"],
                            kept=[dict(start=a, end=b) for a, b in ref["kept_seconds"]])
        else:
            original = dict(duration=audit["end"], source_sha256=audit["source_sha256"],
                            kept=[dict(start=a, end=b) for a, b in intervals(audit["published_windows"])])
        original.update(source_id=sid, game_start=0, game_end=original["duration"])
        edit = training_cut(audit, original)
        row = dict(base, role="fit", **{k: edit[k] for k in
                   ("kept", "original_kept", "known_faults", "additions", "reviewed_play")})
        rows.append(row)
        write(OUT / "training-cuts" / f"{sid}.json", edit)
        print(sid, len(edit["known_faults"]), round(edit["added_seconds"], 2))
    write(OUT / "fit-dev.json", dict(games=rows, parent_lock=sha256(OLD / "checkpoint/lock.json"),
                                    protocol_sha256=sha256(OUT / "protocol.json")))


if __name__ == "__main__":
    main()
