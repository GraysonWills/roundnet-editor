"""Audit whole-game audiovisual edits against independent source-clock serve references."""
import argparse
import json
import math
from pathlib import Path

from roundnet.intervals import edl_parts, overlap, read_json, sha256
from roundnet.point_editor import span, subtract, union
from scripts.score_marker_free_games import read_windows, score_windows


def score_game(reference, edl, fps):
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid frame rate")
    for key in ("source_sha256", "source_id"):
        if reference[key] != edl[key]:
            raise ValueError(f"Source identity mismatch at {key}")
    start, end = reference["start"], reference["end"]
    duration, keep = edl_parts(edl)
    if abs(end - duration) > .1 or abs(start - edl["game_start"]) > .01 or abs(end - edl["game_end"]) > .1:
        raise ValueError("Expected the complete playable game on its original clock")
    cut = subtract([(start, min(end, duration))], keep)
    tolerance = 1 / fps + .001
    categories = ("first_serves", "first_faults_before_repeat", "all_serve_attempts", "rallies",
                  "other_short_terminal_serves", "ambiguous")
    for key in ("first_serves", "all_serve_attempts", "rallies"):
        if not reference[key]:
            raise ValueError(f"Missing {key} reference")
    if "first_faults_before_repeat" not in reference:
        raise ValueError("Explicit fault-before-repeat annotation required, even when empty")

    report, protected = {}, []
    for key in categories:
        items = reference.get(key, [])
        windows = read_windows(items, start, end)
        report[key] = score_windows(items, windows, cut, tolerance)
        if key != "ambiguous":
            protected.extend(windows)
    first, last = min(a for a, _ in protected), max(b for _, b in protected)
    in_play = [(max(a, first), min(b, last)) for a, b in cut if max(a, first) < min(b, last)]
    downtime = union(read_windows(reference["verified_downtime"], start, end))
    uncertain = read_windows(reference.get("ambiguous", []), start, end)
    safe_downtime = subtract(downtime, protected + uncertain)
    verified = overlap(in_play, safe_downtime)
    all_observed_kept = all(not report[key]["clipped"] for key in categories if key != "ambiguous")
    return dict(events=report, duration_seconds=duration, first_last_reviewed=[first, last],
                total_removed_seconds=round(span(cut), 3), in_play_removed_seconds=round(span(in_play), 3),
                verified_in_play_downtime_removed_seconds=round(verified, 3),
                total_independently_labeled_downtime_seconds=round(span(safe_downtime), 3),
                reviewed_downtime_excluded_for_possible_action=round(span(downtime)-span(safe_downtime), 3),
                all_observed_serves_and_rallies_kept=all_observed_kept,
                verified_minutes_and_all_observed_play=verified >= 120 and all_observed_kept,
                removed=cut)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root, config = args.manifest.parent, read_json(args.manifest)
    games = {}
    for game in config["games"]:
        path = root / game["reference"]
        if sha256(path) != game["reference_sha256"]:
            raise ValueError("Original source review has changed")
        reference = read_json(path)
        if reference["game_id"] in games or reference["source_id"] != game["source_id"]:
            raise ValueError("Duplicate game or source mismatch")
        arms = {}
        for name, location in game["edls"].items():
            path_edl = root / location
            edl = read_json(path_edl)
            if edl["lock_sha256"] != config["locks"][name]:
                raise ValueError(f"Unexpected checkpoint for {name}")
            arms[name] = dict(edl_sha256=sha256(path_edl), **score_game(reference, edl, game["fps"]))
        games[reference["game_id"]] = dict(source_id=reference["source_id"],
                                           source_sha256=reference["source_sha256"],
                                           reference_sha256=game["reference_sha256"],
                                           camera_coverage=game["camera_coverage"], arms=arms)
    args.output.write_text(json.dumps(games, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
