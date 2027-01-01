"""Score timestamp-free edit decisions against source-clock reviews after inference."""
import argparse
import json
import math
from pathlib import Path

from roundnet.intervals import edl_parts, overlap, read_json, sha256
from roundnet.point_editor import record_interval, span, subtract, union


def read_windows(items, start, end):
    windows = [record_interval(item) for item in items]
    if any(not start <= a < b <= end + .001 for a, b in windows):
        raise ValueError("Reference window outside the playable game")
    return windows


def score_windows(items, windows, cut, tolerance):
    clipped, losses = [], []
    for index, (item, window) in enumerate(zip(items, windows), start=1):
        a, b = window
        lost = overlap([window], cut)
        losses.append(lost)
        if lost > tolerance:
            identifier = item.get("id", item.get("point_id", index)) if isinstance(item, dict) else index
            clipped.append(dict(id=identifier,
                                start=a, end=b, lost_seconds=round(lost, 4),
                                fully_removed=lost >= b-a-tolerance))
    return dict(count=len(windows), kept_complete=len(windows)-len(clipped),
                clipped=clipped, lost_seconds=round(sum(losses), 4))


def evaluate(reference, edl, fps):
    if (edl["source_sha256"] != reference["source_sha256"]
            or edl.get("source_id") != reference.get("source_id")
            or not math.isfinite(fps) or fps <= 0):
        raise ValueError("Reference and EDL must identify the same recorded footage and a valid frame rate")
    duration, keep = edl_parts(edl)
    start, end = reference["start"], reference["end"]
    if abs(end-duration) > .15 or any(a < start-.001 or b > end+.001 for a, b in keep):
        raise ValueError("Reference and EDL are on different game clocks")
    cut = subtract([(start, min(end, duration))], keep)
    tolerance = 1/fps+.001
    report = {}
    confirmed = []
    categories = {
        "first_serves": reference["first_serves"],
        "rallies": reference["rallies"],
        "other_short_terminal_serves": reference.get("other_short_terminal_serves", []),
        "all_serve_attempts": reference.get("all_serve_attempts", reference.get("all_observed_attempts", [])),
        "published_windows": reference.get("published_windows", []),
        "ambiguous": reference.get("ambiguous", reference.get("ambiguities", reference.get("uncertain_or_protected", []))),
    }
    for key, items in categories.items():
        windows = read_windows(items, start, end)
        report[key] = score_windows(items, windows, cut, tolerance)
        if key in ("first_serves", "rallies", "other_short_terminal_serves", "published_windows"):
            confirmed.extend(windows)
    if not reference["first_serves"] or not reference["rallies"]:
        raise ValueError("First-serve and rally references required")
    first, last = min(a for a, _ in confirmed), max(b for _, b in confirmed)
    downtime = union(read_windows(reference.get("verified_downtime", []), start, end))
    interior = overlap([(first, last)], cut)
    interior_cut = [(max(a, first), min(b, last)) for a, b in cut if max(a, first) < min(b, last)]
    primary_pass = interior >= 120 and not report["first_serves"]["clipped"] and not report["rallies"]["clipped"]
    return dict(**report, game_seconds=end-start, total_cut_seconds=span(cut),
                interior_cut_seconds=interior, interior_bounds=[first, last],
                reviewed_downtime_seconds=span(downtime), reviewed_downtime_cut_seconds=overlap(downtime, cut),
                reviewed_interior_downtime_cut_seconds=overlap(downtime, interior_cut),
                meets_minutes_and_preservation=primary_pass,
                also_keeps_short_terminal_and_published_windows=primary_pass
                and not report["other_short_terminal_serves"]["clipped"] and not report["published_windows"]["clipped"],
                cuts=cut)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path, help="List of independent references and model EDLs")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.evaluation.parent
    results = {}
    for game in read_json(args.evaluation)["games"]:
        ref_file = root / game["reference"]
        ref = read_json(ref_file)
        key = ref["game_id"]
        if key in results:
            raise ValueError(f"Duplicate game {key}")
        modes = {}
        for name, path in game["edls"].items():
            edl = root / path
            modes[name] = dict(edl_sha256=sha256(edl), **evaluate(ref, read_json(edl), game["fps"]))
        results[key] = dict(reference_sha256=sha256(ref_file), source_sha256=ref["source_sha256"], modes=modes)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
