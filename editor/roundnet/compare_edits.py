"""Compare complete source-clock edits, counting both missing and extra clips."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .intervals import edl_parts, overlap, ranges, read_json, seconds, sha256
from .point_editor import span, union


def ordered_matches(expected, actual, within):
    """Maximum number of eligible one-to-one pairs that preserve source order."""
    previous = [0] * (len(actual) + 1)
    for target in expected:
        current = [0]
        for j, prediction in enumerate(actual):
            best = max(previous[j + 1], current[j])
            if within(target, prediction):
                best = max(best, previous[j] + 1)
            current.append(best)
        previous = current
    return previous[-1]


def compare(reference, prediction):
    duration, reference_spans = edl_parts(reference)
    if reference["source_sha256"] != prediction["source_sha256"]:
        raise ValueError("Edits identify different original recordings")
    if abs(seconds(prediction["duration"]) - duration) > 1e-6:
        raise ValueError("Different source durations")
    for key, default in (("game_start", 0), ("game_end", duration)):
        if abs(seconds(reference.get(key, default)) - seconds(prediction.get(key, default))) > 1e-6:
            raise ValueError("Different game scopes")
    ref = union(reference_spans)
    pred = union(ranges(prediction["kept"], duration))
    start, end = reference.get("game_start", 0), reference.get("game_end", duration)
    if not 0 <= start < end <= duration or any(a < start or b > end for a, b in ref + pred):
        raise ValueError("Kept spans must lie within the evaluated game")
    ref_time, pred_time, common = span(ref), span(pred), overlap(ref, pred)
    iou = common / (ref_time + pred_time - common)
    tolerance = 1.0
    def near(a, b):
        return abs(a - b) <= tolerance + 1e-9
    count = ordered_matches(ref, pred, lambda a, b: near(a[0], b[0]) and near(a[1], b[1]))
    precision = count / len(pred) if pred else 0.0
    recall = count / len(ref)
    edges = {}
    for index, name in enumerate(("starts", "ends")):
        matched = ordered_matches([x[index] for x in ref], [x[index] for x in pred], near)
        edges[name] = dict(matched=matched, recall=matched / len(ref))
    return dict(source_sha256=reference["source_sha256"], duration_seconds=duration,
                reference_kept_seconds=ref_time, predicted_kept_seconds=pred_time,
                common_kept_seconds=common, missed_reference_seconds=max(0, ref_time-common),
                extra_kept_seconds=max(0, pred_time-common), kept_time_iou=iou,
                keep_precision=common / pred_time if pred_time else 0.0, keep_recall=common/ref_time,
                reference_clips=len(ref), predicted_clips=len(pred),
                clips_matched_both_ends=count, clip_precision=precision, clip_recall=recall,
                tolerance_seconds=tolerance, separate_edges=edges,
                near_exact=iou >= .95 and precision >= .9 and recall >= .9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    score = compare(read_json(args.reference), read_json(args.prediction))
    score.update(reference_edl_sha256=sha256(args.reference),
                 prediction_edl_sha256=sha256(args.prediction))
    data = json.dumps(score, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
