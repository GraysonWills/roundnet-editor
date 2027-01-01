"""Render corrected training cuts and fresh model decisions on verified source clocks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile

from roundnet.intervals import edl_parts, read_json, sha256
from roundnet.media import first_stream, probe
from roundnet.point_editor import span
from roundnet.render import render
from scripts.prepare_fault_pairs import OUT, write


TRAINING_SOURCES = {"JdyzPtrU490": "recent-roundnet-v2", "LndyzQ6b7oY": "roundnet-no-markers-v1",
                    "uiUw5wmRiDI": "first-serve-weight-edit-v2", "C3X_xOD8C2o": "roundnet-no-markers-v1"}


def packets(path):
    raw = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "packet=pts,dts,flags", "-of", "csv=p=0", str(path)])
    return [(int(p), int(d), b"K" in f) for p, d, f, *_ in
            (line.split(b",") for line in raw.splitlines() if line)]


def correct_joins(path):
    """Resolve ties from sub-frame cut rounding without removing or re-encoding frames."""
    rows = packets(path)
    if any(a[1] >= b[1] for a, b in zip(rows, rows[1:])):
        raise ValueError("Non-monotonic decoding timestamps")
    positions, shifts = {}, {}
    for i, (pts, _, keyframe) in enumerate(rows):
        if pts in positions:
            # The last image of the outgoing shot and the next keyframe share
            # a presentation time. Split the preceding frame period between them.
            outgoing = positions[pts]
            preceding = max(t for t in positions if t < pts)
            shift = (pts - preceding) // 2
            if not keyframe or shift <= 0 or pts - shift < rows[outgoing][1]:
                raise ValueError("Unexpected frame timestamp collision")
            shifts[outgoing] = shift
        positions[pts] = i
    if not shifts:
        return 0
    expr = "PTS" + "".join(f"-{shift}*eq(N,{i})" for i, shift in shifts.items())
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        target = Path(work) / path.name
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-i", str(path), "-map", "0", "-c", "copy",
                        "-bsf:v", f"setts=pts='{expr}':dts=DTS", "-movflags", "+faststart", str(target)], check=True)
        expected = [(p-shifts.get(i, 0), d, k) for i, (p, d, k) in enumerate(rows)]
        if packets(target) != expected or len(set(p for p, _, _ in expected)) != len(rows):
            raise ValueError("Unexpected remux timing")
        target.replace(path)
    return len(shifts)


def export(artifacts, mode, sid):
    run = artifacts / "fault-pairs-v2"
    folder = artifacts / TRAINING_SOURCES[sid] if mode == "training" else run
    source = folder / "sources" / f"{sid}.mp4"
    decisions = OUT / "training-cuts" if mode == "training" else run / "predictions" / mode
    if mode == "reference":
        decisions = run / "references"
    edl = decisions / f"{sid}.json"
    decision = read_json(edl)
    if decision["source_id"] != sid or decision["source_sha256"] != sha256(source):
        raise ValueError(f"Incorrect original for {sid}")
    output = run / "renders" / mode / f"{sid}.mp4"
    receipt = output.with_suffix(".json")
    if output.exists():
        saved = read_json(receipt)
        if saved["edl_sha256"] != sha256(edl) or saved["movie_sha256"] != sha256(output):
            raise ValueError(f"An existing movie or its decisions changed: {sid}")
        if saved.get("joins_checked"):
            return
    else:
        render(source, edl, output, work=run / "render-cache", crf=21)
    adjusted = correct_joins(output)
    expected = span(edl_parts(decision)[1])
    info = probe(output)
    actual = {kind: float(first_stream(info, kind)["duration"]) for kind in ("video", "audio")}
    if max(abs(t - expected) for t in actual.values()) > .12:
        raise ValueError(f"A/V duration mismatch on {sid}")
    write(receipt, dict(source_id=sid, mode=mode, source_sha256=decision["source_sha256"],
                        edl_sha256=sha256(edl), movie_sha256=sha256(output), expected_seconds=expected,
                        stream_seconds=actual, joins_checked=True, presentation_ties_split=adjusted))
    print(mode, sid, expected, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("mode", choices=("training", "reference", "protected", "buffered", "compact", "fidelity", "previous",
                                         "guard", "reviewed"))
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    ids = args.ids
    if not ids:
        ids = list(TRAINING_SOURCES) if args.mode == "training" else [
            row["source_id"] for row in read_json(args.artifacts / "fault-pairs-v2/fresh-all-blind.json")["games"]]
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda sid: export(args.artifacts, args.mode, sid), ids))


if __name__ == "__main__":
    main()
