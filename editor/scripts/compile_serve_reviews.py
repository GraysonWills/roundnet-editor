"""Compile independent original-clock observations without opening any predicted or published cuts.

Each action line gives the contacts in a single observed service sequence,
a slash, the last visible action, 'e' (exchange) or 's' (short) and a note.
For a stopped first delivery, t:u extends coverage through action at u.
Use '-' for inspected idle windows and '?' for ambiguous activity.
Use '# jump-cut SECONDS' between points only when the source was already
edited and the fixed pre/post margins overlap across a visible splice.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
from pathlib import Path

from roundnet.intervals import read_json, sha256
from roundnet.point_editor import record_interval, span, union, subtract
from scripts.prepare_fault_pairs import write
from scripts.prepare_serve_editor import OUT


def window(start, end, **fields):
    return dict(start=round(start, 3), end=round(end, 3), **fields)


def compile_review(row, text):
    duration = row["video_duration"]
    seq, serves, faults, terminals, uncertain, idle = [], [], [], [], [], []
    sid = row["source_id"]
    splice = None
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if line.startswith("# jump-cut "):
            if splice is not None or not terminals:
                raise ValueError(f"{sid}:{number} unexpected splice")
            splice = float(line.removeprefix("# jump-cut "))
            continue
        if not line or line.startswith("#"):
            continue
        if line.startswith(("?", "-")):
            kind, a, b, note = line.split(None, 3)
            target = idle if kind == "-" else uncertain
            a, b = float(a), float(b)
            if not 0 <= a < b <= duration:
                raise ValueError(f"{sid}:{number} invalid interval")
            target.append(window(a, b, id=kind + str(len(target) + 1), observation=note))
            continue
        contacts, info = line.split("/", 1)
        final, kind, note = info.split(None, 2)
        final = float(final)
        if kind not in ("e", "s") or not 0 < final <= duration:
            raise ValueError(f"{sid}:{number} bad terminal")
        pid = f"p{len(seq) + 1:02d}"
        attempts = []
        for j, item in enumerate(contacts.split(), 1):
            fields = item.split(":")
            t = float(fields[0])
            last = float(fields[1]) if len(fields) > 1 else t
            if (
                len(fields) > 2
                or not 0 <= t <= last <= final
                or not math.isfinite(t)
                or (serves and t <= serves[-1]["approx_contact"])
                or (terminals and t < terminals[-1]["last_action"])
            ):
                raise ValueError(f"{sid}:{number} out of order or invalid contact")
            a, b = max(0.0, t - 1.25), min(duration, max(t + 0.75, last + 0.4))
            if splice is not None:
                if not terminals[-1]["last_action"] <= splice <= t:
                    raise ValueError(f"{sid}:{number} splice must separate plays")
                # Preserve both complete windows. Elapsed time uses their union.
                splice = None
            elif serves and serves[-1]["end"] > a + 1e-6:
                raise ValueError(f"{sid}:{number} overlapping services")
            serve = window(a, b, id=f"{pid}-a{j}", point_id=pid, attempt=j, approx_contact=t, observation=note)
            attempts.append(serve)
            serves.append(serve)
        head, tail = attempts[0], attempts[-1]
        if len(attempts) > 1:
            faults.append(head)
        terminal = window(
            tail["start"],
            min(duration, max(tail["end"], final + 0.4)),
            id=f"{pid}-end",
            point_id=pid,
            last_action=final,
            kind="exchange" if kind == "e" else "short",
            observation=note,
        )
        terminals.append(terminal)
        seq.append(
            window(
                head["start"], terminal["end"], id=pid, attempts=[i["id"] for i in attempts], observation=note
            )
        )
    if splice is not None:
        raise ValueError(f"{sid} trailing splice")
    if not seq or not idle:
        raise ValueError(f"{sid} requires play and directly reviewed downtime")
    first = [i for i in serves if i["attempt"] == 1]
    play = union([record_interval(i) for i in serves + terminals])
    idle_windows = union([record_interval(i) for i in idle])
    clean = subtract(idle_windows, play + [record_interval(i) for i in uncertain])
    if abs(span(idle_windows) - span(clean)) > 0.001:
        raise ValueError(f"{sid} idle overlaps a review window: {subtract(idle_windows, clean)}")
    return dict(
        game_id=sid,
        source_id=sid,
        source_sha256=row["source_sha256"],
        competition=row["title"],
        start=0.0,
        end=duration,
        source_clock="Seconds since first video presentation timestamp",
        first_serves=first,
        first_faults_before_repeat=faults,
        all_serve_attempts=serves,
        rallies=terminals,
        point_envelopes=seq,
        ambiguous=uncertain,
        verified_downtime=idle,
        counts=dict(
            attempts=len(serves),
            apparent_first_faults=len(faults),
            sequences=len(seq),
            exchanges=sum(i["kind"] == "exchange" for i in terminals),
            uncertain=len(uncertain),
            idle_seconds=round(span(clean), 3),
        ),
    )


def build(row, root):
    sid = row["source_id"]
    notes = root / "notes" / (sid + ".txt")
    audit = compile_review(row, notes.read_text(encoding="utf-8-sig"))
    audit["review"] = dict(
        observations_sha256=sha256(notes),
        provenance="AI-assisted visual review of the full original, independent of detector outputs and cut lists.",
        method="Survey at one-second intervals. Finer sampling at 5 Hz around potential actions, with source waveform transients for timing. Unrelated impacts are common.",
        timings="Approximate contact and end of visible play. Include 1.25 s before and 0.75 s after a delivery, extending through 0.4 s after the final action. Preserve extended reactions when noted.",
        limitations="A reset and repeat by the same server suggests a first fault. This is not an official ruling. Short outcomes count as terminal plays. Brief or occluded strokes can be missed. Uncertain motions are reported separately. Idle intervals are conservative subsets.",
    )
    return audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=OUT)
    p.add_argument("--check", nargs="+", help="Only validate and print counts for these recordings")
    p.add_argument("--seal", action="store_true")
    args = p.parse_args()
    root = args.root
    games = read_json(root / "catalog.json")["games"]
    seal = root / "reviews" / "seal.json"
    if args.seal and (args.check or seal.exists()):
        raise ValueError("Seal a complete review set once")
    receipts = {}
    for g in games:
        sid = g["source_id"]
        if args.check and sid not in args.check:
            continue
        audit = build(g, root)
        print(sid, audit["counts"])
        if args.check:
            continue
        path = root / "reviews" / (sid + ".json")
        if seal.exists():
            if read_json(path) != audit:
                raise ValueError("Observation file or rules changed")
        else:
            write(path, audit)
        if args.seal:
            receipts[sid] = dict(
                audit=sha256(path),
                prediction_receipt=sha256(root / "receipts" / (sid + ".json")),
                timing_receipt=sha256(root / "timing-receipts" / (sid + ".json")),
                sound_receipt=sha256(root / "audio-controls" / (sid + ".json")),
                previous=sha256(root / "predictions" / "previous" / (sid + ".json")),
            )
    if args.seal:
        write(
            seal,
            dict(
                created=datetime.now(timezone.utc).isoformat(),
                compiler=sha256(__file__),
                catalog=sha256(root / "catalog.json"),
                sources=receipts,
            ),
        )


if __name__ == "__main__":
    main()
