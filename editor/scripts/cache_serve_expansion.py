"""Cache previously unseen event uploads once, independently of judgments about play."""

import argparse
import re
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from roundnet.intervals import read_json, sha256
from roundnet.media import first_stream, probe
from scripts.prepare_serve_confirmation import OUT as PREVIOUS, previous
from scripts.prepare_serve_retest import locked, sources

OUT = PREVIOUS.parent / "serve-editor-v12"
RUN = Path("../artifacts/serve-editor-v12")
SOURCE = Path("../artifacts/serve-extra-v12/sources")
CACHE = Path("../artifacts/serve-editor-v3")
REPEATS = {"FDdFhcPJg1g", "mKr-vVsd73s", "bvZ6pkD-Hd0", "4VF5xWSsNy0"}
GROUPS = {
    "fm-rogue": "6_DGlsTIUoM U73hX19uY3Q tBnL8NPstPs",
    "fm-wideman-ries": "WH6tJ8KQU4Q 4SuhelcVvxQ",
    "fm-stack-yancey": "yQ-28i2nfK8 lgsjYiLHei0",
    "fm-bad-combo": "0W2lPDPKElk pfbwiwuKvkA",
    "fm-paradox": " ".join(sorted(REPEATS)),
}


def identify(sid, row, folder=SOURCE):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{11}", sid) or sid != row["id"]:
        raise ValueError("Unexpected source identifier")
    path = folder / (sid + ".mp4")
    receipt = path.with_suffix(".json")
    if not receipt.exists():
        return None
    rec = read_json(receipt)
    info = probe(path)
    v = first_stream(info, "video")
    a = first_stream(info, "audio")
    if not a or abs(float(v["start_time"])) > 0.01:
        raise ValueError(f"Missing or offset streams in {sid}")
    checks = dict(
        source_id=sid,
        source_sha256=sha256(path),
        duration=float(v["duration"]),
        fps=v["avg_frame_rate"],
        dimensions=[v["width"], v["height"]],
        audio_rate=a["sample_rate"],
        bytes=path.stat().st_size,
        publisher_url="https://www.youtube.com/@" + row["handle"],
        role=row["role"],
        title=row["title"],
        source_url="https://www.youtube.com/watch?v=" + sid,
        event=row["event"],
    )
    if (
        any(rec[k] != value for k, value in checks.items())
        or row["event"] not in ("Seattle", "Toronto", "Atlanta")
        or row["event"] not in row["title"]
        or abs(checks["duration"] - row["duration"]) > 4
    ):
        raise ValueError(f"Receipt or event mismatch {sid}")
    return dict(
        **checks,
        receipt=sha256(receipt),
        video_duration=checks["duration"],
        source_path=(SOURCE / path.name).as_posix(),
        roster_key=next(
            (key for key, ids in GROUPS.items() if sid in ids.split()), sid
        ),
        cohort="returning" if sid in REPEATS else "candidate",
    )


def original_rows(selection, wait_seconds, folder=SOURCE):
    used, hashes = previous()
    for g in read_json(PREVIOUS / "catalog.json")["games"]:
        used.add(g["source_id"])
        hashes.add(g["source_sha256"])
    todo = {sid: r for sid, r in selection.items() if r["role"] == "source_candidate"}
    last = time.monotonic()
    while todo:
        ready = False
        for sid, metadata in list(todo.items()):
            row = identify(sid, metadata, folder)
            if row is None:
                continue
            if sid in used or row["source_sha256"] in hashes:
                raise ValueError(f"Already used recording {sid}")
            used.add(sid)
            hashes.add(row["source_sha256"])
            del todo[sid]
            yield row
            ready = True
            last = time.monotonic()
        if todo and not ready:
            if time.monotonic() - last >= wait_seconds:
                raise FileNotFoundError(f"Missing receipts {list(todo)}")
            time.sleep(5)


def seal(selection, rows):
    order = list(selection)
    records = sorted(rows, key=lambda x: order.index(x["source_id"]))
    locked(
        OUT / "catalog.json",
        dict(
            games=records,
            selection_sha256=sha256(OUT / "selection.json"),
            note="NATS Seattle, Atlanta and Toronto have user-confirmed research permission. Source candidates only. Separate repeat opponents and check for prior cuts or partial recordings before reporting. Group known shared rosters.",
        ),
    )
    locked(OUT / "sources.json", sources(records))
    locked(OUT / "blind.json", sources(records, blind=True))
    print(
        "checked",
        len(records),
        "recordings",
        round(sum(r["video_duration"] for r in records), 1),
        "s",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--wait", type=int, default=0, help="Seconds to allow for the next receipt"
    )
    p.add_argument("--manifest-only", action="store_true")
    p.add_argument("--source", type=Path, default=SOURCE)
    args = p.parse_args()
    selection = read_json(OUT / "selection.json")
    iterator = original_rows(selection, args.wait, args.source)
    if args.manifest_only:
        seal(selection, list(iterator))
        return
    if args.source != SOURCE:
        raise ValueError("Supply the DGX originals in the standard location")
    import torch
    import cv2
    from scripts.cache_serve_evidence import encoder, extract
    from scripts.cache_serve_ball import cache

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = encoder(Path("../weights/yolo26m-pose.pt"), device)
    rows = []
    targets = {1: CACHE / "features", 2: CACHE / "detailed"}
    ball = RUN / "ball"
    for path in [ball, *targets.values()]:
        path.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(2) as pool:
        jobs = []
        for row in iterator:
            jobs.append(pool.submit(cache, row, ball))
            for scale, dest in targets.items():
                extract(row, dest, model, device, 32 // scale, scale)
            rows.append(row)
        for job in jobs:
            job.result()
    seal(selection, rows)


if __name__ == "__main__":
    main()
