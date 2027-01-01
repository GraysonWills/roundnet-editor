"""Prepare source identities and independent labels for the two-head tournament study."""

import os
import re

from roundnet.intervals import edl_parts, read_json, sha256
from roundnet.media import probe, first_stream
from roundnet.point_editor import union, record_interval
from scripts.prepare_fault_pairs import (
    RESULTS,
    OLD,
    OUT as PRIOR,
    write,
    reviewed_play,
    with_play,
)


ROOT = RESULTS.parents[1]
STUDY = os.getenv("ROUNDNET_SERVE_STUDY", "serve-editor-v3")
if STUDY not in (
    "serve-editor-v3",
    "serve-editor-v4",
    "serve-editor-v5",
    "serve-editor-v6",
    "serve-editor-v7",
    "serve-editor-v8",
    "serve-editor-v9",
):
    raise ValueError("Unknown serve study")
OUT = RESULTS / STUDY
TRANSFER = {"serve-editor-v8", "serve-editor-v9"}
EXPERIMENT = RESULTS / "serve-editor-v7" if STUDY in TRANSFER else OUT
ART = ROOT / "artifacts"
FIT = {
    "i6TCITVUQd0": ("fault-pairs-v2", PRIOR / "review-a/reference.json", 0),
    "Rw-cBoOxIMc": ("fault-pairs-v2", PRIOR / "review-b/reference.json", 1),
    "jZC-bmEY8Lc": ("fault-pairs-v2", PRIOR / "review-c/reference.json", 1),
    "0XCDvefAP-0": ("fault-pairs-v2", PRIOR / "review-d/reference.json", 2),
    "uiUw5wmRiDI": (
        "first-serve-weight-edit-v2",
        RESULTS / "first-serve-weight-edit/cohort-b/reference.json",
        1,
    ),
    "FcOTfXfvDZU": (
        "first-serve-weight-edit-v2",
        RESULTS / "first-serve-weight-edit/cohort-a/reference.json",
        3,
    ),
    "8Fm0PrVJj_Q-g3": (
        "first-serve-weight-edit-v2",
        RESULTS / "first-serve-weight-edit/cohort-c/reference.json",
        3,
    ),
    "-x-EeBNz_b4": (
        "roundnet-no-markers-v1",
        RESULTS / "marker-free-tournament-edit/cohort-a/asl-2026-blind.json",
        0,
    ),
}
TEST = {
    "_RBOXP4EkXk": ("serve-editor-v3", "new-paired", "Zach Patterson"),
    "aZIK1ZuUnas": ("serve-editor-v3", "new-paired", "Jacob Narayan"),
    "Nnb10Cm1zvc": ("paired-editor-v1", "archive-paired", "Jacob Narayan"),
    "WW1LXaUF7f0": ("recent-roundnet-v2", "archive-paired", "Jacob Narayan"),
    "VnfyknLrELY": ("serve-editor-v3", "new-action", "Charlie Cavallaro"),
    "93qcPbcXbOs": ("serve-editor-v3", "new-action", "Charlie Cavallaro"),
}
CONFIRM = {
    "xLnEZNtJjg8": ("recent-roundnet-v2", "confirm-paired", "Kieran Rose Roundnet"),
    "fXSvqyddDeA": ("recent-roundnet-v2", "confirm-paired", "Joanna Gould"),
    "c9nPsIjrIzU": ("recent-roundnet-v2", "confirm-paired", "Eddy Leung"),
    "RkdjoNCNg90": ("recent-roundnet-v2", "confirm-paired", "AlecTheG"),
    "mXGckFETEkI": ("recent-roundnet-v2", "confirm-paired", "Jacob Narayan"),
}
EXTEND = {
    "diMBRNLDnIY": ("recent-roundnet-v2", "extended-paired", "Kieran Rose Roundnet"),
    "bViNHTE3CMs": ("recent-roundnet-v2", "extended-paired", "Kieran Rose Roundnet"),
    "AOLQDlEgqbQ": ("recent-roundnet-v2", "extended-paired", "Jacob Narayan"),
    "Q8yQyd_8BIY": ("recent-roundnet-v2", "extended-paired", "AlecTheG"),
    "T9m-SqLeJ0E": ("recent-roundnet-v2", "extended-paired", "AlecTheG"),
    "c5s-xUhLqvY": ("recent-roundnet-v2", "extended-paired", "AlecTheG"),
}
EXTRA_FIT = {
    "JdyzPtrU490": "recent-roundnet-v2",
    "C3X_xOD8C2o": "roundnet-no-markers-v1",
}


def identity(sid, folder):
    path = ART / folder / "sources" / (sid + ".mp4")
    info = probe(path)
    v = first_stream(info, "video")
    a = first_stream(info, "audio")
    if not a or abs(float(v["start_time"])) > 0.01:
        raise ValueError(
            "Study recordings must have audio and a zero-based video clock"
        )
    return dict(
        source_id=sid,
        source_sha256=sha256(path),
        source_path="../" + path.relative_to(ROOT).as_posix(),
        video_duration=float(v["duration"]),
        fps=v["avg_frame_rate"],
        dimensions=[v["width"], v["height"]],
        audio_rate=a["sample_rate"],
    )


def intervals(items):
    return [record_interval(i) for i in items]


def supervision(row, audit, published):
    if (
        audit["source_sha256"] != row["source_sha256"]
        or audit["source_id"] != row["source_id"]
        or abs(audit["end"] - row["video_duration"]) > 0.1
    ):
        raise ValueError("Training annotation mismatch")
    attempts = audit.get("all_serve_attempts", audit.get("all_observed_attempts"))
    centers = [
        float(i.get("approx_contact", i.get("approximate_strike_or_reaction")))
        for i in attempts
    ]
    if any(not a < b for a, b in zip(centers, centers[1:])):
        raise ValueError("Reordered contact times")
    play = reviewed_play(audit)
    if published:
        if (
            published["source_sha256"] != row["source_sha256"]
            or published["source_id"] != row["source_id"]
        ):
            raise ValueError("Target source mismatch")
        target = edl_parts(with_play(published, play))[1]
    else:
        target = play
    ambiguous = intervals(
        audit.get("ambiguous", audit.get("uncertain_or_protected", []))
    )
    faults = audit.get("first_faults_before_repeat")
    if faults is None:
        # The earlier ASL review stored this on the first attempt itself.
        faults = [
            a
            for a in audit["first_serves"]
            if a.get("immediate_result") == "probable_first_fault"
        ]
    confirmed = [
        i
        for i in attempts
        if i.get("id")
        not in {
            item.get("id")
            for item in audit.get("uncertain_or_protected", [])
            if item.get("reason") == "competitive action or contact partly obscured"
        }
    ]
    # Leave all potential attempts in the safety training loss. Keep a separate
    # view for calibration that excludes unconfirmed motion, never ordinal uncertainty alone.
    uncertain_attempts = intervals([i for i in attempts if i not in confirmed])
    return dict(
        contacts=centers,
        services=intervals([i.get("serve_phase", i) for i in attempts]),
        faults=intervals(faults),
        play=play,
        target=target,
        uncertain_attempts=uncertain_attempts,
        paired=bool(published),
        ambiguous=union(ambiguous + intervals(audit.get("unavailable_picture", []))),
    )


def fixture(item):
    return re.sub(
        "[^a-z0-9]+",
        "-",
        "-".join(
            [
                item["tournament"],
                item["stage"] or "",
                *sorted(s.strip().lower() for s in item["teams"]),
            ]
        ).lower(),
    ).strip("-")


def main():
    if STUDY == "serve-editor-v9":
        from scripts.prepare_serve_extra import prepare

        return prepare()
    if STUDY == "serve-editor-v8":
        from scripts.prepare_serve_camp import prepare

        return prepare()
    if STUDY == "serve-editor-v7":
        raise ValueError("Use scripts.prepare_serve_field for the field study")
    if STUDY == "serve-editor-v6":
        from scripts.prepare_serve_series import prepare

        return prepare()
    catalog = read_json(ROOT / "docs/catalog/rally-review.json")["games"]
    previous = {
        row["source_id"]: row
        for row in read_json(OLD / "reference-edits.json")["games"]
    }
    fit = dict(FIT)
    test = TEST
    first = RESULTS / "serve-editor-v3"
    if STUDY in ("serve-editor-v4", "serve-editor-v5"):
        test = CONFIRM
        # Until the initial evaluation is sealed, write only the confirmation
        # roster and the source-only manifest used to prepare caches.
        if not (first / "summary.json").exists():
            fit.clear()
        else:
            seal = read_json(first / "reviews" / "seal.json")
            if (
                sha256(first / "reviews" / "seal.json")
                != read_json(first / "summary.json")["reviews"]
            ):
                raise ValueError("Modified first-stage audit")
            for sid, fold in zip(TEST, (4, 2, 2, 2, 3, 1)):
                path = first / "reviews" / (sid + ".json")
                if seal["sources"][sid]["audit"] != sha256(path):
                    raise ValueError("Missing or modified review")
                fit[sid] = (TEST[sid][0], path, fold)
    if STUDY == "serve-editor-v5":
        second = RESULTS / "serve-editor-v4"
        test = EXTEND
        if (
            not (second / "summary.json").exists()
            or not (OUT / "additional/seal.json").exists()
        ):
            fit.clear()
        else:
            audit = second / "reviews" / "seal.json"
            if sha256(audit) != read_json(second / "summary.json")["reviews"]:
                raise ValueError("Changed confirmation reviews")
            for sid, fold in zip(CONFIRM, (0, 3, 4, 1, 2)):
                path = second / "reviews" / (sid + ".json")
                if read_json(audit)["sources"][sid]["audit"] != sha256(path):
                    raise ValueError("Missing or modified confirmation review")
                fit[sid] = (CONFIRM[sid][0], path, fold)
            for sid, folder in EXTRA_FIT.items():
                path = OUT / "additional" / (sid + ".json")
                if read_json(OUT / "additional/seal.json")[sid] != sha256(path):
                    raise ValueError("Missing additional review")
                fit[sid] = (folder, path, 0)
    train, blind, originals, games, assignments = [], [], [], [], {}
    for sid in (*fit, *test):
        row = identity(sid, (fit.get(sid) or test[sid])[0])
        item = next((g for g in catalog if g["youtube_id"] == sid), None)
        group = fixture(item) if item else sid
        role = "fit" if sid in fit else "test"
        if assignments.setdefault(group, role) != role or row["source_sha256"] in {
            g["source_sha256"] for g in originals
        }:
            raise ValueError("Duplicate source or shared test fixture")
        originals.append(
            {k: row[k] for k in ("source_id", "source_sha256", "source_path")}
        )
        if sid in fit:
            _, path, fold = fit[sid]
            published = None
            if sid in TEST:
                if (first / "published" / (sid + ".json")).is_file():
                    published = read_json(first / "published" / (sid + ".json"))
            elif sid in CONFIRM:
                published = read_json(second / "published" / (sid + ".json"))
            elif sid in EXTRA_FIT:
                if item["coverage"] != "complete" or not item["finished"]:
                    raise ValueError("Incomplete additional training cut")
                if sid == "C3X_xOD8C2o":
                    # The original catalog omitted playback for this game because of a
                    # distant event marker. The archive keeps all 36 published clip
                    # bounds separately, attributed to the same recording by hash.
                    pub = read_json(
                        RESULTS / "marker-free-tournament-edit/cohort-c/reference.json"
                    )
                    if (
                        pub["source_id"] != sid
                        or pub["source_sha256"] != row["source_sha256"]
                    ):
                        raise ValueError("Mismatched archived selection")
                    cut = [
                        dict(start=m["start"], end=m["end"])
                        for m in pub["published_windows"]
                    ]
                else:
                    pub = read_json(
                        ROOT / "docs/catalog/rally-playback" / (item["id"] + ".json")
                    )
                    if pub["youtube_id"] != sid:
                        raise ValueError("Mismatched selection")
                    cut = [
                        dict(start=m["start_ms"] / 1000, end=m["end_ms"] / 1000)
                        for m in pub["events"]
                    ]
                if len(cut) != item["clip_count"] or len(cut) != item["event_count"]:
                    raise ValueError("Missing published intervals")
                published = dict(
                    source_id=sid,
                    source_sha256=row["source_sha256"],
                    duration=row["video_duration"],
                    kept=cut,
                )
                edl_parts(published)
            elif (PRIOR / "references" / (sid + ".json")).is_file():
                published = read_json(PRIOR / "references" / (sid + ".json"))
            elif sid in previous:
                ref = previous[sid]
                published = dict(
                    source_id=sid,
                    source_sha256=ref["source_sha256"],
                    duration=ref["duration"],
                    kept=[dict(start=a, end=b) for a, b in ref["kept_seconds"]],
                )
            train.append(
                dict(
                    row,
                    fold=fold,
                    fixture_id=group,
                    review=path.relative_to(ROOT).as_posix(),
                    review_sha256=sha256(path),
                    **supervision(row, read_json(path), published),
                )
            )
            continue
        if not item or abs(item["duration_seconds"] - row["video_duration"]) > 2:
            raise ValueError("Check source duration against tournament catalog")
        blind.append(dict(source_id=sid, source_sha256=row["source_sha256"]))
        _, cohort, author = test[sid]
        details = dict(
            row,
            cohort=cohort,
            fixture_id=group,
            publisher=author,
            title=item["title"],
            analysis_url=item["analysis_url"],
            source_url=item["source_url"],
            date=item["date"],
            tournament=item["tournament"],
            authorization="Named event, user-authorized private experiment",
        )
        if cohort.endswith("-paired"):
            path = ROOT / "docs/catalog/rally-playback" / (item["id"] + ".json")
            data = read_json(path)
            if (
                data["youtube_id"] != sid
                or item["coverage"] != "complete"
                or not item["finished"]
                or len(data["events"]) != item["event_count"]
            ):
                raise ValueError("Incomplete human selections")
            ref = dict(
                source_id=sid,
                source_sha256=row["source_sha256"],
                duration=row["video_duration"],
                game_start=0.0,
                game_end=row["video_duration"],
                author=item["analysis_by"],
                published_sha256=sha256(path),
                kept=[
                    dict(start=r["start_ms"] / 1000, end=r["end_ms"] / 1000)
                    for r in data["events"]
                ],
            )
            edl_parts(ref)
            dest = OUT / "published" / (sid + ".json")
            write(dest, ref)
            details.update(
                reference_sha256=sha256(dest), reference_author=ref["author"]
            )
        games.append(details)
    if train:
        write(OUT / "train.json", dict(games=train))
    write(OUT / "blind.json", dict(games=blind))
    write(OUT / "catalog.json", dict(games=games))
    if STUDY == "serve-editor-v5":
        if not train:
            for sid, folder in EXTRA_FIT.items():
                item = identity(sid, folder)
                originals.append(
                    {k: item[k] for k in ("source_id", "source_sha256", "source_path")}
                )
        extra = list(test) + list(EXTRA_FIT)
        write(
            OUT / "extension.json",
            dict(
                games=sorted(
                    [g for g in originals if g["source_id"] in extra],
                    key=lambda g: extra.index(g["source_id"]),
                )
            ),
        )
    write(OUT / "sources.json", dict(games=originals))
    if STUDY in ("serve-editor-v4", "serve-editor-v5"):
        write(
            OUT / "confirmation.json",
            dict(games=[r for r in originals if r["source_id"] in test]),
        )
        write(OUT / "legacy.json", read_json(first / "legacy.json"))
    print(
        len(train),
        "fit recordings,",
        sum(len(g["contacts"]) for g in train),
        "attempts,",
        len(blind),
        "test",
    )


if __name__ == "__main__":
    main()
