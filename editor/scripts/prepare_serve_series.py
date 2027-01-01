"""Prepare an additional tournament test with every game from a test series removed from fitting."""

from __future__ import annotations

from roundnet.intervals import read_json, sha256, edl_parts
from scripts import prepare_serve_editor as study
from scripts.prepare_serve_editor import ROOT, OUT, write, ART, fixture, identity

PREVIOUS = OUT.parent / "serve-editor-v5"
ARCHIVE = "recent-roundnet-v2"
GAMES = {
    "hKILaXeEd1o": (ARCHIVE, "Zach Patterson"),
    "Zo6Chb886Y8": (ARCHIVE, "Caedon"),
    "_UFtWPfIVEw": (ARCHIVE, "Jacob Narayan"),
    "LndyzQ6b7oY": ("roundnet-no-markers-v1", "Jacob Narayan"),
    "U6oWEmEasOc": ("paired-editor-v1", "Jacob Narayan"),
    "fbg_jcWyreU": (ARCHIVE, "Jacob Narayan"),
    "iMoCpoSpH80": (ARCHIVE, "Joanna Gould"),
    "6HdercUm554": (ARCHIVE, "Joanna Gould"),
    "OSuKcy3yQCM": (ARCHIVE, "Kieran Rose Roundnet"),
}


def selections(row, meta):
    sid = row["source_id"]
    path = ROOT / "docs/catalog/rally-playback" / (meta["id"] + ".json")
    if sid in {"OSuKcy3yQCM", "iMoCpoSpH80"}:
        # The archived clips use source in/out times. An event marker is
        # distant for these two matches. It never supplies a cut boundary.
        path = ART / ARCHIVE / "review/nats" / (meta["id"] + "-timeline.json")
        raw = read_json(path)
        if (
            raw["source_title"] != meta["source_title"]
            or raw["duration_seconds"] != meta["duration_seconds"]
            or meta["quality_flags"] != ["distant_event_marker"]
        ):
            raise ValueError("Changed archive details")
    else:
        raw = read_json(path)
        if raw["youtube_id"] != sid:
            raise ValueError("Wrong source")
    if (
        meta["coverage"] != "complete"
        or not meta["finished"]
        or len(raw["events"]) != meta["clip_count"]
        or meta["clip_count"] != meta["event_count"]
    ):
        raise ValueError("Not a full published selection")
    duration = row["video_duration"]
    keep = [
        dict(start=e["start_ms"] / 1000, end=e["end_ms"] / 1000) for e in raw["events"]
    ]
    overflow = max(0.0, keep[-1]["end"] - duration)
    if overflow:
        if sid != "Zo6Chb886Y8" or abs(overflow - 0.115) > 0.001:
            raise ValueError("Unexpected reference time beyond the source")
        # The final published out point exceeds the last video frame.
        keep[-1]["end"] = duration
    doc = dict(
        end_capped_seconds=round(overflow, 6),
        source_id=sid,
        source_sha256=row["source_sha256"],
        duration=duration,
        game_start=0.0,
        game_end=duration,
        author=meta["analysis_by"],
        published_sha256=sha256(path),
        kept=keep,
    )
    edl_parts(doc)
    dest = OUT / "published" / (sid + ".json")
    write(dest, doc)
    return sha256(dest)


def ensure_series(train, test):
    """Separate fixtures within each series. Never split a pairing across train and test."""
    groups = {g["series_id"] for g in test}
    if len(groups) != 7 or len(test) != 9:
        raise ValueError("Expected nine games from seven series")
    if any(g["fixture_id"] in groups for g in train):
        raise ValueError("Games from the same series cannot straddle the split")
    for attr in ("source_id", "source_sha256", "fixture_id"):
        if len({g[attr] for g in train + test}) != len(train) + len(test):
            raise ValueError(f"Duplicate {attr}")


def new_fit(test):
    check = PREVIOUS / "reviews/seal.json"
    if not (PREVIOUS / "precision-summary.json").exists():
        return [], []
    if (
        sha256(check) != read_json(PREVIOUS / "summary.json")["reviews"]
        or sha256(check) != read_json(PREVIOUS / "precision-summary.json")["reviews"]
    ):
        raise ValueError("Review not sealed for previous round")
    first = read_json(PREVIOUS / "train.json")["games"]
    series = {g["series_id"] for g in test}
    excluded = [r for r in first if r["fixture_id"] in series]
    train = [r for r in first if r["fixture_id"] not in series]
    if len(excluded) != 6:
        raise ValueError("Unexpected series exclusions")
    for row, fold in zip(
        read_json(PREVIOUS / "catalog.json")["games"], (0, 0, 2, 1, 1, 1), strict=True
    ):
        sid = row["source_id"]
        path = PREVIOUS / "reviews" / (sid + ".json")
        p = PREVIOUS / "published" / (sid + ".json")
        if (
            sha256(path) != read_json(check)["sources"][sid]["audit"]
            or sha256(p) != row["reference_sha256"]
        ):
            raise ValueError("Changed previous review")
        info = {
            k: row[k]
            for k in (
                "source_id",
                "source_path",
                "source_sha256",
                "fixture_id",
                "video_duration",
                "fps",
                "dimensions",
                "audio_rate",
            )
        }
        train.append(
            dict(
                info,
                fold=fold,
                review=path.relative_to(ROOT).as_posix(),
                review_sha256=sha256(path),
                **study.supervision(row, read_json(path), read_json(p)),
            )
        )
    return train, excluded


def prepare():
    if OUT.name != "serve-editor-v6":
        raise ValueError("Use the series study environment")
    catalog = read_json(ROOT / "docs/catalog/rally-review.json")["games"]
    test = []
    for sid, (folder, author) in GAMES.items():
        row = identity(sid, folder)
        meta = next(r for r in catalog if r["youtube_id"] == sid)
        if abs(row["video_duration"] - meta["duration_seconds"]) > 2:
            raise ValueError("Check duration")
        series = fixture(meta)
        cohort = "series-flagged-paired" if meta["quality_flags"] else "series-paired"
        test.append(
            dict(
                row,
                cohort=cohort,
                series_id=series,
                fixture_id=series + f"-game-{meta['game_number']}",
                publisher=author,
                title=meta["title"],
                analysis_url=meta["analysis_url"],
                source_url=meta["source_url"],
                date=meta["date"],
                tournament=meta["tournament"],
                quality_flags=meta["quality_flags"],
                authorization="Named event, user-authorized private experiment",
                reference_sha256=selections(row, meta),
                reference_author=meta["analysis_by"],
            )
        )
    train, excluded = new_fit(test)
    ensure_series(train, test)
    for row in train:
        if row["review_sha256"] != sha256(ROOT / row["review"]):
            raise ValueError("Invalid training label digest")

    def sources(rows, keys=("source_id", "source_sha256", "source_path")):
        return dict(games=[{k: r[k] for k in keys} for r in rows])

    write(OUT / "blind.json", sources(test, ("source_id", "source_sha256")))
    write(OUT / "catalog.json", dict(games=test))
    write(OUT / "confirmation.json", sources(test))
    write(OUT / "sources.json", sources(train + test))
    write(OUT / "legacy.json", read_json(PREVIOUS / "legacy.json"))
    if train:
        write(OUT / "train.json", dict(games=train))
        write(
            OUT / "exclusions.json",
            sources(excluded, ("source_id", "fixture_id", "source_sha256")),
        )
    print(len(train), "fit,", len(excluded), "siblings excluded,", len(test), "test")


if __name__ == "__main__":
    prepare()
