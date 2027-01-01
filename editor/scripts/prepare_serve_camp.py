"""Reserve the complete USA Roundnet camp pairs for transfer with the frozen v7 model."""

from __future__ import annotations

import csv

from roundnet.intervals import read_json, sha256, edl_parts
from scripts.prepare_serve_editor import (
    OUT,
    ROOT,
    ART,
    EXPERIMENT,
    fixture,
    identity,
    write,
)


ORDER = "Iwpc2nL0mL4 26Cr3stwNvo ghN3rD37-7U cy9XQvTbxz8 aD4nS-xxzdk HqB05TmybR8 ux0A1x-992w 5nYsjwBPcik sJ0_kEGslG4 gIIOKZNirZQ AlVLQzhk3aw v8lja6wBxSc".split()
EVENT = "Team USA Camp 2026"
CATALOG = ROOT / "docs/catalog"


def reference(row, meta):
    sid = row["source_id"]
    if meta["quality_flags"]:
        if meta["quality_flags"] != ["distant_event_marker"]:
            raise ValueError("Unexpected marker flag")
        path = CATALOG / "rally-expansion.json"
        original = next(r for r in read_json(path)["videos"] if r["id"] == meta["id"])
        keys = ("published_start_ms", "published_end_ms")
    else:
        path = CATALOG / "rally-playback" / (meta["id"] + ".json")
        original = read_json(path)
        keys = ("start_ms", "end_ms")
    if (
        original["youtube_id"] != sid
        or len(original["events"]) != meta["clip_count"]
        or meta["event_count"] != meta["clip_count"]
    ):
        raise ValueError("Missing published cut")
    spans = [
        dict(start=e[keys[0]] / 1000, end=e[keys[1]] / 1000) for e in original["events"]
    ]
    duration = row["video_duration"]
    beyond = max(0.0, spans[-1]["end"] - duration)
    if beyond > 1:
        raise ValueError("Published selection exceeds source duration")
    spans[-1]["end"] = min(duration, spans[-1]["end"])
    doc = dict(
        source_id=sid,
        source_sha256=row["source_sha256"],
        duration=duration,
        game_start=0.0,
        game_end=duration,
        author=meta["analysis_by"],
        kept=spans,
        analysis_id=meta["id"],
        published_sha256=sha256(path),
        end_capped_seconds=round(beyond, 6),
    )
    edl_parts(doc)
    out = OUT / "published" / (sid + ".json")
    write(out, doc)
    return sha256(out)


def prepare():
    if OUT.name != "serve-editor-v8" or EXPERIMENT.name != "serve-editor-v7":
        raise ValueError("Select the separate camp transfer study")
    listing = CATALOG / "usa-roundnet-sources.csv"
    with listing.open(encoding="utf-8-sig") as f:
        us = {r["youtube_id"] for r in csv.DictReader(f) if r["tournament"] == EVENT}
    eligible = [
        g
        for g in read_json(CATALOG / "rally-review.json")["games"]
        if g["youtube_id"] in us
        and g["tournament"] == EVENT
        and g["finished"]
        and g["coverage"] == "complete"
        and not g["already_edited_title"]
    ]
    if sorted(row["youtube_id"] for row in eligible) != sorted(ORDER):
        raise ValueError("Expected every available USA Roundnet camp pair")
    fit = read_json(EXPERIMENT / "train.json")["games"]
    earlier = read_json(EXPERIMENT / "catalog.json")["games"]
    games = []
    for sid in ORDER:
        meta = next(g for g in eligible if g["youtube_id"] == sid)
        folder = (
            "usar-ytsave-v1"
            if (ART / "usar-ytsave-v1/sources" / (sid + ".mp4")).exists()
            else "recent-roundnet-v2"
        )
        row = identity(sid, folder)
        if abs(row["video_duration"] - meta["duration_seconds"]) > 2:
            raise ValueError("Check full camp recording " + sid)
        series = fixture(meta)
        if any(g.get("series_id", g["fixture_id"]) == series for g in fit + earlier):
            raise ValueError("Series already used in the field study")
        cohort = "camp-flagged-paired" if meta["quality_flags"] else "camp-paired"
        games.append(
            dict(
                row,
                fixture_id=series + f"-game-{meta['game_number']}",
                series_id=series,
                cohort=cohort,
                title=meta["title"],
                analysis_url=meta["analysis_url"],
                date=meta["date"],
                source_url=meta["source_url"],
                tournament=EVENT,
                publisher="USA Roundnet",
                authorization="USAR recordings authorized by the project owner for this private experiment",
                reference_author=meta["analysis_by"],
                quality_flags=meta["quality_flags"],
                reference_sha256=reference(row, meta),
            )
        )
    for field in ("fixture_id", "source_sha256", "source_id"):
        if len({g[field] for g in fit + earlier + games}) != len(fit + earlier + games):
            raise ValueError("Shared development, field or camp recording")
    write(OUT / "catalog.json", dict(usa_list=sha256(listing), games=games))
    for name, keys in (
        ("blind", ("source_id", "source_sha256")),
        ("sources", ("source_id", "source_sha256", "source_path")),
    ):
        write(
            OUT / (name + ".json"), dict(games=[{k: g[k] for k in keys} for g in games])
        )
    write(OUT / "legacy.json", read_json(EXPERIMENT / "legacy.json"))
    print(
        len(games),
        "reserved matches",
        len({g["series_id"] for g in games}),
        "series",
        round(sum(g["video_duration"] for g in games), 3),
        "seconds",
    )


if __name__ == "__main__":
    prepare()
