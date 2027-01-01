"""Set aside a second group of authorized games, including all long eligible sources."""

from scripts.prepare_serve_editor import EXPERIMENT, OUT, ROOT, fixture, identity, write
from roundnet.intervals import read_json, sha256
from scripts.score_fault_pairs import check_file

EVENTS = {"North American Tour Series - Toronto Major", "2026 Pro League Playoffs"}
ORDER = "OGisYOCrf2A P5M7CKdOqC8 ZIQfqteHHE8 8p2vntBtaWc XtO4DojAEdc BkhpgBre_sM O6LSvUsGFkE OPuxZZDCfQU EZcTW4F3BRY".split()


def prepare():
    if OUT.name != "serve-editor-v9" or EXPERIMENT.name != "serve-editor-v7":
        raise ValueError("Select the second field test")
    known = read_json(EXPERIMENT / "train.json")["games"]
    for i in range(3, 9):
        known.extend(read_json(OUT.parent / f"serve-editor-v{i}/catalog.json")["games"])
    playlist = ROOT / "docs/catalog/rally-review.json"
    rows = read_json(playlist)["games"]
    used = {g["source_id"] for g in known}
    series = {fixture(r) for r in rows if r["youtube_id"] in used and r["tournament"]}
    hashes = {r["source_sha256"] for r in known}
    listing = {
        r["youtube_id"]: r
        for r in rows
        if r["finished"]
        and r["tournament"] in EVENTS
        and not r["already_edited_title"]
        and (r["duration_seconds"] or 0) >= 700
        and r["youtube_id"] not in used
        and fixture(r) not in series
    }
    if set(listing) != set(ORDER):
        raise ValueError("Revisit the frozen catalog selection")
    games = []
    for sid in ORDER:
        source = identity(sid, "serve-extra-v9")
        meta = listing[sid]
        group = fixture(meta)
        if source["source_sha256"] in hashes or group in series:
            raise ValueError("Overlapping source or series")
        series.add(group)
        hashes.add(source["source_sha256"])
        receipt = read_json(
            ROOT / source["source_path"].removeprefix("../").replace(".mp4", ".json")
        )
        if (
            abs(source["video_duration"] - meta["duration_seconds"]) > 2
            or meta["coverage"] == "complete"
            or receipt["source_id"] != sid
            or receipt["tournament"] != meta["tournament"]
            or receipt["source_sha256"] != source["source_sha256"]
        ):
            raise ValueError("Unexpected source metadata")
        games.append(
            dict(
                source,
                fixture_id=group,
                series_id=group,
                cohort="new-action",
                title=meta["title"],
                date=meta["date"],
                analysis_url=meta["analysis_url"],
                source_url=meta["source_url"],
                tournament=meta["tournament"],
                publisher=receipt["publisher"],
                reference_author=None,
                authorization="User-authorized named event for this private experiment",
            )
        )
    write(OUT / "catalog.json", dict(catalog_hash=sha256(playlist), games=games))
    for name, keys in (
        ("blind", ("source_id", "source_sha256")),
        ("sources", ("source_id", "source_sha256", "source_path")),
    ):
        write(
            OUT / (name + ".json"), dict(games=[{k: g[k] for k in keys} for g in games])
        )
    write(OUT / "legacy.json", read_json(EXPERIMENT / "legacy.json"))
    check_file(OUT / "legacy.json", sha256(EXPERIMENT / "legacy.json"))
    print(
        "Additional games",
        len(games),
        "seconds",
        round(sum(g["video_duration"] for g in games), 3),
    )


if __name__ == "__main__":
    prepare()
