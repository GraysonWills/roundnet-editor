"""Prepare a roster-separated audiovisual study using only recordings with permission."""

from __future__ import annotations

import argparse
import re
import unicodedata

from roundnet.intervals import read_json, sha256
from roundnet.point_editor import subtract
from scripts.prepare_serve_editor import (
    ROOT,
    ART,
    RESULTS,
    identity,
    supervision,
    write,
)

OUT = RESULTS / "serve-editor-v10"
PRIOR = RESULTS / "serve-editor-v7"
INDEX = ROOT / "docs/catalog/rally-review.json"
CAMP = "3qNO5CBOxm4 dG2Qnz_sYhw FP4JpxA__Do HEB5zYZ77j0 M6EtG-d_CgA r3yXAshSGLk VRJ-67GKAGY YvA1uPF8BnQ".split()
FIELD = "I3sMl4sIPDY XmUspzG0v-U u9-k9W44u04 RZmKJTeIsQA HPa8o61L7pI".split()
OVERTIME = "91nJjdUme4Q XwYMD0PBG6M".split()
EVENTS = {
    "North American Tour Series - Atlanta Slam Sectional": 0,
    "2026 Pro League Playoffs": 1,
    "PRA Honky Tonk Throwdown": 2,
    "North American Tour Series - Toronto Major": 3,
    "North American Tour Series - Seattle Major": 4,
    "Team USA Camp 2026": 5,
}
OTHER = {
    "8Fm0PrVJj_Q-g3": "poznan-women-final",
    "-x-EeBNz_b4": "asl-cheung-larson-kopetic-bunze",
}


def locked(path, data):
    if path.exists():
        if read_json(path) != data:
            raise ValueError(f"Refusing to replace {path}")
    else:
        write(path, data)


def roster(meta):
    """Keep even a partner rotation together. Titles, seeds and round names may change."""

    def normalize(name):
        plain = unicodedata.normalize("NFKD", name.casefold())
        words = re.findall("[a-z0-9]+", plain.encode("ascii", "ignore").decode())
        return "-".join(words)

    players = sorted(normalize(x) for team in meta["players"] for x in team)
    if len(players) != 4 or len(set(players)) < 4 or not players[0]:
        raise ValueError(f"Missing roster on {meta.get('youtube_id')}")
    return "_".join(players)


def metadata():
    index = {}
    for g in read_json(INDEX)["games"]:
        if g["tournament"] not in EVENTS:
            continue
        sid = g["youtube_id"]
        if sid in index and (index[sid]["players"] != g["players"]):
            # A few catalog entries have multiple matches in a single upload.
            index[sid] = dict(g, multiple=True)
        elif sid not in index or g["coverage"] == "complete":
            index[sid] = g
    return index


def roster_key(sid, index):
    if sid in OTHER:
        return OTHER[sid]
    if index[sid].get("multiple"):
        raise ValueError(f"Multiple matches on {sid}")
    return roster(index[sid])


def stored_training():
    # These rows already include the contact audit used in the frozen v7 fit.
    for row in read_json(PRIOR / "train.json")["games"]:
        if sha256(ROOT / row["review"]) != row["review_sha256"]:
            raise ValueError("Earlier fit review changed")
        yield row
    for number in (7, 8, 9):
        folder = RESULTS / f"serve-editor-v{number}"
        seal = folder / "reviews/seal.json"
        confirmed = read_json(folder / "postreview/summary.json")
        if (
            confirmed["seal"] != sha256(seal)
            or confirmed["changes"] != sha256(folder / "postreview/changes.json")
            or confirmed["primary"] != sha256(folder / "comparisons.json")
        ):
            raise ValueError(
                "Recheck no longer corresponds to the archived original review"
            )
        for g in read_json(folder / "catalog.json")["games"]:
            sid = g["source_id"]
            if sid == "OGisYOCrf2A":
                continue
            name = sid + ".json"
            annotated = folder / "reviews" / name
            if sha256(annotated) != read_json(seal)["sources"][sid]["audit"]:
                raise ValueError("Unsealed training review")
            path = folder / "postreview/reviews" / name
            if not path.exists():
                path = annotated
            published = None
            if "reference_sha256" in g:
                f = folder / "published" / name
                if sha256(f) != g["reference_sha256"]:
                    raise ValueError("Changed reference")
                published = read_json(f)
            labels = supervision(g, read_json(path), published)
            yield dict(
                **{
                    k: g[k]
                    for k in (
                        "source_id",
                        "source_path",
                        "source_sha256",
                        "video_duration",
                        "dimensions",
                        "fps",
                        "audio_rate",
                        "fixture_id",
                    )
                },
                review=path.relative_to(ROOT).as_posix(),
                review_sha256=sha256(path),
                **labels,
            )


def inspect_overlap(index):
    """Audit earlier studies using the new grouping rule, without altering their results."""
    result = {}
    for v in range(3, 10):
        where = RESULTS / f"serve-editor-v{v}"
        source = where if v < 8 else PRIOR
        a = read_json(source / "train.json")["games"]
        b = read_json(where / "catalog.json")["games"]
        hits = []
        for g in b:
            for other in a:
                x, y = g["source_id"], other["source_id"]
                if roster_key(x, index) == roster_key(y, index):
                    hits.append(
                        dict(
                            held_out=x,
                            in_fit=y,
                            same_source=x == y,
                            same_hash=g["source_sha256"] == other["source_sha256"],
                        )
                    )
        result[f"v{v}"] = hits
    return result


def development(index):
    held = {roster_key(sid, index) for sid in CAMP + FIELD + OVERTIME}
    rows, excluded = [], {}
    folds = {}
    for r in stored_training():
        sid = r["source_id"]
        key = roster_key(sid, index)
        if key in held:
            excluded[sid] = key
            continue
        # The two earlier licensed action-only sources have no other recordings from
        # their events here. Keep the original development fold for those two.
        fold = r["fold"] if sid in OTHER else EVENTS[index[sid]["tournament"]]
        if folds.setdefault(key, fold) != fold:
            raise ValueError("Same four players across folds")
        if len(r["contacts"]) != len(r["services"]) or subtract(r["play"], r["target"]):
            raise ValueError(f"Missing training coverage on {sid}")
        if any(
            not a <= t < b
            for (a, b), t in zip(r["services"], r["contacts"], strict=True)
        ):
            raise ValueError(f"Review service clock on {sid}")
        # Targets consist of human selections PLUS required play. Unpaired clips
        # cannot provide editorial negatives. Uncertain motion is not an idle label.
        r["fold"], r["roster_key"] = fold, key
        rows.append(r)
    return rows, excluded


def held_game(sid, meta):
    camp = sid in CAMP
    if (
        not meta["finished"]
        or meta["already_edited_title"]
        or meta["clip_count"]
        or meta["tournament"]
        not in (
            {"Team USA Camp 2026"} if camp else set(EVENTS) - {"Team USA Camp 2026"}
        )
    ):
        raise ValueError("Unexpected test source")
    folder = (
        "recent-roundnet-v2"
        if camp
        else ("serve-field-v6" if sid == "RZmKJTeIsQA" else "serve-extra-v10")
    )
    item = identity(sid, folder)
    record = ART / folder / "sources" / (sid + ".json")
    if sid == "RZmKJTeIsQA":
        publisher = "Joanna Gould"
    else:
        receipt = read_json(record)
        publisher = receipt["publisher"]
        if (
            receipt.get("sha256", receipt.get("source_sha256")) != item["source_sha256"]
            or receipt.get("youtube_id", receipt.get("source_id")) != sid
            or (camp and publisher != "USA Roundnet")
            or (not camp and receipt["tournament"] != meta["tournament"])
        ):
            raise ValueError(f"Check the verified download for {sid}")
    if abs(meta["duration_seconds"] - item["video_duration"]) > 3:
        raise ValueError("Unexpected original duration")
    key = roster(meta)
    return dict(
        item,
        roster_key=key,
        fixture_id=key + "-" + sid,
        series_id=key,
        cohort="camp" if camp else ("overtime" if sid in OVERTIME else "tournament"),
        publisher=publisher,
        authorization="Private experiment authorized by user for USA Roundnet or named event",
        **{
            k: meta[k]
            for k in (
                "tournament",
                "title",
                "source_url",
                "analysis_url",
                "date",
                "players",
            )
        },
    )


def verify(train, test):
    for name in ("source_id", "source_sha256", "fixture_id"):
        values = [r[name] for r in train + test]
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate {name}")
    if {r["roster_key"] for r in train} & {r["roster_key"] for r in test}:
        raise ValueError("Same quartet in training and test")


def sources(rows, blind=False):
    keys = ["source_id", "source_sha256"]
    if not blind:
        keys.append("source_path")
    return dict(games=[{k: r[k] for k in keys} for r in rows])


def main():
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--unavailable", nargs="*", default=[], choices=FIELD + OVERTIME)
    args = p.parse_args()
    index = metadata()
    train, excluded = development(index)
    verify(train, [])
    plan = dict(
        catalog=sha256(INDEX),
        parent=sha256(PRIOR / "train.json"),
        reserved=CAMP + FIELD + OVERTIME,
        roster_exclusions=excluded,
        prior_overlap=inspect_overlap(index),
        excluded_edited=["OGisYOCrf2A", "Zo6Chb886Y8"],
        events=EVENTS,
        separate_action_sources=OTHER,
    )
    locked(OUT / "split.json", plan)
    locked(OUT / "train.json", json.loads(json.dumps(dict(games=train))))
    locked(OUT / "training-sources.json", sources(train))
    locked(OUT / "legacy.json", read_json(PRIOR / "legacy.json"))
    print("Held out", excluded, plan["prior_overlap"])
    print(
        "Fit",
        len(train),
        "pairs",
        sum(r["paired"] for r in train),
        "attempts",
        sum(len(r["contacts"]) for r in train),
        "faults",
        sum(len(r["faults"]) for r in train),
    )
    if args.train_only:
        return
    games = [
        held_game(i, index[i])
        for i in CAMP + FIELD + OVERTIME
        if i not in args.unavailable
    ]
    verify(train, games)
    if len({g["cohort"] for g in games}) < 2:
        raise ValueError("Expected both field and camp recordings")
    locked(OUT / "catalog.json", dict(games=games, unavailable=args.unavailable))
    locked(OUT / "sources.json", sources(games))
    locked(OUT / "blind.json", sources(games, True))
    print("Test", len(games), "unique rosters", len({g["roster_key"] for g in games}))


if __name__ == "__main__":
    main()
