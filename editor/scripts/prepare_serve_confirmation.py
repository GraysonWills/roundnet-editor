"""Identify further USA Roundnet recordings absent from the earlier studies."""

from __future__ import annotations
from pathlib import Path
from roundnet.intervals import read_json, sha256
from scripts.prepare_serve_editor import ART, identity
from scripts.prepare_serve_retest import OUT as PRIOR, locked, sources

OUT = PRIOR.parent / "serve-editor-v11"
RUN = Path("../artifacts/serve-editor-v11")
CAMP = [
    "HBeQajWumcs",
    "-uCoMk5oaJ0",
    "ByW-AxxFEmM",
    "fhYzzIlFvFo",
    "0ZJCYjrtqqc",
    "nv5tbWjp9cw",
    "ta6nlHBOrx8",
    "yjDM-rFtvp8",
    "ZJybLx8F59w",
    "ku2yPjO61JM",
    "v4Ti1-g_Tkg",
]
PUBLIC = [
    "3ble8NV_Kmg",
    "BCIislD50IY",
    "BlTPlNj2dKo",
    "eJsrsJlPv5k",
    "FamXvj5T1vg",
    "n2cX63Y7iwI",
    "u5WVHXg1xkw",
]
# The three games are from the same series even though one partner's name
# was punctuated differently across titles.
SERIES = {"ZJybLx8F59w", "ku2yPjO61JM", "v4Ti1-g_Tkg"}
EXCLUDED = {
    "n71RyU4FfBs": "Part two, names match the earlier camp quartet.",
    "wIhJqg5WGSA": "Part one of the same incomplete source.",
    "8ygTfXNEyL0": "Included in the old single-camera study.",
    "d8alYhDdxf4": "Included in the old single-camera study.",
    "qmgWOMHJZaM": "Included in the old single-camera study.",
}


def previous():
    used = set()
    bank = set()
    # Compare identities and content, including game-specific legacy clips.
    for number in range(3, 11):
        root = PRIOR.parent / f"serve-editor-v{number}"
        for part in ["catalog", "train", "legacy"]:
            f = root / (part + ".json")
            if f.is_file():
                for g in read_json(f)["games"]:
                    used.add(g["source_id"])
                    bank.add(g["source_sha256"])
    for rel in [
        "docs/catalog/recent-roundnet/games.json",
        "docs/results/marker-free-tournament-edit/fit-dev.json",
    ]:
        for g in read_json(PRIOR.parents[2] / rel)["games"]:
            if g.get("youtube_id"):
                used.add(g["youtube_id"])
            used.add(g["source_id"])
            bank.add(g["source_sha256"])
    return used, bank


def prepare():
    used, bank = previous()
    rows = []
    for sid in CAMP + PUBLIC:
        name = "recent-roundnet-v2"
        item = identity(sid, name)
        path = ART / name / "sources" / (sid + ".json")
        receipt = read_json(path)
        if (
            sid in used
            or sid in EXCLUDED
            or item["source_sha256"] in bank
            or receipt["publisher"] != "USA Roundnet"
            or receipt["youtube_id"] != sid
            or receipt["sha256"] != item["source_sha256"]
            or item["fps"] != "30/1"
        ):
            raise ValueError("Source or permission conflict for " + sid)
        used.add(sid)
        bank.add(item["source_sha256"])
        rows.append(
            dict(
                **item,
                receipt=sha256(path),
                source_url=receipt["source_url"],
                publisher=receipt["publisher"],
                title=receipt["title"],
                cohort="camp" if sid in CAMP else "tournament",
                roster_key="hemmen-uchida-radell-ding" if sid in SERIES else sid,
                authorization="User confirmed USA Roundnet permission for private model experiments.",
            )
        )
    return rows


def main():
    rows = prepare()
    locked(
        OUT / "catalog.json",
        dict(
            games=rows,
            exclusions=EXCLUDED,
            note="Previously downloaded sources. The present models did not train on these files. Group titles that identify a shared series. No claim of entirely new players or venues.",
        ),
    )
    locked(OUT / "sources.json", sources(rows))
    locked(OUT / "blind.json", sources(rows, blind=True))
    print(
        len(rows),
        "recordings",
        round(sum(r["video_duration"] for r in rows), 1),
        "seconds",
    )


if __name__ == "__main__":
    main()
