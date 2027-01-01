"""Verify the frozen v17g.1 checkout and optional release ZIP with the standard library."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

EDITOR = Path(__file__).resolve().parent / "editor"
ARCHIVE_SHA256 = "f146ac1aeeceb6ee7a8e9f45cb1e800664bb09674b79500c70c67350eccc5c27"
MANIFEST_SHA256 = "ac3cebc1c1b26ab02cd7ad529b921261159b17d8e90495ded444b84549222554"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(archive):
    manifest = EDITOR / "SHA256.json"
    if digest(manifest) != MANIFEST_SHA256:
        raise ValueError("The v17g.1 manifest changed.")
    expected = json.loads(manifest.read_text(encoding="utf-8"))
    for name, wanted in expected.items():
        file = (EDITOR / name).resolve()
        if (
            not file.is_relative_to(EDITOR)
            or not file.is_file()
            or digest(file) != wanted
        ):
            raise ValueError(f"File missing or changed: {name}")
    print(f"Verified {len(expected)} v17g.1 files in the checkout.")
    if archive is not None:
        if digest(archive) != ARCHIVE_SHA256:
            raise ValueError("The release ZIP has a different SHA-256 digest.")
        with ZipFile(archive) as package:
            names = package.namelist()
            if len(names) != len(expected) + 1 or set(names) != set(expected) | {
                "SHA256.json"
            }:
                raise ValueError("Unexpected ZIP members.")
            for name, wanted in {**expected, "SHA256.json": MANIFEST_SHA256}.items():
                if hashlib.sha256(package.read(name)).hexdigest() != wanted:
                    raise ValueError(f"Archive member differs: {name}")
        print("Verified the v17g.1 release archive and every member.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path)
    verify(parser.parse_args().archive)
