"""Verify the frozen v17g checkout and optional release ZIP with the standard library."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

EDITOR = Path(__file__).resolve().parent / "editor"
ARCHIVE_SHA256 = "b89e2ad1efbf7921d1e3698af92391d553f5c18471b0318d358dd3dbc3b96251"
MANIFEST_SHA256 = "806e8614e63fdb38d1c5236756efee165fb9e8c707de8a229352433be9ea721c"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(archive):
    manifest = EDITOR / "SHA256.json"
    if digest(manifest) != MANIFEST_SHA256:
        raise ValueError("The v17g manifest changed.")
    expected = json.loads(manifest.read_text(encoding="utf-8"))
    for name, wanted in expected.items():
        file = (EDITOR / name).resolve()
        if (
            not file.is_relative_to(EDITOR)
            or not file.is_file()
            or digest(file) != wanted
        ):
            raise ValueError(f"File missing or changed: {name}")
    print(f"Verified {len(expected)} v17g files in the checkout.")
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
        print("Verified the v17g release archive and every member.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path)
    verify(parser.parse_args().archive)
