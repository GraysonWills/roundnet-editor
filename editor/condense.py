"""Export a condensed roundnet game, numbered MP4 clips or both using the v17g model."""

from __future__ import annotations
import argparse
from pathlib import Path
import os
import sys
import shutil
import hashlib
import json
from roundnet.exports import add_export_arguments, destinations

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "docs" / "results"
STUDY = RESULTS / "serve-editor-v12"
PARENT = RESULTS / "serve-editor-v10"
POSE = ROOT / "weights" / "yolo26m-pose.pt"


def check_hashes():
    manifest = json.loads((ROOT / "SHA256.json").read_text(encoding="utf-8"))
    for rel, want in manifest.items():
        file = ROOT / rel
        if not file.is_file() or not file.resolve().is_relative_to(ROOT):
            raise FileNotFoundError(rel)
        with file.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != want:
                raise ValueError(f"Checksum mismatch for {rel}")
    print(f"Verified {len(manifest)} package files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?")
    add_export_arguments(parser, review=True)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check files and load the model without opening a video.",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=ROOT / "cache",
        help="Reusable video, pose, sound and ball representations.",
    )
    args = parser.parse_args()
    if not args.check:
        if not args.source or not args.source.is_file():
            parser.error("Provide an existing recording as the source.")
        plan = destinations(parser, args)
        for suffix in (".edl.json", ".review.html", ".serves.json"):
            path = plan.output.with_suffix(suffix)
            if os.path.lexists(path):
                parser.error(f"Output already exists: {path}. Choose a new name or directory.")
    if sys.version_info < (3, 11):
        parser.error("Use Python 3.11 or newer.")
    check_hashes()
    for cmd in ("ffmpeg", "ffprobe"):
        if shutil.which(cmd) is None:
            raise FileNotFoundError(f"{cmd} is missing from PATH")
    cache = args.cache.resolve()
    (cache / "config").mkdir(exist_ok=True, parents=True)
    os.environ.update(
        YOLO_CONFIG_DIR=str(cache / "config"),
        MPLCONFIGDIR=str(cache / "config"),
        YOLO_OFFLINE="true",
        YOLO_AUTOINSTALL="false",
    )
    import cv2
    if cv2.__version__.split(".")[0] != "4":
        parser.error('Ball tracking needs OpenCV 4.x. Run python -m pip install "opencv-python>=4.8,<5"')
    from scripts.condense_readout import condense, model, setup, load

    if args.check:
        from scripts.cache_serve_evidence import encoder

        device = setup()
        bundle = model.load(STUDY, PARENT, "field", device)
        load(RESULTS / 'serve-readout', device)
        encoder(POSE, device)
        print(f"Loaded the detector, editorial model and pose encoder on {device}.")
        print(f"Roundnet Editor v17g.1, v17g model, baseline lock  {bundle['hash']}")
        return
    condense(
        source=args.source.resolve(),
        output=plan.output,
        plan=plan,
        study=STUDY,
        parent=PARENT,
        cache_root=cache,
        ball_root=None,
        weights=POSE,
        review_only=args.review_only,
    )


if __name__ == "__main__":
    main()
