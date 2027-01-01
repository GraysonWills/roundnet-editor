"""Shared CLI destinations and non-overwriting publication for movie and clip exports."""
from __future__ import annotations

from contextlib import contextmanager, suppress
from dataclasses import dataclass
import os
from pathlib import Path
import tempfile


def add_export_arguments(parser, *, review=False):
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument(
        "output", type=Path, nargs="?",
        help="Name the movie explicitly. NAME.mp4 puts individual clips in NAME.clips/.",
    )
    destination.add_argument(
        "--output-dir", type=Path, metavar="DIR",
        help="Write condensed.mp4 and clips/ here. Missing directories are created.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--export", choices=("both", "video", "clips"), default="both",
        help="Export both formats (default), only the combined video or only numbered clips.",
    )
    if review:
        mode.add_argument(
            "--review-only", action="store_true",
            help="Write the edit list, report and HTML review without rendering any videos.",
        )


def destinations(parser, args):
    if args.output_dir is not None:
        root = args.output_dir.resolve()
        movie = root / "condensed.mp4"
        clips = root / "clips"
    elif args.output is not None and args.output.suffix.lower() == ".mp4":
        movie = args.output.parent.resolve() / args.output.name
        clips = movie.with_suffix(".clips")
    else:
        parser.error("Choose --output-dir DIR or provide a new .mp4 output path.")
    if args.source.resolve() == movie.resolve() and args.output is not None:
        parser.error("The output must be separate from the input.")
    review = getattr(args, "review_only", False)
    plan = ExportPlan(
        movie,
        video=not review and args.export != "clips",
        clips=clips if not review and args.export != "video" else None,
    )
    try:
        plan.check()
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return plan


@dataclass(frozen=True)
class ExportPlan:
    output: Path  # Also supplies the base name for review files in clips-only mode.
    video: bool
    clips: Path | None

    def check(self):
        if self.output.parent.exists() and not self.output.parent.is_dir():
            raise ValueError(f"Expected an output directory: {self.output.parent}")
        for path in (self.output if self.video else None, self.clips):
            if path is not None and os.path.lexists(path):
                raise FileExistsError(f"Output already exists: {path}. Choose a new destination.")

    @contextmanager
    def stage(self):
        """Build all media before making it visible. Never replace existing files."""
        self.check()
        self.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".roundnet-", dir=self.output.parent) as tmp:
            movie = Path(tmp) / "movie.mp4" if self.video else None
            folder = Path(tmp) / "clips" if self.clips else None
            if folder:
                folder.mkdir()
            yield movie, folder

            # mkdir and link provide exclusive creation even if another job finished first.
            if folder:
                self.clips.mkdir()
            links = []
            try:
                if folder:
                    for file in sorted(folder.iterdir()):
                        path = self.clips / file.name
                        os.link(file, path)
                        links.append((file, path))
                if movie:
                    os.link(movie, self.output)
            except BaseException:
                for file, path in links:
                    with suppress(OSError):
                        if file.samefile(path):
                            path.unlink()
                if folder:
                    with suppress(OSError):
                        self.clips.rmdir()
                raise
        if self.video:
            print(f"Video: {self.output}")
        if self.clips:
            print(f"Clips and index: {self.clips}")
