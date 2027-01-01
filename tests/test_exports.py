"""Offline CLI checks. Run python -m unittest discover -s tests from the checkout."""

import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


EDITOR = Path(__file__).resolve().parents[1] / "editor"
INTERVALS = [(0.3, 1.0), (1.8, 2.9)]


def ffmpeg(*args):
    return subprocess.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", *args], timeout=30
    )


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "Needs FFmpeg")
class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(scratch.cleanup)
        cls.root = Path(scratch.name)
        cls.source = cls.root / "private game.mp4"
        cls.silent = cls.root / "no audio.mp4"
        # The EDL should drop every black frame. Only the red play has sound.
        ffmpeg(
            "-f", "lavfi", "-i",
            "color=black:s=64x48:r=10:d=3,"
            "drawbox=c=red:t=fill:enable='between(n,3,9)',"
            "drawbox=c=blue:t=fill:enable='between(n,18,28)'",
            "-f", "lavfi", "-i",
            "anoisesrc=d=3:r=48000:a=0.2:seed=1,volume=0:enable='gte(t,1.5)'",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", cls.source,
        )
        ffmpeg("-i", cls.source, "-an", "-c:v", "copy", cls.silent)

    def setUp(self):
        self.out = self.root / self._testMethodName / "chosen folder"
        self.edl = self.root / "reviewed.json"

    def export(self, source, *args, intervals=INTERVALS, wrong_hash=False, fail=False):
        original = hashlib.sha256(source.read_bytes()).hexdigest()
        self.edl.write_text(json.dumps({
            "source_sha256": "0" * 64 if wrong_hash else original,
            "duration": 3,
            "review": {"reviewer": "Private Reviewer"},
            "kept": [{"start": a, "end": b} for a, b in intervals],
        }), encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "-B", "-m", "roundnet.render", source, self.edl, *args],
            cwd=EDITOR, capture_output=True, timeout=60,
        )
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), original)
        self.assertEqual(result.returncode != 0, fail, result.stdout + result.stderr)

    def check_movie(self, path, frames, audio=True):
        info = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-show_streams", "-of", "json", path,
        ], timeout=15))
        streams = {s["codec_type"]: s for s in info["streams"]}
        self.assertEqual(set(streams), {"video", "audio"} if audio else {"video"})
        for stream in streams.values():
            self.assertAlmostEqual(float(stream["duration"]), len(frames) / 10, delta=0.05)

        # Check every frame, including the two sides of the joined cut.
        rgb = ffmpeg(
            "-i", path, "-vf", "scale=1:1", "-pix_fmt", "rgb24",
            "-fps_mode", "passthrough", "-f", "rawvideo", "-",
        )
        colors = "".join(
            "R" if red > 180 else "B" if blue > 180 else "-"
            for red, blue in zip(rgb[::3], rgb[2::3])
        )
        self.assertEqual(colors, frames)
        if audio:
            pcm = ffmpeg("-i", path, "-ac", "1", "-ar", "8000", "-f", "u8", "-")
            for i, frame in enumerate(frames):
                middle = pcm[i * 800 + 200:i * 800 + 600]
                self.assertEqual(max(middle) - min(middle) > 10, frame == "R")

    def test_default_outputs_follow_source_intervals(self):
        self.export(self.source, "--output-dir", self.out)
        self.check_movie(self.out / "condensed.mp4", "R" * 7 + "B" * 11)
        clips = self.out / "clips"
        names = ["clip-001.mp4", "clip-002.mp4"]
        self.assertEqual(sorted(p.name for p in clips.glob("*.mp4")), names)
        self.check_movie(clips / names[0], "R" * 7)
        self.check_movie(clips / names[1], "B" * 11)
        index = (clips / "index.csv").read_text(encoding="utf-8-sig")
        self.assertNotIn(str(self.root), index)
        self.assertNotIn(self.source.name, index)
        self.assertNotIn("Private Reviewer", index)
        rows = list(csv.DictReader(index.splitlines()))
        self.assertEqual([r["clip"] for r in rows], names)
        for row, (a, b) in zip(rows, INTERVALS):
            self.assertAlmostEqual(float(row["start_seconds"]), a)
            self.assertAlmostEqual(float(row["end_seconds"]), b)
            self.assertAlmostEqual(float(row["duration_seconds"]), b - a)

    def test_legacy_movie_path_and_no_audio(self):
        movie = self.out / "my.edit.mp4"
        self.export(self.silent, movie)
        self.check_movie(movie, "R" * 7 + "B" * 11, audio=False)
        self.check_movie(self.out / "my.edit.clips" / "clip-002.mp4", "B" * 11, audio=False)

    def test_full_game_fallback_exports_one_untrimmed_clip(self):
        self.export(self.silent, "--output-dir", self.out, intervals=[(0, 3)])
        frames = "---" + "R" * 7 + "-" * 8 + "B" * 11 + "-"
        clip = self.out / "clips" / "clip-001.mp4"
        self.assertEqual(list(clip.parent.glob("*.mp4")), [clip])
        for path in (self.out / "condensed.mp4", clip):
            self.check_movie(path, frames, audio=False)
            self.assertFalse(path.samefile(self.silent))

    def test_single_format_exports(self):
        for mode in ("video", "clips"):
            with self.subTest(mode=mode):
                folder = self.out / mode
                self.export(self.source, "--output-dir", folder, "--export", mode)
                self.assertEqual((folder / "condensed.mp4").is_file(), mode == "video")
                self.assertEqual((folder / "clips").exists(), mode == "clips")
                if mode == "clips":
                    self.check_movie(folder / "clips" / "clip-001.mp4", "R" * 7)

    def test_both_refuses_existing_files_before_export(self):
        for name in ("condensed.mp4", "clips/clip-001.mp4"):
            with self.subTest(name=name):
                folder = self.out / Path(name).stem
                original = folder / name
                original.parent.mkdir(parents=True)
                original.write_bytes(b"keep me")
                self.export(self.source, "--output-dir", folder, "--export", "both", fail=True)
                self.assertEqual(original.read_bytes(), b"keep me")
                self.assertEqual(list(folder.rglob("*.mp4")), [original])
                self.assertFalse((folder / "clips" / "index.csv").exists())

    def test_clips_validate_the_source_fingerprint(self):
        self.export(
            self.source, "--output-dir", self.out, "--export", "clips",
            wrong_hash=True, fail=True,
        )
        self.assertFalse(list(self.out.rglob("*.mp4")))
        self.assertFalse((self.out / "clips" / "index.csv").exists())

    def test_add_clips_to_an_existing_movie(self):
        self.export(self.source, "--output-dir", self.out, "--export", "video")
        original = (self.out / "condensed.mp4").read_bytes()
        self.export(self.source, "--output-dir", self.out, "--export", "clips")
        self.assertEqual(original, (self.out / "condensed.mp4").read_bytes())
        self.check_movie(self.out / "clips" / "clip-002.mp4", "B" * 11)
        self.export(self.source, "--output-dir", self.out, "--export", "clips", fail=True)

    def test_condense_rejects_conflicting_options_before_loading_models(self):
        for options in (
            ["--output-dir", self.out, "--export", "clips", "--review-only"],
            [self.out / "game.mp4", "--output-dir", self.out],
            [self.source],
            [],
        ):
            with self.subTest(options=options):
                result = subprocess.run(
                    [sys.executable, "-B", "condense.py", self.source, *options],
                    cwd=EDITOR, capture_output=True, timeout=15,
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertNotIn(b"Verified", result.stdout)
                self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
