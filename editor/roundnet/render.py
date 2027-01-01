"""Render a reviewed or predicted EDL on the original video timeline."""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid

from .intervals import edl_parts, read_json, sha256
from .media import first_stream, probe


def ffmpeg(args):
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def validate_movie(path, duration, audio, tolerance):
    info = probe(path)
    if not first_stream(info, "video") or bool(first_stream(info, "audio")) != audio:
        raise ValueError(f"Unexpected stream layout in {path}")
    actual = float(info["format"]["duration"])
    if not math.isfinite(actual) or abs(actual - duration) > tolerance:
        raise ValueError(f"{path} runs {actual:.3f}s, expected {duration:.3f}s")


def encode_part(source, stage, video, audio, format_start, seek, length, fps, crf):
    args = ["-ss", f"{seek:.9f}", "-i", str(source)]
    video_options = ["-fps_mode", "passthrough"]
    audio_input = 0
    if fps > 0 and length < 1 / float(fps) - 1e-8:
        # Accurate seeking can discard the only frame visible during a cut
        # shorter than one frame. Display the frame visible at its midpoint.
        midpoint = format_start + seek + length / 2
        frames = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", str(video["index"]), "-read_intervals",
            f"{midpoint:.9f}%{midpoint+1:.9f}", "-show_entries", "frame=best_effort_timestamp_time",
            "-of", "json", str(source),
        ])
        timestamps = [float(f["best_effort_timestamp_time"]) for f in json.loads(frames)["frames"]
                      if "best_effort_timestamp_time" in f]
        if not timestamps:
            raise ValueError(f"No video frame available for the cut at {seek}s")
        pts = max((t for t in timestamps if t <= midpoint + 1e-6), default=timestamps[0])
        # ffprobe timestamps have six decimals. Seek slightly earlier to avoid
        # rounding a timestamp just past the frame it identifies.
        args = ["-ss", f"{max(0, pts - format_start - .00001):.9f}", "-i", str(source)]
        if audio:
            args.extend(["-ss", f"{seek:.9f}", "-i", str(source)])
            audio_input = 1
        rate = Fraction(1 / length).limit_denominator(1_000_000)
        video_options = ["-vf", "trim=end_frame=1,setpts=PTS-STARTPTS", "-r", str(rate), "-fps_mode", "cfr"]
    args += ["-map", f"0:{video['index']}", "-t", f"{length:.9f}", *video_options,
             "-c:v", "libx264", "-preset", "fast", "-crf", str(crf)]
    if audio:
        args += ["-map", f"{audio_input}:{audio['index']}", "-af", "aresample=async=1:first_pts=0,apad",
                 "-c:a", "pcm_s24le"]
    ffmpeg([*args, str(stage)])


def render(source, edl_file, output, work=None, crf=16):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.suffix.lower() != ".mp4" or source == output or output.exists():
        raise ValueError("Choose a new .mp4 output path distinct from the source")
    if not 0 <= crf <= 51:
        raise ValueError("CRF must be between 0 and 51")
    edl = read_json(edl_file)
    duration, kept = edl_parts(edl)
    if sha256(source) != edl["source_sha256"]:
        raise ValueError("The source file does not match the EDL fingerprint")
    info = probe(source)
    video, audio = first_stream(info, "video"), first_stream(info, "audio")
    if video is None:
        raise ValueError("Source has no video")
    try:
        fps = Fraction(video.get("avg_frame_rate", "0/1"))
    except (ZeroDivisionError, ValueError):
        fps = 0
    tolerance = max(0.12, 2 / float(fps)) if fps > 0 else 0.25
    if video.get("duration") and abs(float(video["duration"]) - duration) > tolerance:
        raise ValueError("EDL duration differs from the input video stream")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a fully validated movie. Exclusive hard linking also protects a
    # concurrently created output and never opens the original for writing.
    tmp_out = output.with_name(f".{output.stem}-{uuid.uuid4().hex}.mp4")
    try:
        format_start = float(info["format"].get("start_time", 0))
        origin = float(video.get("start_time", format_start)) - format_start
        container_duration = float(info["format"].get("duration", "inf"))
        copy_whole = (kept == [(0.0, duration)] and source.suffix.lower() == ".mp4"
                      and abs(origin) < .001 and abs(container_duration - duration) <= .025)
        if copy_whole:
            shutil.copyfile(source, tmp_out)
        else:
            ff_version = subprocess.check_output(["ffmpeg", "-version"]).splitlines()[0].decode()
            identity = [4, ff_version, edl["source_sha256"], kept, crf]
            key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
            storage = Path(work or output.parent / ".render-cache") / key
            storage.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=storage) as scratch_dir:
                scratch = Path(scratch_dir)
                manifest = ["ffconcat version 1.0"]
                for i, (start, end) in enumerate(kept):
                    length = end - start
                    part = storage / f"{i:06}.mkv"
                    checksum = part.with_suffix(".sha256")
                    valid = (part.is_file() and checksum.is_file()
                             and sha256(part).encode("ascii") == checksum.read_bytes())
                    if not valid:
                        stage = scratch / part.name
                        encode_part(source, stage, video, audio, format_start,
                                    max(0, origin + start), length, fps, crf)
                        validate_movie(stage, length, bool(audio), tolerance)
                        staged_checksum = stage.with_suffix(".sha256")
                        staged_checksum.write_text(sha256(stage), encoding="ascii")
                        os.replace(stage, part)
                        os.replace(staged_checksum, checksum)
                    manifest += [f"file '../{part.name}'", f"duration {length:.9f}"]
                concat = scratch / "parts.ffconcat"
                concat.write_text("\n".join(manifest) + "\n", encoding="ascii")
                args = ["-f", "concat", "-safe", "0", "-i", str(concat), "-c:v", "copy"]
                if audio:
                    args += ["-c:a", "aac", "-b:a", "256k"]
                ffmpeg([*args, "-movflags", "+faststart", str(tmp_out)])
        validate_movie(tmp_out, sum(b-a for a,b in kept), bool(audio), tolerance)
        os.link(tmp_out, output)
    finally:
        tmp_out.unlink(missing_ok=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("edl", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--work", type=Path, help="Persistent segment cache")
    parser.add_argument("--crf", type=int, default=16)
    args = parser.parse_args()
    print(render(args.source, args.edl, args.output, args.work, args.crf))


if __name__ == "__main__":
    main()
