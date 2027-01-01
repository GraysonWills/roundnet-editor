"""Render a decision list on a single encoder clock for difficult fractional-frame joins."""

from __future__ import annotations

from pathlib import Path

from .intervals import edl_parts, read_json, sha256
from .media import first_stream, probe
from .render import ffmpeg, validate_movie


def graph(kept, duration, audio):
    """Select original video frames once and trim audio at individual samples.

    A source frame at the right edge of a kept interval belongs to the next
    interval. The timestamp translation removes exactly the preceding gaps.
    The audio stream is translated independently to avoid one frame of drift
    per join from rounding every interval to the video clock.
    """
    terms, gaps = [], []
    # Compare and shift the exact same integer ticks. Double precision
    # seconds can turn a frame at 0.8 into 0.7999999999999999, including
    # the right endpoint and duplicating the first PTS of the next clip.
    end = 0
    for a, b in kept:
        first, last = round(a * 1_000_000), round(b * 1_000_000)
        if first < end or first >= last:
            raise ValueError("Overlapping or empty source interval")
        terms.append(f"gte(pts,{first})*lt(pts,{last})")
        gaps.append(f"{first - end}*gte(PTS,{first})")
        end = last
    video = (
        "[0:v:0]settb=AVTB,setpts=PTS-STARTPTS,"
        f"select='{'+'.join(terms)}',setpts='PTS-({'+'.join(gaps)})'[v]"
    )
    if not audio:
        return video
    split = "".join(f"[s{i}]" for i in range(len(kept)))
    branches = [
        f"[0:a:0]aresample=async=1:first_pts=0,apad=whole_dur={duration:.9f},asplit={len(kept)}{split}"
    ]
    for i, (a, b) in enumerate(kept):
        branches.append(
            f"[s{i}]atrim=start={a:.9f}:end={b:.9f},asetpts=PTS-STARTPTS[a{i}]"
        )
    streams = "".join(f"[a{i}]" for i in range(len(kept)))
    branches.append(f"{streams}concat=n={len(kept)}:v=0:a=1[a]")
    return ";\n".join([video, *branches])


def encode(source, edl_path, target, scratch, crf=19):
    """Write to a new staging MP4. The caller publishes after packet verification."""
    doc = read_json(edl_path)
    duration, kept = edl_parts(doc)
    if sha256(source) != doc["source_sha256"]:
        raise ValueError("Source mismatch")
    if target.exists() or target.suffix != ".mp4" or not 0 <= crf <= 51:
        raise ValueError("Invalid staging file or quality")
    info = probe(source)
    v = first_stream(info, "video")
    a = first_stream(info, "audio")
    if (
        not v
        or abs(float(v.get("start_time", 0))) > 0.001
        or abs(float(info["format"].get("start_time", 0))) > 0.001
        or abs(float(v["duration"]) - duration) > 0.05
    ):
        raise ValueError("Expected a zero-based source clock")
    file = Path(scratch) / "filter.txt"
    file.write_text(graph(kept, duration, bool(a)), encoding="ascii")
    args = [
        "-xerror",
        "-threads",
        "4",
        "-i",
        str(source),
        "-filter_complex_threads",
        "2",
        "-filter_complex_script",
        str(file),
        "-map",
        "[v]",
        "-fps_mode:v",
        "passthrough",
        "-enc_time_base:v",
        "1:90000",
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-preset",
        "fast",
        "-threads:v",
        "6",
    ]
    if a:
        args += ["-map", "[a]", "-c:a", "aac", "-b:a", "256k"]
    ffmpeg([*args, "-movflags", "+faststart", str(target)])
    validate_movie(target, sum(b - a for a, b in kept), bool(a), 0.12)
