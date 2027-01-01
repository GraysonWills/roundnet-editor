"""Render from immutable sources and verify original-clock picture and sound at each edit."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from roundnet.intervals import edl_parts, read_json, sha256
from roundnet.media import first_stream, probe
from roundnet.point_editor import span
from roundnet.render import render
from roundnet import continuous_render
from scripts.prepare_serve_editor import OUT, write
from scripts.render_fault_pairs import correct_joins, packets


def render_checked(source, edl, movie, work, continuous=False):
    """Never expose an invalid packet clock as a completed export."""
    movie.parent.mkdir(exist_ok=True, parents=True)
    if movie.exists():
        raise FileExistsError(movie)
    with tempfile.TemporaryDirectory(dir=movie.parent) as scratch:
        part = Path(scratch) / "segments.mp4"
        if not continuous:
            render(source, edl, part, work=work, crf=19)
            try:
                adjusted = correct_joins(part)
            except ValueError as error:
                print("Retrying on one encoder clock", movie.name, str(error), flush=True)
                continuous = True
        if continuous:
            part = Path(scratch) / "continuous.mp4"
            continuous_render.encode(source, edl, part, scratch)
            adjusted = correct_joins(part)
        os.link(part, movie)
    return adjusted, continuous


def export(artifacts, row, mode, dest, continuous=False, *, study=OUT):
    sid = row["source_id"]
    source = artifacts / row["source_path"].removeprefix("../artifacts/")
    edl = dest / (sid + ".json")
    decision = read_json(edl)
    if (
        decision["source_id"] != sid
        or row["source_sha256"] != decision["source_sha256"]
        or sha256(source) != decision["source_sha256"]
    ):
        raise ValueError("Original source mismatch")
    run = artifacts / study.name
    movie = run / "renders" / mode / (sid + ".mp4")
    receipt = movie.with_suffix(".json")
    expected = span(edl_parts(decision)[1])
    if movie.exists():
        previous = read_json(receipt)
        if previous["movie_sha256"] == sha256(movie) and previous["edl_sha256"] == sha256(edl):
            return
        raise ValueError("Existing movie differs from requested EDL")
    adjusted, continuous = render_checked(source, edl, movie, run / "render-cache", continuous)
    info = probe(movie)
    times = {k: float(first_stream(info, k)["duration"]) for k in ("video", "audio")}
    if max(abs(t - expected) for t in times.values()) > 0.12:
        raise ValueError("Duration mismatch")
    write(
        receipt,
        dict(
            mode=mode,
            source_id=sid,
            source_sha256=row["source_sha256"],
            edl_sha256=sha256(edl),
            movie_sha256=sha256(movie),
            stream_seconds=times,
            expected_seconds=expected,
            presentation_ties_split=adjusted,
            continuous_clock=continuous,
        ),
    )
    print(mode, sid, round(expected, 2), "s", adjusted, "ties", flush=True)


def decode(path, options):
    return subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "3",
            "-i",
            str(path),
            "-filter_threads",
            "1",
            *options,
            "pipe:1",
        ],
        check=True,
        stdout=subprocess.PIPE,
    ).stdout


SR = 8000


def samples(path, sample_rate=SR):
    # Full streams with no seek or timebase conversion on video. Sort packet PTS
    # into presentation order, and match against independently decoded frames.
    rows = packets(path)
    pts = np.asarray(sorted(p for p, d, f in rows), "f8")
    info = probe(path)
    v = first_stream(info, "video")
    a = first_stream(info, "audio")
    p, q = map(int, v["time_base"].split("/"))
    pts = pts * p / q
    if min(np.diff(pts)) <= 0 or any(i[1] >= j[1] for i, j in zip(rows, rows[1:])):
        raise ValueError("Nonmonotone packet times")
    thumb = decode(
        path,
        [
            "-an",
            "-vf",
            "scale=64:36:flags=area,format=gray",
            "-fps_mode",
            "passthrough",
            "-enc_time_base:v",
            "1:1000000",
            "-threads",
            "1",
            "-f",
            "rawvideo",
        ],
    )
    frames = np.frombuffer(thumb, np.uint8).reshape(len(pts), 64 * 36)
    data = decode(path, ["-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le"])
    if abs(float(a["start_time"])) > 0.002 or abs(float(v["start_time"])) > 0.045:
        raise ValueError("Check stream offsets manually")
    return pts, frames, np.frombuffer(data, "<f4")


def audio_lag(original, output, source_start, edit_start, length, sample_rate=SR):
    # Compare a middle sample from every sufficiently long clip. Search for
    # sub-frame audio displacement from AAC priming or inaccurate joining.
    n = min(sample_rate, round((length - 0.22) * sample_rate))
    if n < sample_rate * 0.1:
        return None
    margin = round(0.08 * sample_rate)
    i = round((source_start + length / 2) * sample_rate) - n // 2
    j = round((edit_start + length / 2) * sample_rate) - n // 2
    x = original[i : i + n].astype("f8")
    y = output[j - margin : j + n + margin].astype("f8")
    if len(x) != n or len(y) != n + 2 * margin:
        raise ValueError("Missing samples on the requested audio clock")
    x -= x.mean()
    if x.std() < 0.00001:
        return None
    energy = np.cumsum(np.r_[0, y * y])
    sums = np.cumsum(np.r_[0, y])
    centered = energy[n:] - energy[:-n] - (sums[n:] - sums[:-n]) ** 2 / n
    scale = np.sqrt(np.maximum(1e-20, centered * np.sum(x * x)))
    # The valid positive lags need no wrap padding beyond the longer vector.
    # Native audio rates resolve an offset of a few samples which can badly
    # decorrelate a high-frequency sound when downsampled to 8 kHz.
    size = 1 << (len(y) - 1).bit_length()
    spectrum = np.fft.rfft(y, size) * np.fft.rfft(x, size).conj()
    scores = np.fft.irfft(spectrum, size)[:len(scale)] / scale
    k = int(np.argmax(scores))
    return (k - margin) / sample_rate, float(scores[k])


def check_content(original, output, spans, sample_rate=SR):
    source_pts, video, audio = original
    edit_pts, frames, sound = output
    cursor = 0.0
    mae = []
    offsets = []
    for a, b in spans:
        length = b - a
        lag = audio_lag(audio, sound, a, cursor, length, sample_rate)
        if lag:
            offsets.append(lag)
        # Match first interior image, midpoint and last interior image with
        # the original clock. Allow sub-frame boundary quantization.
        if length > 0.15:
            for t in (min(0.1, length / 3), length / 2, max(length - 0.1, length * 2 / 3)):
                i = np.searchsorted(edit_pts, cursor + t, side="right") - 1
                local = edit_pts[i] - cursor
                j, k = np.searchsorted(source_pts, [a + local - 0.064, a + local + 0.064])
                if j >= k:
                    raise ValueError("Missing source image")
                mae.append(float(abs(video[j:k].astype("f4") - frames[i]).mean(1).min()))
        cursor += length
    if not offsets or not mae:
        raise ValueError("No content samples")
    return dict(
        picture_samples=len(mae),
        worst_luma_mae=round(max(mae), 4),
        mean_luma_mae=round(float(np.mean(mae)), 4),
        audio_samples=len(offsets),
        audio_sample_rate=sample_rate,
        max_audio_offset_ms=round(max(abs(t) for t, c in offsets) * 1000, 4),
        min_audio_correlation=round(min(c for t, c in offsets), 5),
        median_audio_correlation=round(float(np.median([c for t, c in offsets])), 5),
    )


def verify(artifacts, row, tasks, *, study=OUT):
    sid = row["source_id"]
    source = artifacts / row["source_path"].removeprefix("../artifacts/")
    if sha256(source) != row["source_sha256"]:
        raise ValueError("Changed original")
    sample_rate = int(row["audio_rate"])
    orig = samples(source, sample_rate)
    results = []
    for mode, edls in tasks:
        movie = artifacts / study.name / "renders" / mode / (sid + ".mp4")
        edl = edls / (sid + ".json")
        decision = read_json(edl)
        proof = read_json(movie.with_suffix(".json"))
        if (
            sha256(movie) != proof["movie_sha256"]
            or sha256(edl) != proof["edl_sha256"]
            or row["source_sha256"] != proof["source_sha256"]
            or sid != proof["source_id"]
            or decision["source_sha256"] != proof["source_sha256"]
            or mode != proof["mode"]
        ):
            raise ValueError("Incorrect receipt")
        out = samples(movie, sample_rate)
        spans = edl_parts(decision)[1]
        stats = check_content(orig, out, spans, sample_rate)
        print(sid, mode, stats, flush=True)
        if (
            stats["max_audio_offset_ms"] > 55
            or stats["min_audio_correlation"] < 0.75
            or stats["worst_luma_mae"] > 9
            or stats["mean_luma_mae"] > 2.5
        ):
            raise ValueError("Inspect original vs export alignment")
        info = probe(movie)
        v, a = first_stream(info, "video"), first_stream(info, "audio")
        if (
            [v["width"], v["height"]] != row["dimensions"]
            or a["sample_rate"] != row["audio_rate"]
            or (v["codec_name"], a["codec_name"]) != ("h264", "aac")
            or a["channels"] != 2
            or max(abs(float(x["duration"]) - span(spans)) for x in [v, a]) > 0.12
        ):
            raise ValueError("Stream layout or duration mismatch")
        results.append(dict(proof, video_frames=len(out[0]), clips=len(spans), alignment=stats))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifacts", type=Path)
    p.add_argument("modes", nargs="+")
    p.add_argument("--ids", nargs="+")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--verify", type=Path, help="Verify rendered files and write a report")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--continuous", action="store_true", help="Start with a single encoder clock")
    p.add_argument("--decisions", type=Path, default=OUT)
    args = p.parse_args()
    tasks = []
    grouped = []
    for row in read_json(OUT / "catalog.json")["games"]:
        if args.ids and row["source_id"] not in args.ids:
            continue
        work = []
        for mode in args.modes:
            if mode in ("published", "reviewed") and "reference_sha256" not in row:
                continue
            edls = args.decisions / ("published" if mode == "published" else "predictions/" + mode)
            if mode == "rechecked":
                edls = args.decisions / "postreview/rechecked"
                if not (edls / (row["source_id"] + ".json")).exists():
                    continue
            if not (edls / (row["source_id"] + ".json")).exists():
                raise ValueError("Missing decision file")
            tasks.append((row, mode, edls))
            work.append((mode, edls))
        if work:
            grouped.append((row, work))
    if not tasks:
        raise ValueError("No exports selected")
    if args.preview:
        for row, mode, d in tasks:
            print(
                row["source_id"],
                mode,
                round(span(edl_parts(read_json(d / (row["source_id"] + ".json")))[1]), 3),
            )
        return
    with ThreadPoolExecutor(args.jobs) as pool:
        if args.verify:
            rows = list(pool.map(lambda task: verify(args.artifacts, *task), grouped))
            write(
                args.verify,
                dict(
                    verified="SHA-256, stream layout and duration, full picture and sound decode, packet clocks, luminance and waveform samples against original source time.",
                    renders=sum(rows, []),
                ),
            )
        else:
            list(pool.map(lambda task: export(args.artifacts, *task, continuous=args.continuous), tasks))


if __name__ == "__main__":
    main()
