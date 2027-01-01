"""Cache small moving yellow regions without using markers, cuts or a known net location.

Each frame contributes at most eight candidate pixels on a 320 by 180 chroma grid.
The cache also contains a slowly varying estimate of where the net is. A bright
patch can be a shirt, another ball or the rim, so this is only one input channel.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import time
import uuid

import cv2
import numpy as np

from roundnet.intervals import read_json, sha256
from roundnet.media import first_stream, probe

FPS, W, H, TOP = 30, 320, 180, 8
VERSION = "yellow-motion-yuv420-30-v1"
FRAME = 6 * W * H
KERNEL = np.ones((5, 5), np.uint8)
YELLOW_Y = np.clip((np.arange(256) - 68) * 0.65, 0, 255).astype("u1")
YELLOW_U = np.clip(128 - np.arange(256), 0, 255).astype("u1")
YELLOW_V = np.clip(69 - abs(np.arange(256) - 135), 0, 255).astype("u1")


def color(frame):
    y = frame[: 4 * W * H].reshape(2 * H, 2 * W)
    u, v = frame[4 * W * H :].reshape(2, H, W)
    luma = cv2.resize(y, (W, H), interpolation=cv2.INTER_AREA)
    score = cv2.min(
        cv2.LUT(luma, YELLOW_Y), cv2.min(cv2.LUT(u, YELLOW_U), cv2.LUT(v, YELLOW_V))
    )
    return score


def candidates(prev, now, after):
    # Positive, local chroma changes capture a small fast object even when
    # one of the neighbours repeats a frame. Suppress stable yellow objects.
    dynamic = cv2.subtract(now, cv2.min(prev, after))
    motion = cv2.min(dynamic, cv2.subtract(now, 12))
    peaks = cv2.bitwise_and(
        cv2.compare(motion, 8, cv2.CMP_GT),
        cv2.compare(motion, cv2.dilate(motion, KERNEL), cv2.CMP_EQ),
    )
    locations = cv2.findNonZero(peaks)
    result = np.zeros((TOP, 6), dtype=np.float32)
    if locations is None:
        return result
    x, y = locations[:, 0].T
    strength = motion[y, x]
    pick = np.argsort(-strength.astype("i2"), kind="stable")[:TOP]
    x, y = x[pick], y[pick]
    r = result[: len(x)]
    r[:, 0], r[:, 1] = x, y
    r[:, 2], r[:, 3] = strength[pick], now[y, x]
    r[:, 4], r[:, 5] = prev[y, x], after[y, x]
    return result


def net_center(accum, count):
    area = cv2.boxFilter(accum / max(count, 1), -1, (17, 5))
    yy, xx = np.mgrid[:H, :W]
    mask = np.exp(-0.5 * (((xx - W / 2) / 56) ** 2 + ((yy - H * 0.65) / 31) ** 2))
    salience = area * mask
    y, x = np.unravel_index(salience.argmax(), salience.shape)
    return float(x), float(y), float(salience[y, x])


def extract(original, expected):
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-threads",
        "2",
        "-i",
        str(original),
        "-an",
        "-map",
        "0:v:0",
        "-filter_threads",
        "1",
        "-vf",
        f"setpts=PTS-STARTPTS,fps={FPS}:round=near,scale={2 * W}:{2 * H}:flags=bilinear",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    out = np.empty((expected + 2, TOP, 6), "f4")
    prior = current = None
    n = 0
    centers, accum = [], np.zeros((H, W), "f4")
    period = FPS * 12
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as ff:
        try:
            while block := ff.stdout.read(FRAME * 16):
                if len(block) % FRAME:
                    raise ValueError("Truncated chroma data")
                for frame in np.frombuffer(block, np.uint8).reshape(-1, FRAME):
                    after = color(frame)
                    if current is None:
                        prior = current = after
                        continue
                    out[n] = candidates(prior, current, after)
                    accum += cv2.subtract(current, 23)
                    n += 1
                    if n % period == 0:
                        centers.append(net_center(accum, period))
                        accum.fill(0)
                    prior, current = current, after
            if ff.wait() or current is None:
                raise ValueError(f"Video decode failed on {original.name}")
        except BaseException:
            ff.kill()
            raise
    out[n] = candidates(prior, current, current)
    accum += cv2.subtract(current, 23)
    n += 1
    centers.append(net_center(accum, n % period or period))
    if abs(n - expected) > 1:
        raise ValueError(f"{n} images for {expected} ticks")
    if n < expected:
        out[n] = out[n - 1]
    return out[:expected].astype("u2"), np.array(centers, "f4")


def cache(row, folder):
    sid = row["source_id"]
    path = Path(row["source_path"])
    start = time.perf_counter()
    if Path(sid).name != sid or sha256(path) != row["source_sha256"]:
        raise ValueError("Expected verified media")
    target = folder / (sid + ".npz")
    info = dict(
        version=VERSION,
        source_id=sid,
        source_sha256=row["source_sha256"],
        fps=FPS,
        implementation=sha256(__file__),
    )
    if target.exists():
        with np.load(target, allow_pickle=False) as f:
            meta = json.loads(str(f["metadata"]))
            if any(meta[k] != v for k, v in info.items()):
                raise ValueError("Stale ball features")
        print("reuse", sid, flush=True)
        return
    video = first_stream(probe(path), "video")
    duration = float(video["duration"])
    expected = math.ceil(FPS * duration - 1e-7)
    points, centers = extract(path, expected)
    info.update(duration=duration, frames=expected)
    tmp = target.with_suffix(f".{uuid.uuid4().hex}.partial")
    with tmp.open("xb") as fp:
        np.savez_compressed(
            fp, candidates=points, anchors=centers, metadata=json.dumps(info)
        )
    os.replace(tmp, target)
    print(
        json.dumps(
            dict(
                source_id=sid,
                frames=expected,
                seconds=round(time.perf_counter() - start, 3),
                cache_sha256=sha256(target),
                bytes=target.stat().st_size,
            )
        ),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("manifest", type=Path, nargs="+")
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--only", nargs="+")
    args = p.parse_args()
    cv2.setNumThreads(1)
    args.destination.mkdir(parents=True, exist_ok=True)
    rows = [
        g
        for ref in args.manifest
        for g in read_json(ref)["games"]
        if not args.only or g["source_id"] in args.only
    ]
    if not rows or len({r["source_id"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct sources")
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda g: cache(g, args.destination), rows))


if __name__ == "__main__":
    main()
