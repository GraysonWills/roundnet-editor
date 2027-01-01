"""Cache audiovisual evidence on a common clock without reading any cuts or scores."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time
import uuid

import numpy as np
import torch
from torch.nn import functional as F

from roundnet.intervals import sha256, read_json
from roundnet.media import first_stream, probe


VERSION = "serve-evidence/pose26m-motion10-audio100-v1"
POSE_SHA = "2fbf16367022256a226035695c5c389384c6706e8bb8ab8fcd0e7976f05443c4"
FPS, SR, WIDTH, HEIGHT = 10, 24000, 576, 320


def decoder(path):
    return ["ffmpeg", "-v", "error", "-nostdin", "-xerror", "-threads", "3", "-i", str(path)]


def audio(path, n, stream, origin):
    """20 ms Hann-window log energy and peaks every 10 ms, on the video clock."""
    if stream is None:
        return np.zeros((10 * n, 34), dtype="f2"), 0
    samples = subprocess.check_output(
        decoder(path)
        + [
            "-vn",
            "-map",
            f"0:{stream['index']}",
            "-af",
            "aresample=async=1",
            "-ac",
            "1",
            "-ar",
            str(SR),
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    x = np.frombuffer(samples, "<f4")
    offset = round(SR * (float(stream.get("start_time", 0)) - origin))
    x = x[max(0, -offset) :]
    length = min(n * (SR // FPS), len(x) + max(0, offset))
    x = np.pad(x, (max(0, offset), max(0, n * (SR // FPS) - length) + 240))
    # Each 20 ms window is centered on the midpoint of its 10 ms interval.
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, (120, 0)), 480)[::240][: n * 10]
    data = np.empty((n * 10, 34), dtype="f4")
    hann = np.hanning(480).astype("f4")
    # Finer frequency spacing below 2 kHz, broad bands for short high-frequency clicks.
    indices = np.unique(np.rint(np.geomspace(1, 257, 105)).astype(int))
    bounds = indices[np.round(np.linspace(0, len(indices) - 1, 33)).astype(int)]
    for i in range(0, len(windows), 4096):
        batch = windows[i : i + 4096]
        spectrum = np.abs(np.fft.rfft(batch * hann, n=512)) ** 2
        bands = np.add.reduceat(spectrum, bounds[:-1], axis=1) / np.diff(bounds)
        data[i : i + len(batch), :32] = 10 * np.log10(1e-11 + bands)
        data[i : i + len(batch), 32] = 20 * np.log10(1e-6 + np.max(abs(batch), axis=1))
        data[i : i + len(batch), 33] = 10 * np.log10(1e-12 + np.mean(batch * batch, axis=1))
    return data.astype("f2"), length


def encoder(path, device):
    if sha256(path) != POSE_SHA:
        raise ValueError("Unexpected frozen COCO pose weights")
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    from ultralytics import YOLO, settings

    settings.update({"sync": False})
    model = YOLO(str(path)).model.eval().fuse(verbose=False)
    model = model.requires_grad_(False).to(device)
    return model.half() if device == "cuda" else model.float()


@torch.inference_mode()
def visual(path, n, model, device, batch, scale):
    w, h = WIDTH * scale, HEIGHT * scale
    cmd = decoder(path) + [
        "-an",
        "-map",
        "0:v:0",
        "-filter_threads",
        "1",
        "-vf",
        f"setpts=PTS-STARTPTS,fps={FPS}:round=near,scale={w}:{h}:flags=bilinear",
        "-pix_fmt",
        "rgb24",
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    pose, motion = [], []
    prev = None
    size = h * w * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as ff:
        while raw := ff.stdout.read(batch * size):
            if len(raw) % size:
                raise ValueError("Incomplete input frame")
            rgb = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
            im = torch.from_numpy(rgb.copy()).to(device).permute(0, 3, 1, 2)
            im = (im.half() if device == "cuda" else im.float()) / 255
            detect = model(im)[0]
            if detect.ndim != 3 or detect.shape[2] != 57:
                raise ValueError("Expected end-to-end person detections with 17 COCO keypoints")
            # Preserve the largest confident players even when another court is in view.
            det = detect.float()
            height = (det[:, :, 3] - det[:, :, 1]).clamp_min(0) / h
            quality = det[:, :, 4] * height.sqrt()
            idx = quality.topk(16, dim=1).indices
            top = det.gather(1, idx[:, :, None].expand(-1, -1, 57))
            if scale > 1:
                top[:, :, :4] /= scale
                top[:, :, 6::3] /= scale
                top[:, :, 7::3] /= scale
            pose.append(top.half().cpu().numpy())
            gray = F.avg_pool2d(im.float().mean(1, keepdim=True), 4 * scale)
            prior = torch.cat([gray[:1] if prev is None else prev, gray[:-1]], dim=0)
            diff = gray - prior
            diff = (diff - diff.mean((2, 3), keepdim=True)).abs()
            prev = gray[-1:].clone()
            tiles = torch.cat([F.avg_pool2d(diff, 8), F.avg_pool2d((diff > 0.11).float(), 8)], dim=1)
            motion.append(tiles.half().cpu().numpy())
        if ff.wait():
            raise RuntimeError("Video decoding failed")
    pose, motion = np.concatenate(pose), np.concatenate(motion)
    if not len(pose) or abs(len(pose) - n) > 1:
        raise ValueError(f"Decoded {len(pose)} images, expected {n}")
    return tuple(np.concatenate([z, z[-1:]])[:n] for z in (pose, motion))


def extract(row, destination, model, device, batch, scale):
    start = time.perf_counter()
    sid, path = row["source_id"], Path(row["source_path"])
    if Path(sid).name != sid or sha256(path) != row["source_sha256"]:
        raise ValueError(f"Unexpected original for {sid}")
    out = destination / (sid + ".npz")
    if out.is_file():
        with np.load(out, allow_pickle=False) as data:
            m = json.loads(str(data["metadata"]))
            if (m["version"], m["source_sha256"], m["weights_sha256"], m.get("scale", 1)) != (
                VERSION,
                row["source_sha256"],
                POSE_SHA,
                scale,
            ):
                raise ValueError(f"Conflicting cache for {sid}")
        print("reused", sid, flush=True)
        return
    info = probe(path)
    video, sound = (first_stream(info, kind) for kind in ("video", "audio"))
    duration = float(video["duration"])
    n = math.ceil(duration * FPS - 1e-7)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print("encoding", sid, n, "frames", flush=True)
    audio_data, samples = audio(path, n, sound, float(video.get("start_time", 0)))
    poses, motion = visual(path, n, model, device, batch, scale)
    if not all(np.isfinite(z).all() for z in (audio_data, poses, motion)):
        raise ValueError(f"Invalid evidence in {sid}")
    metadata = dict(
        source_id=sid,
        source_sha256=row["source_sha256"],
        duration=duration,
        version=VERSION,
        fps=FPS,
        audio_hz=100,
        audio_samples=samples,
        sample_rate=SR,
        width=WIDTH,
        height=HEIGHT,
        scale=scale,
        weights_sha256=POSE_SHA,
        device=device,
        frames=n,
    )
    temp = out.with_suffix("." + uuid.uuid4().hex + ".partial")
    with temp.open("wb") as f:
        np.savez_compressed(f, audio=audio_data, pose=poses, motion=motion, metadata=json.dumps(metadata))
    os.replace(temp, out)
    print(
        json.dumps(
            dict(
                **metadata,
                elapsed=round(time.perf_counter() - start, 3),
                peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
                bytes=out.stat().st_size,
                cache_sha256=sha256(out),
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("../weights/yolo26m-pose.pt"))
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--scale", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = encoder(args.weights, device)
    for row in read_json(args.manifest)["games"]:
        extract(row, args.cache, model, device, args.batch, args.scale)


if __name__ == "__main__":
    main()
