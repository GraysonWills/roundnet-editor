"""Motion evidence for a small, fast ball. No calibrated court or event clock needed."""

from __future__ import annotations

import json

import numpy as np

from roundnet.serve_evidence import relative, shift

FORMAT = "yellow-motion-yuv420-30-v1"


def anchor(centers, n):
    """Use the persistent bright rim when plausible, otherwise a broad center prior."""
    if centers.ndim != 2 or centers.shape[1] != 3 or not len(centers):
        raise ValueError("Invalid anchor clock")
    valid = (
        (np.abs(centers[:, 0] - 160) < 85)
        & (centers[:, 1] > 66)
        & (centers[:, 1] < 166)
        & (centers[:, 2] > 2.5)
    )
    if valid.sum() >= max(1, len(centers) * 0.15):
        typical = np.median(centers[valid, :2], axis=0)
        reliable = valid & (np.linalg.norm(centers[:, :2] - typical, axis=1) <= 24)
    else:
        typical = np.array([160, 115], "f4")
        reliable = np.zeros(len(centers), bool)
    coords = np.where(reliable[:, None], centers[:, :2], typical)
    # The last 30 Hz image can be a repeated partial tick if a video
    # duration was rounded up by the container. No other gaps are valid.
    if not (n - 1 <= len(coords) * 360 <= n + 360):
        raise ValueError("Incomplete anchor clock")
    return coords[np.minimum(np.arange(n) // 360, len(coords) - 1)].astype("f4")


def triple(x, y, confidence, dx, dy, lag):
    """A smooth three-frame track suppresses flicker, spectators and other courts.

    For each middle point, score all older/newer candidate pairs. Project the
    local path toward the net in both directions. Allow rim misses and soft tosses.
    """

    def delta(z, k):
        return (shift(z, k)[:, None, :] - z[:, :, None]) / k

    vx, vy = delta(x, -lag), delta(y, -lag)
    wx, wy = delta(x, lag), delta(y, lag)
    error = (vx[..., None] - wx[:, :, None, :]) ** 2 + (
        vy[..., None] - wy[:, :, None, :]
    ) ** 2
    # Tolerance grows with the speed. Multiplication by confidence makes any
    # path through an empty slot or an end-of-file padding slot impossible.
    speed2 = (vx * vx + vy * vy + 0.1)[..., None]
    q = (
        shift(confidence, -lag)[:, None, :, None]
        * shift(confidence, lag)[:, None, None, :]
    )
    quality = q / (1 + error / (2.7 + 0.085 * speed2))
    quality *= np.minimum(speed2 / 3.0, 1.0) * np.minimum(850.0 / speed2, 1.0)
    n, p = x.shape
    index = quality.reshape(n, p, -1).argmax(axis=2)
    ii, jj = np.indices((n, p))
    a, b = index // p, index % p
    cred = confidence * np.sqrt(quality[ii, jj, a, b])
    cred[:lag] = cred[-lag:] = 0
    ux = (vx[ii, jj, a] + wx[ii, jj, b]) * 0.5
    uy = (vy[ii, jj, a] + wy[ii, jj, b]) * 0.5
    magnitude = np.sqrt(ux**2 + uy**2 + 0.001)
    direction = -(ux * dx + uy * dy) / magnitude
    dt = direction / magnitude
    miss = np.abs(dx * uy - dy * ux) / magnitude
    fast = cred * np.clip((magnitude - 1.5) / 6, 0, 1)
    court = 1 / (1 + (miss / 21) ** 2)
    target = court * np.clip(1.8 - np.abs(dt) / 6, 0, 1)
    return [
        cred,
        fast,
        fast * np.clip(magnitude / 16, 0, 1),
        fast * (uy > 0),
        fast * (uy < 0),
        fast * target,
        fast * target * (dt > 0),
        fast * target * (dt < 0),
        cred * court * (np.abs(dt) <= 2),
        cred * np.clip((5 - magnitude) / 4, 0, 1),
        fast * (dy < -32),
        fast * (dy >= -32),
        fast * court * (dt > 2) * (dt < 8),
    ]


def ball_features(points, centers, frames, block=1920):
    """Return features at 10 Hz in the same half-open bins as pose, motion and audio."""
    n = len(points)
    if points.shape[1:] != (8, 6) or abs(n - 3 * frames) > 2 or block < 4 or n < 7:
        raise ValueError("Invalid candidate clock")
    net = anchor(centers, n)
    if len(net) != n or not np.isfinite(points).all() or not np.isfinite(net).all():
        raise ValueError("Incomplete flight data")
    pieces = []
    for first in range(0, n, block):
        left, right = max(first - 2, 0), min(first + block + 2, n)
        x, y, pulse, strength, prev, after = (
            points[left:right].astype("f4").transpose(2, 0, 1)
        )
        dx = x - net[left:right, 0:1]
        dy = y - net[left:right, 1:2]
        confidence = np.minimum(pulse / 26, 1.0) * np.minimum(strength / 39, 1.0)
        confidence *= 1 / (1 + (dx / 111) ** 4 + (dy / 96) ** 4)
        radius = (dx / 31) ** 2 + (dy / 21) ** 2
        localized = confidence / (1 + radius)
        close = confidence * np.clip(1 - np.minimum(prev, after) / 31, 0, 1)
        parts = [
            confidence,
            localized,
            close,
            confidence * (dy < -29),
            confidence * (dy > 1),
            confidence * (np.abs(dx) < 40),
            confidence * (np.abs(dx) > 60),
            confidence * (radius < 0.45),
        ]
        for lag in (1, 2):
            parts.extend(triple(x, y, confidence, dx, dy, lag))
        a = np.column_stack([arr.max(axis=1) for arr in parts])
        pieces.append(a[first - left : min(n, first + block) - left])
    z = np.concatenate(pieces, axis=0)
    z = np.pad(z, ((0, 3 * frames - n), (0, 0))) if n < 3 * frames else z[: 3 * frames]
    bins = z.reshape(frames, 3, -1)
    features = np.column_stack([bins.max(1), bins.mean(1)])
    return np.column_stack(
        [features * 3.0, relative(features[:, : bins.shape[2]], 0.15)]
    ).astype("f4")


def load(path, row, frames):
    with np.load(path, allow_pickle=False) as f:
        m = json.loads(str(f["metadata"]))
        if (m["source_sha256"], m["source_id"], m["version"], m["fps"]) != (
            row["source_sha256"],
            row["source_id"],
            FORMAT,
            30,
        ):
            raise ValueError("Wrong ball cache")
        if len(f["candidates"]) != m["frames"]:
            raise ValueError("Short ball cache")
        return ball_features(f["candidates"], f["anchors"], frames)
