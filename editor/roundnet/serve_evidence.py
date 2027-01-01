"""Source-only features for serve localization and editing. No event or score inputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


HZ = 10
PEOPLE = 5
FORMAT = "serve-evidence/pose26m-motion10-audio100-v1"


def relative(x, floor=1e-3, axis=0):
    """Normalize against this recording's background, independently for each channel."""
    p25, mid, p75 = np.percentile(x, [25, 50, 75], axis=axis, keepdims=True).astype("f4")
    return np.clip((x - mid) / np.maximum((p75 - p25) * 0.75, floor), -5, 7)


def shift(x, by):
    return x[np.clip(np.arange(len(x)) + by, 0, len(x) - 1)]


def running(x, radius):
    padded = np.pad(x, ((radius, radius), (0, 0)), mode="edge")
    cumulative = np.cumsum(np.pad(padded, ((1, 0), (0, 0))), axis=0, dtype="f8")
    length = 2 * radius + 1
    return ((cumulative[length:] - cumulative[:-length]) / length).astype("f4")


def sound_features(sound):
    """Retain fast transients as well as the slower noise floor and frequency profile."""
    levels = sound.astype("f4")
    if len(levels) % 10 or levels.shape[1] != 34:
        raise ValueError("Expected ten spectral frames per 100 ms")
    bands = np.column_stack([levels[:, :32].reshape(-1, 16, 2).mean(-1), levels[:, 32:]])
    energy = relative(bands, floor=3.0)
    attack = (bands - (shift(bands, -2) + shift(bands, -4)) * 0.5) / 10
    decay = (bands - (shift(bands, 2) + shift(bands, 4)) * 0.5) / 10
    bins = energy.reshape(-1, 10, 18)
    sustained = bins.mean(1)
    peaks = bins.max(1)
    onsets = attack.reshape(-1, 10, 18).max(1)
    sharp = np.minimum(attack, decay).reshape(-1, 10, 18).max(1)
    pulses = np.column_stack([energy[:, a:b].mean(1) for a, b in [(1, 6), (6, 12), (12, 16)]])
    pulses = pulses.reshape(-1, 10, 3)
    values = np.column_stack(
        [
            sustained,
            peaks,
            peaks - running(sustained, 7),
            onsets,
            sharp,
            pulses.std(axis=1),
            np.max(pulses, 1) - np.min(pulses, 1),
        ]
    )
    return np.clip(values, -6, 8)


def motion_features(motion):
    values = []
    for z in motion.astype("f4").transpose(1, 0, 2, 3):
        # Whole field, near court, and center. Pool over the horizontal reflection.
        y = np.log1p(z * 100)
        for crop in (y, y[:, 3:9, 2:16], y[:, 4:8, 5:13]):
            flat = crop.reshape(len(z), -1)
            high = np.partition(flat, -6, axis=1)[:, -6:]
            values.extend([high.max(1), high.mean(1), flat.mean(1), flat.std(1)])
        core = y[:, 2:, 1:-1].reshape(len(z), 4, 2, 4, 4).mean((2, 4))
        values.extend([*core.mean(2).T, *core.max(2).T, *core.max(1).T])
    signals = np.column_stack(values)
    return np.column_stack([relative(signals, 0.14), relative(signals - running(signals, 7), 0.1)])


def lengths(x):
    return np.sqrt(np.maximum(0, (x * x).sum(-1)))


def player_features(pose):
    """Extract local limb movement without assuming player identity or side of court."""
    det = pose.astype("f4")
    left, top, right, bottom, score = det[:, :, :5].transpose(2, 0, 1)
    height = np.maximum(bottom - top, 1)
    size = np.maximum(height, 0.75 * (right - left))
    center = np.stack([left + right, top + bottom], -1) * 0.5
    # Rank the players within view, downweight tiny people and partial detections.
    rank = size * np.clip(score / 0.22, 0, 1) ** 0.45
    rank *= np.clip(0.6 + ((bottom - 175) / 170), 0.32, 1.2)
    valid = (score > 0.015) & (height > 26) & (right - left > 7)
    rank *= valid
    order = np.argsort(-rank, axis=1)
    chosen = order[:, :PEOPLE]

    def take(a):
        return a[np.arange(len(a))[:, None], chosen]

    c, h, w, conf = take(center), take(height), take(right - left), take(score)
    scale = np.maximum(take(size), 40)
    visible = take(valid).astype("f4")
    key = det[:, :, 6:].reshape(len(det), -1, 17, 3)
    xy = key[:, :, :, :2]
    # Use only limbs, torso and ankles. Pose features carry no face embeddings.
    p = take(xy)[:, :, 5:]
    left_limb, right_limb = p[:, :, ::2], p[:, :, 1::2]
    axis = (left_limb + right_limb) / 2
    torso = axis[:, :, 0] - axis[:, :, 3]
    values = [
        np.clip(conf, 0, 1),
        h / 115,
        w / 85,
        w / scale,
        (c[:, :, 1] - 180) / 70,
        abs(c[:, :, 0] - 288) / 200,
        abs(torso[:, :, 0]) / scale * 4,
        -torso[:, :, 1] / scale * 3,
    ]
    for j in (0, 1, 2, 3, 4, 5):
        values.extend(
            [
                abs(left_limb[:, :, j, 0] - right_limb[:, :, j, 0]) / scale * 2,
                abs(left_limb[:, :, j, 1] - right_limb[:, :, j, 1]) / scale * 3,
            ]
        )
    for a, b in ((2, 0), (2, 3), (4, 3), (5, 3)):
        d = p[:, :, 2 * a : 2 * a + 2] - axis[:, :, b : b + 1]
        values.extend(
            [np.max(abs(d[:, :, :, 0]), axis=-1) / scale * 3, -np.min(d[:, :, :, 1], axis=-1) / scale * 3]
        )
    for lag in (-2, 2, -5, 5):
        # Associate a player only over this short interval. Large jumps or
        # missing people reduce confidence instead of connecting distant tracks.
        cc = shift(center, lag)
        cost = lengths(c[:, :, None, :] - cc[:, None, :, :]) / scale[:, :, None]
        cost += 0.38 * abs(np.log(scale[:, :, None] / np.maximum(shift(size, lag)[:, None, :], 25)))
        cost += (~shift(valid, lag))[:, None, :] * 10
        match = np.argmin(cost, -1)
        rows = np.arange(len(c))[:, None]
        q = shift(xy, lag)[rows, match, 5:]
        diff = (q - p) / scale[:, :, None, None]
        ok = np.min(cost, axis=-1) < (0.72 if abs(lag) == 2 else 1.0)
        translation = diff[:, :, 6:8].mean(axis=2)
        residual = lengths(diff - translation[:, :, None, :])
        speed = lengths(diff)
        values.extend(
            [
                ok,
                ok * lengths(translation) * 5,
                ok * speed[:, :, :2].mean(-1) * 5,
                ok * residual[:, :, 4:6].max(-1) * 4,
                ok * speed[:, :, 4:6].max(-1) * 4,
                ok * speed[:, :, 10:].max(-1) * 5,
                ok * abs(translation[:, :, 1]) * 6,
                ok * residual[:, :, 0:2].max(-1) * 5,
                ok * residual[:, :, 2:4].max(-1) * 4,
            ]
        )
    individual = np.clip(np.stack(values, axis=2), -3, 4) * visible[:, :, None]
    # Counts and formation statistics provide a court-level view of simultaneous reactions.
    sorted_h = np.sort(h * visible, axis=1)[:, ::-1]
    feet = np.stack([c[:, :, 0], take(bottom)], axis=-1)
    distance = lengths(feet - np.array([288.0, 204.0], "f4")) / scale
    formation = np.column_stack(
        [
            visible.sum(-1),
            sorted_h / 100,
            np.sort(np.where(visible, distance, 3), axis=1),
            (visible * (c[:, :, 0] < 288)).sum(-1),
            (visible * (c[:, :, 0] > 288)).sum(-1),
        ]
    )
    summary = np.column_stack([formation, individual.max(1), individual.sum(1) / 4])
    return np.column_stack([relative(summary, 0.16), individual.reshape(len(c), -1)]).astype("f4")


def load_evidence(path, row):
    with np.load(Path(path), allow_pickle=False) as file:
        m = json.loads(str(file["metadata"]))
        if (m["source_sha256"], m["source_id"], m["version"], m["fps"]) != (
            row["source_sha256"],
            row["source_id"],
            FORMAT,
            HZ,
        ):
            raise ValueError("Mismatched source or evidence format")
        x = {
            name: fn(file[k])
            for name, k, fn in (
                ("sound", "audio", sound_features),
                ("motion", "motion", motion_features),
                ("pose", "pose", player_features),
            )
        }
    if any(len(z) != m["frames"] or not np.isfinite(z).all() for z in x.values()):
        raise ValueError("Invalid features")
    return m, x
