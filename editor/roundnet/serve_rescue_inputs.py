"""Independent audiovisual inputs for checking faint strokes from the frozen cache.

Everyone is represented with the same limb features, anonymous within a frame.
Short-range matches carry only distances and changes of position.
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .intervals import sha256
from . import serve_evidence as base

PEOPLE = 5
SPECTRUM = 24
SCALES = {1: "features", 2: "detailed"}
POSE = "2fbf16367022256a226035695c5c389384c6706e8bb8ab8fcd0e7976f05443c4"
VERSION = "limbs-and-attacks-1"


def fine_sound(sound):
    """Keep 10 ms bins, including simultaneous attacks across spectral bands."""
    a = np.asarray(sound, dtype="f4")
    if a.ndim != 2 or a.shape[1] != 34 or not len(a) or len(a) % 10:
        raise ValueError("Expected 100 Hz spectra")
    b = np.column_stack([a[:, :32].reshape(-1, 16, 2).mean(-1), a[:, 32:]])
    relative = base.relative(b, 3.0)
    # 4 band groups, plus broadband rise and high band shape.
    group = b[:, :16].reshape(-1, 4, 4).mean(-1)
    broad = np.column_stack([group, b[:, 16], group[:, 3] - group[:, 1]])
    prior = 0.5 * (base.shift(broad, -2) + base.shift(broad, -6))
    on = (broad - prior) / 9.0
    return (
        np.clip(np.column_stack([relative, on]), -6.0, 8.0)
        .reshape(-1, 10 * SPECTRUM)
        .astype("f4")
    )


def norm(x):
    return np.sqrt(np.maximum(0, np.sum(x * x, axis=-1)))


def actors(pose):
    """Anonymous short-range wrist, shoulder, foot and anchoring evidence."""
    p = np.asarray(pose, dtype="f4")
    if p.ndim != 3 or p.shape[1:] != (16, 57) or not len(p):
        raise ValueError("Unexpected pose detections")
    x, y, u, v, score = p[:, :, :5].transpose(2, 0, 1)
    h, w = (v - y).clip(1), (u - x).clip(1)
    scale = np.maximum(np.maximum(h, w * 0.82), 34)
    ok = (score > 0.015) & (w > 7) & (h > 26)
    weighted = (
        ok * scale * (score / 0.24).clip(0, 1) ** 0.45 * ((v - 86) / 157).clip(0.3, 1.2)
    )
    keep = np.argsort(-weighted, axis=1)[:, :PEOPLE]
    t = np.arange(len(p))[:, None]

    def take(a):
        return a[t, keep]

    points = p[:, :, 6:].reshape(len(p), 16, 17, 3)[:, :, 5:]
    coords = points[:, :, :, :2]
    hips = coords[:, :, 6:8].mean(2)
    neck = coords[:, :, :2].mean(2)
    mid = (hips + neck) * 0.5
    middle = take(mid)
    size = take(scale)
    visible = take(ok)
    key = take(coords)
    shoulder, hip, foot = take(neck), take(hips), key[:, :, 10:].mean(2)
    side = np.where(hip[:, :, 0:1] < 288, 1.0, -1.0).astype("f4")
    flip = np.concatenate([side, np.ones_like(side)], 2) / size[:, :, None]

    def vector(a):
        return np.clip(a * flip, -1.4, 1.4) * 2.5

    # The two hands are ranked by reach, never by a persistent identity.
    joint = take(points[:, :, :, 2])
    arm = key[:, :, 4:6] - shoulder[:, :, None]
    choice = norm(arm)[:, :, 0] >= norm(arm)[:, :, 1]

    def select(pair, first=True):
        return np.where(
            (choice if first else ~choice)[:, :, None], pair[:, :, 0], pair[:, :, 1]
        )

    far, near = select(arm), select(arm, False)
    stand = key[:, :, 10] - key[:, :, 11]
    spans = norm(key[:, :, 4] - key[:, :, 5]) / size
    view = [
        take(score),
        size / 120,
        take(w) / size,
        take(v) / 260,
        abs(hip[:, :, 0] - 288) / 202,
        (hip[:, :, 1] - 180) / 80,
        joint[:, :, 4:6].max(2),
        joint[:, :, 4:6].min(2),
        joint[:, :, 10:].mean(2),
        *np.moveaxis(vector(shoulder - hip), 2, 0),
        *np.moveaxis(vector(foot - hip), 2, 0),
        *np.moveaxis(vector(far), 2, 0),
        *np.moveaxis(vector(near), 2, 0),
        *np.moveaxis(vector(select(key[:, :, 2:4]) - shoulder), 2, 0),
        *np.moveaxis(vector(select(key[:, :, 2:4], False) - shoulder), 2, 0),
        *np.moveaxis(np.abs(vector(stand)), 2, 0),
        spans * 2,
        norm(key[:, :, 0] - key[:, :, 1]) / size * 3,
        np.min(key[:, :, 8:10, 1] - hip[:, :, None, 1], 2) / size * 3,
    ]
    for lag in (-9, -4, -1, 1, 4, 9):
        r = (t + lag).clip(0, len(p) - 1)
        # Nearest compatible torso in the other frame. Ignore ambiguous jumps.
        delta = middle[:, :, None, :] - mid[r[:, 0], None, :, :]
        cost = norm(delta) / size[:, :, None] + 0.45 * np.abs(
            np.log(scale[r[:, 0], None, :] / size[:, :, None])
        )
        cost += ~ok[r[:, 0], None, :] * 10.0
        j = np.argmin(cost, axis=2)
        valid = np.take_along_axis(cost, j[:, :, None], 2)[:, :, 0] < (
            0.48 + 0.065 * abs(lag)
        )
        diff = (coords[r, j] - key) / size[:, :, None, None]
        body = diff[:, :, 6:8].mean(2)
        reach = diff[:, :, 4:6] - body[:, :, None]
        gain = valid * (5.0 if abs(lag) == 1 else 3.0 if abs(lag) == 4 else 2.2)
        view.extend(
            [
                valid,
                gain * norm(body),
                gain * body[:, :, 0] * side[:, :, 0],
                gain * body[:, :, 1],
                gain * norm(reach).max(2),
                gain * norm(diff[:, :, 4:6]).max(2),
                gain * norm(diff[:, :, 10:]).max(2),
                gain * norm(diff[:, :, 0:2] - body[:, :, None]).max(2),
                gain * norm(diff[:, :, 2:4] - body[:, :, None]).max(2),
                gain * select(reach)[:, :, 0] * side[:, :, 0],
                gain * select(reach)[:, :, 1],
            ]
        )
    out = np.stack(view, axis=2) * visible[:, :, None]
    return np.clip(out, -4, 4).astype("f4")


def scene(motion, people):
    valid = people[:, :, 0] > 0
    # Include still receivers as well as the fastest moving player.
    occupancy = np.column_stack(
        [valid.sum(1) / 4, np.sort(people[:, :, 1], 1), np.sort(people[:, :, 4], 1)]
    )
    summary = people[:, :, 26:].reshape(len(people), PEOPLE, 6, -1)
    rate = summary[:, :, (1, 4), 1].mean(2)
    swing = summary[:, :, (1, 4), 4].mean(2)
    signals = np.column_stack(
        [occupancy, np.sort(rate, axis=1), np.sort(swing, axis=1)]
    )
    return (
        np.column_stack(
            [base.motion_features(motion), signals, base.relative(signals, 0.16)]
        )
        .clip(-5.0, 6.0)
        .astype("f4")
    )


def features(path, row, scale):
    if set(row) != {"source_id", "source_sha256"} or scale not in SCALES:
        raise ValueError("Identity and scale only")
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        identity = {
            **row,
            "version": base.FORMAT,
            "fps": 10,
            "audio_hz": 100,
            "width": 576,
            "height": 320,
            "weights_sha256": POSE,
        }
        if (
            any(meta[k] != v for k, v in identity.items())
            or meta.get("scale", 1) != scale
            or meta.get("control") is not None
        ):
            raise ValueError("Wrong evidence cache")
        players = actors(z["pose"])
        area = scene(z["motion"], players)
        sound = fine_sound(z["audio"])
    n = meta["frames"]
    if not len(players) == len(area) == len(sound) == n:
        raise ValueError("Different clocks")
    x = np.column_stack([sound, area, players.reshape(n, -1)])
    if not np.isfinite(x).all():
        raise ValueError("Invalid rescue evidence")
    dimensions = [sound.shape[1], area.shape[1], players.shape[2]]
    return x, dimensions, meta


def version():
    return {Path(p).name: sha256(p) for p in (__file__, base.__file__)}


def prepare(cache, row, scale):
    sid = row["source_id"]
    if not sid or Path(sid).name != sid or "/" in sid or "\\" in sid:
        raise ValueError("Invalid source")
    path = Path(cache) / SCALES[scale] / (sid + ".npz")
    values, dims, metadata = features(path, row, scale)
    return values.astype("f2"), dict(
        source=row,
        scale=scale,
        cache=sha256(path),
        dimensions=dims,
        frames=len(values),
        duration=metadata["duration"],
        version=VERSION,
        code=version(),
    )
