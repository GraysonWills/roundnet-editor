"""Compare pre-serve formations without player names, event markers or face features."""

from __future__ import annotations

import numpy as np


def formation(pose, indices):
    """Per-proposal constellations on the 576 by 320 pose grid.

    The symmetric similarity below handles player order, partial detections
    and small time shifts between movements. No player tracking is required.
    """
    at = np.asarray(indices, dtype=int)
    if at.ndim != 1 or np.any((at < 0) | (at >= len(pose))):
        raise ValueError("Invalid proposal positions")
    if pose.ndim != 3 or pose.shape[2] != 57 or pose.shape[1] < 4:
        raise ValueError("Invalid pose input")
    out = []
    for offsets in (
        [-23, -20, -17, -14],
        [-11, -9, -7, -5],
        [-4, -2, 0, 2],
        [3, 5, 7, 9],
    ):
        # Sample four times instead of assigning fragile long tracks to people.
        boxes = pose[np.clip(at[:, None] + offsets, 0, len(pose) - 1)].astype("f4")
        left, t, r, b, s = boxes[:, :, :, :5].transpose(3, 0, 1, 2)
        h = np.maximum(b - t, 0.72 * (r - left))
        quality = (
            np.clip((h - 25) / 50, 0, 1)
            * np.clip(s / 0.32, 0, 1) ** 0.5
            * np.clip((b - 90) / 110, 0.05, 1)
        )
        order = np.argsort(-quality, axis=2)[:, :, :4]
        z = np.take_along_axis(boxes, order[..., None], axis=2)
        a = np.take_along_axis(quality, order, axis=2)
        size = np.maximum(40, np.take_along_axis(h, order, axis=2))
        limb = z[..., 6:].reshape(*z.shape[:3], 17, 3)[:, :, :, 5:, :2]
        mid = limb[:, :, :, 6:8].mean(axis=3)
        position = np.stack([(z[..., 0] + z[..., 2]) / 2, z[..., 3]], axis=-1)
        local = (limb - mid[..., None, :]) / size[..., None, None]
        out.append((position, size, a, np.clip(local, -1.2, 1.2)))
    return out


def compare(times, left, right):
    """Average across unordered players, comparing location then body configuration."""
    values = []
    for p, h, a, body in times:
        pos = p[left, :, :, None] - p[right, :, None, :]
        scale = (h[left, :, :, None] + h[right, :, None, :]) * 0.5
        dz = np.abs(h[left, :, :, None] - h[right, :, None, :]) / scale
        depth = (pos / scale[..., None]) ** 2
        d = depth[..., 0] + 1.4 * depth[..., 1] + 0.18 * dz**2
        # Use shoulder, elbow, wrist, hip, knee and ankle offsets.
        posture = ((body[left, :, :, None] - body[right, :, None, :]) ** 2).mean(
            (-1, -2)
        )
        wl = a[left, :, :, None]
        wr = a[right, :, None, :]

        def similarity(cost):
            k = np.exp(-cost) * np.minimum(wl, wr)
            overlap = k.max(axis=3).sum((1, 2)) + k.max(axis=2).sum((1, 2))
            return overlap / np.maximum(1, (wl + 0).sum((1, 2, 3)) + wr.sum((1, 2, 3)))

        values.extend(
            (similarity(10 * d), similarity(2 * d), similarity(3 * d + 32 * posture))
        )
    return np.column_stack(values)
