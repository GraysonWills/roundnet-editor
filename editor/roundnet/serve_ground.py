"""Local ground contact and return to standing from anonymous pose keypoints.

Both pose scales come from the same camera. A short chain may survive brief
occlusion but never crosses a source. No trained weights are changed here.
"""

from __future__ import annotations
import numpy as np
from scipy.ndimage import maximum_filter1d as widest, uniform_filter1d as average


def players(pose):
    """Measure the posture of the principal people, separately on each scale."""
    p = np.asarray(pose, dtype="f4")
    if p.ndim != 3 or p.shape[1:] != (16, 57) or not len(p) or not np.isfinite(p).all():
        raise ValueError("Invalid frozen pose sequence")
    x, y, u, v, score = p[:, :, :5].transpose(2, 0, 1)
    h, w = (v - y).clip(1), (u - x).clip(1)
    z = p[:, :, 6:].reshape(*x.shape, 17, 3)

    def mean(i):
        return z[:, :, i : i + 2, :2].mean(axis=2)

    neck, hip, knee, ankle = map(mean, (5, 11, 13, 15))
    middle = (hip + neck) / 2
    ax = middle[:, :, 0]
    # Normalize by the longer box edge, as height shrinks on a dive.
    scale = np.maximum(h, w * 0.83).clip(24)
    aspect = (w / h).clip(0, 3)
    known = (
        (score > 0.105) & (v > 125) & (scale > 31) & (w > 8) & (ax > -8) & (ax < 584)
    )
    depth = ((v - 100) / 115).clip(0.15, 1.4)
    importance = known * depth * scale * (score / 0.45).clip(0, 1) ** 0.4
    order = np.argsort(-importance, axis=1, kind="stable")[:, :6]
    # Hip height above ground and ankles separates a kneeling player
    # from a forward bend with feet planted. High width also catches crops.
    ground = (v - hip[:, :, 1]) / scale
    legs = (ankle[:, :, 1] - hip[:, :, 1]) / scale
    torso = (hip[:, :, 1] - neck[:, :, 1]) / scale
    thighs = (knee[:, :, 1] - hip[:, :, 1]) / scale
    hand = (v - z[:, :, 9:11, 1].max(2)) / scale
    tilt = np.abs(neck[:, :, 0] - hip[:, :, 0]) / scale
    spread = np.abs(z[:, :, 15, 0] - z[:, :, 16, 0]) / scale
    # Keep the body regions in camera coordinates until association.
    quality = (score / 0.38).clip(0, 1) * known
    prone = np.maximum((aspect - 0.78) * 1.12, (0.24 - ground) * 4).clip(0, 1)
    prone *= np.maximum((0.42 - ground) * 5, (0.28 - torso) * 5).clip(0.05, 1)
    seated = np.maximum((0.37 - legs) * 7, (0.39 - ground) * 6).clip(0, 1)
    seated *= np.maximum((0.46 - ground) * 6, (torso - 0.21) * 5).clip(0.05, 1)
    folded = ((aspect - 0.58) * 2.3).clip(0, 1) * np.maximum(
        (0.33 - torso) * 5, (0.27 - hand) * 5
    ).clip(0.02, 1)
    standing = np.minimum((legs - 0.23) * 6, (0.85 - aspect) * 3.5).clip(0, 1)
    signal = np.stack(
        [
            score,
            scale / 110,
            v / 260,
            aspect,
            ground,
            legs,
            torso,
            thighs,
            hand,
            tilt,
            spread,
            prone,
            seated,
            folded,
            standing,
        ],
        2,
    )
    signal = (signal.clip(-2, 3) * quality[:, :, None]).astype("f4")
    state = np.stack((ax, v, scale, score * known), 2)
    ii = np.arange(len(p))[:, None]
    return state[ii, order], signal[ii, order]


def associated(state, pose):
    """Track sustained falls by local compatibility, tolerating missed boxes."""
    n, m = state.shape[:2]
    x, y, size, score = state.transpose(2, 0, 1)
    prone, seated, folded = pose[:, :, 11:14].transpose(2, 0, 1)
    low = np.maximum.reduce((prone, seated, folded))
    # Require brief support for a dive, then accept less pronounced bends
    # at that location as the athlete gets back up.
    crouch = (pose[:, :, 3] > 0.79) | (
        (pose[:, :, 3] > 0.60) & (pose[:, :, 5] < 0.37) & (score > 0.35)
    )
    live = (score > 0.125) & ((low > 0.25) | crouch)
    seed = (score > 0.18) & ((prone > 0.38) | ((seated > 0.65) & (folded > 0.55)))
    level = np.zeros((n, m), dtype="i2")
    # Sparse only on frames with low detections. Bound time and space
    # between observations so another court cannot prolong a stoppage.
    for t in np.nonzero(live.any(1))[0]:
        k = np.nonzero(live[t])[0]
        lo = max(t - 5, 0)
        length = np.zeros(len(k), dtype="i2")
        if t > 0 and np.any(level[lo:t]):
            span = np.maximum(size[lo:t, None, :], size[t, k, None]).clip(42)
            dx = abs(x[lo:t, None, :] - x[t, k, None])
            dy = abs(y[lo:t, None, :] - y[t, k, None])
            lag = np.arange(t - lo, 0, -1, dtype="i2")[:, None, None]
            match = (dx < span * (0.65 + 0.05 * lag)) & (dy < span * 0.34 + 5)
            prev = level[lo:t, None, :]
            length = np.where(match & (prev > 0), prev + lag, 0).max((0, 2))
        level[t, k] = np.maximum(length, seed[t, k])
    age = level.max(axis=1)
    # Isolated mistakes and people continuously seated in the background
    # are common. Apply them only as features, never as perpetual holds.
    sustained = (age >= 3) & (age <= 86)
    incident = widest(sustained.astype("f4"), size=5)
    ongoing = widest(np.where(live, low, 0).max(1), size=5)
    return np.column_stack((incident, ongoing, (age.clip(0, 90) / 35).astype("f4")))


def summarize(pose):
    state, signals = players(pose)
    tracks = associated(state, signals)
    low = signals[:, :, 11:14].max(2)
    index = np.arange(len(low))
    worst = signals[index, np.argmax(low, 1)]
    maximum = signals.max(1)
    average_view = signals.mean(1)
    counts = np.column_stack(
        [(signals[:, :, k] > 0.5).sum(1) / 4 for k in (0, 11, 12, 13, 14)]
    )
    x = np.column_stack((tracks, worst, maximum, average_view, counts))
    if x.shape != (len(pose), 53) or not np.isfinite(x).all():
        raise ValueError("Bad posture features")
    return x.astype("f4")


def episodes(a, b):
    """Propose short recovery intervals without using a cut or contact."""
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 53 or not len(a):
        raise ValueError("Expected two posture views")
    both = np.maximum(a, b)
    alarm = both[:, 0]
    early = both[:, 2] < 2.49
    sustained = (average(alarm, 5, mode="nearest") > 0.43) & early
    begins = np.flatnonzero(sustained & ~np.r_[False, sustained[:-1]])
    ends = np.flatnonzero(sustained & ~np.r_[sustained[1:], False]) + 1
    output = []
    for lo, hi in zip(begins, ends, strict=True):
        width = hi - lo
        if width < 5:
            continue
        s = max(0, int(lo) - 5)
        # A static bent spectator has no fresh fall. A sustained recovery
        # gets more settling time than one low step.
        strength = float(np.max(both[s:hi, 3 + 11]))
        if lo > 0 and (np.max(both[s : lo + 1, 2]) > 2 and strength < 0.5):
            continue
        pad = 13 if width >= 12 and strength >= 0.36 else 7
        output.append((s, min(len(a), int(hi) + pad), round(strength, 4), int(width)))
    return output
