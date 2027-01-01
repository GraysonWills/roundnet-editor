"""Learned vetoes on delayed reactions, applied after shortening decisions.

Each veto is a linear projection of local evidence. The two decisions are
whether the parent is too short and whether this proposed trim is risky.
No identified games or global clock positions enter either prediction.
"""

from __future__ import annotations
import numpy as np


def signal(v, b, columns, enabled):
    result = {}

    def scale(name, x, unit):
        result[name] = np.clip(x / unit, 0, 1)

    for k in ("width", "active", "strong"):
        scale(k, v[k], 130)
        scale("short/" + k, v[k], 55)
        scale("long/" + k, v[k] - 55, 60)
    for k in ("play", "delayed", "late", "end", "rally"):
        scale(k, v[k], 32)
        scale("now/" + k, v[k], 12)
        scale("older/" + k, v[k] - 12, 15)
        result["absent/" + k] = (v[k] >= 150).astype(float)
    for k, unit in (
        ("visible", 4),
        ("upright", 3),
        ("low", 1),
        ("run", 30),
        ("sprint", 20),
        ("arms", 14),
    ):
        scale("body/" + k, b[k], unit)
    scale("relative", v["strong"], np.maximum(1, v["width"]))
    scale("standing", b["upright"], np.maximum(0.05, b["visible"]))
    for k in ("play", "end", "rally", "late"):
        x, y = (columns[f"{j}.{k}@0"] for j in (4, 5))
        scale("video/" + k, np.minimum(x, y), 30)
        scale("spread/" + k, abs(x - y), 15)
    if enabled:
        for name in (
            "activity",
            "ongoing",
            "best",
            "risk",
            "track",
            "active",
            "vision_any",
            "cue",
        ):
            for level in ("-4", "0"):
                key = name + "@" + level
                scale("av/" + key, columns[key], 20)
        for k in ("play", "end", "rally", "late"):
            for j in range(4):
                name = f"{j}.{k}@0"
                scale("av/" + name, columns[name], 25)
    return result


def partition(v, enabled):
    return np.where(
        enabled, np.where(v["strong"] < 12, 1, np.where(v["strong"] < 60, 2, 3)), 0
    )


def visual_ages(movement, right):
    end = np.rint(right * 10).astype(int)
    cols = {}
    for j, z in enumerate(movement, 4):
        times = np.clip(end[:, None] - 1 - np.arange(-4, 44), 0, len(z) - 1)
        peaks = np.maximum.accumulate(z[times], axis=1)[:, 4:]
        for col, key in enumerate(("play", "contact", "late", "end", "rally")):
            cols[f"{j}.{key}@0"] = (peaks[:, :, col] < 0).sum(axis=1)
    return cols


def masks(v, b, columns, enabled, policy):
    phases = partition(v, enabled)
    signal_map = signal(v, b, columns, "activity@0" in columns)
    out = {}
    for name, guards in policy.items():
        vote = np.isin(phases, [g["phase"] for g in guards])
        for guard in guards:
            if not np.any(phases == guard["phase"]):
                continue
            w = guard["weights"]
            if (
                not w
                or sum(abs(a) for a in w.values()) > 1.001
                or not np.isfinite(guard["threshold"])
                or not 0 <= guard["reserve"] <= 0.2
                or guard["phase"] not in (0, 1, 2, 3)
            ):
                raise ValueError("Unverified response settings")
            score = sum(signal_map[k] * a for k, a in sorted(w.items()))
            if not np.isfinite(score).all():
                raise ValueError("Unreliable reaction signal")
            vote &= (phases != guard["phase"]) | (
                score <= guard["threshold"] + guard["reserve"]
            )
        out[name] = vote
    return out


def respond(v, b, columns, enabled, steps, policy):
    answer = steps.copy()
    found = masks(v, b, columns, enabled, policy["warnings"])
    for name, select in found.items():
        pad = policy["padding"][name]
        if not isinstance(pad, int) or not 0 <= pad <= 22:
            raise ValueError("Unsafe extension")
        answer = np.where(select, np.minimum(answer, -pad), answer)
    return answer
