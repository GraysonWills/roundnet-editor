"""Estimate progressively stronger evidence for discrete amounts of post-play slack."""

from __future__ import annotations
import numpy as np
from . import serve_tail as tail


def evidence(g, columns, style):
    # A stale peak can indicate a distant rally, a missed detection, or a
    # soft finish. Separate time since activity from missing recent activity.
    values = {}
    for name, column in columns.items():
        if "@" in name and name.split("@")[1] in ("-3", "-1", "1", "3"):
            continue
        age = np.asarray(column, dtype="f8")
        values[name] = np.minimum(age, 22.0) / 22.0
        if style == "bends":
            values[name + "/recent"] = np.clip((age - 5.0) / 9.0, 0.0, 1.0)
            values[name + "/stale"] = np.clip((age - 18.0) / 9.0, 0.0, 1.0)
    if style not in ("plain", "bends"):
        raise ValueError("Unknown basis")
    for k in ("age", "gap", "width", "best", "uncertainty", "since"):
        v = g[k]
        values["time/" + k] = np.minimum(v / 44, 1)
        if style == "bends":
            center = {
                "width": 75,
                "age": 37,
                "gap": 23,
                "best": 24,
                "uncertainty": 10,
                "since": 32,
            }[k]
            values["above/" + k] = np.clip((v - center) / 12, 0, 1)
    return values


def decide(g, columns, params):
    limit = tail.room(g, **params["limits"])
    permitted = evidence(g, columns, params["style"])
    selected = np.zeros(len(limit), dtype=int)
    for head in params["readouts"]:
        w = head["weights"]
        t = head["ticks"]
        if (
            not 0 < t <= tail.CAP
            or not isinstance(t, int)
            or not w
            or len(w) > 120
            or sum(abs(x) for x in w.values()) > 1.001
            or not np.isfinite(head["threshold"])
        ):
            raise ValueError("Invalid step weights")
        value = sum(permitted[k] * a for k, a in sorted(w.items()))
        if not np.isfinite(value).all():
            raise ValueError("Invalid confidence")
        use = (limit >= t) & (value > head["threshold"] + params["reserve"])
        selected[use] = np.maximum(t, selected[use])
    if (selected > limit).any():
        raise ValueError("Unsafe proposal")
    return selected
