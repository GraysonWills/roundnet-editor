"""V15 candidate. Operates only on source signals, frozen outputs and learned weights."""

from __future__ import annotations
import numpy as np
from . import serve_decisions as dec
from .intervals import edl_parts
from .point_editor import union

HZ = 10
EDGE_COLUMNS = (
    "bias",
    "extra",
    "certainty",
    "repeat",
    "agreement",
    "unoccluded",
    "inactive",
    "quiet",
    "no_live",
    "no_continuation",
    "no_peak",
    "no_motion",
    "no_fault",
    "no_posture",
    "low_spread",
    "settled",
    "stable_time",
)


def edge_features(b, edl, threshold=0.8, lead=1.7, tail=0.9):
    """One feature vector per side of each baseline clip, with hard limits.

    A reliable anchor is required before either end may move. Earlier clips
    extended by v14 for a fall keep the complete extension. More evidence of
    activity can only reduce the predicted trim in the constrained model.
    """
    duration, keep = edl_parts(edl)
    left, right = np.asarray(keep, dtype=float).T
    times, score = b["a_clocks"], b["a_score"]
    n = len(b["x_cue"])
    if not len(times):
        return [
            (np.zeros((len(keep), len(EDGE_COLUMNS))), np.zeros(len(keep)))
            for _ in range(2)
        ]
    at = times[None, :]
    inside = (at >= left[:, None]) & (at < right[:, None]) & (score >= threshold)
    first = inside.argmax(1)
    last = inside.shape[1] - 1 - inside[:, ::-1].argmax(1)
    valid = inside.any(1) & (right - left >= 2.8) & (left > 0) & (right < duration)
    valid &= not edl["fallback_full_source"]
    holds = edl.get("recovery", {}).get("holds", [])
    protected = np.array([any(a <= h["start"] < c for h in holds) for a, c in keep])
    raw = b["raw"]

    def clip(x):
        return np.clip(x, 0, 1)

    def one(k, side):
        t = times[k]
        end = np.maximum(b["z_end"][k], b["z_old_end"][k])
        guard = np.maximum(end + tail, 2.1)
        distance = right - t - end if side else t - left
        slack = right - t - guard if side else t - left - lead
        ok = valid & (distance <= 5.5)
        if side:
            ok &= ~protected
        limit = np.where(ok, np.clip(slack, 0, 1.8 if side else 1.2), 0.0)
        edge = right if side else left
        offsets = np.arange(-16, 5) if side else np.arange(-5, 13)
        pos = (np.rint(edge * 10).astype(int)[:, None] + offsets).clip(0, n - 1)

        def low(trace):
            return clip((-trace[pos].max(1) - 0.5) / 5)

        tail_width = b["z_tail"][k] - b["z_end"][k]
        signals = np.stack(
            [
                np.ones(len(k)),
                clip(slack / 2),
                clip((score[k] - 1.0) / 3.0),
                clip((b["a_repeat"][k] + 1.5) / 4),
                1 - clip(b["a_doubt"][k]),
                1 - clip(b["x_blocked"][pos].max(1) * 3),
                low(raw[:, :, 4].max(0)),
                low(b["x_audio"]),
                low(b["x_live"]),
                low(raw[:, :, 7].max(0)),
                low(b["x_weak"]),
                low(b["x_best"]),
                low(b["x_fault"]),
                low(b["x_risk"]),
                1 - clip(b["z_spread"][k]),
                clip(raw[:, :, 9].min(0)[pos].min(1) / 5),
                1 - clip(tail_width),
            ],
            1,
        ).astype("f8")
        if not np.isfinite(signals).all() or signals.shape[1] != len(EDGE_COLUMNS):
            raise ValueError("Invalid boundary inputs")
        return signals, limit

    return [one(first, 0), one(last, 1)]


def confidence(x, gate):
    if gate == "inactive":
        return x[:, 6]
    if gate == "settled":
        return x[:, 15]
    if gate == "motion":
        return x[:, 11]
    if gate == "no_live":
        return x[:, 8]
    if gate == "activity":
        return np.minimum.reduce([x[:, 6], x[:, 8], x[:, 11]])
    if gate == "agreement":
        return np.mean(x[:, [6, 8, 9, 10, 11, 13]], axis=1)
    if gate == "none":
        return np.ones(len(x))
    raise ValueError("Unknown edge protection")


def trim(features, weight, cap, scale=1.0, gate="none", floor=0.0):
    x, limit = features
    w = np.asarray(weight, dtype="f8")
    if w.shape != (len(EDGE_COLUMNS),) or not np.isfinite(w).all() or (w[1:] < 0).any():
        raise ValueError("Invalid safety coefficients")
    possible = np.minimum(limit, np.clip(scale * (x @ w), 0.0, cap))
    return np.where(
        confidence(x, gate) >= floor, np.floor(10 * possible + 1e-7) / 10, 0.0
    )


def shave(edl, features, settings):
    _, original = edl_parts(edl)
    bounds = np.asarray(original, dtype=float)
    for side, params in enumerate(settings):
        delta = trim(features[side], **params) * (1 if not side else -1)
        # Preserve sub-tick endpoints of the original stream.
        bounds[:, side] = np.where(
            delta != 0, np.round(bounds[:, side] + delta, 3), bounds[:, side]
        )
    if (bounds[:, 1] <= bounds[:, 0]).any():
        raise ValueError("Empty trimmed clip")
    return [tuple(map(float, p)) for p in bounds]


def smooth(x):
    a = np.concatenate((x[:1], x, x[-1:]))
    return (a[:-2] + 2 * a[1:-1] + a[2:]) * 0.25


def contact_features(b, mix=0.7):
    """Use a fixed scale preference to make edits linear in the contact output row."""
    raw, h = b["raw"], b["hidden"]
    if raw.shape != (2, h.shape[1], 10) or h.shape != (2, raw.shape[1], 80):
        raise ValueError("Expected synchronized dual-scale readouts")
    if not 0.5 <= mix <= 1:
        raise ValueError("Invalid voting weight")
    q = (
        0.70 * raw[:, :, 0]
        + 0.13 * raw[:, :, 3]
        + 0.17 * np.maximum(raw[:, :, 1], raw[:, :, 2])
    )
    w = np.where(q[0] >= q[1], mix, 1 - mix).astype("f4")
    base = smooth(w * q[0] + (1 - w) * q[1])
    features = smooth(w[:, None] * h[0] + (1 - w[:, None]) * h[1])
    return base, features * 0.70


def contact_scores(b, delta, mix=0.7):
    """Change only RetryNet.out.weight[contact], keeping every bias fixed."""
    base, h = contact_features(b, mix)
    update = np.asarray(delta, dtype=np.float64)
    if update.shape != (80,) or not np.isfinite(update).all():
        raise ValueError("Invalid row update")
    return base + h @ update


def missing_proposals(score, edl, threshold=-1.8, before=1.95, after=2.85):
    """Only add isolated events. Do not move or shorten a previous detection."""
    d, original = edl_parts(edl)
    n = len(score)
    if not np.isfinite(score).all() or not 0 <= n / 10 - d < 0.10001:
        raise ValueError("Inconsistent time base")
    visible = np.zeros(n, bool)
    for a, b in original:
        visible[round(a * 10) : round(b * 10) if b < d else n] = True
    proposed = []
    # Do not run peak suppression against already safe events.
    limit = (
        np.convolve(visible.astype("i4"), np.ones(21, "i4"), "same")
        if n >= 21
        else np.zeros(n)
    )
    worth = np.where((limit >= 21) | (score < threshold), -np.inf, score)
    for t, v in dec.peaks(worth, 1.8):
        if v >= threshold:
            proposed.append((max(0, round(t - before, 3)), min(d, round(t + after, 3))))
    return union(proposed)


def decision(edl, kept, **info):
    duration, _ = edl_parts(edl)
    result = union(kept)
    if not result:
        raise ValueError("Empty edit")
    candidate = dict(
        edl,
        mode="readout_v15",
        kept=[dict(start=a, end=b) for a, b in result],
        fallback_full_source=result == [(0.0, duration)],
        readout=info,
    )
    edl_parts(candidate)
    return candidate


def follow(b, edl, extra):
    """Keep following activity until the players settle after an extra delivery."""
    if not extra:
        return []
    d, _ = edl_parts(edl)
    raw = b["raw"]
    evidence = np.maximum.reduce(
        [raw[:, :, 4].max(0), raw[:, :, 7].max(0), b["x_best"]]
    )
    n = len(evidence)
    windows = []
    for start, end in extra:
        right = end
        for _ in range(12):
            where = round(right * 10)
            a = max(0, where - 8)
            z = min(n, where + 9)
            alive = np.flatnonzero(evidence[a:z] >= -1.55)
            if not len(alive):
                break
            upto = min(d, (a + int(alive[-1]) + 11) / 10)
            if upto <= right:
                break
            right = upto
        windows.append((start, right))
    return union(windows)


def revise(b, edl, settings, temporal=None, rescue=True, tighten=True, secondary=None):
    """No game IDs, event clocks, or reference masks take part in the policy."""
    if (
        edl.get("mode") != "recovery_v14"
        or edl.get("fallback_full_source")
        or edl.get("audio") != "present"
        or edl.get("condition") != "aligned"
    ):
        return dict(edl)
    if temporal is not None and "temporal" not in settings:
        raise ValueError("No temporal readout configuration")
    if "temporal" in settings:
        from . import serve_edge_risk

        if temporal is None:
            raise ValueError("Temporal scores required")
        contact = settings.get("contact")
        if settings["temporal"]["guard"]["boost"] is None:
            vote = np.zeros(len(temporal))
        elif contact is None:
            raise ValueError("Missing contact weights")
        elif "context" in contact:
            from . import serve_context_row

            vote = serve_context_row.read(b, contact)
        else:
            vote = contact_scores(b, contact["delta"], contact["mix"])
        return serve_edge_risk.automatic(
            b, edl, temporal, vote, settings["temporal"], rescue, tighten, secondary
        )
    d, original = edl_parts(edl)
    if not 0 <= len(b["x_cue"]) / 10 - d < 0.10001:
        raise ValueError("Time base differs")
    kept = original
    if tighten:
        sides = settings["edges"]
        features = [
            edge_features(b, edl, **spec["options"])[j] for j, spec in enumerate(sides)
        ]
        kept = shave(edl, features, [r["settings"] for r in sides])
    extra = []
    if rescue:
        contact = settings["contact"]
        if "context" in contact:
            from . import serve_context_row

            row = serve_context_row.read(b, contact)
        else:
            row = contact_scores(b, contact["delta"], contact["mix"])
        extra = missing_proposals(
            row, edl, contact["threshold"], contact["before"], contact["after"]
        )
        if contact.get("adaptive"):
            extra = follow(b, edl, extra)
    return decision(
        edl,
        kept + extra,
        rescue=extra,
        adjusted=sum(a != b for a, b in zip(original, kept, strict=True)),
    )
