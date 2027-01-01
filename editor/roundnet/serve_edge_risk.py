"""Conservative policy for temporal readout weights on source-only clocks."""

from __future__ import annotations
import numpy as np

from . import serve_readout as base
from .intervals import edl_parts


SAMPLES = 36


def fall_veto(b, edl):
    """A v14 hold or veto is final, including a fall blocking an earlier proposal."""
    _, kept = edl_parts(edl)
    holds = edl.get("recovery", {}).get("holds", [])
    if "episodes" not in b:
        raise ValueError("Need the original posture evidence")
    # A v14 alternative could be 1.5 s earlier and its lookback was 4 s.
    risks = [((i + 5) / 10, j / 10) for i, j, s, _ in b["episodes"] if s >= 0.35]
    return np.asarray(
        [
            any(a <= h["start"] < e for h in holds)
            or any(a <= onset <= e and finish >= e - 5.5 for onset, finish in risks)
            for a, e in kept
        ]
    )


def edge_matrix(edl, side, n):
    _, kept = edl_parts(edl)
    origin = np.rint(np.asarray(kept)[:, side] * 10).astype(int)
    offsets = np.arange(SAMPLES)[None, :]
    return np.clip(origin[:, None] + (offsets if side == 0 else -offsets - 1), 0, n - 1)


def restrictions(b, edl):
    """Upper trim limits independent of fit. Keep every v14 posture decision."""
    edges = base.edge_features(b, edl, threshold=0.8, lead=1.75, tail=1.0)
    veto = fall_veto(b, edl)
    result = []
    for side, (x, limit) in enumerate(edges):
        if side:
            limit = np.where(veto, 0.0, limit)
        result.append((x, np.floor(limit * 10 + 1.0e-7).astype(int)))
    return result


def trace(scores, edl, side):
    """Preview probability of play through the proposed cut."""
    if not np.isfinite(scores).all() or scores.shape[1] != 5:
        raise ValueError("Bad readout")
    pos = edge_matrix(edl, side, len(scores))
    risk = scores[:, 0] if not side else np.maximum(scores[:, 0], scores[:, 4])
    return np.maximum.accumulate(risk[pos], axis=1)


def allowance(values, threshold, buffer):
    """Number of edge ticks below threshold before a safety buffer."""
    return np.maximum(0, (values < threshold).sum(1) - buffer)


def temporal_shave(b, edl, scores, settings):
    _, kept = edl_parts(edl)
    sides = restrictions(b, edl)
    endpoints = np.asarray(kept, dtype=float)
    for side, params in enumerate(settings):
        x, limit = sides[side]
        current = trace(scores, edl, side)
        room = allowance(current, params["threshold"], params["buffer"])
        allowed = base.confidence(x, params["gate"]) >= params["floor"]
        ticks = np.where(allowed, np.minimum(room, np.minimum(limit, params["cap"])), 0)
        v = endpoints[:, side]
        endpoints[:, side] = np.where(
            ticks != 0, np.round(v + (0.1 if not side else -0.1) * ticks, 3), v
        )
    return [tuple(map(float, x)) for x in endpoints]


def contact_guard(original, kept, signals, setup=15):
    """Veto any shortening which would move into a credible contact's setup."""
    if not isinstance(setup, int) or not 15 <= setup <= 40:
        raise ValueError("Keep at least the standard contact setup")
    out = []
    for (old_a, old_b), (a, b) in zip(original, kept, strict=True):
        if a > old_a and np.any(
            signals[max(0, round(old_a * 10) - 1) : round(a * 10) + setup]
        ):
            a = old_a
        if b < old_b and np.any(
            signals[max(0, round(b * 10) - 12) : round(old_b * 10) + 1]
        ):
            b = old_b
        out.append((a, b))
    return out


def safety_bits(z, edited, play, hit, buffer, weak, boost, lead, tail):
    """Keep contact context and a distinct support interval around ongoing play.

    The edited row can trigger at a lower contact confidence only if the
    temporal evidence also sees a plausible action. An uncertain response
    can extend the baseline without voting to shorten anything.
    """
    n = len(z)
    if (
        z.shape != (n, 5)
        or edited.shape != (n,)
        or not (np.isfinite(z).all() and np.isfinite(edited).all())
    ):
        raise ValueError("Invalid temporal or contact readout")
    z_hit = base.smooth(0.8 * z[:, 1] + 0.2 * np.maximum(z[:, 1], z[:, 2]))
    center = z_hit >= hit
    if boost is not None:
        center |= (edited >= boost) & (z_hit >= weak)
    region = base.dec.expand(base.dec.mask_bits(center), lead, tail)
    motion = np.maximum(z[:, 0], z[:, 4])
    region |= base.dec.above(motion, play, buffer, buffer)
    return region & ((1 << n) - 1)


def chase_bits(original, secondary, continuation, options, kept=None):
    """Bridge a brief lapse after a long rally if both sensors see more play."""
    n = len(secondary)
    if continuation.shape != (n,) or not np.isfinite(continuation).all():
        raise ValueError("Invalid continuation scores")
    supported = (
        np.maximum(secondary[:, 0], secondary[:, 4]) >= options["motion"]
    ) & (continuation >= options["ongoing"])
    extensions = []
    for index, (start, end) in enumerate(original):
        if round((end - start) * 10) < options["minimum"]:
            continue
        i = round(end * 10)
        segment = supported[i : i + options["lookahead"]]
        hits = np.flatnonzero(segment[:-2] & segment[1:-1] & segment[2:])
        if hits.size:
            last = min(n, i + int(hits[-1]) + 3 + options["tail"])
            # If the edge model shortened this rally, also restore the trim.
            left = end if kept is None else kept[index][1]
            extensions.append((left, last / 10))
    return base.dec.window_bits(extensions, n)


def automatic(b, edl, z, edited, policy, rescue=True, tighten=True, secondary=None):
    d, original = edl_parts(edl)
    n = len(z)
    if (
        n != len(b["x_cue"])
        or z.shape != (n, 5)
        or not 0 <= n / 10 - d < 0.10001
        or not np.isfinite(z).all()
    ):
        raise ValueError("Unaligned temporal and frozen activations")
    if tighten and "motion_rows" in policy:
        from . import serve_motion_readout as motion

        kept = motion.trim(b, edl, z, policy["motion_rows"])
    else:
        kept = temporal_shave(b, edl, z, policy["edges"]) if tighten else original
    if tighten:
        signals = (z[:, 1] >= policy["veto"]) | (b["x_cue"] >= 0.8)
        kept = contact_guard(original, kept, signals, policy.get("setup", 15))
    if not rescue:
        return base.decision(edl, kept, guard=False)
    extra = safety_bits(z, edited, **policy["guard"])
    if "secondary" in policy:
        # A second fit with greater loss on weak deliveries may only add time.
        if (
            secondary is None
            or secondary.shape != z.shape
            or not np.isfinite(secondary).all()
        ):
            raise ValueError("Missing or invalid second readout")
        options = policy["secondary"]
        hit = base.smooth(
            0.8 * secondary[:, 1] + 0.2 * np.maximum(secondary[:, 1], secondary[:, 2])
        )
        extra |= base.dec.above(
            hit, options["threshold"], options["lead"], options["tail"]
        )
        if "chase" in policy:
            extra |= chase_bits(
                original, secondary, b["raw"][:, :, 7].max(0), policy["chase"], kept
            )
    bits = base.dec.window_bits(kept, n) | extra
    joined = base.dec.close_gaps(bits, n, policy["join"])
    pieces = base.dec.spans(joined, n, d)
    return base.decision(
        edl,
        pieces,
        guard=True,
        adjusted=sum(a != b for a, b in zip(original, kept, strict=True)),
    )
