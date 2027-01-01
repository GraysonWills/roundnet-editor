"""Finish a rally using two frozen timing estimates and player posture at 10 Hz."""

from __future__ import annotations

from math import ceil, isfinite

from .intervals import edl_parts
from .point_editor import union

MODE = "recovery_v14"
HZ = 10
MAX_TRIM = 1.5
MAX_HOLD = 4.0
RECENT = 4.0
SETTLE = 0.2


def _windows(episodes, duration):
    """Convert the padded windows produced by serve_ground.episodes to seconds."""
    for i, j, strength, length in episodes:
        if not (
            all(isfinite(x) for x in (i, j, strength, length))
            and 0 <= i < j <= ceil(duration * HZ)
            and 0 <= strength <= 1
            and 0 < length <= j - i
            and all(int(x) == x for x in (i, j, length))
        ):
            raise ValueError("Invalid posture episode or time base")
        # The detector reserves five lead-in ticks and includes settling time.
        yield (int(i) + 5) / HZ, int(j) / HZ, float(strength), int(length) / HZ


def refine(safe, trim, episodes):
    """Keep v12 starts. Shorten only agreed clips and protect a fall at the cut.

    No label, match-specific clock or target duration enters the policy.
    Both timing passes must belong to the same aligned source and field model.
    """
    duration, original = edl_parts(safe)
    _, tighter = edl_parts(trim)
    for key in (
        "source_id",
        "source_sha256",
        "duration",
        "game_start",
        "game_end",
        "cache_sha256",
        "checkpoint_lock_sha256",
        "condition",
        "audio",
    ):
        if key not in safe or safe[key] != trim.get(key):
            raise ValueError(f"Mismatched timing inputs at {key}")
    if safe["condition"] != "aligned":
        raise ValueError("Expected aligned source evidence")
    if (
        safe["fallback_full_source"]
        or trim["fallback_full_source"]
        or safe["audio"] != "present"
    ):
        return dict(safe)
    if (safe["mode"], trim["mode"]) != ("safe_half", "trim_full"):
        raise ValueError("Expected the original safe and full trim policies")

    windows = list(_windows(episodes, duration))
    by_start = dict(tighter)
    kept = []
    holds = []
    shortened = vetoed = 0
    for start, end in original:
        proposal = by_start.get(start, end)
        if not end - MAX_TRIM - 1e-7 <= proposal < end:
            proposal = end
        edge = proposal
        for onset, finish, strength, length in windows:
            if not start <= onset <= end or finish < proposal - RECENT:
                continue
            # Even a brief fall near a proposed cut cancels an early exit.
            if strength >= 0.35:
                edge = max(edge, end)
            # Extend only a sustained incident already under way in this clip.
            # Never chain a second fall from the extra footage.
            if (
                strength >= 0.65
                and length >= 3.0
                and onset + 1.0 <= end
                and finish >= proposal
            ):
                limit = min(duration, end + MAX_HOLD, round(finish + SETTLE, 1))
                edge = max(edge, limit)
        if edge > end:
            holds.append(dict(start=start, previous=end, through=edge))
        shortened += edge < end
        vetoed += proposal < end <= edge
        kept.append((start, edge))

    merged = union(kept)
    result = dict(
        safe,
        mode=MODE,
        kept=[dict(start=a, end=b) for a, b in merged],
        recovery=dict(
            base=safe["mode"],
            trim=trim["mode"],
            shortened=shortened,
            vetoed=vetoed,
            holds=holds,
            merged=len(kept) - len(merged),
        ),
        fallback_full_source=merged == [(0.0, duration)],
    )
    edl_parts(result)
    return result
