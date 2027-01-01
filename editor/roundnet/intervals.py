"""Source-relative half-open intervals, shared by rendering, review and scoring."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def seconds(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"Expected finite seconds, got {value!r}")
    return float(value)


def ranges(records, duration):
    """Validate without silently sorting, clipping, or merging a user's edits."""
    result = []
    for item in records:
        start, end = seconds(item["start"]), seconds(item["end"])
        if not 0 <= start < end <= duration or (result and start < result[-1][1]):
            raise ValueError(f"Invalid or overlapping range [{start}, {end}) in {duration}s source")
        result.append((start, end))
    return result


def edl_parts(edl):
    duration = seconds(edl["duration"])
    if duration <= 0 or not edl.get("source_sha256") or not edl.get("kept"):
        raise ValueError("An EDL needs a source identity, positive duration and at least one kept range")
    return duration, ranges(edl["kept"], duration)


def overlap(left, right):
    i = j = 0
    total = 0.0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        total += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        if d <= b:
            j += 1
    return total
