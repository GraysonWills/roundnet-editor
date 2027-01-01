"""Apply a separate high-rate audit only to training labels for sequence calibration."""

from __future__ import annotations

from copy import deepcopy

from roundnet.intervals import read_json
from roundnet.point_editor import union
from roundnet import serve_decisions as dec, serve_alignment as align

from scripts.prepare_serve_editor import OUT

AUDIT = OUT / "contact-audit.json"


def refine(row, changes):
    """Restore additional attempts and recenter the 1.25 s lead.

    Earlier reference footage is retained in the target even where a confirmed
    contact moved. No source observation or checkpoint file is rewritten.
    """
    out = deepcopy(row)
    for c in changes:
        if c["source_id"] != row["source_id"]:
            continue
        previous = c["prior_contact"]
        t = c["contact"]
        if t < 1.25 or t >= row["video_duration"] - 0.75:
            raise ValueError("Invalid contact audit")
        if previous is None:
            if min(abs(t - u) for u in out["contacts"]) < 2:
                raise ValueError("Added duplicate delivery")
            i = sum(u < t for u in out["contacts"])
            q = c["play_end"]
            window = [round(t - 1.25, 3), q]
            for key, value in (("contacts", t), ("play", window), ("services", window)):
                out[key].insert(i, value)
            if c.get("kind") == "fault":
                out["faults"].append(window)
            out["ambiguous"] = [(a, b) for a, b in out["ambiguous"] if not a <= t <= b]
        else:
            i = out["contacts"].index(previous)
            q = max(c.get("play_end", 0), out["play"][i][1], round(t + 0.75, 3))
            service = [
                round(t - 1.25, 3),
                max(out["services"][i][1], c.get("play_end", 0), round(t + 0.75, 3)),
            ]
            out["contacts"][i] = t
            out["play"][i] = [service[0], q]
            out["services"][i] = service
            out["faults"] = [
                service if a <= previous <= b else [a, b] for a, b in out["faults"]
            ]
    out["faults"].sort()
    if any(a >= b for a, b in zip(out["contacts"], out["contacts"][1:])):
        raise ValueError("Nonchronological correction")
    out["target"] = union(out["target"] + out["play"])
    return out


def corrected(games, changes=None):
    if changes is None:
        changes = read_json(AUDIT)["changes"]
    known = {g["sid"] for g in games}
    if any(c["source_id"] not in known for c in changes):
        raise ValueError("Audit must apply to development recordings only")
    for g in games:
        r = refine(g["row"], changes)
        g["row"] = r
        n = g["n"]
        confirmed = [
            w
            for w, (a, b) in zip(align.normalized_play(r), r["play"], strict=True)
            if not any(
                u <= a + 0.001 and v >= b - 0.001 for u, v in r["uncertain_attempts"]
            )
        ]
        g.update(
            must=dec.window_bits(confirmed, n),
            margin=dec.window_bits(confirmed, n, 0.25),
            original=dec.window_bits(r["play"], n),
            all=dec.window_bits(r["play"], n),
            goal=dec.window_bits(r["target"], n),
        )
    return games
