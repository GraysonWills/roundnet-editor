"""Learn a local timing correction from held-out delivery residuals on development games."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

from roundnet import serve_decisions as dec, serve_local as local
from roundnet.intervals import sha256, read_json
from roundnet.point_editor import subtract, span
from scripts import train_serve_adaptive as original
from scripts.prepare_serve_editor import OUT, write
from scripts.score_fault_pairs import check_file
from scripts.score_serve_editor import compare, pooled_overlap


def code():
    return {
        **original.code(),
        Path(__file__).name: sha256(__file__),
        Path(local.__file__).name: sha256(local.__file__),
    }


def trials():
    # Low-confidence proposals receive their own borders. Avoid lengthening
    # every strong serve just to cover one weak proposal.
    style = original.options("adaptive_style", None)
    policy = dict(style, attack=-4.0, support=-1.8, cue=-2.3, block=[0.30, 24, 42])
    return {
        "focus_style": dict(policy=policy),
        "focus": dict(
            policy=dict(
                policy,
                lead=1.67,
                minimum=2.08,
                upper=0.03,
                tail=0.12,
                response=0.26,
                follow=0.86,
            ),
            tail=[-0.2, 12, 11],
        ),
        "focus_extra": dict(
            policy=dict(
                policy,
                lead=1.82,
                minimum=2.31,
                upper=0.28,
                tail=0.36,
                response=0.48,
                follow=1.1,
                include=policy["include"]
                + [["phase_peak", -1.1, 19, 24], ["shadow_peak", 0.4, 21, 32]],
            ),
            tail=[-0.55, 17, 17],
        ),
    }


def variants():
    # First factor scales the adaptive boundary edit, second the correction
    # estimated from cross-fitted residuals. No intervention touches raw video.
    return {
        "focus": ("focus", 1.0, 1.0),
        "focus_half": ("focus", 1.0, 0.5),
        "focus_prior": ("focus", 1.0, 0.0),
        "focus_plain": ("focus", 0.0, 0.0),
        "focus_extra": ("focus_extra", 1.0, 1.0),
        "focus_style": ("focus_style", 1.0, 0.0),
        "focus_style_plain": ("focus_style", 0.0, 0.0),
    }


def examples(games, estimates, settings):
    rows = {side: [] for side in ("left", "right")}
    for g in games:
        x, r = g["x"], g["r"]
        ids, edges = local.coordinates(x, r, estimates[g["sid"]], settings)
        if not len(ids):
            continue
        used = set()
        data = {side: local.design(x, r, ids, side) for side in rows}
        for t, a, b in original.fit.calibration.fit.previous.learnable(g["row"]):
            dist = abs(r["center"][ids] - t)
            j = int(dist.argmin())
            if dist[j] > 1.0:
                continue
            if j in used:
                raise ValueError("Cannot assign two deliveries to one proposed event")
            used.add(j)
            margins = {"left": edges[j, 0] - min(a, t - 1.25), "right": b - edges[j, 1]}
            for side in rows:
                rows[side].append((g["fold"], data[side][j], margins[side]))
    return rows


def fit_shift(records, ridge, margin, exclude=None):
    rows = [r for r in records if r[0] != exclude]
    z = np.stack([r[1] for r in rows])
    error = np.asarray([r[2] for r in rows]) + margin
    metric = z.T @ z / len(z) + np.eye(z.shape[1]) * ridge
    delta, n = original.fit.safety_edit(z, error, metric)
    add = local.bias(z, dict(delta=delta))
    if min(add - error) < -1.0e-7:
        raise ValueError("Uncovered proposal after weight correction")
    return dict(
        delta=delta.tolist(),
        examples=len(rows),
        active=n,
        mean_seconds=float(add.mean()),
        max_seconds=float(add.max()),
        minimum_slack=float(np.min(add - error)),
        ridge=ridge,
        margin=margin,
    )


def fit(rows, ridge, margin, exclude=None):
    return {s: fit_shift(r, ridge, margin, exclude) for s, r in rows.items()}


def assess(games, estimates, params, correction, strength=1.0):
    paired = []
    lost = seconds = missing = contacts = attempts = 0
    games_lost = set()
    for g in games:
        row = g["row"]
        cfg = (
            correction
            if "left" in correction or not strength
            else correction[g["fold"]]
        )
        mask = (
            local.bits(g["x"], g["r"], estimates[g["sid"]], params, cfg, strength)
            or g["full"]
        )
        missing += (g["safety"] & ~mask).bit_count()
        kept = dec.spans(mask, g["n"], row["video_duration"])
        for t, a, b in original.fit.calibration.fit.previous.learnable(row):
            attempts += 1
            contacts += int(not any(u <= t < v for u, v in kept))
            gap = span(subtract([(a, b)], kept))
            if gap > 1e-6:
                lost += 1
                seconds += gap
                games_lost.add(g["sid"])
        if g["paired"]:

            def doc(intervals):
                return dict(
                    source_sha256=row["source_sha256"],
                    duration=row["video_duration"],
                    kept=[dict(start=u, end=v) for u, v in intervals],
                )

            paired.append(compare(doc(row["target"]), doc(kept)))
    return dict(
        paired=pooled_overlap(paired),
        attempts=attempts,
        windows_lost=lost,
        contacts_lost=contacts,
        games_lost=len(games_lost),
        missing_with_margin=missing / 10,
        lost_seconds=round(seconds, 4),
    )


def display(k, stats):
    print(
        k,
        round(stats["paired"]["kept_time_iou"], 4),
        round(stats["paired"]["clip_recall"], 4),
        stats["contacts_lost"],
        stats["windows_lost"],
        stats["lost_seconds"],
        stats["missing_with_margin"],
        flush=True,
    )


def train(root, dest, pilot=False):
    if OUT.name != "serve-editor-v7" or (dest / "lock.json").exists():
        raise ValueError("Expected an unused field development output")
    prior = root / "boundaries/lock.json"
    lock = read_json(prior)
    for k in ("train", "blind"):
        check_file(OUT / (k + ".json"), lock[k])
    check_file(root / "protection/lock.json", lock["protection"])
    if lock["implementation"] != original.code():
        raise ValueError("Boundary model changed")
    games, _ = original.fit.calibration.fit.development(root)
    groups = sorted({g["fold"] for g in games})
    samples = {s: original.fit.samples(games, s) for s in ("left", "right")}
    current = original.curves(games, lock["weights"], 1.0)
    plain = original.curves(games, lock["weights"], 0.0)
    held = {}
    for i in groups:
        weights = original.fit.train(samples, lock["recipe"], i)
        held.update(original.curves([g for g in games if g["fold"] == i], weights, 1.0))
    settings = trials()
    rows = examples(games, held, settings["focus"])
    calibrated = examples(games, current, settings["focus"])
    # Bound both the calibrated boundary and the one estimated without
    # the source's own competition group.
    for k in rows:
        rows[k].extend(calibrated[k])
    candidates = []
    for ridge, margin in [(0.04, 0.05), (0.20, 0.10), (0.6, 0.15), (2.0, 0.2)]:
        correction = fit(rows, ridge, margin)
        a = assess(games, current, settings["focus"], correction)
        b = assess(games, held, settings["focus"], correction)
        display(("fit", ridge), a)
        display(("recover", ridge), b)
        # Withhold the fold's examples from the residual projection too.
        # Earlier stacking and policy selection still use development data.
        split = {i: fit(rows, ridge, margin, i) for i in groups}
        c = assess(games, held, settings["focus"], split)
        display(("leave", ridge), c)
        candidates.append(
            dict(
                ridge=ridge,
                margin=margin,
                calibrated=a,
                crossfit_repaired=b,
                leave_group=c,
                adjustment=correction,
            )
        )
    eligible = [
        c
        for c in candidates
        if c["calibrated"]["missing_with_margin"] == 0
        and c["crossfit_repaired"]["windows_lost"] == 0
    ]
    if not eligible:
        if pilot:
            return
        raise ValueError("No complete coverage across development windows")
    winner = min(
        eligible,
        key=lambda c: (
            c["leave_group"]["contacts_lost"],
            c["leave_group"]["windows_lost"],
            c["leave_group"]["lost_seconds"],
            -c["calibrated"]["paired"]["kept_time_iou"],
        ),
    )
    results = {}
    for key, (policy, w, scale) in variants().items():
        report = assess(
            games,
            current if w else plain,
            settings[policy],
            winner["adjustment"],
            scale,
        )
        display(key, report)
        results[key] = report
    if pilot:
        return
    file = dest / "development.json"
    write(
        file,
        dict(
            candidates=candidates,
            results=results,
            scope="Diagnostics on development data only. The fold check withholds the evaluation group's rows from the correction and its boundary refit. It is not a nested test of the entire stack.",
        ),
    )
    write(
        dest / "lock.json",
        dict(
            created=datetime.now(timezone.utc).isoformat(),
            implementation=code(),
            training=lock["train"],
            blind=lock["blind"],
            boundaries=sha256(prior),
            plan=sha256(OUT / "local-plan.json"),
            development=sha256(file),
            settings=settings,
            adjustment=winner["adjustment"],
            ridge=winner["ridge"],
            margin=winner["margin"],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--pilot", action="store_true")
    train(**vars(p.parse_args()))
