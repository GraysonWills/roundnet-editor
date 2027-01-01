"""Calibrate an independent weight edit for cut boundaries using development games only."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path


from roundnet import serve_adaptive as bounds, serve_decisions as dec
from roundnet.intervals import read_json, sha256
from roundnet.point_editor import subtract, span
from scripts import fit_serve_adaptive as fit
from scripts.prepare_serve_editor import OUT, write
from scripts.score_fault_pairs import check_file
from scripts.score_serve_editor import compare, pooled_overlap


def code():
    return {**fit.code(), Path(__file__).name: sha256(__file__)}


def measure(games, candidates, params, detail=True):
    common = total = keep = contacts = attempts = missing = clipped = cuts = 0
    seconds = 0.0
    rows, details = [], {}
    for g in games:
        x, r, row = g["x"], g["r"], g["row"]
        cfg = params if "attack" in params else params[g["fold"]]
        mask = bounds.bits(x, r, candidates[g["sid"]], cfg) or g["full"]
        missing += (g["safety"] & ~mask).bit_count()
        keep += mask.bit_count()
        if g["paired"]:
            common += (mask & g["goal"]).bit_count()
            total += (mask | g["goal"]).bit_count()
        if not detail:
            continue
        dur = row["video_duration"]
        kept = dec.spans(mask, g["n"], dur)
        item = dict(fold=g["fold"], kept=kept, missed_contacts=[], lost=[])
        for t, a, b in fit.calibration.fit.previous.learnable(row):
            attempts += 1
            if not any(u <= t < v for u, v in kept):
                item["missed_contacts"].append(t)
                contacts += 1
            omitted = subtract([(a, b)], kept)
            if omitted:
                item["lost"].extend(omitted)
                seconds += span(omitted)
                clipped += 1
        cuts += len(kept)
        if g["paired"]:

            def doc(windows):
                return dict(
                    duration=dur,
                    source_sha256=row["source_sha256"],
                    kept=[dict(start=a, end=b) for a, b in windows],
                )

            item["corrected"] = compare(doc(row["target"]), doc(kept))
            rows.append(item["corrected"])
        details[g["sid"]] = item
    stats = dict(
        iou=common / total, uncovered_with_margin=missing / 10, kept_seconds=keep / 10
    )
    if detail:
        stats.update(
            paired=pooled_overlap(rows),
            seconds_lost=seconds,
            windows_lost=clipped,
            contacts_cut=contacts,
            attempts=attempts,
            clips=cuts,
            games=details,
        )
    return stats


def options(level, baseline):
    base = dict(
        attack=-2.7,
        support=-1.2,
        cue=-2.0,
        gap=12,
        pre=0.0,
        post=0.0,
        lead=1.56,
        minimum=1.94,
        response=0.18,
        follow=0.28,
        upper=0.05,
        tail=-0.20,
        block=[0.34, 21, 35],
        include=[
            ["recovery_peak", -0.85, 16, 20],
            ["retry_peak", -0.15, 16, 19],
            ["live", 1.0, 2, 5],
        ],
    )
    if level == "fault_trim":
        return dict(
            base,
            include=baseline["include"],
            gap=baseline["gap"],
            block=baseline["block"],
            first_only=True,
            reference=baseline,
        )
    if level == "adaptive":
        return dict(
            base,
            lead=1.71,
            minimum=2.14,
            response=0.33,
            follow=0.48,
            upper=0.12,
            tail=0.0,
            block=[0.30, 24, 42],
            witness=[-0.25, 18, 15],
            preserve_end=True,
            reference=baseline,
        )
    if level == "adaptive_short":
        return dict(base, witness=[0.15, 12, 11], follow=0.84)
    if level == "adaptive_style":
        return dict(
            base,
            lead=1.49,
            minimum=1.9,
            response=0.08,
            follow=0.36,
            upper=-0.14,
            tail=-0.42,
            block=[0.38, 19, 31],
        )
    raise ValueError("Unknown policy")


def variants(lock):
    cfg = lock["selected"]
    return {
        **{k: (v, 1.0) for k, v in cfg.items()},
        **{k + "_base": (v, 0.0) for k, v in cfg.items()},
        "adaptive_half": (cfg["adaptive"], 0.5),
    }


def curves(games, weights, strength):
    return {
        g["sid"]: bounds.decision_features(g["r"], weights, strength) for g in games
    }


def brief(k, report):
    return [
        k,
        round(report["paired"]["kept_time_iou"], 4),
        round(report["paired"]["clip_recall"], 4),
        report["contacts_cut"],
        report["windows_lost"],
        round(report["seconds_lost"], 3),
        report["uncovered_with_margin"],
    ]


def choose(games, rows, baseline):
    # Prefer lighter lifts if coverage and overlap are indistinguishable.
    candidates = []
    for width, band in ((0, 0.0), (144, 1.3), (256, 2.3), (480, 2.6), (800, 3.3)):
        recipe = dict(width=width, bandwidth=band, margin=0.15)
        weights = fit.train(rows, recipe)
        values = curves(games, weights, 1.0)
        reports = {}
        for name in ("adaptive", "adaptive_short", "adaptive_style", "fault_trim"):
            params = options(name, baseline)
            if name != "fault_trim":
                # Tighten only when the entire margin is still present.
                guarded = dict(
                    params, block=baseline["block"], include=baseline["include"]
                )
                choices = [
                    params,
                    dict(
                        params,
                        attack=baseline["attack"],
                        cue=baseline["cue"],
                        support=baseline["support"],
                        block=baseline["block"],
                    ),
                    guarded,
                    dict(
                        guarded,
                        attack=baseline["attack"],
                        cue=baseline["cue"],
                        support=baseline["support"],
                    ),
                ]
            else:
                choices = [params]
            choices.append(
                dict(
                    choices[-1],
                    include=choices[-1]["include"]
                    + [["phase_peak", -1.4, 21, 26], ["ongoing", -0.2, 4, 16]],
                )
            )
            for option in choices:
                result = measure(games, values, option, False)
                if result["uncovered_with_margin"] == 0:
                    break
            reports[name] = dict(params=option, result=result)
        print(
            "Development",
            width,
            {
                k: (round(v["result"]["iou"], 4), v["result"]["uncovered_with_margin"])
                for k, v in reports.items()
            },
            flush=True,
        )
        candidates.append(dict(recipe=recipe, weights=weights, methods=reports))
    eligible = [
        c
        for c in candidates
        if all(v["result"]["uncovered_with_margin"] == 0 for v in c["methods"].values())
    ]
    if not eligible:
        raise ValueError("A development action was uncovered")
    ranked = sorted(eligible, key=lambda c: -c["methods"]["adaptive"]["result"]["iou"])
    # A very wide basis can memorize an outlier. Use the narrowest within
    # half an overlap point of the best under the same coverage criterion.
    best = ranked[0]["methods"]["adaptive"]["result"]["iou"]
    picked = min(
        [
            c
            for c in eligible
            if c["methods"]["adaptive"]["result"]["iou"] >= best - 0.005
        ],
        key=lambda c: c["recipe"]["width"],
    )
    grid = [
        dict(
            recipe=c["recipe"], trials={k: r["result"] for k, r in c["methods"].items()}
        )
        for c in candidates
    ]
    return picked, grid


def train(experiment, destination, pilot=False):
    if not pilot and (destination / "lock.json").is_file():
        raise FileExistsError(destination)
    games, _ = fit.calibration.fit.development(experiment, pilot)
    if pilot:
        baseline = fit.calibration.setting(
            **fit.calibration.preset("protected"),
            **fit.calibration.fit.both(games, True, 0.006, 0.15),
        )
    else:
        prior = read_json(experiment / "protection/lock.json")
        check_file(OUT / "train.json", prior["train"])
        check_file(OUT / "blind.json", prior["blind"])
        if prior["code"] != fit.calibration.code():
            raise ValueError("Unexpected base model")
        baseline = prior["selected"]["protected"]["setting"]
    rows = {k: fit.samples(games, k) for k in ("left", "right")}
    picked, grid = choose(games, rows, baseline)
    weights, recipe = picked["weights"], picked["recipe"]
    settings = {k: r["params"] for k, r in picked["methods"].items()}
    lock = dict(selected=settings, weights=weights, recipe=recipe)
    print("Selected", recipe, flush=True)
    trials = {}
    for strength in (0.0, 0.5, 1.0):
        values = curves(games, weights, strength)
        for key, (cfg, weight) in variants(lock).items():
            if strength != weight:
                continue
            report = measure(games, values, cfg)
            print("Calibrated", *brief(key, report), flush=True)
            trials[key] = dict(calibrated=report)
    # Diagnostic only. Refit this boundary update without the held-out group.
    # The upstream stacking and choice of policy still use the development set.
    values = {}
    references = {}
    for group in sorted({g["fold"] for g in games}):
        w = fit.train(rows, recipe, group)
        references[group] = dict(
            baseline,
            **fit.calibration.fit.both(
                games, True, baseline["left"]["ridge"], 0.15, group
            ),
        )
        values.update(curves([g for g in games if g["fold"] == group], w, 1.0))
    for key, cfg in settings.items():
        variants_by_group = {
            k: dict(cfg, reference=base) if "reference" in cfg else cfg
            for k, base in references.items()
        }
        report = measure(games, values, variants_by_group)
        print("Leave group", *brief(key, report), flush=True)
        trials[key]["leave_group"] = report
    if pilot:
        return
    dev = destination / "development.json"
    write(
        dev,
        dict(
            scope="Development calibration using held-out temporal features. The group diagnostic refits only the final boundary weights. This is not an independent test.",
            grid=grid,
            results=trials,
        ),
    )
    write(
        destination / "lock.json",
        dict(
            **lock,
            created=datetime.now(timezone.utc).isoformat(),
            source=OUT.name,
            train=prior["train"],
            blind=prior["blind"],
            protection=sha256(experiment / "protection/lock.json"),
            implementation=code(),
            development=sha256(dev),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("experiment", "destination"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--pilot", action="store_true")
    train(**vars(parser.parse_args()))
