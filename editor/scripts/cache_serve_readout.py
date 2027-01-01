"""Collect frozen intermediate activations for v15 without accepting review labels.

Run with the unmodified extracted v14 distribution on PYTHONPATH. The input
manifest contains only clip identifiers, cache names and source digests.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from roundnet import serve_retry_editor as model
from roundnet.intervals import read_json, sha256
from scripts import condense_recovery as v14


@torch.inference_mode()
def features(bundle, cache, row, ev, condition="aligned"):
    """Expose the actual penultimate activations on both synchronized clocks."""
    views = model.fine_inputs(cache, row, ev, bundle["device"])
    detector, delta = bundle["retry"]
    retry = model.retry
    hidden, scores = [], []
    for x in views:
        chunks = []

        def capture(module, args, result):
            chunks.append(result[0].detach().cpu().numpy())

        hook = detector.norm.register_forward_hook(capture)
        try:
            raw = retry.predict(detector, model.intervention(x, condition), delta)
        finally:
            hook.remove()
        parts = []
        for t, h in zip(range(0, len(x), 4000), chunks, strict=True):
            offset = min(t, retry.MARGIN)
            parts.append(h[offset : offset + min(len(x) - t, 4000)])
        hidden.append(np.concatenate(parts))
        scores.append(raw[1])
    h = np.stack(hidden)
    raw = np.stack(scores)
    weight = retry.edited(detector.out.weight, delta, 0.5).cpu().numpy()
    bias = detector.out.bias.cpu().numpy()
    error = np.abs(h @ weight.T + bias - raw).max()
    if error > 0.001:
        raise RuntimeError(
            f"Wrong readout clock or numeric precision, max error {error}"
        )
    x, a, votes = model.proposals(bundle, ev, condition)
    z = model.timing.estimate(votes, 1.0)
    q = model.guard.policy.limits(a)
    base = model.guard.measures(x, a, z, model.guard.detector(raw))
    extra = dict(
        estimated=base[1],
        editorial=base[2],
        margins=base[0],
        old_end=q[1][0.5],
        end=z["end"][0.5],
        tail=z["end"][0.95],
        hit=z["hit"][0.5],
        early=z["hit"][0.01],
        late=z["hit"][0.05],
        spread=z["spread"],
        edit_start=z["edit_start"],
        edit_end=z["edit_end"],
    )
    return dict(
        hidden=h,
        raw=raw,
        weight=weight,
        bias=bias,
        **{
            "x_" + k: v
            for k, v in x.items()
            if isinstance(v, np.ndarray) and v.ndim == 1
        },
        **{
            "a_" + k: v
            for k, v in a.items()
            if isinstance(v, np.ndarray) and v.ndim == 1
        },
        **{"z_" + k: v for k, v in extra.items()},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("artifacts", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    device = v14.setup()
    bundle = model.load(
        Path("docs/results/serve-editor-v12"),
        Path("docs/results/serve-editor-v10"),
        "field",
        device,
    )
    target = args.output
    target.mkdir(exist_ok=True, parents=True)
    for sid, spec in read_json(args.manifest).items():
        path = target / (sid + ".npz")
        if path.exists():
            continue
        t0 = time.perf_counter()
        cache, ball = (args.artifacts / spec[k] for k in ("cache", "ball"))
        row = {k: spec[k] for k in ("source_id", "source_sha256")}
        ev = model.infer.read_evidence(row, cache, ball, bundle["pose_sha256"])
        cut, _ = v14.choose(bundle, cache, row, ev)
        data = features(bundle, cache, row, ev)
        if spec.get("posture", False):
            data["episodes"] = np.array(v14.episodes(cache, ev), dtype=float).reshape(
                -1, 4
            )
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f, **data, baseline=json.dumps(cut))
        path.with_suffix(".tmp").replace(path)
        print(
            sid,
            data["hidden"].shape,
            sha256(path),
            round(time.perf_counter() - t0, 2),
            flush=True,
        )


if __name__ == "__main__":
    main()
