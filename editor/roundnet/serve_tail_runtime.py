"""Inference for discrete post-rally trims. The parent decides all clip starts."""

from __future__ import annotations

import numpy as np
import torch
from . import serve_tail as tail, serve_tail_steps as step, serve_tail_vision as vision


@torch.inference_mode()
def finish(
    state, base, calls, observations, streams=None, measured=None, postures=None
):
    doc, nets, digest = state
    out = base
    ok = tail.eligible(base) and bool(observations)
    changes = []
    closure = None
    policy = doc["parameters"]
    reserve = policy.get("recovery")
    if ok or (reserve and not base["fallback_full_source"]):
        count = doc["motion_networks"]
        if not 0 <= count <= len(nets) - 2:
            raise ValueError("Missing models")
        k = len(nets) - count
        movement = []
        columns = None
        steps = np.zeros(len(base["kept"]), dtype=int)
        if count:
            if measured is None:
                measured = vision.inputs(streams)
            if (ok and measured.shape != observations[1].shape) or not (
                -0.0001 <= len(measured) / 10 - base["duration"] <= 0.1001
            ):
                raise ValueError("Different sensor frame count")
            visual = torch.as_tensor(
                measured, device=next(nets[-1].parameters()).device
            )
            movement = [tail.temporal.predict(net, visual) for net in nets[k:]]
        if ok:
            bank, x, z, w = observations
            scores = [z, w] + [tail.temporal.predict(net, x) for net in nets[:k]]
            g, columns = tail.measure(bank, base, scores + movement)
            steps = step.decide(g, columns, policy)
            if policy.get("caution"):
                from . import serve_tail_caution

                steps = serve_tail_caution.restrict(
                    g, columns, steps, policy["caution"]
                )
        if reserve:
            from . import serve_tail_reserve as protect

            cues = protect.observations(tail.edl_parts(base)[1], movement)
            signed = protect.vote(cues, columns, ok, steps, reserve)
            if "visible" in reserve:
                from . import serve_tail_body, serve_tail_visibility as sight

                if postures is None:
                    postures = serve_tail_body.signals(streams)
                if len(postures) != len(measured):
                    raise ValueError("Different posture clock")
                ends = np.asarray([c["end"] for c in base["kept"]])
                bodies = sight.observe(ends, postures)
                signed = sight.restrict(cues, bodies, signed, reserve)
                if ok and policy.get("stable"):
                    from . import serve_tail_consensus

                    signed = serve_tail_consensus.guard(
                        g, columns, cues, bodies, policy, signed
                    )
                if policy.get("response"):
                    from . import serve_tail_response as reaction

                    evidence = columns if ok else reaction.visual_ages(movement, ends)
                    signed = reaction.respond(
                        cues, bodies, evidence, ok, signed, policy["response"]
                    )
                    # Recalibration may cancel a trim or add reaction time only.
                    extra = policy.get("recalibration", {})
                    flags = reaction.masks(cues, bodies, evidence, ok, extra)
                    for key, flag in flags.items():
                        pad = int(key.split("/")[1])
                        if pad not in (0, 6, 12, 18, 24, 30, 36):
                            raise ValueError("Invalid hold")
                        signed = np.where(flag, np.minimum(signed, -pad), signed)
                    fragment = base["duration"] - float(ends[-1])
                    if 0 < fragment <= 6.000001:
                        signed[-1] = 0
                        closure = dict(clip=len(ends) - 1, seconds=round(fragment, 6))
            out, steps = protect.apply(base, signed)
            if closure:
                out["kept"][-1]["end"] = base["duration"]
                tail.edl_parts(out)
        else:
            out = tail.apply(base, steps)
        changes = [
            dict(clip=int(i), ticks=int(steps[i])) for i in np.flatnonzero(steps)
        ]
    stamp = dict(
        settings=digest,
        version=doc["name"],
        parent=base["mode"],
        eligible=ok,
        changes=changes,
        ticks=sum(row["ticks"] for row in changes),
    )
    if closure:
        stamp["closure"] = closure
    out = dict(out, tail_edit=stamp)
    if ok or changes or closure:
        out["mode"] = doc["name"]
    return out, dict(calls, tail_edit=stamp)
