"""Require support for late-play dynamics before changing a clip boundary."""
from __future__ import annotations
import numpy as np


def observe(right, signals):
    if signals.ndim!=3 or signals.shape[1:]!=(2,10) or not np.isfinite(signals).all():
        raise ValueError("Incorrect posture input")
    n=len(signals)
    last=np.rint(right*10).astype(int)
    if np.any(last>n) or np.any(last<=0):
        raise ValueError("Bad endpoint clock")
    samples=signals.mean(axis=1)
    z=samples[np.clip(last[:,None]-np.arange(47,-12,-1),0,n-1)]
    live=z[:,22:47]
    return dict(
        visible=live[:,:,9].mean(1),
        upright=live[:,:,8].mean(1),
        run=(z[:,:32,4]>.9).sum(1),
        sprint=(z[:,:32,4]>1.3).sum(1),
        low=z[:,:,0].max(1),
        arms=(z[:,32:47,7]>1.2).sum(1),
    )


def restrict(v, bodies, choice, params):
    # Short chases require a burst of actual displacement. Long rallies may
    # finish with quiet, occluded recoveries. Keep those without a speed test.
    sustained=v["strong"]>=params["sustained"]
    rush=bodies["run"]>=params["run"]
    chase=(choice<0)&~sustained
    quiet=np.maximum(0,v["rally"]-params["wide"])
    sparse=bodies["visible"]<params["visible"]
    uncertain=(bodies["upright"]<params["upright"]) | sparse
    limit=np.where(uncertain, np.minimum(quiet,params["cap"]),25)
    # Caution for a short, possibly occluded take-off or landing.
    unclear=uncertain & (v["width"]>=params["min_width"]) & (v["active"]>=40)
    limit=np.where(unclear | (v["active"]<params["min_rally"]),0,limit)
    limit=np.where((v["strong"]>=params["effort"]) & (v["rally"]<33),
                   np.minimum(limit,params["effort_limit"]),limit)
    return np.where(chase & ~rush, 0, np.minimum(limit,choice))
