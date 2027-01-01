"""Local evidence of low postures and continuing pursuit from the two pose scales."""
from __future__ import annotations
import numpy as np


def signals(streams):
    parts = []
    for j in (1, 2):
        p = streams[j]["pose"]
        if p.shape[1] != 461:
            raise ValueError("Expected normalized summary and five pose vectors")
        people = p[:, 141:].reshape(len(p),5,64)
        if not np.isfinite(people).all():
            raise ValueError("Missing motion data")
        c,h,w,aspect,y,x,lean,upright=people[:,:,:8].transpose(2,0,1)
        # Ignore tiny boxes and the small, low-confidence people among spectators.
        # Body-relative displacement is measured on backward and forward matches.
        valid=(h>=.26)&(y>-.85)&(c>=.12)
        weight=valid*np.clip(c/.38,0,1)
        wide=np.clip((aspect-.62)*2.2,0,1)
        low=np.clip((.82-upright)*2,0,1)
        tilted=np.clip((lean-.35)*1.25,0,1)
        speed=np.maximum(people[:,:,29],people[:,:,38])
        vertical=np.maximum(people[:,:,34],people[:,:,43])
        arm=np.maximum(people[:,:,32],people[:,:,41])
        settled=np.clip((upright-.5)*2.1,0,1)*np.clip((.89-aspect)*2.7,0,1)
        fallen=weight*wide*np.maximum(low,tilted)
        sp=weight*speed
        channels=[
            fallen.max(1),
            np.sort(fallen,axis=1)[:,-2],
            (weight*wide).max(1),
            (weight*low*tilted).max(1),
            sp.max(1),
            (sp*wide).max(1),
            (weight*vertical).max(1),
            (weight*arm).max(1),
            (weight*settled).sum(1),
            weight.sum(1),
        ]
        parts.append(np.column_stack(channels))
    result=np.stack(parts,axis=1)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite body estimate")
    return result
