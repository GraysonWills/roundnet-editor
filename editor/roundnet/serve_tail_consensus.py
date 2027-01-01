"""Abstain from edits that depend on a single recency sample.

Probe the audio-visual and motion-only clocks separately and together,
preserving missing observations, fixed parent boundaries and all fall holds.
"""

from __future__ import annotations

import numpy as np
from . import serve_tail_steps as step, serve_tail_reserve as protection
from . import serve_tail_visibility as sight


def move(values,n,delta):
    return np.where(values==n,n,np.clip(values+delta,0,n))


def displace(columns,cues,audio,video):
    other={}
    for name,v in columns.items():
        if "@" not in name:
            other[name]=v
        else:
            delta=video if name.startswith(("4.","5.")) else audio
            other[name]=move(v,44,delta) if delta else v
    late=dict(cues)
    if video:
        for name in ("play","delayed","late","end","rally"):
            late[name]=move(cues[name],protection.LOOK,video)
    return other,late


def offsets(corners):
    return [(i,j) for i in (-1,0,1) for j in (-1,0,1) if (i or j) and (corners or i*j>=0)]


def guard(g,columns,cues,bodies,policy,base):
    if not np.any(base>0):
        return base
    # Never give a positive change a larger trim. Restore play according
    # to the actual observations. Jitter may cancel but cannot create cuts.
    selected=base>0
    answer=base[selected].copy()
    g,columns,cues,bodies=({k:v[selected] for k,v in x.items()} for x in (g,columns,cues,bodies))
    for a,b in offsets(policy["stable"]=="corners"):
        shifted,v=displace(columns,cues,a,b)
        t=step.decide(g,shifted,policy)
        if policy.get("caution"):
            from . import serve_tail_caution as caution
            t=caution.restrict(g,shifted,t,policy["caution"])
        conf=policy["recovery"]
        allowed=protection.vote(v,shifted,True,t,conf)
        allowed=sight.restrict(v,bodies,allowed,conf)
        answer=np.minimum(answer,np.maximum(allowed,0))
    result=base.copy()
    result[selected]=answer
    return result
