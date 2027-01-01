"""Learned, monotone right-edge edits in deciseconds on top of frozen v16s.

A cue gives the elapsed time since the most recent active tick, bounded by
a short lookback. Nonnegative readouts mean adding evidence at a fixed
eligible edge can only reduce the proposed cut. The original end always wins
when the guard abstains. Identifiers and annotations never enter this module.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import torch
from . import serve_temporal_edit as temporal, serve_edge_risk as risk
from .intervals import edl_parts,read_json,sha256


LOOKBACK=44
CAP=25


def eligible(edl):
    mode=edl.get("readout",{})
    return (not edl["fallback_full_source"] and edl["audio"]=="present"
         and edl["condition"]=="aligned" and not mode.get("silent_recovery")
         and not mode.get("visual_reserve") and "guard" in mode)


def guard_inputs(b,edl,clocks,scores):
    duration,kept=edl_parts(edl)
    left,right=np.asarray(kept,dtype=float).T
    width=(right-left)*10
    valid=(left>0)&(right<duration-1e-6)&(width>=38)&eligible(edl)
    valid &= ~risk.fall_veto(b,edl)
    samples=b["a_clocks"]
    reliable=np.zeros_like(valid)
    age=np.full(len(kept),-1.)
    gap=age.copy()
    best=age.copy()
    uncertainty=age.copy()
    if len(samples):
        inside=((samples[None,:]>=left[:,None]) & (samples[None,:]<right[:,None])
                & (b["a_score"]>=.8))
        reliable=inside.any(1)
        last=inside.shape[1]-1-inside[:,::-1].argmax(1)
        age=(right-samples[last])*10
        gap=age-10*np.maximum(b["z_end"][last],b["z_old_end"][last])
        best=age-10*np.minimum(b["z_end"][last],b["z_old_end"][last])
        uncertainty=10*(b["z_tail"][last]-b["z_end"][last])
        for x in (gap,best,age,uncertainty):
            x[~reliable]=-1
    z,w=scores[:2]
    impact=(z[:,1]>=-1.) | (w[:,1]>=-1.) | (b["x_cue"]>=.8)
    seen=impact[clocks]
    since=(~np.maximum.accumulate(seen,axis=1)).sum(1)-4
    return dict(valid=valid,reliable=reliable,width=width,age=age,gap=gap,best=best,
                uncertainty=uncertainty,since=since)


def room(g,limit,minimum,hit,anchor,quantile,guard):
    """Cap deletion and protect both signal estimates of serve contact."""
    if not(1<=limit<=CAP and minimum>=34 and hit>=12 and anchor>=17
           and quantile in ("none","best","gap") and guard>=-6):
        raise ValueError("Unsafe limits")
    safe=np.minimum(g["width"]-minimum,g["since"]-hit)
    if quantile!="none":
        safe=np.minimum(safe,g[quantile]-guard)
        safe=np.where(g["reliable"],np.minimum(safe,g["age"]-anchor),0)
    else:
        safe=np.where(g["reliable"],np.minimum(safe,g["age"]-anchor),safe)
    return np.floor(np.where(g["valid"],safe,0).clip(0,limit)+1e-6).astype(int)


def measure(b,edl,scores):
    """Vector at each clip end. Include 0.4s just beyond the clip as a veto."""
    n=len(b["x_cue"])
    if len(scores)<2 or any(z.shape!=(n,5) or not np.isfinite(z).all() for z in scores):
        raise ValueError("Invalid timeline")
    duration,kept=edl_parts(edl)
    if not -.0001<=n/10-duration<=.1001:
        raise ValueError("Different signal clock")
    end=np.rint(np.array(kept)[:,1]*10).astype(int)
    clocks=np.clip(end[:,None]-1-np.arange(-4,LOOKBACK),0,n-1)
    g=guard_inputs(b,edl,clocks,scores)
    columns={}
    def add(name,v,levels):
        peaked=np.maximum.accumulate(v[clocks],axis=1)[:,4:]
        for t in levels:
            columns[name+"@"+str(t)]=(peaked<t).sum(1)
    raw=b["raw"].max(0)
    for name in ("best","active","live","track","risk","vision_any","cue","last","blocked"):
        v=b["x_"+name]
        add(name,v,[-6,-4,-2,0,2] if name!="blocked" else [.25])
    add("unsettled",-b["x_settled"],[-7,-5,-3,-1])
    add("ongoing",raw[:,7],[-6,-4,-2,0,2])
    add("activity",raw[:,4],[-6,-4,-2,0,2])
    add("retry",raw[:,0],[-6,-4,-2,0])
    add("threat",np.maximum(raw[:,7],b["x_best"]),[-6,-4,-2,0])
    for j,z in enumerate(scores):
        for k,c in enumerate(("play","contact","late","end","rally")):
            add(str(j)+"."+c,z[:,k],[-5,-3,-2,-1,0,1,2,3,4])
    for name in ("gap","best","age"):
        columns["est."+name]=np.clip(g[name],0,LOOKBACK).astype(int)
    return g,columns


def propose(g,columns,params):
    ceilings=room(g,**params["limits"])
    votes=[np.zeros_like(ceilings)]
    for row in params["rows"]:
        if not np.isfinite(row["bias"]) or not -LOOKBACK<=row["bias"]<=2:
            raise ValueError("Unexpected intercept")
        weights=row["weights"]
        if (not weights or min(weights.values())<0 or not np.isfinite(sum(weights.values()))
             or sum(weights.values())>1.251):
            raise ValueError("Invalid tail weights")
        value=sum(columns[k]*v for k,v in sorted(weights.items()))
        votes.append(np.floor(value+row["bias"]+1e-7).astype(int))
    return np.minimum(ceilings,np.maximum.reduce(votes))


def apply(edl,steps):
    _,kept=edl_parts(edl)
    if (steps.shape!=(len(kept),) or not np.issubdtype(steps.dtype,np.integer)
         or steps.min()<0 or steps.max()>CAP or (not eligible(edl) and steps.any())):
        raise ValueError("Ineligible edit")
    spans=[dict(start=l,end=round(r-t/10,6) if t else r)
           for (l,r),t in zip(kept,steps.tolist(),strict=True)]
    out=dict(edl,kept=spans)
    edl_parts(out)
    return out


def load(folder:Path,device,expected):
    cfg=folder/"tail.json"
    doc=read_json(cfg)
    if doc["base_settings"]!=expected or doc["version"]!=1:
        raise ValueError("Mismatched v16s settings")
    nets=[]
    for item in doc["networks"]:
        path=folder/item["name"]
        if not path.resolve().is_relative_to(folder.resolve()) or sha256(path)!=item["sha256"]:
            raise ValueError("Invalid finish layer")
        weights=torch.load(path,map_location="cpu",weights_only=True)
        model=temporal.Readout(weights["mode"])
        model.load_state_dict(weights["state"],strict=True)
        nets.append(model.eval().to(device))
    return doc,nets,sha256(cfg)


@torch.inference_mode()
def finish(state,base,calls,observations):
    doc,nets,digest=state
    out=base
    eligible_edge=eligible(base) and bool(observations)
    changes=[]
    if eligible_edge:
        bank,x,z,w=observations
        scores=[z,w]+[temporal.predict(net,x) for net in nets]
        g,columns=measure(bank,base,scores)
        steps=propose(g,columns,doc["parameters"])
        out=apply(base,steps)
        changes=[dict(clip=int(i),ticks=int(steps[i])) for i in np.flatnonzero(steps)]
    stamp=dict(settings=digest,version=doc["name"],parent=base["mode"],eligible=eligible_edge,
        changes=changes,ticks=sum(row["ticks"] for row in changes))
    out=dict(out,tail_edit=stamp)
    if eligible_edge:
        out["mode"]=doc["name"]
    return out,dict(calls,tail_edit=stamp)
