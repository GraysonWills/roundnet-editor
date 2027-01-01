"""Continuous point-state prediction and source-clock scoring for recent games."""
from __future__ import annotations

import math
import numpy as np

from .intervals import overlap


def union(intervals):
    result = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if result and a <= result[-1][1] + 1e-7:
            result[-1] = (result[-1][0], max(b, result[-1][1]))
        else:
            result.append((a,b))
    return result


def subtract(intervals, exclusions):
    output = []
    exclusions = union(exclusions)
    for a, b in union(intervals):
        cursor = a
        for c, d in exclusions:
            if d <= cursor:
                continue
            if c >= b:
                break
            if c > cursor:
                output.append((cursor, min(b, c)))
            cursor = max(cursor, d)
            if cursor >= b:
                break
        if cursor < b:
            output.append((cursor,b))
    return output


def record_interval(item):
    if isinstance(item, (list, tuple)):
        return tuple(map(float,item))
    if "start" in item and "end" in item:
        return float(item["start"]), float(item["end"])
    if "start_ms" in item and "end_ms" in item:
        return float(item["start_ms"])/1000, float(item["end_ms"])/1000
    raise ValueError(f"Expected source-clock bounds: {item}")


def kind(item):
    return str(item.get("kind", item.get("type","point"))) if isinstance(item,dict) else "point"


def marker_time(item):
    if isinstance(item, (int,float)):
        return float(item)
    if not isinstance(item,dict):
        return None
    if item.get("event_ms") is not None:
        return float(item["event_ms"])/1000
    for key in ("marker","event_seconds","marker_seconds"):
        if item.get(key) is not None:
            return float(item[key])
    return None


def game_labels(game):
    a, b = float(game["start"]), float(game["end"])
    rows = game.get("points", game.get("events", []))
    points, markers, pairs = [], {}, []
    for row in rows:
        marker = marker_time(row)
        if marker is not None:
            markers[marker] = kind(row)
        if isinstance(row,dict) and not ({"start","end"} <= row.keys() or {"start_ms","end_ms"} <= row.keys()):
            continue
        s, e = record_interval(row)
        if not a-.02 <= s < e <= b+.02:
            raise ValueError(f"{game['game_id']} invalid point {(s,e)} in {(a,b)}")
        s,e = max(s,a), min(e,b)
        points.append((s,e))
        if marker is not None:
            pairs.append((marker, s, e, kind(row)))
    for row in game.get("markers", []):
        marker = marker_time(row)
        if marker is None:
            raise ValueError(f"Missing event time in {row}")
        markers[marker] = kind(row)
    if any(not a-.02 <= t <= b+.02 for t in markers):
        raise ValueError(f"{game['game_id']} marker out of game")
    partials = list(map(record_interval,game.get("protected_segments",[])))
    protected = union(points+partials)
    coverage = [(a,b)] if game.get("dense_points") else list(map(record_interval,game.get("coverage_windows",[])))
    resets = list(map(record_interval, game.get("resets",[])))
    if any(not a-.02 <= s < e <= b+.02 for s,e in coverage+resets+partials):
        raise ValueError(f"{game['game_id']} reset or coverage out of range")
    coverage = union((max(a,s),min(b,e)) for s,e in coverage)
    resets = union((max(a,s),min(b,e)) for s,e in resets)
    if overlap(resets,protected) > .02:
        raise ValueError(f"{game['game_id']} explicit resets overlap protected points")
    explicit = subtract(resets, protected)
    # A complete annotation of point-window bounds implies the complement is outside
    # those reference windows. Explicit reset labels are still counted separately.
    negatives = union(explicit + subtract(coverage,protected))
    complete = bool(game.get("dense_markers") or (game.get("dense_points") and len(pairs)==len(points) and points))
    human = []
    if game.get("human_edit_windows"):
        human = union(map(record_interval,game["human_edit_windows"]))
    elif complete and pairs and len(pairs)==len(markers):
        human = union((s,e) for _,s,e,_ in pairs)
    elif game.get("dense_points") and points:
        human = union(points)
    return dict(points=sorted(points), partials=partials, protected=protected,human=human, pairs=pairs, markers=sorted(markers.items()), marker_complete=complete,
                coverage=coverage, explicit=explicit, negatives=negatives)


def span(intervals):
    return sum(b-a for a,b in intervals)


def scores(game, labels, keep):
    a, b = game["start"], game["end"]
    kept = union(keep)
    if any(s < a-1e-5 or e > b+1e-5 for s,e in kept):
        raise ValueError("Keep interval outside game")
    cut = subtract([(a,b)], kept)
    pts = labels["points"]
    action = union(pts)
    lost = overlap(action,cut)
    clipped = [(s,e) for s,e in pts if overlap([(s,e)],cut) > .001]
    verified = overlap(labels["negatives"],cut)
    partial_lost = overlap(union(labels["partials"]),cut)
    total_protected_lost = overlap(labels["protected"],cut)
    first_last = [(min(s for s,_ in pts),max(e for _,e in pts))] if pts else []
    inner_removed = overlap(first_last,cut)
    before_first = overlap([(a,first_last[0][0])],cut) if pts else 0
    after_last = overlap([(first_last[0][1],b)],cut) if pts else 0
    human = labels["human"]
    return dict(game_seconds=b-a, kept_seconds=span(kept), cut_seconds=span(cut),
                cut_count=len(cut), points=len(pts), clipped_points=len(clipped),
                clipped_windows=clipped, reference_seconds=span(action), reference_seconds_lost=lost,
                labeled_nonpoint_seconds=span(labels["negatives"]), labeled_nonpoint_cut_seconds=verified,
                explicit_reset_seconds=span(labels["explicit"]), explicit_reset_cut_seconds=overlap(labels["explicit"],cut),
                partial_protected_seconds=span(union(labels["partials"])),partial_protected_seconds_lost=partial_lost,
                total_protected_seconds_lost=total_protected_lost,
                cut_inside_first_last_labeled_point_seconds=inner_removed,
                cut_before_first_labeled_point_seconds=before_first,cut_after_last_labeled_point_seconds=after_last,
                games_with_full_reference=int(bool(human)),
                human_edit_seconds=span(human),model_kept_on_full_reference_games_seconds=span(kept) if human else 0,
                matched_human_edit_seconds=overlap(human,kept),human_edit_lost_seconds=overlap(human,cut),
                matching_supplied_human_cut_seconds=(span(cut)-overlap(human,cut)) if human else 0,
                unreviewed_cut_seconds=max(0,span(cut)-total_protected_lost-verified))


def segment_mean(x, lo, hi):
    """Mean bounded window at each time bin. hi is inclusive."""
    ii = np.arange(len(x))
    a, b = np.clip(ii+lo,0,len(x)-1), np.clip(ii+hi+1,1,len(x))
    a = np.minimum(a,b-1)
    prefix = np.pad(np.cumsum(x,axis=0,dtype=np.float64),((1,0),(0,0)))
    return ((prefix[b]-prefix[a])/(b-a)[:,None]).astype("f4")


def temporal_features(appearance, motion, audio):
    """Frozen scene projection plus motion/audio context before and after each bin."""
    gen = np.random.default_rng(1729)
    proj = gen.standard_normal((appearance.shape[1],48), dtype=np.float32)/math.sqrt(appearance.shape[1])
    scene = np.log1p(np.maximum(0,appearance.astype("f4"))) @ proj
    # Subtract a game's typical appearance to reduce dependence on camera and kit color.
    relative = scene-np.median(scene,axis=0)
    change = np.abs(np.diff(scene,axis=0,prepend=scene[:1]))
    motion = np.log1p(80*np.maximum(motion.astype("f4"),0))
    audio = audio.astype("f4")
    base = np.column_stack([motion, audio, change.mean(1), change.max(1)])
    rel = base - np.median(base,axis=0)
    # The evidence on either side of a candidate point is especially informative
    # for short serves and the transition between a return and the ensuing reset.
    before = segment_mean(base,-4,-1)
    after = segment_mean(base,1,4)
    return np.column_stack([scene,relative,base,rel,before,after,
                            segment_mean(base,-1,1),segment_mean(base,-8,8),
                            after-before,segment_mean(relative,-3,3)])


def label_bins(edges, labels):
    targets = np.full(len(edges)-1, -1, dtype="i1")
    for s,e in labels["negatives"]:
        # A negative bin must itself be completely outside action.
        targets[(edges[:-1]>=s-1e-8) & (edges[1:]<=e+1e-8)] = 0
    for s,e in labels["protected"]:
        targets[(edges[:-1]<e) & (edges[1:]>s)] = 1
    return targets


def training_bins(edges,labels):
    y = label_bins(edges,labels)
    confidence = np.ones(len(y),dtype="f4")
    if labels["human"] and labels["marker_complete"]:
        # Published scoring windows are a human editing target. Missing unscored
        # attempts make their complement less reliable than an observed reset.
        guards = union([(a-3,b+3) for a,b in labels["protected"]]+[(t-3,t+3) for t,_ in labels["markers"]])
        eligible = y==-1
        for a,b in guards:
            eligible &= (edges[1:]<=a) | (edges[:-1]>=b)
        y[eligible],confidence[eligible] = 0,.2
    return y,confidence


def design(x, center, scale, nonlinearity):
    z = np.clip((x-center)/scale,-6,6)
    return np.column_stack([np.ones(len(z),dtype="f4"),z,np.tanh(z @ nonlinearity)])


def fit_head(samples):
    """Direct ridge edit to the point-state readout of the frozen representation."""
    xs, ys, ws = [], [], []
    for sample in samples:
        x,y = sample[:2]
        confidence = sample[2] if len(sample)>2 else np.ones(len(y))
        accepted = y>=0
        if not accepted.any():
            continue
        x,y,confidence = x[accepted],y[accepted],confidence[accepted]
        w = np.zeros(len(y))
        for label in (0,1):
            strong = (y==label)&(confidence>=1)
            weak = (y==label)&(confidence<1)
            if strong.any():
                w[strong] = (.8 if weak.any() else 1.)/strong.sum()
            if weak.any():
                w[weak] = .2/weak.sum()
        xs.append(x); ys.append(y); ws.append(w)
    if not xs:
        raise ValueError("No verified training labels")
    x,y,w = np.concatenate(xs),np.concatenate(ys),np.concatenate(ws)
    if len(np.unique(y)) != 2:
        raise ValueError("Training requires a point window and a confirmed reset")
    for k in (0,1):
        selected = y==k
        w[selected] /= 2*w[selected].sum()
    center = (w @ x).astype("f4")
    scale = np.maximum(.02,np.sqrt(w @ ((x-center)**2))).astype("f4")
    gen = np.random.default_rng(1730)
    nonlinearity = gen.standard_normal((x.shape[1],128),dtype=np.float32)/math.sqrt(x.shape[1])
    matrix = design(x,center,scale,nonlinearity).astype("f8")
    gram = matrix.T @ (matrix*w[:,None])
    ridge = np.full(len(gram),.06)
    ridge[0] = 1e-8
    target = 2*y.astype("f8")-1
    weight = np.linalg.solve(gram + np.diag(ridge), matrix.T @ (w*target))
    # One readout-only residual edit. It expands undersized margins on training
    # examples of either class. Neither thresholds nor held-out games enter this step.
    margin = target*(matrix@weight)
    correction = target*np.clip(.5-margin,0,.75)
    delta = .6*np.linalg.solve(gram+np.diag(ridge),matrix.T@(w*correction))
    return dict(center=center,scale=scale,nonlinearity=nonlinearity,
                weight_before=weight.astype("f4"),weight_delta=delta.astype("f4"),weight=(weight+delta).astype("f4"))


def predict_head(x, head, weight="weight"):
    return design(x,head["center"],head["scale"],head["nonlinearity"]) @ head[weight]


def decoded(edges, score, threshold, handle, min_wait):
    """Keep either side of every predicted action, bridging short internal pauses."""
    if threshold is None:
        return [(float(edges[0]),float(edges[-1]))]
    quiet = np.asarray(score)<threshold
    switches = np.flatnonzero(np.diff(np.r_[False,quiet,False]))
    cuts = []
    for i,j in switches.reshape(-1,2):
        a,b = edges[i]+handle,edges[j]-handle
        if b-a>=min_wait:
            cuts.append((a,b))
    return subtract([(float(edges[0]),float(edges[-1]))],cuts)


def marker_offsets(labels, q, pad):
    samples = [(max(0,t-a),max(0,b-t)) for group in labels for t,a,b,_ in group["pairs"]]
    if not samples:
        return None
    global_ = np.quantile(samples,q,axis=0,method="higher") + pad
    kinds = sorted({k for group in labels for _,_,_,k in group["pairs"]})
    by_kind = {}
    for k in kinds:
        rows = [(max(0,t-a),max(0,b-t)) for group in labels for t,a,b,kk in group["pairs"] if kk==k]
        local = np.quantile(rows,q,axis=0,method="higher") + pad
        by_kind[k] = ((len(rows)*local+32*global_)/(len(rows)+32)).tolist()
    return {"global":global_.tolist(),"by_kind":by_kind,"q":q,"padding":pad}


def marker_windows(game, labels, offsets):
    a,b = game["start"],game["end"]
    if offsets is None or not labels["marker_complete"] or not labels["markers"]:
        return [(a,b)]
    kept = []
    for t,k in labels["markers"]:
        before,after = offsets["by_kind"].get(k,offsets["global"])
        kept.append((max(a,t-before),min(b,t+after)))
    return union(kept)
