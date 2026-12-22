"""Independent motion check for proposed contacts. Uses the assigned player's pose only."""
import csv
import numpy as np


def evidence(t, kp, when, pid):
    lo, hi = np.searchsorted(t, [when-.85, when+.36])
    seq = t[lo:hi] - when
    p = kp[lo:hi, pid]
    # YOLO may zero x,y if a keypoint's confidence is below its drawing threshold.
    valid = (np.isfinite(p).all(axis=2) & (p[:,:,2] >= .5)
             & (p[:,:,0] > 0) & (p[:,:,1] > 0))
    torso_ok = valid[:,[5,6,11,12]].all(axis=1)
    hips = p[:,[11,12],:2].mean(axis=1)
    shoulders = p[:,[5,6],:2].mean(axis=1)
    height = np.linalg.norm(shoulders-hips, axis=1)
    torso_ok &= height >= 3
    raised = False
    swing = horizontal = 0.
    samples = 0
    for wrist in [9,10]:
        rel = (p[:,wrist,:2]-hips)/np.maximum(height,1)[:,None]
        ok = torso_ok & valid[:,wrist] & (np.linalg.norm(rel,axis=1)<3.4)
        raised |= bool(np.any(ok & (seq <= .14) & (rel[:,1] < -1.46)))
        idx = np.flatnonzero(ok & (np.abs(seq)<=.35))
        samples = max(samples,len(idx))
        if len(idx)<3:
            continue
        # Require a displacement close to contact, not a single errant wrist.
        for j in range(1,len(idx)):
            left,right=idx[:j],idx[j:]
            if seq[left[-1]] < -.24 or seq[right[0]] > .24:
                continue
            before = np.median(rel[left[-3:]],axis=0)
            after = np.median(rel[right[:3]],axis=0)
            delta = after-before
            swing = max(swing, float(np.linalg.norm(delta)))
            horizontal = max(horizontal,abs(float(delta[0])))
    return samples, swing, horizontal, raised


def movement(t,foot,boxes,tc,pid):
    lo,hi=np.searchsorted(t,[tc-.55,tc+.95])
    span=[]
    for pl in (pid,1-pid):
        pts=foot[lo:hi,pl]
        pts=pts[np.isfinite(pts).all(axis=1)]
        if len(pts)<4:
            span.append(None)
        else:
            dx,dy=np.percentile(pts,90,axis=0)-np.percentile(pts,10,axis=0)
            span.append(float(np.hypot(dx,dy*.55)))
    lo,hi=np.searchsorted(t,[tc-.36,tc+.36])
    b=boxes[lo:hi,pid]
    b=b[np.isfinite(b).all(axis=1)]
    width_change=0.
    if len(b)>=4:
        w=b[:,2]-b[:,0]
        width_change=float((np.percentile(w,90)-np.percentile(w,10))/max(1,np.median(b[:,3]-b[:,1])))
    return span[0],span[1],width_change


def filter_rows(rows,t,kp,foot,boxes):
    accepted, audit = [], []
    last = None
    rally = shot = 0
    for row in rows:
        x=dict(row)
        tc=float(x["time"])
        n, swing, dx, raised=evidence(t,kp,tc,int(x["pid"]))
        start=last is None or row["rally"]!=last["rally"] or tc-float(last["time"])>3.0
        reason=""
        own,opp,width=movement(t,foot,boxes,tc,int(x["pid"]))
        moving=(own or 0)>=.48
        reacting=(opp or 0)>=.68
        waiting=own is not None and opp is not None and own<.46 and opp<.52
        overhead=raised and swing>=.55
        # A box changing shape plus both players moving can support a partially
        # occluded swing. Standing on the baseline by itself never qualifies.
        body=moving and reacting and width>=.12
        if waiting and not overhead:
            reason="stationary players"
        elif x["type"]=="serve":
            if not (overhead or ((body and (swing>=.55 or width>=.16)) or (moving and swing>=.9 and dx>=.6 and width>=.15))):
                reason="unsupported service motion"
        elif float(x["conf"])==.5 and float(x["dx"])==0 and float(x["lat"])==0:
            reason="missing stroke direction"
        elif n<3 and not body:
            reason="insufficient reliable wrist positions"
        elif not body and (swing<.39 or dx<.20):
            reason="weak swing"
        if not reason:
            if start:
                rally+=1
                shot=0
            shot+=1
            x.update(rally=rally,shot=shot)
            accepted.append(x)
            last=row
        audit.append(dict(time=x["time"],player=x["player"],original=row["type"],
                          result="excluded" if reason else x["type"],reason=reason,
                          samples=n,swing=round(swing,3),horizontal=round(dx,3),raised=int(raised),movement=own,opponent_movement=opp,width_change=round(width,3)))
    return accepted,audit


def apply_filter(src, pose, tracks, dst, audit_path):
    with open(src,encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        fields=reader.fieldnames
        rows=list(reader)
    with np.load(pose,allow_pickle=False) as data, np.load(tracks,allow_pickle=False) as tr:
        t=data["t"]
        slots=data["near_id"].astype(int)
        order=np.stack([slots,1-slots],axis=1)
        ind=np.arange(len(t))[:,None]
        feet=tr["foot_slot"][ind,order]
        boxes=tr["box_slot"][ind,order]
        good, audit = filter_rows(rows,t,data["kp"],feet,boxes)
    for path,cols,items in [(dst,fields,good),(audit_path,list(audit[0]) if audit else ["time"],audit)]:
        with open(path,"w",encoding="utf-8",newline="") as fh:
            writer=csv.DictWriter(fh,fieldnames=cols)
            writer.writeheader()
            writer.writerows(items)
    return len(good),len(rows)
