"""Pre-inference trend correction. No per-frame histogram stretching."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from run import load, restore, segments, predict, projection, HERE, TRAIN
from analyze import save_rows, grid, flicker, corr, variant


def exp_fit(t, r):
    """Nonnegative single exponential with an offset. Fit robustly over a tau grid."""
    t = t - t[0]
    best = None
    for tau in np.geomspace(2*np.median(np.diff(t)), 2*t[-1], 96):
        v = np.exp(-t/tau)
        d = np.stack((v, np.ones_like(t)), axis=1)
        w = np.ones(len(t))
        for _ in range(5):
            a, b = np.linalg.lstsq(d*w[:,None], r*w, rcond=None)[0]
            if a < 0:
                a, b = 0., np.median(r)
            if b < 0:
                b = 0.
                a = np.sum(w*w*r*v)/np.sum(w*w*v*v)
            err = r-(a*v+b)
            scale = max(1e-6,1.4826*np.median(abs(err-np.median(err))))
            w = np.sqrt(np.minimum(1.,1.345*scale/(abs(err)+1e-10)))
        cost = float(np.sum(np.abs(err)))
        if best is None or cost < best[0]:
            best = cost, a*v+b, tau
    return best[1], float(best[2])


def reference(movie, m):
    """Select moderate signal away from borders and the candidate ROI(s)."""
    avg = movie.mean(0,dtype="float64")
    y,x = np.indices(avg.shape)
    ok = (x>=16)&(y>=16)&(x<240)&(y<240)
    if m["id"] == "L01":
        ok &= ((x-116)/35)**2+((y-120)/26)**2>1.7**2
    for box in m.get("boxes",{}).values():
        a,b,c,d = np.rint(np.array(box)/4).astype(int)
        ok[b:d,a:c]=False
    lo,hi = np.percentile(avg[ok],[35,80])
    ok &= (avg>lo)&(avg<hi)
    train = (x//8+y//8)%2==0
    return [np.median(movie[:,ok&subset],axis=1).astype(float) for subset in (train,~train)]


def estimate(movie, m):
    ref, monitor = reference(movie, m)
    t = np.array(m["ms"])*.001
    fit,tau = exp_fit(t,ref)
    r2 = 1-np.sum((ref-fit)**2)/max(1e-12,np.sum((ref-ref.mean())**2))
    ratio = fit[0]/np.maximum(fit,1e-8)
    decline = 100*(1-fit[-1]/max(fit[0],1e-8))
    status = "corrected"
    if m["id"].startswith("V"):
        status = "rendered preview"
    elif decline < 1 or r2 < .5 or ratio.max()>1.7 or fit.min()<=0:
        status = "no reliable decay"
    gain = ratio if status=="corrected" else np.ones(len(t))
    return dict(gain=gain, check=monitor, ref=ref, fit=fit, t=t, tau=tau,
                r2=r2, drop=decline, status=status)


def drift(x):
    k=max(3,round(len(x)/10))
    return 100*(np.median(x[-k:])/np.median(x[:k])-1)


def process(cache, key, model):
    x,m=load(cache,key)
    blocks=segments(m)
    raw=projection(x)
    info=estimate(raw,m)
    corrected=raw*info["gain"].astype("f")[:,None,None]
    np.savez(cache/f"{key}_trend.npz",**info)
    if key.startswith("V"):
        return
    print(key,info['status'],'drift',round(drift(info['check']),2),
          round(drift(info['check']*info['gain']),2),flush=True)
    y=predict(model,corrected,blocks)
    assert np.isfinite(y).all()
    np.save(cache/f"{key}_normfast.npy",y)


def series(cache,key):
    x,m=load(cache,key)
    raw=projection(x)
    with np.load(cache/f"{key}_trend.npz") as z:
        info={k:z[k] for k in z}
    c=raw*info["gain"].astype("f")[:,None,None]
    y=np.load(cache/f"{key}_normfast.npy",mmap_mode="r")
    return m,raw,c,y,info


def summarize(cache,dest):
    rows=[]
    for p in sorted(cache.glob("L*_normfast.npy")):
        key=p.name.split("_")[0]
        m,x,c,y,z=series(cache,key)
        seg=segments(m)
        gridc=grid(c)
        fc=flicker(c,seg)
        row=dict(id=key,split="fit" if key in TRAIN else "held-out",frames=len(x),
                 status=str(z["status"]),fit_r2=float(z["r2"]),tau_s=float(z["tau"]),
                 gain_end=z["gain"][-1],drift_before_pct=drift(z["check"]),
                 drift_after_pct=drift(z["check"]*z["gain"]))
        for method in ["Gaussian","Mean3","FAST","FAST+LF"]:
            a=variant(c,y,seg,method)
            row[method+"_step_reduction_pct"]=100*(1-flicker(a,seg)/fc)
            row[method+"_trace_r"]=np.median([corr(u,v) for u,v in zip(gridc.T,grid(a).T)])
            del a
        rows.append(row)
        print(key, np.round([row["drift_before_pct"],row["drift_after_pct"],
                             row["FAST_step_reduction_pct"],row["FAST_trace_r"]],3),flush=True)
    save_rows(dest/"normalization.csv",rows)
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch",type=Path)
    parser.add_argument("--weights",type=Path,default=HERE/"results"/"fast.pt")
    parser.add_argument("--ids",nargs="+")
    parser.add_argument("--output",type=Path,default=Path("reproduced"))
    parser.add_argument("--summarize-only",action="store_true")
    a=parser.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    if not a.summarize_only:
        torch.set_num_threads(6)
        net=restore(a.weights)
        for key in a.ids or sorted(p.stem for p in a.scratch.glob("L??.json")):
            process(a.scratch,key,net)
    if not a.ids or a.summarize_only:
        summarize(a.scratch,a.output)
