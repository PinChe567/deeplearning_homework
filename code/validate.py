"""Validate denoising using disjoint detector pixels, motion tests and added fluorescence."""
import argparse
from pathlib import Path
from prepare import collect
import cv2
import numpy as np
import torch
from analyze import METHODS, save_rows, ring_sectors, harmonic, circular_distance, variant
from run import HERE, TRAIN, load, segments, predict, restore
from bleach import series

CENTER = (116, 120)
RADII = (35, 26)
PAD = 48


def translations(c):
    """Register to the temporal mean of L01, using only a band-passed central crop."""
    def hp(f):
        a = f[52:188,48:184]
        return cv2.GaussianBlur(a,(0,0),1.3) - cv2.GaussianBlur(a,(0,0),8)
    template = hp(c.mean(0))
    term = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 60, 1e-5)
    scores, warps = [], []
    for frame in c:
        w = np.eye(2,3,dtype="f")
        score, w = cv2.findTransformECC(template,hp(frame),w,cv2.MOTION_TRANSLATION,term)
        scores.append(score)
        warps.append(w)
    return np.array(scores), np.stack(warps)


def register(movie, warps):
    return np.stack([cv2.warpAffine(f,w,f.shape[::-1],flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_REFLECT_101) for f,w in zip(movie,warps)])


def phase(movie, pad=0):
    f = ring_sectors(movie, (CENTER[0]-pad,CENTER[1]-pad), RADII)
    d = 100*(f/np.percentile(f,20,axis=0)-1)
    return d, harmonic(d)


def tracking(cache):
    m, raw, c, fast, info = series(cache,"L01")
    blocks = segments(m)
    scores, warps = translations(c)
    field = {name: variant(c,fast,blocks,name) for name in METHODS}
    before = {k:phase(v)[1] for k,v in field.items()}
    aligned = {k:register(v,warps) for k,v in field.items()}
    sectors, z = {}, {}
    for k, v in aligned.items():
        sectors[k], z[k] = phase(v)
    strong = abs(z["Input"]) >= np.median(abs(z["Input"]))
    return dict(m=m,raw=raw,c=c,fast=fast,info=info,blocks=blocks,warps=warps,scores=scores,
                sectors=sectors,z=z,field=field,pre=before,strong=strong)


def angle(z):
    return np.degrees(np.angle(z))%360


def row(test, key, n, values):
    return dict(test=test, id=key, n=n, **{k:float(values[k]) for k in METHODS})


def angular_checks(tr, dest, gaps):
    z, pre, strong = tr["z"], tr["pre"], tr["strong"]
    m, w = tr["m"], tr["warps"]
    # Hold the XY transforms and frame selection fixed when testing the gain.
    raw_z = phase(register(tr["raw"], w))[1]
    gain_shift = circular_distance(raw_z, z["Input"])
    traces = []
    for i,t in enumerate(m["ms"]):
        rec = dict(stack=m["ids"][i],time_s=t/1000,gain=tr["info"]["gain"][i],
                   dx_px=w[i,0,2],dy_px=w[i,1,2],ecc=tr["scores"][i],upper_half=int(strong[i]))
        for k in METHODS:
            rec[k+"_deg"] = angle(z[k][i])
            rec[k+"_magnitude_pct"] = abs(z[k][i])
        rec["Raw_deg"] = angle(raw_z[i])
        rec["Raw_magnitude_pct"] = abs(raw_z[i])
        rec["gain_shift_deg"] = gain_shift[i]
        for k in ["Raw", *METHODS]:
            rec[k+"_split_gap_deg"] = gaps[k][i]
        traces.append(rec)
    save_rows(dest/"phase.csv",traces)
    print("L01 registration ECC and translation range",min(tr["scores"]),w[:,:,2].min(0),w[:,:,2].max(0))
    print("L01 median |z|",np.median(abs(z["Input"])))
    print("L01 raw to corrected, same XY (deg)", np.median(gain_shift[strong]))
    print("L01 raw split gaps, upper and lower (deg)",
          np.median(gaps["Raw"][strong]), np.median(gaps["Raw"][~strong]))
    def shift(a,b):
        return np.median(circular_distance(a,b)[strong])
    return [row("median_shift_vs_corrected_deg","L01",strong.sum(),
                {k:shift(z[k],z["Input"]) for k in METHODS}),
            row("median_shift_due_to_xy_alignment_deg","L01",strong.sum(),
                {k:shift(z[k],pre[k]) for k in METHODS}),
            row("median_magnitude_ratio","L01",strong.sum(),
                {k:np.median(abs(z[k][strong])/abs(z["Input"][strong])) for k in METHODS})]


def halves(paths, x, idx):
    """Split each 4x4 bin into two 8-pixel checkerboards before the maximum over z."""
    size = 256-2*PAD
    a = np.empty((len(idx),size,size),dtype="f")
    b = np.empty_like(a)
    for j, i in enumerate(idx):
        ok, planes = cv2.imdecodemulti(np.fromfile(paths[i],np.uint8),cv2.IMREAD_UNCHANGED)
        assert ok and len(planes)==5
        a[j] = b[j] = 0
        for h, plane in enumerate(planes):
            f = plane[4*PAD:-4*PAD,4*PAD:-4*PAD].astype("f")
            avg_a = cv2.resize((f[::2,::2]+f[1::2,1::2])*.5,(size,size),interpolation=cv2.INTER_AREA)
            avg_b = cv2.resize((f[1::2,::2]+f[::2,1::2])*.5,(size,size),interpolation=cv2.INTER_AREA)
            assert np.allclose((avg_a+avg_b)*.5,x[i,h,PAD:-PAD,PAD:-PAD],atol=.001,rtol=0)
            np.maximum(a[j],avg_a,out=a[j])
            np.maximum(b[j],avg_b,out=b[j])
    return a,b


def split_test(cache,groups,key,net,tr):
    x,m = load(cache,key)
    mapping = {(n,ms):path for n,ms,path in groups[m["source"]]}
    paths = [mapping[k] for k in zip(m["ids"],m["ms"])]
    blocks = segments(m)
    if key=="L01":
        idx = np.arange(len(paths))
    else:
        start, end = max(blocks,key=lambda v:v[1]-v[0])
        mid = (start+end)//2
        idx = np.arange(mid-8,mid+8)
        assert start<=idx[0] and idx[-1]<end
        blocks = [(0,len(idx))]
    a,b = halves(paths,x,idx)
    def angle_gap(half_a, half_b):
        za, zb = [phase(register(v, tr["warps"]), PAD)[1] for v in (half_a, half_b)]
        return circular_distance(za, zb)
    # Evaluate the uncorrected halves before applying the shared gain in place.
    gaps = {"Raw": angle_gap(a, b)} if key == "L01" else {}
    with np.load(cache/f"{key}_trend.npz") as trend:
        gain = trend["gain"][idx,None,None].astype("f")
    a *= gain
    b *= gain
    fa,fb = predict(net,a,blocks), predict(net,b,blocks)
    err, gap, gap_low = {}, {}, {}
    def mse(x1,x2):
        return np.square(x1[:,8:-8,8:-8]-x2[:,8:-8,8:-8]).mean(dtype="float64")
    for k in METHODS:
        y1,y2 = variant(a,fa,blocks,k),variant(b,fb,blocks,k)
        err[k] = (mse(y1,b)+mse(y2,a))*.5
        if key=="L01":
            diff = angle_gap(y1,y2)
            gaps[k] = diff
            gap[k] = np.median(diff[tr["strong"]])
            gap_low[k] = np.median(diff[~tr["strong"]])
    change = {k:100*(1-err[k]/err["Input"]) for k in METHODS}
    rows = [row("cross_half_mse_gain_pct",key,len(idx),change)]
    if gap:
        rows.extend([row("median_split_angle_upper_deg",key,tr["strong"].sum(),gap),
                     row("median_split_angle_lower_deg",key,(~tr["strong"]).sum(),gap_low)])
    return rows, gaps


def pulse_test(cache,net):
    """Known addition on a real background. Score by paired subtraction at fixed times."""
    m,_,c,_,_ = series(cache,"L04")
    n = 192
    assert segments(m)[0][1]>=n
    base = np.ascontiguousarray(c[:n,80:176,80:176])
    times = np.asarray(m["ms"][:n])/1000
    onset = np.arange(16,n-8,24)
    yy,xx = np.indices(base.shape[1:])
    rr = np.hypot(yy-48,xx-48)
    roi = rr<=5
    profile = np.exp(-.5*(rr/6)**2)
    profile *= .15*base[:8,roi].mean()
    blocks = [(0,n)]
    y = predict(net,base,blocks)
    rows = []
    for tail, label in [(0,"one_frame"),(.5,"decay_500ms")]:
        shape = np.zeros(n)
        for i in onset:
            if tail:
                shape[i:i+16]=np.exp(-(times[i:i+16]-times[i])/tail)
            else:
                shape[i]=1.
        extra = (profile[None]*shape[:,None,None]).astype("f")
        plus = base+extra
        y_plus = predict(net,plus,blocks)
        height, leak = {}, {}
        for k in METHODS:
            output = variant(plus,y_plus,blocks,k)-variant(base,y,blocks,k)
            response = output[:,roi].mean(1)/extra[onset[0],roi].mean()*100
            height[k],leak[k] = np.median(response[onset]),np.median(response[onset-1])
        rows.extend([row(label+"_onset_pct","L04",len(onset),height),
                     row(label+"_one_frame_early_pct","L04",len(onset),leak)])
    return rows


def main(a):
    torch.set_num_threads(3)
    net = restore(a.weights)
    a.output.mkdir(exist_ok=True,parents=True)
    groups = {p.relative_to(a.local).as_posix():r for p,r in collect(a.local)[0].items()}
    tr = tracking(a.scratch)
    ring_rows, gaps = split_test(a.scratch,groups,"L01",net,tr)
    rows = angular_checks(tr,a.output,gaps) + pulse_test(a.scratch,net) + ring_rows
    for r in rows:
        print(r,flush=True)
    for key in ["L02","L04","L07","L09","L10","L11","L12","L13"]:
        new, _ = split_test(a.scratch,groups,key,net,tr)
        rows.extend(new)
        for r in new:
            print(r,flush=True)
    save_rows(a.output/"tests.csv",rows)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scratch",type=Path)
    ap.add_argument("--local",type=Path,required=True)
    ap.add_argument("--weights",type=Path,default=HERE/"results"/"fast.pt")
    ap.add_argument("--output",type=Path,default=Path("reproduced"))
    main(ap.parse_args())
