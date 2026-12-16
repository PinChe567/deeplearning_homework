"""Network-independent evaluation for real recordings and a known rotating signal."""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["Input", "Gaussian", "Mean3", "FAST", "FAST+LF"]
cv2.setNumThreads(1)


def blur(x, sigma):
    return np.stack([cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101) for a in x])


def variant(x, y, blocks, which):
    if which == "Input":
        return x
    if which == "FAST":
        return y
    if which == "Gaussian":
        return blur(x, 1.0)
    if which == "Mean3":
        out = np.empty_like(x)
        for a, b in blocks:
            out[a] = (x[a] + x[a+1]) / 2
            out[b-1] = (x[b-1] + x[b-2]) / 2
            out[a+1:b-1] = (x[a:b-2] + x[a+1:b-1] + x[a+2:b]) / 3
        return out
    if which == "FAST+LF":
        # Our diagnostic extension, outside the paper's model.
        # Restore low spatial frequencies of the input, independently at each t.
        return y + blur(x - y, 3.0)
    raise ValueError(which)


def save_rows(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow({k: (f"{v:.7g}" if isinstance(v, (np.floating, float)) else v)
                                 for k,v in row.items()})


def load_recording(cache, key):
    from run import load, projection, segments
    x, meta = load(cache, key)
    y = np.load(cache / f"{key}_fast.npy", mmap_mode="r")
    x = projection(x)
    assert len(x) == len(meta['ids']) and x.shape == y.shape
    return meta, x, y, segments(meta)


def corr(x, y):
    return float(np.corrcoef(x.ravel(), y.ravel())[0, 1])


def grid(x):
    """Non-overlapping 32 × 32 px grid on the inner 224 × 224 px field."""
    return x[:,16:-16,16:-16].reshape(len(x), 7, 32, 7, 32).mean((2,4), dtype="float64").reshape(len(x), -1)


def flicker(x, blocks):
    """Median of the spatial RMS of successive differences. Includes real motion."""
    vals = []
    for a, b in blocks:
        for i in range(a, b-1, 60):
            d = np.diff(x[i:min(b,i+61),16:-16,16:-16], axis=0)
            vals.extend(np.sqrt((d*d).mean((1,2), dtype="float64")))
    return np.median(vals)


def region(x, box):
    u, v, w, h = np.rint(np.array(box) * x.shape[-1] / 1024).astype(int)
    return x[:,v:h,u:w].mean((1,2), dtype="float64")


def dff(trace, time, start=8, stop=16):
    baseline = trace[(time >= start) & (time < stop)].mean()
    if not (np.isfinite(baseline) and baseline > 0):
        raise ValueError(f"Invalid baseline {baseline} in [{start}, {stop})")
    return 100 * (trace / baseline - 1)


def responses(m, roi_traces):
    time = np.array(m["ms"]) / 1000
    rows = []
    for roi, ref in m["reference"].items():
        for event in m["events"]:
            a, b = event["start"], event["end"]
            on = (time >= a) & (time < b)
            row = dict(id=m["id"], roi=roi, odor=event["label"], onset_s=a, end_s=b,
                       n_on=int(on.sum()), n_base=int(((time >= a-10) & (time < a-2)).sum()))
            row["ImageJ_pct"] = dff(np.array(ref), time, a-10, a-2)[on].mean()
            for name in METHODS:
                row[name+"_pct"] = dff(roi_traces[name][roi], time, a-10, a-2)[on].mean()
            rows.append(row)
    return rows


def ring_sectors(x, center, radii, low=.68, high=1.30):
    yy, xx = np.indices(x.shape[1:])
    u, v = (xx-center[0])/radii[0], (yy-center[1])/radii[1]
    radius = np.hypot(u, v)
    ok = (radius >= low) & (radius <= high)
    phase = np.arctan2(v,u) % (2*np.pi)
    bins = (phase*16/(2*np.pi)).astype(int)
    return np.array([x[:,ok & (bins==i)].mean(1, dtype="float64") for i in range(16)]).T


def harmonic(signal):
    angles = np.exp(2j*np.pi*(np.arange(16)+.5)/16)
    return signal @ angles/16


def circular_distance(z, ref):
    return np.abs(np.degrees(np.angle(z * np.conj(ref))))


def quantify(cache, key):
    from run import TRAIN
    meta, x, y, blocks = load_recording(cache, key)
    raw = grid(x)
    raw_diff = flicker(x, blocks)
    raw_mean = x[:,16:-16,16:-16].mean(0, dtype="float64")
    rows, roi_traces, angles = [], {}, {}
    t = np.array(meta["ms"]) / 1000
    valid_pairs = np.concatenate([np.arange(a, b-1) for a,b in blocks])
    for name in METHODS:
        out = variant(x, y, blocks, name)
        g = grid(out)
        change = flicker(out, blocks)
        avg = out[:,16:-16,16:-16].mean(0, dtype="float64")
        gr = [corr(v,w) for v,w in zip(raw.T,g.T) if min(np.std(v),np.std(w))>1e-9]
        row = dict(id=key, source=meta["source"],
                   split="fit" if key in TRAIN else ("public" if key.startswith("V") else "held-out"),
                   method=name, frames=len(x), last_s=t[-1], segments=len(blocks),
                   pairs=len(valid_pairs), missing=" ".join(map(str,meta["absent"])),
                   invalid=" ".join(map(str,meta["invalid"])),
                   step_rms=change, step_reduction_pct=100*(1-change/raw_diff),
                   median_grid_r=np.median(gr), mean_image_r=corr(raw_mean,avg),
                   grid_difference_r=corr(np.diff(g,axis=0)[valid_pairs], np.diff(raw,axis=0)[valid_pairs]),
                   mean_bias_pct=100*(avg.mean()/raw_mean.mean()-1),
                   L01_phase_shift_deg="", L01_amplitude_ratio="", imagej_trace_r="",
                   source_sha256=meta["sha256"] if name=="Input" else "")
        if key == "L01":
            f = ring_sectors(out, (116,120), (35,26))
            a = harmonic(100*(f / np.percentile(f,20,axis=0) - 1))
            angles[name] = a
            base = angles["Input"]
            strong = np.abs(base) >= np.median(np.abs(base))
            row["L01_phase_shift_deg"] = np.median(circular_distance(a[strong],base[strong]))
            row["L01_amplitude_ratio"] = np.median(np.abs(a[strong])/np.abs(base[strong]))
        if key.startswith("V"):
            roi_traces[name] = {k:region(out,v) for k,v in meta["boxes"].items()}
            row["imagej_trace_r"] = np.median([corr(trace,np.array(meta["reference"][roi]))
                                              for roi,trace in roi_traces[name].items()])
        rows.append(row)
        del out
    return rows, responses(meta,roi_traces) if roi_traces else []


def simulate(seed):
    """Synthetic ring with a narrow moving hot spot and four known 90° jumps."""
    yy,xx = np.indices((128,128))
    u,v = (xx-63.5)/38, (yy-63.5)/30
    radius, angle = np.hypot(u,v), np.arctan2(v,u)
    t = np.arange(100)
    phi = np.radians((2.5*t + 90*(t//20))%360)
    annulus = np.exp(-.5*((radius-1)/.19)**2)
    spot = np.exp(6*(np.cos(angle[None]-phi[:,None,None])-1))
    clean = (.18 + (.23+.26*spot)*annulus + .09*np.exp(-radius**2/1.8)).astype("f")
    rng = np.random.default_rng(seed)
    noisy = rng.poisson(clean*100)/100 + rng.normal(0,.025,clean.shape)
    return clean, noisy.astype("f"), np.exp(1j*phi)


def ssim(a, b):
    """Mean local SSIM with 11px Gaussian window, sigma 1.5 and range 1."""
    def smooth(x):
        return np.stack([cv2.GaussianBlur(f,(11,11),1.5)[5:-5,5:-5] for f in x])
    ma, mb = smooth(a), smooth(b)
    va, vb = smooth(a*a)-ma*ma, smooth(b*b)-mb*mb
    cov = smooth(a*b)-ma*mb
    return np.mean(((2*ma*mb+.01**2)*(2*cov+.03**2)) /
                   ((ma*ma+mb*mb+.01**2)*(va+vb+.03**2)))


def positive_control(weights, dest, threads=4):
    import torch
    from run import predict, restore
    torch.set_num_threads(threads)
    net = restore(weights)
    data, examples = [], {}
    for seed in (21,22,23):
        clean, x, phase = simulate(seed)
        blocks = [(0,len(x))]
        den = predict(net, x, blocks)
        amp = np.abs(harmonic(ring_sectors(clean,(63.5,63.5),(38,30))))
        jumps = np.array([20,40,60,80])
        slow = np.min(np.abs(np.arange(len(x))[:,None] - jumps[None]), axis=1) >= 4
        for name in METHODS:
            out = variant(x, den, blocks, name)
            z = harmonic(ring_sectors(out,(63.5,63.5),(38,30)))
            err = circular_distance(z, phase)
            data.append(dict(seed=seed, method=name, psnr_db=-10*np.log10(np.mean((out-clean)**2)),
                             ssim=ssim(clean,out), slow_mae_deg=err[slow].mean(),
                             jump_mae_deg=err[jumps].mean(), jump_gain=np.mean(np.abs(z[jumps])/amp[jumps])))
            if seed==21:
                examples[name] = out
        print("Ring test", seed, flush=True)
    save_rows(dest/"simulation.csv", data)
    return data, examples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scratch", type=Path, nargs="?")
    p.add_argument("--output", type=Path, default=Path("reproduced"))
    p.add_argument("--demo", action="store_true", help="Offline ring test with known truth")
    p.add_argument("--weights", type=Path, default=ROOT/"results"/"fast.pt")
    p.add_argument("--figures", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.demo:
        data, examples = positive_control(args.weights, args.output)
        for name in METHODS:
            r = [a for a in data if a["method"]==name]
            print(name, {k:round(float(np.mean([x[k] for x in r])),3) for k in list(r[0])[2:]})
        if args.figures:
            from figures import control_plot
            control_plot(args.output, data, examples)
    if args.scratch:
        rows, events = [], []
        files = sorted(args.scratch.glob("[LV]*_fast.npy"))
        if not files:
            p.error("Run inference first.")
        for path in files:
            key = path.name.split("_")[0]
            metrics, windows = quantify(args.scratch,key)
            print(key, "FAST change (%)", round(metrics[3]["step_reduction_pct"],2),
                  "median r", round(metrics[3]["median_grid_r"],3), flush=True)
            rows.extend(metrics)
            events.extend(windows)
        save_rows(args.output/"recordings.csv",rows)
        save_rows(args.output/"odor_windows.csv",events)
        if args.figures:
            from figures import plots
            plots(args.scratch, args.output, rows, events)
    elif not args.demo:
        p.error("Pass the scratch folder or use --demo.")


if __name__ == "__main__":
    main()
