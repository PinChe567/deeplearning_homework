"""Train or apply FAST on time-ordered, plane-resolved fly movies."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from fast import Unet_Lite, Projection_Loss, sampler, generate_subimages

HERE = Path(__file__).resolve().parents[1]
TRAIN = ["L03", "L05", "L06", "L08"]
C, SEED, PATCH, STEPS = 4, 123, 64, 2400


def network():
    return Unet_Lite(in_channels=C, out_channels=C, final_sigmoid=True,
                     f_maps=[64, 64, 64], num_groups=32).to(memory_format=torch.channels_last)


def load(cache, key):
    m = json.loads((cache / f"{key}.json").read_text())
    x = np.load(cache / f"{key}.npy", mmap_mode="r")[:len(m["ids"])]
    assert len(x) == len(m["ms"]) and np.all(np.diff(m["ms"]) > 0)
    return x, m


def segments(m):
    dt = np.diff(m["ms"])
    cut = np.where((np.diff(m["ids"]) != 1) | (dt > 1.5 * np.median(dt)))[0] + 1
    return [(int(i), int(j)) for i, j in zip(np.r_[0, cut], np.r_[cut, len(dt)+1])]


def stats(x):
    # First eight valid frames per plane. No per-frame brightness fit.
    ref = x[:8].astype("float64")
    return ref.mean((0, 2, 3)).astype("f"), ref.std((0, 2, 3)).clip(1e-6).astype("f")


def patches(cache, rng):
    sources = []
    for key in TRAIN:
        x, m = load(cache, key)
        starts = np.array([i for a, b in segments(m) for i in range(a, b-C)])
        sources.append((x, starts, *stats(x)))
    while True:
        samples = []
        for _ in range(2):
            x, starts, mu, sd = sources[rng.integers(len(sources))]
            t = rng.choice(starts)
            z = rng.integers(x.shape[1])
            y, u = rng.integers(0, x.shape[-1] - PATCH + 1, 2)
            block = (x[t:t+C+1, z, y:y+PATCH, u:u+PATCH] - mu[z]) / sd[z]
            block = np.rot90(block, rng.integers(4), axes=(-2, -1))
            samples.append(block if rng.random() < .5 else block[:, :, ::-1])
        batch = torch.from_numpy(np.stack(samples))
        flip = torch.rand(len(samples), C, 1, 1) < .5
        x, y = batch[:, :-1], batch[:, 1:]
        yield torch.where(flip, x, y), torch.where(flip, y, x)


def train(cache, output):
    torch.manual_seed(SEED)
    data = patches(cache, np.random.default_rng(SEED))
    model = network().train()
    project = Projection_Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0001, amsgrad=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.0001)
    print("Training on", TRAIN, sum(p.numel() for p in model.parameters()), "parameters", flush=True)
    tick = perf_counter()
    history = []
    for step in range(1, STEPS + 1):
        x, target = next(data)
        g1, g2 = sampler(x, step)
        x1 = generate_subimages(x, g1)
        y2 = generate_subimages(target, g2)
        with torch.no_grad():
            teacher = generate_subimages(model(x.contiguous(memory_format=torch.channels_last)), g1)
        pred = model(x1.contiguous(memory_format=torch.channels_last))
        st = F.mse_loss(pred, y2) + project(pred, y2)
        sc = F.mse_loss(pred, teacher)
        optimizer.zero_grad(set_to_none=True)
        (st + sc).backward()
        optimizer.step()
        schedule.step()
        history.append([st.item(), sc.item()])
        if step % 100 == 0 or step == 1:
            print(step, "ST, SC", np.mean(history[-100:], 0).round(5),
                  f"{perf_counter()-tick:.1f}s", flush=True)
        if step % 400 == 0:
            torch.save({"state_dict": model.state_dict(), "step": step,
                        "loss": np.array(history).reshape(-1, 100, 2).mean(1).tolist()},
                       output)
    return model.eval()


def restore(weights):
    net = network()
    payload = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict(payload["state_dict"])
    return net.eval()

def projection(x):
    # Compare identical full-field XY projections to avoid varying z choices.
    return x.max(axis=1) if x.shape[1] > 1 else x[:, 0]


@torch.inference_mode()
def predict(model, movie, boundaries, stride=1):
    """C-frame estimates are combined with equal weights, never across a gap."""
    mu, sd = stats(movie[:, None])
    out = np.zeros_like(movie, dtype="f")
    n = np.zeros(len(movie), dtype=np.int32)
    for start, end in boundaries:
        if end-start < C:
            # No adjacent four-frame context. Leave missing, do not invent data.
            continue
        steps = list(range(start, end-C+1, stride))
        if steps[-1] != end-C:
            steps.append(end-C)
        for j in steps:
            a = (movie[j:j+C] - mu[0]) / sd[0]
            inp = torch.from_numpy(a[None]).contiguous(memory_format=torch.channels_last)
            pred = model(inp)[0].numpy()
            out[j:j+C] += pred
            n[j:j+C] += 1
    if not np.all(n):
        raise ValueError("Isolated block shorter than C. Report it separately before analysis.")
    out /= n[:, None, None]
    return out * sd[0] + mu[0]


def run_one(cache, key, model):
    x, meta = load(cache, key)
    movie = projection(x)
    tick = perf_counter()
    predictions = predict(model, movie, segments(meta))
    seconds = perf_counter() - tick
    assert np.isfinite(predictions).all()
    np.save(cache / (key + "_fast.npy"), predictions)
    print(key, len(movie), "frames", f"{seconds:.1f}s, {len(movie)/seconds:.2f} fps", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--weights", type=Path, default=HERE/"results"/"fast.pt")
    parser.add_argument("--train", action="store_true", help="New fit using L03, L05, L06 and L08")
    parser.add_argument("--ids", nargs="+", help="Subset of recordings, e.g. V2 V3")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(4 if args.train else args.threads)
    if args.train:
        args.weights = args.scratch / "retrained.pt"
        train(args.scratch, args.weights)
        torch.set_num_threads(args.threads)
    model = restore(args.weights)
    if torch.load(args.weights, weights_only=True, map_location="cpu")["step"] != STEPS:
        raise ValueError("Use a fully trained checkpoint.")
    items = args.ids or sorted(p.stem for p in args.scratch.glob("[LV]*.json"))
    if not items:
        parser.error("Run prepare.py first.")
    for key in items:
        run_one(args.scratch, key, model)


if __name__ == "__main__":
    main()
