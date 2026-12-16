"""FAST on registered time series from each z plane. Never mix planes in a time window."""
from pathlib import Path
import argparse, csv, json, random, time, hashlib
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from fast import Projection_Loss, sampler, generate_subimages
from run import network, restore, segments, predict, load, C, SEED

HOME = Path(__file__).resolve().parents[1]
REF = HOME / "results" / "eb"
ORIGINS = {"L08":(133,118,33,38),"L09":(121,117,32,38)}
DIGEST = {"L08":"4a817c0ab912895c66c27397b235b0c57a9f678566d807cc8e2d22406a668d2e",
          "L09":"d85d1a10acbe874f3f42845cbc92493d6efa828df444517b6082b095ae78db6d"}
H = 72
STEPS_PER_PLANE = 4
EPOCHS = 100

def preprocess(cache, work):
    with (REF/"alignment.csv").open() as f:
        rows=list(csv.reader(f))[1:]
    for k,(cx,cy,rx,ry) in ORIGINS.items():
        movie,meta=load(cache,k)
        assert meta["sha256"]==DIGEST[k], "Use the specified input stacks with these fixed transforms."
        info=np.asarray([r[1:] for r in rows if r[0]==k],dtype=np.float64)
        assert np.array_equal(info[:,0],meta["ids"]) and np.allclose(info[:,1]*1000,meta["ms"])
        xy=info[:,2:].reshape(len(info),5,3)
        blocks=segments(meta)
        np.savez(work/(k+"_meta.npz"),ids=info[:,0].astype(int),tm=info[:,1],xy=xy,blocks=blocks,roi=[cx,cy,rx,ry])
        for z in range(5):
            dest=work/f"{k}_z{z+1}_raw.npy"
            a=np.empty((len(info),H*2,H*2),np.float32)
            for t, (dx,dy,score) in enumerate(xy[:,z,:]):
                mat=np.float32([[1,0,cx-H+dx],[0,1,cy-H+dy]])
                a[t]=cv2.warpAffine(movie[t,z],mat,(2*H,2*H),
                    flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT_101)
            np.save(dest,a)
            print(k,z+1,a.shape,blocks,flush=True)

def train(work):
    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rng=np.random.default_rng(SEED)
    model=network().train()
    opt=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=1e-4,amsgrad=True)
    project=Projection_Loss()
    sources=[]
    for k in ORIGINS:
        blocks=np.load(work/f"{k}_meta.npz")["blocks"]
        for z in range(1,6):
            raw=np.load(work/f"{k}_z{z}_raw.npy",mmap_mode='r')
            mu=raw[:8].mean(dtype='float64').astype('f')
            sd=raw[:8].std(dtype='float64').astype('f')
            # Cover all temporal positions over the fit. A window never bridges missing #20.
            eligible=np.array([i for a,b in blocks for i in range(a,b-C)])
            starts=list(eligible[::C+1])
            for a,b in blocks:
                starts.extend([a,b-C-1])
            starts=np.unique(starts)
            coverage=np.zeros(len(raw),dtype=bool)
            for t in starts:coverage[t:t+C+1]=True
            assert coverage.all()
            order=rng.permutation(starts)
            filler=rng.choice(eligible,EPOCHS*STEPS_PER_PLANE-len(starts))
            sources.append((raw,mu,sd,rng.permutation(np.r_[order,filler])))
    tick=time.time()
    history=[]
    step=0
    for epoch in range(EPOCHS):
        losses=[]
        for j in rng.permutation(len(sources)*STEPS_PER_PLANE):
            raw,mu,sd,order=sources[j//STEPS_PER_PLANE]
            t=order[epoch*STEPS_PER_PLANE+j%STEPS_PER_PLANE]
            y,x=rng.integers(0,H*2-64+1,2)
            crop=(raw[t:t+C+1,y:y+64,x:x+64]-mu)/sd
            crop=np.rot90(crop,rng.integers(4),axes=(1,2))
            if rng.random()<.5:crop=crop[:,:,::-1]
            batch=torch.from_numpy(crop.copy()[None])
            flip=torch.rand(1,C,1,1)<.5
            a,b=batch[:,:-1],batch[:,1:]
            x=torch.where(flip,a,b)
            y=torch.where(flip,b,a)
            step+=1
            g1,g2=sampler(x,step)
            with torch.no_grad():
                target=generate_subimages(model(x.contiguous(memory_format=torch.channels_last)),g1)
            pred=model(generate_subimages(x,g1).contiguous(memory_format=torch.channels_last))
            noisy=generate_subimages(y,g2)
            st=F.mse_loss(pred,noisy)+project(pred,noisy)
            sc=F.mse_loss(pred,target)
            opt.zero_grad(set_to_none=True)
            (st+sc).backward()
            opt.step()
            losses.append([st.item(),sc.item()])
        history.append(np.mean(losses,0).tolist())
        if epoch==0 or (epoch+1)%5==0:
            print(epoch+1,step,history[-1],round(time.time()-tick,1),'s',flush=True)
            torch.save(dict(state_dict=model.state_dict(),step=step,loss=history),work/"eb_fast.pt")
    with (work/'loss.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['epoch','spatiotemporal','scale_consistency'])
        w.writerows([[i+1,*l] for i,l in enumerate(history)])
    return model.eval()

def infer(model,work):
    start=time.time()
    for z in (3,2,4,1,5):
        for k in ORIGINS:
            f=work/f"{k}_z{z}_raw.npy"
            raw=np.load(f)
            blocks=np.load(work/f"{k}_meta.npz")["blocks"]
            out=predict(model,raw,blocks,stride=1)
            assert np.isfinite(out).all()
            tmp=work/f"{k}_z{z}_tmp.npy"
            np.save(tmp,out)
            tmp.replace(work/f"{k}_z{z}_fast.npy")
            print(k,z,len(out),round(time.time()-start,2),'s',flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cache',type=Path,help='Directory prepared with prepare.py --local')
    cli.add_argument('work',type=Path)
    cli.add_argument('--train',action='store_true',help='Retrain instead of using included weights')
    cli.add_argument('--threads',type=int,default=4)
    args=cli.parse_args()
    args.work.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    preprocess(args.cache,args.work)
    model=train(args.work) if args.train else restore(REF/'eb_fast.pt')
    infer(model,args.work)

