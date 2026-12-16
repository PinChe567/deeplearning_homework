"""Project already registered, individually denoised EB planes, preserving time gaps.
Internal view numbers 6 and 7 mean maximum and average, never physical depths.
"""
from pathlib import Path
import argparse, shutil
import numpy as np

def project(source, work):
    work.mkdir(parents=True,exist_ok=True)
    for k in ['L08','L09']:
        meta=source/f'{k}_meta.npz'
        if source.resolve()!=work.resolve(): shutil.copyfile(meta,work/meta.name)
        n=len(np.load(meta)['ids'])
        for mode in ['fast','raw']:
            layers=[np.load(source/f'{k}_z{z}_{mode}.npy',mmap_mode='r') for z in range(1,6)]
            assert all(x.shape==(n,144,144) for x in layers)
            for v in [6,7]:
                out=np.lib.format.open_memmap(work/f'{k}_z{v}_{mode}.npy',mode='w+',shape=layers[0].shape,dtype=np.float32)
                for a in range(0,n,48):
                    data=np.stack([x[a:a+48] for x in layers])
                    out[a:a+48]=np.max(data,axis=0) if v==6 else np.mean(data,axis=0,dtype=np.float64)
                print(k,mode,v,out.shape,out.min(),out.max(),flush=True)
                del out

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    ap.add_argument('work',type=Path)
    args=ap.parse_args()
    project(args.source,args.work)
