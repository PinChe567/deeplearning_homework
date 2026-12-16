"""Full-length AQuA-Fiji detection on the FAST output for the public odor movies."""
from pathlib import Path
import argparse, csv, hashlib, json, subprocess, tempfile, time
import numpy as np
from eb_aqua import prepare,FIELDS

KEYS=['V1','V2','V3']
SIZE=128

def inputs(work,key):
    m=json.loads((work/f'{key}.json').read_text())
    tm=np.array(m['ms'])/1000
    assert len(tm)==696 and m['ids']==list(range(len(tm))) and np.all(np.abs(np.diff(tm)-.190)<.002)
    # All original map rectangles, excluding TH background. Pixel boundaries in the detector grid.
    boxes={s:np.rint(np.array(coords)*SIZE/1024).astype(int).tolist() for s,coords in m['boxes'].items()}
    roi=np.zeros((SIZE,SIZE),np.uint8)
    for x,y,x2,y2 in boxes.values():
        assert 0<=x<x2<=SIZE and 0<=y<y2<=SIZE
        roi[y:y2,x:x2]=1
    fast=np.load(work/f'{key}_fast.npy',mmap_mode='r')
    assert fast.shape==(len(tm),2*SIZE,2*SIZE)
    film=fast.reshape(len(tm),SIZE,2,SIZE,2).mean((2,4))
    # One fixed offset and scale per entire movie. Never normalize individual frames.
    offset=max(0.,-float(film.min()))
    u=np.rint((film+offset)*16)
    assert u.min()>=0 and u.max()<=65535
    u=u.astype('>u2')
    digest=hashlib.sha256(u.tobytes()+roi.tobytes()).hexdigest()
    return m,tm,boxes,roi,u,offset,digest

def detect(args,cmd,key):
    m,tm,boxes,roi,u,offset,digest=inputs(args.work,key)
    file=args.work/(key+'_labels.npz')
    if args.resume and file.exists():
        with np.load(file) as a:
            if a['sha'].item()==digest:return
    with tempfile.TemporaryDirectory(dir=args.work) as tmp:
        p=Path(tmp).resolve()
        u.tofile(p/'input.bin')
        roi.tofile(p/'mask.bin')
        log=args.work/(key+'_aqua.log')
        print('start',key,len(u),int(roi.sum()),offset,flush=True)
        t0=time.monotonic()
        with log.open('w') as fh:
            r=subprocess.run(cmd+[str(len(tm)),'1','1',str(np.median(np.diff(tm))),str(p),str(SIZE)],stdout=fh,stderr=subprocess.STDOUT)
        if r.returncode or not (p/'stages.csv').exists():
            raise RuntimeError(log.read_text(errors='replace')[-1400:])
        points=np.fromfile(p/'points.bin',dtype=FIELDS)
        with (p/'stages.csv').open() as f:stats=next(csv.DictReader(f))
        assert np.isfinite(points['df']).all() and roi[points['y'],points['x']].all()
        assert len(np.unique(points['label']))<=int(stats['final_events'])
        np.savez_compressed(file,points=points,sha=digest,offset=offset,**stats)
        print('done',key,stats,len(points),round(time.monotonic()-t0,1),'s',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work',type=Path)
    ap.add_argument('--fiji',type=Path,required=True)
    ap.add_argument('--jdk',type=Path,required=True)
    ap.add_argument('--aqua',type=Path,required=True)
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--ids',nargs='+',choices=KEYS,default=KEYS)
    args=ap.parse_args()
    cmd=prepare(args)
    for key in args.ids:detect(args,cmd,key)
