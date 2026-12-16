"""Run official AQuA-Fiji 1.1.3 on single planes of the FAST outputs and matched raw controls."""
from pathlib import Path
import argparse, csv, os, subprocess, tempfile, hashlib, time, shutil, sys
import numpy as np

SHA="b79c63d3f7199c2cac538c9398abf4cc5cef889007b04c94cdaff4bdc6e12a8e"
FIELDS=np.dtype([('t','>i4'),('y','>i4'),('x','>i4'),('label','>i4'),('df','>f4')])

def prepare(args):
    if hashlib.sha256(args.aqua.read_bytes()).hexdigest()!=SHA:
        raise ValueError('Expected the official 1.1.3 Aqua jar. Check the URL in the protocol.')
    classes=args.work/'classes'
    classes.mkdir(exist_ok=True)
    jars=[next((args.fiji/'jars').glob(s)) for s in ('ij-1*.jar','commons-math3*.jar','mines-jtk*.jar')]
    classpath=os.pathsep.join(map(str,[classes.resolve(),args.aqua.resolve(),*[p.resolve() for p in jars]]))
    subprocess.run([str(args.jdk/'javac'),'-encoding','UTF-8','-cp',classpath,'-d',str(classes),str(Path(__file__).with_name('EbAqua.java'))],check=True)
    return [str(args.jdk/'java'),'-Xmx2200m','-XX:+UseSerialGC','-cp',classpath,'va.vt.cbil.EbAqua']

def process(args,cmd,k,z,mode):
    stem=f"{k}_z{z}_{mode}"
    mat=np.load(args.work/f"{k}_meta.npz")
    xfile=args.work/(stem+".npy")
    if not xfile.exists(): raise FileNotFoundError(xfile)
    img=np.load(xfile,mmap_mode='r')
    rx,ry=mat['roi'][2:]
    for a,b in mat['blocks']:
        sid=int(mat['ids'][a])
        tag=f"{stem}_{sid}"
        output=args.work/(tag+'_labels.npz')
        x=np.rint(img[a:b,16:-16,16:-16]*16)
        assert np.isfinite(x).all() and x.min()>=0 and x.max()<=65535,(tag,x.min(),x.max())
        u=x.astype('>u2')
        digest=hashlib.sha256(u.tobytes()).hexdigest()
        if args.resume and output.exists():
            with np.load(output) as old:
                if old['sha'].item()==digest: continue
        with tempfile.TemporaryDirectory(dir=args.work) as temp:
            p=Path(temp).resolve()
            u.tofile(p/'input.bin')
            dt=np.median(np.diff(mat['tm'][a:b]))
            log=args.work/(tag+'.log')
            print('start',tag,len(x),round(dt,5),flush=True)
            t0=time.monotonic()
            with log.open('w') as fh:
                res=subprocess.run(cmd+[str(b-a),str(rx),str(ry),str(dt),str(p)],stdout=fh,stderr=subprocess.STDOUT)
            if res.returncode!=0 or not (p/'stages.csv').exists():
                raise RuntimeError(log.read_text(errors='replace')[-900:])
            points=np.fromfile(p/'points.bin',dtype=FIELDS)
            stats=list(csv.DictReader((p/'stages.csv').open()))[0]
            assert np.isfinite(points['df']).all()
            assert len(np.unique(points['label']))<=int(stats['final_events'])
            np.savez_compressed(output,points=points,sha=digest,first=a,last=b,**stats)
            print('done',tag,stats,len(points),round(time.monotonic()-t0,1),'s',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work',type=Path)
    ap.add_argument('--fiji',type=Path,required=True)
    ap.add_argument('--jdk',type=Path,required=True,help="JDK bin directory containing java and javac")
    ap.add_argument('--aqua',type=Path,required=True)
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--planes',nargs='+',type=int,default=[3,2,4,1,5])
    ap.add_argument('--recordings',nargs='+',default=['L08','L09'])
    ap.add_argument('--modes',nargs='+',default=['fast','raw'])
    args=ap.parse_args()
    cmd=prepare(args)
    errors=[]
    for z in args.planes:
        for mode in args.modes:
            for k in args.recordings:
                try: process(args,cmd,k,z,mode)
                except Exception as ex:
                    print("Failed",k,z,mode,str(ex),flush=True)
                    errors.append([k,z,mode])
    if errors:raise RuntimeError(errors)

if __name__=='__main__': main()

