"""Run the submitted FAST weights on a simulated ring. Optionally run the Fiji detector too."""
from pathlib import Path
import argparse
import numpy as np
import torch
from run import restore,predict
from eb_angles import plane,write

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,default=Path('reproduced/demo'))
p.add_argument('--fiji',type=Path)
p.add_argument('--jdk',type=Path)
p.add_argument('--aqua',type=Path)
args=p.parse_args()
args.work=args.output
args.work.mkdir(exist_ok=True,parents=True)
args.resume=False
if any([args.jdk,args.aqua,args.fiji]) and not all([args.jdk,args.aqua,args.fiji]):
    p.error("Pass --jdk, --aqua and --fiji together.")
rng=np.random.default_rng(123)
# This is an artificial time course, not a private recording.
yy,xx=np.mgrid[-72:72,-72:72]
q=xx/33+1j*yy/38
ring=np.exp(-.5*((abs(q)-1)/.18)**2)
t=np.arange(160)
baseline=210+100*ring
clean=np.broadcast_to(baseline,(len(t),144,144)).copy()
for onset,deg in [(25,45),(60,145),(95,240),(130,320)]:
    spatial=np.exp(12*(np.cos(np.angle(q)-np.deg2rad(deg))-1))
    age=t-onset
    pulse=np.where(age>=0,(1-np.exp(-np.maximum(age,0)/1.7))*np.exp(-np.maximum(age,0)/8),0)
    clean+=125*ring*spatial*pulse[:,None,None]
noisy=(rng.poisson(clean*5)/5).astype('f')
torch.set_num_threads(4)
root=Path(__file__).resolve().parents[1]
model=restore(root/'results/eb/eb_fast.pt')
out=predict(model,noisy,[(0,len(t))])
assert out.shape==clean.shape and np.isfinite(out).all()
print('Synthetic input and output shape:',out.shape)
for label,data in [('Input',noisy),('FAST',out)]:
    print(label,'RMSE to known signal:',round(float(np.sqrt(np.mean((data-clean)**2))),3))
k='DEMO'
np.save(args.work/'DEMO_z3_raw.npy',noisy)
np.save(args.work/'DEMO_z3_fast.npy',out)
if args.aqua:
    import eb_aqua
    np.savez(args.work/'DEMO_meta.npz',ids=t,tm=t*.19,blocks=np.array([[0,len(t)]]),roi=[72,72,33,38])
    mat=np.load(args.work/'DEMO_meta.npz')
    eb_aqua.process(args,eb_aqua.prepare(args),k,3,'fast')
    rows,stats,events,_,_,_=plane(args.work,k,3,'fast',mat,noisy,out,np.ones(len(t)))
    write(args.work/'demo_angles.csv',rows)
    print('Detected events:',stats['events'],'accepted frames:',stats['valid'])
    print('Individual peak directions:',[(int(e['peak_stack']),round(float(e['individual_peak_deg']),1)) for e in events])

