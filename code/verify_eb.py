"""Offline audit of event directions, timestamps, frame status and masks. Requires only NumPy."""
from pathlib import Path
import csv,argparse
import numpy as np

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def audit(root):
    stats=read(root/'coverage.csv')
    events=read(root/'events.csv')
    assert len(stats)==12
    for k in ['L08','L09']:
        table=read(root/f'{k}_frames.csv')
        assert len(table)==6*706
        phases={}
        for z in range(1,6):
            with np.load(root/f'{k}_z{z}.npz',allow_pickle=False) as archive:
                for mode in (['fast','raw'] if z==3 else ['fast']):
                    def array(s):return archive[mode+'_'+s]
                    frame=array('sample').astype(int)
                    ids=array('stack')
                    tm=array('time')
                    assert len(ids)==(706 if k=='L08' else 705)
                    assert set(range(706))-set(ids)==(set() if k=='L08' else {20})
                    assert np.all(np.diff(tm)>0) and np.isclose(tm[-1],133.911 if k=='L08' else 133.912)
                    q=[a for a in table if a['source']==mode and int(a['z'])==z]
                    assert len(q)==706
                    assert [i for i,r in enumerate(q) if r['status']=='missing']==([] if k=='L08' else [20])
                    x,y=array('x').astype(float)-56,array('y').astype(float)-56
                    _,_,rx,ry=array('ellipse')
                    phi=np.arctan2(y/ry,x/rx)
                    rho=np.hypot(y/ry,x/rx)
                    assert np.all((rho>=.55)&(rho<=1.30))
                    w=np.maximum(array('df').astype(float),0)
                    def count(a):return np.bincount(frame,weights=a,minlength=len(ids))
                    vector=count(np.cos(phi)*w)+1j*count(np.sin(phi)*w)
                    valid=(count(w>0)>=8)&(abs(vector)>=.35*count(w))&(array('ecc')>0)
                    calc=np.degrees(np.angle(vector))%360
                    exported=np.array([float(q[i]['aqua_deg'] or 'nan') for i in ids])
                    assert np.array_equal(valid,np.isfinite(exported))
                    assert np.all(np.abs((exported[valid]-calc[valid]+180)%360-180)<.000002)
                    data=array('sector_F')
                    harmonic=(data/np.percentile(data,20,axis=0)-1)@np.exp(1j*np.arange(16)*np.pi/8)
                    sector=np.array([float(q[i]['sector_deg'] or 'nan') for i in ids])
                    assert np.max(abs((sector-np.angle(harmonic,deg=True)+180)%360-180))<.000002
                    for i,j in enumerate(ids):
                        assert int(q[j]['stack'])==j and abs(float(q[j]['time_s'])-tm[i])<.000001
                    def subset(r):return r['recording']==k and r['source']==mode and int(r['z'])==z
                    rec=next(a for a in stats if subset(a))
                    assert int(rec['events'])==len(set(array('event')))==sum(subset(a) for a in events)
                    assert int(rec['valid'])==valid.sum()
                    for status in ('valid','no_event','registration','weak','diffuse','missing'):
                        assert sum(a['status']==status for a in q)==int(rec[status])
                    print(k,z,mode,rec['events'],'events,',int(valid.sum()),'angles /',len(ids))
                    if z==3:phases[mode]=exported
        gap=np.abs((phases['raw']-phases['fast']+180)%360-180)
        print(k,'shared valid frames:',np.isfinite(gap).sum(),'median raw/FAST angle difference:',round(float(np.nanmedian(gap)),2),'deg')
    print('PASS: every frame and all 12 plane/condition combinations match the archived detector output.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',nargs='?',type=Path,default=Path(__file__).resolve().parents[1]/'results/eb')
    audit(p.parse_args().root)

