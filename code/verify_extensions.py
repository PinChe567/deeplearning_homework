"""Audit the two EB projections, vector combination and odor windows without a GPU or private movies."""
import argparse
from pathlib import Path
import numpy as np
from verify_eb import read

def close(x,y,tol=1.1e-6):
    np.testing.assert_allclose(x,y,atol=tol,rtol=0,equal_nan=True)

def projections(root):
    dest=root/'combined'
    frames=read(dest/'frames.csv')
    sums=read(dest/'coverage.csv')
    events=read(dest/'events.csv')
    phases={}
    for k in ['L08','L09']:
        ids=np.array([j for j in range(706) if k!='L09' or j!=20])
        n=len(ids)
        def vectors(path,prefix):
            with np.load(path) as a:
                get=lambda s:a[prefix+s]
                close(ids,get('stack'))
                t=get('sample').astype(int)
                w=np.clip(get('df').astype(float),0,None)
                rx,ry=get('ellipse')[-2:]
                x=(get('x').astype(float)-56)/rx
                y=(get('y').astype(float)-56)/ry
                dist=np.hypot(x,y)
                assert (dist>=.55).all() and (dist<=1.30).all()
                S=np.zeros(n,complex)
                np.add.at(S,t,w*(x+1j*y)/dist)
                mass=np.bincount(t,weights=w,minlength=n)
                count=np.bincount(t,weights=w>0,minlength=n)
                ok=(get('ecc')>0)&(count>=8)&(abs(S)>=.35*mass)
                return S,mass,ok,len(np.unique(get('event'))),get('time')
        for method in ['MIP','Mean','Weighted']:
            table=[r for r in frames if r['recording']==k and r['z']==method]
            assert len(table)==706 and all(int(r['stack'])==j for j,r in enumerate(table))
            assert [j for j,r in enumerate(table) if r['status']=='missing']==([] if k=='L08' else [20])
            summary=next(s for s in sums if s['recording']==k and s['method']==method)
            if method=='Weighted':
                S=np.zeros(n,complex)
                mass=np.zeros(n)
                planes=[[] for _ in ids]
                for z in range(1,6):
                    V,W,ok,_,tm=vectors(root/'eb'/f'{k}_z{z}.npz','fast_')
                    S[ok]+=V[ok]
                    mass[ok]+=W[ok]
                    for i in np.flatnonzero(ok):planes[i].append('Z'+str(z))
                valid=(mass>0)&(abs(S)>=.35*mass)
                for i,j in enumerate(ids):assert table[j]['contributing_planes']=='|'.join(planes[i])
                assert sum(valid[i] and len(p)>1 for i,p in enumerate(planes))==int(summary['valid_with_multiple_planes'])
            else:
                S,mass,valid,num,tm=vectors(dest/f'{k}_{method}.npz','')
                assert int(summary['events'])==num==sum(e['recording']==k and e['z']==method for e in events)
            close(tm,[float(table[j]['time_s']) for j in ids])
            measured=np.array([float(table[j]['aqua_deg'] or 'nan') for j in ids])
            assert np.array_equal(valid,np.isfinite(measured))
            assert int(summary['valid'])==valid.sum()==sum(r['status']=='valid' for r in table)
            close((np.angle(S[valid],deg=True)-measured[valid]+180)%360,180)
            close(abs(S[valid])/mass[valid],[float(table[j]['R']) for j in ids[valid]])
            phases[k,method]=measured
            print(k,method,int(valid.sum()),'accepted /',n)
    for r in read(dest/'agreement.csv'):
        diff=np.abs((phases[r['recording'],r['first']]-phases[r['recording'],r['second']]+180)%360-180)
        assert np.isfinite(diff).sum()==int(r['shared'])
        close(np.nanmedian(diff),float(r['median_abs_difference_deg']),2e-6)

def odor(root):
    dest=root/'odor'
    frames=read(dest/'frames.csv')
    events=read(dest/'events.csv')
    windows=read(dest/'windows.csv')
    assert len(frames)==2088 and len(windows)==10
    with np.load(dest/'detections.npz') as data:
        for summary in read(dest/'summary.csv'):
            k=summary['recording']
            get=lambda name:data[k+'_'+name]
            t,roi,pt=get('time'),get('roi'),get('points')
            assert len(t)==696 and np.all(np.diff(t)>0)
            f=[r for r in frames if r['recording']==k]
            close(t,[float(r['time_s']) for r in f])
            assert all(i==int(r['frame']) for i,r in enumerate(f))
            masks=np.zeros((696,128,128),dtype=np.uint16)
            masks[pt['t'],pt['y'],pt['x']]=pt['label']
            assert not masks[:,roi==0].any() and np.count_nonzero(masks)==len(pt)
            area=100*np.mean(masks[:,roi>0]>0,axis=1)
            close(area,[float(r['area_pct']) for r in f])
            assert (area>0).sum()==int(summary['frames_with_event'])
            for name,(l,u,r,b) in zip(get('names'),get('boxes')):
                close(100*np.mean(masks[:,u:b,l:r]>0,axis=(1,2)),[float(v[name+'_pct']) for v in f])
            peaks=[]
            for row in (v for v in events if v['recording']==k):
                points=pt[pt['label']==int(row['event'])]
                idx=np.unique(points['t'])
                mass=np.bincount(points['t'],weights=np.maximum(points['df'],0))
                peak=idx[np.argmax(mass[idx])]
                assert peak==int(row['peak_frame'])
                peaks.append(t[peak])
            peaks=np.array(peaks)
            assert len(peaks)==int(summary['events_in_roi'])==len(np.unique(pt['label']))
            stim=[w for w in windows if w['recording']==k]
            assert len(stim)==len(get('windows'))
            for w,(a,b) in zip(stim,get('windows')):
                assert a==float(w['start_s']) and b==float(w['end_s'])
                for part,lo,hi in [('pre',2*a-b,a),('odor',a,b)]:
                    selected=(t>=lo)&(t<hi)
                    close(area[selected].mean(),float(w[part+'_mean_pct']))
                    assert selected.sum()==int(w[part+'_frames'])
                    assert (area[selected]>0).sum()==int(w[part+'_active_frames'])
                    assert ((peaks>=lo)&(peaks<hi)).sum()==int(w[part+'_peaks'])
                    assert len(np.unique(pt['label'][selected[pt['t']]]))==int(w[part+'_events'])
                close(float(w['odor_mean_pct'])-float(w['pre_mean_pct']),float(w['delta_pp']),2e-6)
            print(k,len(peaks),'events,',len(t),'frames,',len(stim),'stimuli')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path(__file__).resolve().parents[1]/'results')
    root=p.parse_args().root
    if (root/'combined').exists():projections(root)
    if (root/'odor').exists():odor(root)
    assert (root/'combined').exists() or (root/'odor').exists()
    print('PASS for the extension tables found in',root)
