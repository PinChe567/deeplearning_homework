"""Measure projected AQuA events and combine five independent plane vectors."""
from pathlib import Path
from itertools import combinations
import argparse, json
import numpy as np
import cv2
from eb_angles import KEYS, NAMES, write, encode, val, plane

VIEWS={6:'MIP',7:'Mean',8:'Weighted'}
EXTRA=NAMES+('no_valid_plane',)

def count(t,w,n):
    return np.bincount(t,weights=w,minlength=n)

def pooled(root,k,mat,mean_rows,mean_frames):
    """Sum unnormalized vectors only from individually accepted planes. Do not count 3D events."""
    ids=mat['ids']
    n=len(ids)
    yy,xx=np.mgrid[-56:56,-56:56]
    _,_,rx,ry=mat['roi']
    q=xx/rx+1j*yy/ry
    unit=np.exp(1j*np.angle(q))
    size=((abs(q)>=.55)&(abs(q)<=1.30)).sum()
    vectors=np.zeros(n,complex)
    mass=np.zeros(n)
    positives=np.zeros(n,int)
    any_event=np.zeros(n,bool)
    colors=np.zeros((n,112,112),'u1')
    strength=np.full(colors.shape,-1,dtype='f')
    layers=[[] for _ in ids]
    for z in range(1,6):
        with np.load(root/f'{k}_z{z}.npz') as a:
            for key,expected in [('stack',ids),('time',mat['tm']),('ellipse',mat['roi']),('ecc',mat['xy'][:,z-1,2])]:
                np.testing.assert_allclose(a['fast_'+key],expected)
            t,y,x=[a['fast_'+s].astype(int) for s in ['sample','y','x']]
            w=np.maximum(0.,a['fast_df'].astype(float))
            ecc=a['fast_ecc']
        any_event[t]=True
        v=w*unit[y,x]
        vector=count(t,v.real,n)+1j*count(t,v.imag,n)
        total=count(t,w,n)
        positive=count(t,w>0,n).astype(int)
        ok=(positive>=8)&(ecc>0)&(abs(vector)>=.35*total)
        vectors[ok]+=vector[ok]
        mass[ok]+=total[ok]
        positives[ok]+=positive[ok]
        # Union of contributing masks. Resolve overlap for color display only.
        use=ok[t]&(w>strength[t,y,x])
        coords=(t[use],y[use],x[use])
        colors[coords]=z
        strength[coords]=w[use]
        for i in np.flatnonzero(ok):
            layers[i].append([z,val(np.angle(vector[i],deg=True)%360),val(abs(vector[i])/total[i],4),int(positive[i])])
    reason=np.select([~any_event,mass==0,abs(vectors)<.35*mass],[1,6,4],default=0)
    rows=[];frames=[]
    for j,m in enumerate(mean_rows):
        row=dict(m)
        row.update(z='Weighted',event_ids='',contributing_planes='',registration_ecc='')
        rows.append(row)
        if row['status']=='missing':continue
        i=np.searchsorted(ids,j)
        mask=colors[i]
        area=int(np.count_nonzero(mask))
        r=abs(vectors[i])/mass[i] if mass[i] else np.nan
        a=np.angle(vectors[i],deg=True)%360 if mass[i] else np.nan
        p=a if reason[i]==0 else np.nan
        pct=100*area/size
        row.update(status=EXTRA[reason[i]],aqua_deg=p,angle_before_qc_deg=a,R=r,positive_pixels=int(positives[i]),
                   mask_pixels=area,coverage_pct=pct,positive_dF=mass[i],
                   contributing_planes='|'.join('Z'+str(v[0]) for v in layers[i]))
        f=mean_frames[i]
        frames.append(dict(p=val(p),u=val(a),r=val(r,4),n=int(positives[i]),f=val(pct),s=int(reason[i]),
                           a=f['a'],amp=f['amp'],h=f['h'],ids=layers[i],mask=encode(mask,'.png') if area else ''))
    return rows,frames,int(any_event.sum())

def angle_array(rows):
    return np.array([float(a['aqua_deg']) if a['status']=='valid' else np.nan for a in rows])

def export(work,out):
    target=out/'results/combined'
    media=out/'reports/media'
    for path in [target,media]:path.mkdir(exist_ok=True,parents=True)
    summary=[];events=[];stages=[];differences=[];allrows=[]
    for k in KEYS:
        mat=np.load(work/f'{k}_meta.npz')
        ids,tm=mat['ids'],mat['tm']
        angles={}
        for z,view in VIEWS.items():
            data=dict(k=k,z=z,t=tm.tolist(),stacks=ids.tolist(),rx=int(mat['roi'][2]),ry=int(mat['roi'][3]))
            if z!=8:
                raw,fast=[np.load(work/f'{k}_z{z}_{mode}.npy',mmap_mode='r') for mode in ('raw','fast')]
                ec=mat['xy'][:,:,2].min(axis=1)
                rows,stats,peaks,stgs,frames,arch=plane(work,k,z,'fast',mat,raw,fast,ec)
                for row in rows:row.update(z=view,contributing_planes='')
                for row in peaks+stgs:row['z']=view
                stages.extend(stgs)
                events.extend(peaks)
                any_evt=stats['frames_with_mask']
                np.savez_compressed(target/f'{k}_{view}.npz',**arch)
                if z==7:mean_rows,mean_frames=rows,frames
                lo,hi=np.percentile(raw[:,::3,::3],[.25,99.75])
                data['range']=[float(lo),float(hi)]
                data['images']=[encode(np.uint8(255*np.clip((x-lo)/(hi-lo),0,1)),'.webp') for x in fast]
            else:
                rows,frames,any_evt=pooled(out/'results/eb',k,mat,mean_rows,mean_frames)
                peaks=[]
            allrows.extend(rows)
            data['series']={'fast':dict(frames=frames,events=[dict(id=e['event_id'],t=float(e['peak_s']),stack=int(e['peak_stack']),a=val(e['individual_peak_deg'])) for e in peaks])}
            dest=media/f'{k}_z{z}.js'
            dest.write_text("window.ebMovies['"+k+"_"+str(z)+"']="+json.dumps(data,separators=(',',':'),allow_nan=False)+";\n",encoding='utf8')
            assert dest.stat().st_size<24*1024**2
            a=angles[view]=angle_array(rows)
            counts={s:sum(r['status']==s for r in rows) for s in EXTRA}
            assert sum(counts.values())==706
            multi=sum('|' in r['contributing_planes'] and r['status']=='valid' for r in rows)
            summary.append(dict(recording=k,method=view,analyzed=len(ids),events=len(peaks) if z!=8 else '',
                frames_with_any_event=any_evt,**counts,valid_pct=100*counts['valid']/len(ids),
                valid_with_multiple_planes=multi if z==8 else ''))
            print(k,view,summary[-1],flush=True)
        for a,b in combinations(angles,2):
            v=np.abs((angles[a]-angles[b]+180)%360-180)
            differences.append(dict(recording=k,first=a,second=b,shared=int(np.isfinite(v).sum()),
                median_abs_difference_deg=np.nanmedian(v) if np.isfinite(v).any() else ''))
    write(target/'frames.csv',allrows)
    write(target/'coverage.csv',summary)
    write(target/'events.csv',events)
    write(target/'stages.csv',stages)
    write(target/'agreement.csv',differences)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work',type=Path)
    ap.add_argument('--out',type=Path,default=Path('reproduced'))
    args=ap.parse_args()
    cv2.setNumThreads(1)
    export(args.work,args.out)
