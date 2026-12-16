"""Quantify the EB annulus on individual registered planes. Angle rules are the course extension."""
import argparse,csv,hashlib,json,shutil
from pathlib import Path
import numpy as np
import cv2,base64

KEYS=("L08","L09")
NAMES=("valid","no_event","registration","weak","diffuse","missing")
ROOT=Path(__file__).resolve().parents[1]

def write(path,rows,fields=None):
    with path.open('w',newline='',encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k:round(float(a),6) if isinstance(a,(float,np.floating)) and np.isfinite(a)
                         else '' if isinstance(a,(float,np.floating)) else a for k,a in row.items()})

def val(x,n=3):
    return None if not np.isfinite(x) else round(float(x),n)

def encode(x,ext):
    opts=[cv2.IMWRITE_WEBP_QUALITY,84] if ext=='.webp' else [cv2.IMWRITE_PNG_COMPRESSION,6]
    ok,b=cv2.imencode(ext,x,opts)
    assert ok
    return base64.b64encode(b).decode()

def plane(work,k,z,mode,mat,raw,fast,ec):
    ids,tm,blocks=mat['ids'],mat['tm'],mat['blocks']
    cx,cy,rx,ry=map(int,mat['roi'])
    movie=fast if mode=='fast' else raw
    n=len(tm)
    yy,xx=np.mgrid[-56:56,-56:56]
    coord=xx/rx+1j*yy/ry
    rad=abs(coord)
    valid=(rad>=.55)&(rad<=1.30)
    unit=np.exp(1j*np.angle(coord))
    sector=(np.floor((np.angle(coord,deg=True)+11.25)/22.5).astype(int))%16
    # Sector reference uses the entire trace, without extending an event through a gap.
    fl=np.stack([movie[:,16:-16,16:-16][:,valid&(sector==i)].mean(1,dtype=np.float64) for i in range(16)],axis=1)
    sig=100*(fl/np.percentile(fl,20,axis=0)-1)
    h=2*sig@np.exp(1j*np.arange(16)*np.pi/8)/16
    ref=np.angle(h,deg=True)%360
    ref[abs(h)<1e-9]=np.nan
    pointlist=[];stages=[];off=0
    for a,b in blocks:
        p=work/f"{k}_z{z}_{mode}_{ids[a]}_labels.npz"
        with np.load(p) as v:
            assert v['first']==a and v['last']==b
            hashed=hashlib.sha256(np.rint(movie[a:b,16:-16,16:-16]*16).astype('>u2').tobytes()).hexdigest()
            assert v['sha'].item()==hashed
            stages.append(dict(recording=k,z=z,source=mode,first_stack=int(ids[a]),last_stack=int(ids[b-1]),frames=b-a,
                     **{k0:v[k0].item() for k0 in ('active_regions','supervoxels','candidate_events','cleaned','final_events','noise_variance')},aqua_input_sha256=hashed))
            pts=v['points'].copy()
            pts['t']+=int(a);pts['label']+=off
            off+=int(v['final_events'])
            pointlist.append(pts)
    pts=np.concatenate(pointlist)
    t,y,x,l,w=[pts[name].astype(int if name!='df' else float) for name in ('t','y','x','label','df')]
    assert valid[y,x].all() and np.all(t<n) and np.all(l>0)
    w=np.maximum(0,w)
    # All masks and dF are Fiji outputs. Positive-weight threshold, R and angles are defined here.
    def weighted(index,size):
        v=w*unit[y,x]
        vector=np.bincount(index,weights=v.real,minlength=size)+1j*np.bincount(index,weights=v.imag,minlength=size)
        total=np.bincount(index,weights=w,minlength=size)
        count=np.bincount(index,weights=(w>0).astype(int),minlength=size).astype(int)
        a=np.where(total>0,np.angle(vector,deg=True)%360,np.nan)
        r=np.where(total>0,abs(vector)/np.maximum(total,1e-12),np.nan)
        return count,total,a,r
    positive,mass,theta,R=weighted(t,n)
    area=np.bincount(t,minlength=n)
    assert area.max()<=valid.sum()
    reason=np.select([area==0,ec<=0,positive<8,R<.35],[1,2,3,4],default=0)
    quality=reason==0
    accepted=np.where(quality,theta,np.nan)
    hits=[[] for _ in range(n)]
    events=[]
    if len(l):
        pairs,index=np.unique(l*n+t,return_inverse=True)
        nc,mc,ac,rc=weighted(index,len(pairs))
        for j,pair in enumerate(pairs):
            event,ti=divmod(int(pair),n)
            hits[ti].append([event,val(ac[j]),val(rc[j],4),int(nc[j])])
        for event in np.unique(l):
            j=np.flatnonzero(pairs//n==event)
            jp=j[np.argmax(mc[j])]
            ti=int(pairs[jp]%n)
            events.append(dict(recording=k,z=z,source=mode,event_id=int(event),first_s=tm[pairs[j[0]]%n],
                 last_s=tm[pairs[j[-1]]%n],active_frames=len(j),peak_stack=ids[ti],peak_s=tm[ti],
                 individual_peak_deg=ac[jp],peak_R=rc[jp],peak_positive_pixels=nc[jp],peak_positive_dF=mc[jp]))
    # Index along the actual trace, not along a filled-in time axis.
    masks=np.zeros((n,112,112),np.uint8)
    if len(t):
        # Map each frame's event IDs to a local palette. ID 0 denotes background.
        unique,local=np.unique(t*(int(l.max())+1)+l,return_inverse=True)
        frame_idx=unique//(int(l.max())+1)
        frame_start=np.searchsorted(frame_idx,t)
        palette=local-frame_start+1
        assert palette.max()<=255
        masks[t,y,x]=palette
    compact={'sample':t.astype('uint16'),'y':y.astype('uint8'),'x':x.astype('uint8'),
             'event':l.astype('uint16'),'df':pts['df'].astype('float32'),'sector_F':fl,
             'stack':ids,'time':tm,'ecc':ec,'ellipse':mat['roi']}
    rows=[];packed=[]
    cols=[f'dff_pct_{j*22.5:g}deg' for j in range(16)]
    for num in range(int(ids[-1])+1):
        row=dict(recording=k,z=z,source=mode,stack=num,time_s='',status='missing',event_ids='',
                 aqua_deg='',angle_before_qc_deg='',R='',mask_pixels='',positive_pixels='',coverage_pct='',
                 positive_dF='',sector_deg='',amplitude_pp='',registration_ecc='',**dict.fromkeys(cols,''))
        i=np.searchsorted(ids,num)
        if i<n and ids[i]==num:
            frac=100*area[i]/valid.sum()
            row.update(time_s=tm[i],status=NAMES[reason[i]],event_ids='|'.join(str(a[0]) for a in hits[i]),
                       aqua_deg=accepted[i],angle_before_qc_deg=theta[i],R=R[i],mask_pixels=area[i],
                       positive_pixels=positive[i],coverage_pct=frac,positive_dF=mass[i],sector_deg=ref[i],
                       amplitude_pp=abs(h[i]),registration_ecc=ec[i],**dict(zip(cols,sig[i])))
            packed.append(dict(p=val(accepted[i]),u=val(theta[i]),r=val(R[i],4),n=int(positive[i]),
                         f=val(frac),s=int(reason[i]),a=val(ref[i]),amp=val(abs(h[i])),h=sig[i].round(3).tolist(),
                         ids=hits[i],mask=encode(masks[i],'.png') if area[i]>0 else ''))
        rows.append(row)
    # No continuity statistic across a missing recording or an invalid phase.
    changes=np.abs((np.diff(accepted)+180)%360-180)
    changes[np.diff(ids)!=1]=np.nan
    pairs_ok=np.isfinite(changes)
    e=np.concatenate([np.abs(np.diff(movie[a:b,16:-16,16:-16][:,valid],axis=0)).mean(1) for a,b in blocks])
    summary=dict(recording=k,z=z,source=mode,analyzed=n,missing=int(ids[-1]+1-n),events=len(events),
                 frames_with_mask=int((area>0).sum()),**{name:int((reason==i).sum()) for i,name in enumerate(NAMES[:5])},
                 valid_pct=100*quality.sum()/n,broad_valid=int(np.sum(quality&(area>=valid.sum()*.5))),
                 paired_steps=int(pairs_ok.sum()),median_abs_step_deg=np.median(changes[pairs_ok]) if pairs_ok.any() else '',
                 median_frame_change=np.median(e),max_abs_step_deg=max(changes[pairs_ok]) if pairs_ok.any() else '')
    assert sum(summary[a] for a in NAMES[:5])==n
    assert len(events)==len(np.unique(l))
    return rows,summary,events,stages,packed,compact

def run(work,out,media,planes,rawplanes):
    for path in (out,media):path.mkdir(parents=True,exist_ok=True)
    sums=[];evts=[];stgs=[]
    for k in KEYS:
        mat=np.load(work/f'{k}_meta.npz')
        ids,tm=mat['ids'],mat['tm']
        cx,cy,rx,ry=map(int,mat['roi'])
        allrows=[]
        for z in planes:
            raw=np.load(work/f'{k}_z{z}_raw.npy',mmap_mode='r')
            fast=np.load(work/f'{k}_z{z}_fast.npy',mmap_mode='r')
            assert raw.shape==fast.shape==(len(tm),144,144)
            ec=mat['xy'][:,z-1,2]
            data=dict(k=k,z=z,rx=rx,ry=ry,t=tm.tolist(),stacks=ids.tolist(),series={})
            archive={}
            for mode in (['fast','raw'] if z in rawplanes else ['fast']):
                rows,summary,events,stages,packed,compressed=plane(work,k,z,mode,mat,raw,fast,ec)
                sums.append(summary);evts.extend(events);stgs.extend(stages)
                allrows.extend(rows)
                archive.update({mode+'_'+name:v for name,v in compressed.items()})
                data['series'][mode]=dict(frames=packed,events=[dict(id=e['event_id'],t=float(e['peak_s']),stack=int(e['peak_stack']),a=val(e['individual_peak_deg']),w=val(e['peak_positive_dF'],6)) for e in events])
                print(k,z,mode,summary['events'],summary['frames_with_mask'],summary['valid'],flush=True)
            np.savez_compressed(out/f'{k}_z{z}.npz',**archive)
            lo,hi=np.percentile(raw[:,::3,::3],[.25,99.75])
            data['images']=[]
            for i in range(len(tm)):
                pair=np.hstack([raw[i],fast[i]])
                data['images'].append(encode(np.uint8(255*np.clip((pair-lo)/(hi-lo),0,1)),'.webp'))
            data['range']=[float(lo),float(hi)]
            dest=media/f"{k}_z{z}.js"
            dest.write_text("window.ebMovies['"+k+"_"+str(z)+"']="+json.dumps(data,allow_nan=False,separators=(',',':'))+";\n",encoding='utf8')
            assert dest.stat().st_size<24*1024**2
        write(out/f'{k}_frames.csv',allrows)
    write(out/'coverage.csv',sums)
    write(out/'events.csv',evts)
    write(out/'stages.csv',stgs)
    for name in ('eb_fast.pt','loss.csv'):
        if (work/name).exists():shutil.copyfile(work/name,out/name)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--out',type=Path,default=Path('reproduced'))
    p.add_argument('--planes',type=int,nargs='+',default=[3,2,4,1,5])
    p.add_argument('--raw-planes',type=int,nargs='+',default=[3])
    a=p.parse_args()
    cv2.setNumThreads(1)
    run(a.work,a.out/'results/eb',a.out/'reports/media',a.planes,a.raw_planes)

