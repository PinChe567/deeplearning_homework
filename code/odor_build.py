"""Export time-aligned odor detections, ROI occupancy and stimulus comparisons."""
import argparse, json
from pathlib import Path
import numpy as np
import cv2
from eb_angles import write,encode
from odor_aqua import inputs,KEYS,SIZE

def summarize(work,out):
    target=out/'results/odor'
    media=out/'reports/media'
    for path in (target,media):path.mkdir(parents=True,exist_ok=True)
    summaries=[];rows=[];events=[];windows=[];arrays={}
    for key in KEYS:
        m,tm,boxes,roi,u,offset,digest=inputs(work,key)
        n=len(tm)
        with np.load(work/f'{key}_labels.npz') as a:
            assert a['sha'].item()==digest
            pt=a['points']
            stages={k:a[k].item() for k in ['active_regions','supervoxels','candidate_events','cleaned','final_events','noise_variance']}
        t,y,x,label=[pt[s].astype(int) for s in ['t','y','x','label']]
        assert not len(t) or (min(t)>=0 and max(t)<n and min(label)>=1 and max(label)<65536)
        assert roi[y,x].all()
        mask=np.zeros((n,SIZE,SIZE),np.uint16)
        mask[t,y,x]=label
        assert np.count_nonzero(mask)==len(pt)
        arrays.update({key+'_points':pt,key+'_time':tm,key+'_roi':roi,key+'_boxes':np.array(list(boxes.values())),
                       key+'_names':np.array(list(boxes)),key+'_windows':np.array([[a['start'],a['end']] for a in m['events']])})
        pix=np.bincount(t,minlength=n)
        pct=100*pix/roi.sum()
        rois={}
        for name,(x1,y1,x2,y2) in boxes.items():
            crop=mask[:,y1:y2,x1:x2]
            rois[name]=100*np.mean(crop>0,(1,2))
        def current(ti):
            return next((a['label'] for a in m['events'] if a['start']<=tm[ti]<a['end']),'')
        peaks=[]
        for ident in np.unique(label):
            where=np.flatnonzero(label==ident)
            f=np.unique(t[where])
            mass=np.bincount(t[where],weights=np.maximum(0.,pt['df'][where].astype(float)),minlength=n)
            peak=int(f[np.argmax(mass[f])])
            regions=[s for s,(x1,y1,x2,y2) in boxes.items() if np.any((x[where]>=x1)&(x[where]<x2)&(y[where]>=y1)&(y[where]<y2))]
            events.append(dict(recording=key,event=int(ident),first_frame=f[0],last_frame=f[-1],first_s=tm[f[0]],last_s=tm[f[-1]],
                         active_frames=len(f),peak_frame=peak,peak_s=tm[peak],peak_positive_dF=mass[peak],peak_odor=current(peak),roi='|'.join(regions)))
            peaks.append(dict(id=int(ident),peak=peak,first=int(f[0]),last=int(f[-1]),roi=regions))
        sums=dict(recording=key,reporter='TH-GFP' if key=='V1' else 'GH146-GCaMP6f',source=m['source'],frames=n,last_s=tm[-1],
                  roi_pixels=int(roi.sum()),events_in_roi=len(peaks),frames_with_event=int((pix>0).sum()),frame_fraction_pct=100*np.mean(pix>0),
                  **stages,offset=offset,video_sha256=m['sha256'],input_and_roi_sha256=digest)
        summaries.append(sums)
        print(key,len(peaks),sums['frames_with_event'],len(pt),flush=True)
        phases=[]
        for a in m['events']:
            start,end=a['start'],a['end']
            stim=(tm>=start)&(tm<end)
            pre=(tm>=start-(end-start))&(tm<start)
            assert not any(current(i) for i in np.flatnonzero(pre))
            def distinct(indices):
                return len(np.unique(label[indices[t]]))
            def peakcount(indices):
                return sum(bool(indices[e['peak']]) for e in peaks)
            info=dict(recording=key,odor=a['label'],start_s=start,end_s=end,pre_start_s=2*start-end,pre_frames=int(pre.sum()),odor_frames=int(stim.sum()),
                      pre_events=distinct(pre),odor_events=distinct(stim),pre_peaks=peakcount(pre),odor_peaks=peakcount(stim),
                      pre_active_frames=int((pix[pre]>0).sum()),odor_active_frames=int((pix[stim]>0).sum()),
                      pre_mean_pct=float(pct[pre].mean()),odor_mean_pct=float(pct[stim].mean()),
                      delta_pp=float(pct[stim].mean()-pct[pre].mean()))
            windows.append(info)
            phases.append(info)
        raw=np.load(work/f'{key}.npy',mmap_mode='r')[:,0]
        fast=np.load(work/f'{key}_fast.npy',mmap_mode='r')
        frames=[]
        for i in range(n):
            ids=np.unique(mask[i])
            ids=ids[ids>0].tolist()
            assert len(ids)<256
            rows.append(dict(recording=key,frame=i,time_s=tm[i],odor=current(i),events=len(ids),event_ids='|'.join(map(str,ids)),
                             area_px=int(pix[i]),area_pct=pct[i],**{s+'_pct':a[i] for s,a in rois.items()}))
            pair=cv2.resize(np.hstack([raw[i],fast[i]]),(2*SIZE,SIZE),interpolation=cv2.INTER_AREA)
            # Local grayscale PNG indices decode to the exact event IDs in ids.
            png=encode(np.searchsorted([0]+ids,mask[i]).astype('u1'),'.png') if ids else ''
            frames.append(dict(ids=ids,mask=png,img=encode(np.clip(pair,0,255).astype('u1'),'.webp')))
        data=dict(k=key,summary=sums,frames=frames,t=tm.tolist(),boxes=boxes,areas=pct.round(6).tolist(),
                  rois={s:v.round(6).tolist() for s,v in rois.items()},events=peaks,windows=phases)
        path=media/f'{key}_odor.js'
        path.write_text("window.odorMovies['"+key+"']="+json.dumps(data,separators=(',',':'),allow_nan=False)+";\n",encoding='utf8')
        assert path.stat().st_size<24*1024**2
    write(target/'summary.csv',summaries)
    write(target/'frames.csv',rows,list(dict.fromkeys(k for r in rows for k in r)))
    write(target/'events.csv',events,['recording','event','first_frame','last_frame','first_s','last_s','active_frames','peak_frame','peak_s','peak_positive_dF','peak_odor','roi'])
    write(target/'windows.csv',windows)
    np.savez_compressed(target/'detections.npz',**arrays)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work',type=Path)
    ap.add_argument('--out',type=Path,default=Path('reproduced'))
    args=ap.parse_args()
    cv2.setNumThreads(1)
    summarize(args.work,args.out)
