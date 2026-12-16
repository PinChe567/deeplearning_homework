"""Build a portable, offline viewer. All calculations use uncompressed arrays."""
import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np

from analyze import grid, region, dff, variant, load_recording, flicker


def prepare_view(cache, key):
    normalized = key.startswith("L") and (cache/f"{key}_normfast.npy").exists()
    ring = normalized and key=="L01"
    info = {}
    if normalized:
        from bleach import series
        from run import segments
        from validate import translations, register, phase, angle
        m,raw,x,y,trend = series(cache,key)
        blocks = segments(m)
        info = dict(end=float(trend["gain"][-1]), status=str(trend["status"]))
        if ring:
            _,warps=translations(x)
            info["stack"] = m["ids"]
            info["gain"] = trend["gain"].round(6).tolist()
            info["phase"] = []
    else:
        m, x, y, blocks = load_recording(cache, key)
    t = np.array(m["ms"]) / 1000
    public = "boxes" in m
    ix = np.arange(len(t)) if ring else np.rint(np.linspace(0, len(t)-1, 12)).astype(int)
    lo, hi = np.percentile((raw if normalized else x)[ix],[.25,99.85])
    values, images = [], []
    names = ("Raw","Input","Gaussian","FAST") if normalized else ("Input","FAST","FAST+LF")
    for name in names:
        movie = raw if name=="Raw" else variant(x, y, blocks, name)
        if ring:
            movie = register(movie,warps)
            sectors, vector = phase(movie)
            if name=="Input":
                # Select the same frames for all four images.
                info["strong"] = (abs(vector) >= np.median(abs(vector))).tolist()
            info["phase"].append(np.round(angle(vector),4).tolist())
        if public:
            traces = [dff(region(movie, box), t) for box in m["boxes"].values()]
        else:
            g = grid(movie)
            traces = (100 * (g / g[:8].mean(axis=0) - 1)).T
        if ring:
            traces = np.vstack((traces,sectors.T))
        values.append(np.rint(np.array(traces)*100).astype(int).tolist())
        tile = np.hstack([np.vstack(movie[j:j+1]) for j in ix])
        pixels = np.uint8(255*np.clip((tile-lo)/(hi-lo),0,1))
        ok, data = cv2.imencode(".jpg",pixels,[cv2.IMWRITE_JPEG_QUALITY,87])
        assert ok
        images.append(base64.b64encode(data).decode())
        del movie
    labels = list(m["boxes"]) if public else [f"Row {i//7+1}, column {i%7+1}" for i in range(49)]
    boxes = ([np.rint(np.array(b)/4).astype(int).tolist() for b in m["boxes"].values()] if public else
             [[16+32*j,16+32*i,48+32*j,48+32*i] for i in range(7) for j in range(7)])
    if ring:
        labels += [f'Sector {i+1:02d}  /  {(i+.5)*22.5:g}°' for i in range(16)]
    if public:
        values.append([np.rint(dff(np.array(s),t)*100).astype(int).tolist() for s in m["reference"].values()])
    return dict(key=key, info=info, source=m['source'], t=t.tolist(), frames=ix.tolist(), labels=labels,
                images=images, values=values, events=m.get("events",[]), boxes=boxes,
                blocks=blocks, reduction=round(100*(1-flicker(y,blocks)/flicker(x,blocks)),1))


def build(cache, dest):
    data = []
    files = list(cache.glob("[LV]*_fast.npy")) + list(cache.glob("L??_normfast.npy"))
    for key in sorted(set(p.name.split("_")[0] for p in files)):
        data.append(prepare_view(cache,key))
        print(key, "viewer", flush=True)
    if not data:
        raise ValueError("No inference arrays in scratch.")
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(PAGE.replace("DATAHERE",json.dumps(data,separators=(",",":")).replace("</","<\\/")),encoding="utf8")


PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>FAST | Fly light-sheet recordings</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f8f8;color:#102f43;font:15px/1.45 "Segoe UI",Arial,sans-serif}
main{max-width:1140px;margin:auto;padding:24px 30px}h1,h2,p,figure{margin:0}
header,.flex,.strip{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
header{padding-bottom:16px;border-bottom:1px solid #bacdd0}h1{font-size:clamp(22px,3vw,32px);letter-spacing:-.9px}
small,.muted,footer{font-size:13px;color:#526a79}.tag{color:#007666;font-size:12px;font-weight:700;letter-spacing:1.7px}
.flex{margin:12px 0}label{display:flex;align-items:center;gap:9px;font-weight:600}
select,button{background:white;color:inherit;border:1px solid #acc1c7;border-radius:5px;padding:7px;font:inherit;max-width:100%}
select:focus,button:focus,input:focus{outline:2px solid #078570;outline-offset:2px}
button{cursor:pointer;min-width:35px}button:hover{background:#e0eeec}
#record{max-width:min(470px,67vw)}.strip{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}
.strip.four{grid-template-columns:repeat(4,1fr)}
figure{position:relative;overflow:hidden}figure canvas{display:block;width:100%;aspect-ratio:1;max-height:31vh;object-fit:contain;background:#0b1721;cursor:crosshair}
figure figcaption{font-size:14px;font-weight:700;margin-bottom:5px;display:flex;align-items:baseline;justify-content:space-between;gap:4px}
figure figcaption span{font-size:16px;font-variant-numeric:tabular-nums}
#example{font-size:13px;padding:5px 9px;color:#00695c;border-color:#7fb9b0}
[hidden]{display:none!important}
@media(max-width:810px){figure figcaption span{font-size:13px}}
@media(max-width:420px){figure figcaption{font-size:11px}main label{max-width:100%}}
#slider{flex:1;min-width:140px;accent-color:#007e73}
#timeline{font-variant-numeric:tabular-nums;font-size:14px;font-weight:600;min-width:176px}
section{background:white;border:1px solid #d4e1e3;padding:15px 19px 10px;border-radius:7px;margin:12px 0}
h2{font-size:17px;font-weight:600}#legend{display:flex;gap:16px;flex-wrap:wrap}
#legend label{font-size:13px;gap:4px}#trace{width:100%;height:207px;display:block;touch-action:pan-y}
#readout{font:13px/1.6 Consolas,monospace;min-height:23px;color:#274c60}
#source{color:#4c6573;margin-bottom:9px;font-size:13px}a{color:#006d64}footer{padding:5px 0 20px}
#stats{font-size:14px;color:#38586a} #stats b{font-size:21px;color:#00796a}
@media(max-width:640px){main{padding:12px}.strip{gap:6px}.strip.four{grid-template-columns:repeat(2,1fr)}figure figcaption{font-size:12px}
section{padding:10px}label{font-size:13px}header{gap:6px}#trace{height:196px}#legend{gap:8px}#stats b{font-size:16px}}
</style>
<main>
<header><div><div class="tag">FAST &nbsp; / &nbsp; DROSOPHILA</div><h1>Light-sheet recordings</h1></div><div id="stats"></div></header>
<div class="flex"><label>Recording<select id="record"></select></label><label>Region<select id="roi"></select></label></div>
<p id="source"></p>
<div class="strip" id="images">
<figure><figcaption>Input</figcaption><canvas width="256" height="256"></canvas></figure>
<figure><figcaption style="color:#b44616">FAST</figcaption><canvas width="256" height="256"></canvas></figure>
<figure><figcaption style="color:#007365">FAST + LF</figcaption><canvas width="256" height="256"></canvas></figure>
<figure hidden><figcaption>FAST</figcaption><canvas width="256" height="256"></canvas></figure>
</div>
<div class="flex"><button id="prev" aria-label="Previous snapshot">‹</button><input aria-label="Snapshot index" type="range" id="slider" min="0" max="11" value="1"><button id="next" aria-label="Next snapshot">›</button><span id="timeline"></span><button id="example" hidden>Go to 7.42 s</button></div>
<div class="muted" id="hint"></div>
<section><div class="flex" style="margin:0 0 4px"><h2 id="axis">Regional signal</h2><div id="legend"></div></div>
<canvas id="trace" role="img" aria-label="Time series of selected region"></canvas><div id="readout"></div>
<p class="muted" id="basis"></p></section>
<p class="muted" id="odors"></p>
<footer>The ring angle measures the distribution of fluorescence. No heading labels or spike times are available. FAST + LF adds back broad spatial variations from each input frame.
<br>Wang et al. (2025) · <a href="https://doi.org/10.1038/s41467-025-64681-8">FAST paper</a> · Huang et al. (2026), CC BY 4.0 · <a href="https://doi.org/10.5281/zenodo.23469212">AeroSense data</a> · R60D05 recordings are private.</footer>
</main>
<script>
const data=DATAHERE;
const $=id=>document.getElementById(id),views=[...document.querySelectorAll('figure canvas')];
let colors,names,ring,corrected;
let cur,imgs=[],reg=0,enabled=[],hover=null,layout;
function option(s,i){return new Option(s,i)}
data.forEach((d,i)=>$('record').add(option(d.key+'  ·  '+(d.key[0]=='V'?['','TH-GFP  /  3 odors','GH146  /  3 odors','GH146  /  4 odors'][+d.key[1]]:d.source.replaceAll('/','  /  ')),i)));
function select(){
 cur=data[+$('record').value];hover=null;const pub=cur.events.length>0;
 corrected=!!cur.info?.status;ring=!!cur.info?.phase;
 colors=corrected?['#546a7c','#007e73','#6947a2','#c55322']:['#647a8b','#c55322','#007e73','#534395'];
 names=corrected?['Raw','Corrected','+ Gaussian','+ FAST']:['Input','FAST','FAST + LF','ImageJ'];
 if(corrected && cur.info.status!=='corrected')names[1]='Gain ×1';
 $('images').classList.toggle('four',corrected);
 $('example').hidden=!ring;
 $('trace').style.cursor=ring?'crosshair':'default';
 views.forEach((el,i)=>{el.parentElement.hidden=i>=cur.images.length;const cap=el.previousElementSibling;cap.textContent=names[i];cap.style.color=colors[i]});
 $('roi').replaceChildren(...cur.labels.map(option));reg=pub?Math.max(0,cur.labels.indexOf('middle')):ring?53:24;$('roi').value=reg;
 $('slider').max=cur.frames.length-1;$('slider').value=ring?7:1;enabled=cur.values.map(()=>true);
 $('legend').replaceChildren(...cur.values.map((v,i)=>{const l=document.createElement('label'),c=document.createElement('input');c.type='checkbox';c.style.accentColor=colors[i];c.checked=true;l.style.color=colors[i];l.append(c,names[i]);c.onchange=()=>{enabled[i]=c.checked;chart()};return l}));
 $('stats').innerHTML='<b>'+cur.reduction+'%</b> lower median frame difference with FAST'+(corrected?' after trend check':'');
 $('source').textContent=cur.t.length+' frames   ·   '+cur.t.at(-1).toFixed(2)+' s   ·   '+(pub?(cur.key==='V1'?'Structural GFP marker':'GH146-GCaMP6f, one fly across Videos 2 and 3'):(['L03','L05','L06','L08'].includes(cur.key)?'Used for training':'Held out of training')+'   ·   '+cur.blocks.length+' continuous segment'+(cur.blocks.length===1?'':'s'));
 if(corrected)$('source').textContent+='   ·   '+cur.info.status+'   ·   end gain ×'+cur.info.end.toFixed(3);
 $('hint').textContent=ring?'Click a sector or square to plot its signal. Click the trace to jump in time. Dots show ring fluorescence direction, independent of the selected region.': 'Click a region on any image. The 12 snapshots share a display range. The plot includes every valid frame.';
 $('axis').textContent=pub?'Video brightness and fluorescence (%)':'Regional intensity change (%)';
 $('basis').textContent=pub?'Each trace uses its own 8–16 s mean. ImageJ measures fluorescence. Video brightness depends on the color map and compression. Shaded periods indicate odor delivery.':'Each trace uses its own first eight frames as baseline. Each square covers 32 × 32 pixels on a five-plane maximum projection. Missing intervals are left blank.';
 $('odors').textContent=cur.events.map(e=>e.start+'–'+e.end+' s  '+e.label).join('   ·   ');
 imgs=cur.images.map(s=>{let im=new Image();im.onload=drawImages;im.src='data:image/jpeg;base64,'+s;return im});refresh()
}
function drawImages(){
 const k=+$('slider').value;
 views.forEach((el,i)=>{const c=el.getContext('2d'),im=imgs[i];c.clearRect(0,0,256,256);if(!im||!im.naturalWidth)return;
 c.drawImage(im,k*256,0,256,256,0,0,256,256);
 if(ring && cur.info.strong[k]){
   const phi=cur.info.phase[i][k]*Math.PI/180, x=116+35*Math.cos(phi), y=120+26*Math.sin(phi);
   c.beginPath();c.arc(x,y,3.4,0,2*Math.PI);c.fillStyle=colors[i];c.fill();
   c.lineWidth=2.5;c.strokeStyle='#102f43';c.stroke();c.lineWidth=1.2;c.strokeStyle='#fff';c.stroke()
 }
 if(ring && reg>=49){
   const a=(reg-49)*Math.PI/8,b=a+Math.PI/8;
   c.beginPath();c.ellipse(116,120,35*1.30,26*1.30,0,a,b);c.ellipse(116,120,35*.68,26*.68,0,b,a,true);c.closePath();
   c.strokeStyle='#142f3b';c.lineWidth=2.5;c.stroke();c.strokeStyle='#70ffdf';c.lineWidth=1.3;c.stroke();return
 }
 const [x,y,w,h]=cur.boxes[reg];
 c.lineWidth=2;c.strokeStyle='#052d37';c.strokeRect(x,y,w-x,h-y);c.lineWidth=1.2;c.strokeStyle='#56ffe2';c.strokeRect(x,y,w-x,h-y)})
}
views.forEach(el=>el.onclick=e=>{
 const b=el.getBoundingClientRect(),s=Math.min(b.width,b.height),x=(e.clientX-b.left-(b.width-s)/2)/s*256,y=(e.clientY-b.top-(b.height-s)/2)/s*256;
 const dx=(x-116)/35,dy=(y-120)/26,r=Math.hypot(dx,dy);
 if(ring&&r>=.68&&r<=1.30){reg=49+Math.floor((Math.atan2(dy,dx)+Math.PI*2)%(Math.PI*2)*8/Math.PI);$('roi').value=reg;refresh();return}
 const n=cur.boxes.findIndex(a=>x>=a[0]&&x<a[2]&&y>=a[1]&&y<a[3]);
 if(n>=0){reg=n;$('roi').value=n;refresh()}
});
function refresh(){let j=+$('slider').value;
 $('timeline').textContent=(ring?'Frame ':'Snapshot ')+(j+1)+'/'+cur.frames.length+'   ·   '+cur.t[cur.frames[j]].toFixed(2)+' s';
 if(ring){
   const strong=cur.info.strong[j];
   $('timeline').textContent='Stack '+String(cur.info.stack[j]).padStart(2,'0')+'   ·   '+cur.t[j].toFixed(3)+' s   ·   Gain ×'+cur.info.gain[j].toFixed(3)+(strong?'':'   ·   Weak vector');
   views.forEach((el,i)=>{
     const cap=el.previousElementSibling, label=document.createElement('span');
     label.textContent=strong?cur.info.phase[i][j].toFixed(1)+'°':'—';
     cap.textContent=names[i];cap.append(label)
   });
   $('axis').textContent=reg>=49?'Sector ΔF/F₀ (%)':'Regional intensity change (%)';
   $('basis').textContent=(reg>=49?'Sector baselines use each trace’s 20th percentile.':'Each square uses the mean of its first eight frames.')+' All views share the same XY alignment. Angles run clockwise from the right and appear for the 24 strongest corrected vectors. Stacks 12–13 are missing. Brightness changes rapidly during the first second.';
 }
 drawImages();chart()
}
function chart(){
 const el=$('trace'),c=el.getContext('2d'),w=el.clientWidth,h=el.clientHeight,scale=window.devicePixelRatio||1;
 el.width=w*scale;el.height=h*scale;c.scale(scale,scale);
 const vals=cur.values.map(a=>a[reg].map(x=>x/100)),pool=vals.filter((_,i)=>enabled[i]).flat();
 const left=55,top=12,right=w-22,bottom=h-29,end=cur.t.at(-1);
 let lo=Math.min(0,...pool),hi=Math.max(0,...pool),pad=(hi-lo||1)*.07;lo-=pad;hi+=pad;
 const X=t=>left+t/end*(right-left),Y=v=>bottom-(v-lo)/(hi-lo)*(bottom-top);
 layout={left,right,end};c.font='12px Segoe UI, Arial';c.lineWidth=1;
 c.fillStyle='#e1f0f4';for(const e of cur.events)c.fillRect(X(e.start),top,X(e.end)-X(e.start),bottom-top);
 c.textAlign='right';for(let j=0;j<=4;j++){
 let v=lo+j*(hi-lo)/4;c.fillStyle='#4a6473';c.fillText(v.toFixed(hi-lo<3?2:1),left-9,Y(v)+4);
 c.strokeStyle='#d9e3e6';c.beginPath();c.moveTo(left,Y(v));c.lineTo(right,Y(v));c.stroke()}
 c.textAlign='center';let step=end<12?2:end<55?5:end<90?15:30;
 if(w<550)step*=2;
 for(let t=0;t<=end;t+=step)c.fillText(t+' s',X(t),h-7);
 for(let i=0;i<vals.length;i++){
 if(!enabled[i])continue;c.strokeStyle=colors[i];c.lineWidth=i===(corrected?3:1)?1.8:1.35;c.setLineDash(i===3&&!corrected?[5,3]:[]);
 c.beginPath();for(const [a,b] of cur.blocks){
 c.moveTo(X(cur.t[a]),Y(vals[i][a]));for(let j=a+1;j<b;j++)c.lineTo(X(cur.t[j]),Y(vals[i][j]))}c.stroke()}
 c.setLineDash([]);const idx=hover===null?cur.frames[+$('slider').value]:hover;
 const xx=X(cur.t[idx]);c.strokeStyle='#315261';c.lineWidth=1;c.beginPath();c.moveTo(xx,top);c.lineTo(xx,bottom);c.stroke();
 const parts=[cur.t[idx].toFixed(3)+' s'];
 vals.forEach((v,i)=>{if(enabled[i]){c.fillStyle=colors[i];c.beginPath();c.arc(xx,Y(v[idx]),3,0,Math.PI*2);c.fill();parts.push(names[i]+' '+v[idx].toFixed(2)+'%')}});
 $('readout').textContent=parts.join('   |   ')
}
function nearestSample(e){
 const x=e.clientX-$('trace').getBoundingClientRect().left;
 const t=(x-layout.left)/(layout.right-layout.left)*layout.end;
 return cur.t.reduce((p,b,i)=>Math.abs(b-t)<Math.abs(cur.t[p]-t)?i:p,0)
}
$('trace').onpointermove=e=>{hover=nearestSample(e);chart()};
$('trace').onclick=e=>{if(ring){hover=null;$('slider').value=nearestSample(e);refresh()}};
$('example').onclick=()=>{if(ring){hover=null;$('slider').value=cur.info.stack.indexOf(39);refresh()}};
$('trace').onpointerleave=()=>{hover=null;chart()};
$('roi').onchange=()=>{reg=+$('roi').value;refresh()};
$('slider').oninput=refresh;$('record').onchange=select;
$('prev').onclick=()=>{$('slider').stepDown();refresh()};
$('next').onclick=()=>{$('slider').stepUp();refresh()};
window.onresize=chart;select()
</script></html>"""


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--out",type=Path,default=Path("reproduced/Comparison.html"))
    a=parser.parse_args()
    build(a.scratch,a.out)
