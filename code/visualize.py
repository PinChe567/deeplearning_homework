"""Make the L01 comparison movie and the summary figure from measured arrays."""
import argparse
import csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageFont, ImageDraw
import imageio_ffmpeg
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from validate import tracking, angle, CENTER, RADII, circular_distance, METHODS, ring_sectors, register
from bleach import drift

NAVY, INK, PALE = "#102b40", "#204358", "#bcd0da"
TEAL, CORAL, GOLD = "#58e0cf", "#ff9570", "#f9d77d"
WHITE = "#f4fafa"
FONT = {w:font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans",weight=w))
        for w in ("normal","bold")}


def compose(tr,j):
    """Render one source slot, including the two missing stack numbers."""
    m, w, info = tr["m"], tr["warps"], tr["info"]
    ids = m["ids"]
    n = max(ids)+1
    i = ids.index(j) if j in ids else None
    img = Image.new("RGB",(1280,720),"#0b2031")
    p = ImageDraw.Draw(img)
    def txt(x,y,s,size=17,color=WHITE,bold=False,anchor="lt"):
        font = ImageFont.truetype(FONT["bold" if bold else "normal"],size)
        p.text((x,y),s,fill=color,font=font,anchor=anchor)
    txt(32,22,"R60D05   /   Where is the brighter sector?",29,WHITE,True)
    txt(32,63,"L01     •     5-plane projection     •     Same crop and intensity scale     •     5.26 volumes/s",17,PALE)
    stamp = f'{m["ms"][i]/1000:.2f} s' if i is not None else "Gap"
    txt(1248,22,stamp,29,GOLD,True,"rt")
    gain = f'Gain  ×{info["gain"][i]:.3f}' if i is not None else 'No interpolation'
    txt(1248,63,f"Stack {j:02d}    /    "+gain,17,PALE,False,"rt")
    p.line((32,94,1248,94),fill="#365568")
    xx = [32,340,648,956]
    labels = ["Raw projection","Drift corrected","+ Gaussian   σ = 1 px","+ FAST   C = 4"]
    colors = [WHITE,TEAL,GOLD,CORAL]
    movies = [tr["raw"],tr["c"],tr["field"]["Gaussian"],tr["fast"]]
    keys = [None,"Input","Gaussian","FAST"]
    left, top, side = CENTER[0]-64, CENTER[1]-64, 292
    for x,label,color,movie,k in zip(xx,labels,colors,movies,keys):
        txt(x,111,label,20,color,True)
        if i is None:
            p.rectangle((x,145,x+side,145+side),fill=NAVY)
            txt(x+side/2,290,"No volume",19,PALE,False,"mm")
            continue
        values = movie[i,top:top+128,left:left+128]
        tile = Image.fromarray(np.uint8(255*np.clip((values-205)/355,0,1)))
        img.paste(tile.resize((side,side),Image.Resampling.BILINEAR),(x,145))
        if k and tr["strong"][i]:
            a = np.angle(tr["z"][k][i])
            dx,dy = w[i,:,2]
            u = x+side*(64.5+dx+RADII[0]*np.cos(a))/128
            v = 145+side*(64.5+dy+RADII[1]*np.sin(a))/128
            p.ellipse((u-9,v-9,u+9,v+9),outline="#0b2031",width=5)
            p.ellipse((u-8,v-8,u+8,v+8),outline=color,width=3)
    txt(32,460,"Corrected signal across 16 sectors",19,WHITE,True)
    txt(753,463,"ΔF/F₀   (%)",16,PALE,False,"rt")
    cmap = mpl.colormaps["magma"]
    x0,y0,ww,hh = 86,501,650,144
    d = tr["sectors"]["Input"]
    heat = np.full((16,n,3),[65,86,103],dtype=np.uint8)
    heat[:,ids] = np.uint8(cmap(np.clip((d.T+2)/9,0,1))[:,:,:3]*255)
    img.paste(Image.fromarray(heat).resize((ww,hh),Image.Resampling.NEAREST),(x0,y0))
    for a in (0,90,180,270,360):
        txt(x0-10,y0+hh*a/360,f"{a}°",14,PALE,False,"rm")
    for tick in range(0,10,2):
        xt = x0+ww*(.5+tick/.19014)/n
        txt(xt,y0+hh+10,f"{tick} s",14,PALE,False,"mt")
    for k,col in (("Input",TEAL),("FAST",CORAL)):
        for t,ix in enumerate(ids):
            if not tr["strong"][t]:
                continue
            xp = x0+ww*(ix+.5)/n
            yp = y0+hh*angle(tr["z"][k][t])/360
            p.ellipse((xp-3.5,yp-3.5,xp+3.5,yp+3.5),fill=col,outline="#102438")
    cursor = x0+ww*j/n
    p.rectangle((cursor,y0-2,cursor+ww/n,y0+hh+1),outline=WHITE,width=2)
    ramp = np.uint8(cmap(np.linspace(1,0,hh))[:,:3]*255)
    img.paste(Image.fromarray(ramp[:,None]).resize((11,hh)),(749,y0))
    for lab,yc in [("≥7",501),("0",613),("≤−2",645)]:
        txt(768,yc,lab,14,PALE,False,"lm")
    p.line((824,460,824,670),fill="#365568")
    txt(850,460,"Apparent phase",19,WHITE,True)
    txt(850,491,"0° at right, clockwise after XY alignment",16,PALE)
    for a,(lab,k,col) in enumerate(zip(["Corrected","Gaussian","FAST"],keys[1:],colors[1:])):
        ypos = 534+32*a
        txt(850,ypos,lab,18,col,True)
        val = f'{angle(tr["z"][k][i]):.1f}°' if i is not None and tr["strong"][i] else "—"
        txt(1248,ypos,val,19,col,True,"rt")
    if i is None:
        note="Acquisition gap"
    elif not tr["strong"][i]:
        note="Weak vector   /   angle hidden"
    elif m["ms"][i]<1000:
        note="First second   /   rapid brightness change"
    else:
        note="Upper half of corrected vector strengths"
    txt(850,641,note,16,GOLD)
    txt(32,689,"Dots mark the intensity vector. Gray columns are missing. This is a proxy for location, without a measured heading or spike train.",16,PALE)
    return img


def movie(tr,path):
    fps = 1000/np.median(np.diff(tr["m"]["ms"]))
    writer = imageio_ffmpeg.write_frames(str(path),(1280,720),fps=float(fps),
        codec="libx264",pix_fmt_out="yuv420p",quality=None,macro_block_size=16,
        output_params=["-crf","17","-preset","medium","-threads","2","-movflags","+faststart"])
    writer.send(None)
    try:
        for j in range(max(tr["m"]["ids"])+1):
            writer.send(compose(tr,j).tobytes())
    finally:
        writer.close()


def summary(tr,results):
    with (results/"tests.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    with (results/"phase.csv").open(encoding="utf8") as f:
        frames = list(csv.DictReader(f))
    def split_angles(key, upper):
        raw = [float(r["Raw_split_gap_deg"]) for r in frames if int(r["upper_half"]) == upper]
        return np.r_[np.median(raw), metric(key)]
    def metric(key):
        r = next(x for x in rows if x['test']==key)
        return np.array([float(r[k]) for k in METHODS])
    m,z,info = tr["m"],tr["z"],tr["info"]
    t,keep = info["t"],tr["strong"]
    gray,green,purple,orange = "#4c6273","#007d75","#7664a2","#ce5229"
    mpl.rcParams.update({"font.size":11,"font.family":"DejaVu Sans",
                         "axes.labelcolor":INK,"text.color":NAVY,
                         "axes.titlecolor":NAVY,"xtick.color":INK,"ytick.color":INK})
    fig = plt.figure(figsize=(14,9),facecolor="white")
    gs = fig.add_gridspec(2,2,left=.077,right=.975,top=.816,bottom=.132,hspace=.57,wspace=.26)
    ax, bx, cx, dx = [fig.add_subplot(s) for s in gs]
    fig.text(.031,.961,"R60D05    /    LIGHT-SHEET MICROSCOPY",fontsize=11,weight="bold",color=green)
    fig.text(.031,.91,"Can we trust the angle and the timing?",fontsize=23,weight="bold")
    fig.text(.031,.872,"A–C use the same 48 L01 volumes. All angles share one XY alignment. D tests known fluorescence pulses added to L04.",fontsize=11.5,color=INK)
    def style(a,title,label):
        a.set_title(title,loc="left",fontsize=13.2,weight="bold",pad=12)
        a.spines[["top","right","left"]].set_visible(False)
        a.spines["bottom"].set_color("#c7d3d6")
        a.set_ylabel(label)
        a.set_axisbelow(True)
        a.grid(axis="y",color="#dce6e9",lw=.8)
        a.tick_params(length=0,pad=6)
    def timeaxis(a):
        a.set_xlim(-.1,9.45)
        a.set_xlabel("Time (s)")
        a.axvspan(-.1,1,color="#fff1d5",lw=0)
        a.axvspan(2.186,2.567,color="#cbd5d9",lw=0)
    style(ax,"A    Drift decreases, especially outside the ring","Change from early median (%)")
    timeaxis(ax)
    f = info["check"]
    ring = ring_sectors(register(tr["raw"],tr["warps"]),CENTER,RADII).mean(1)
    for wave,col,lab,ls in [(f,gray,"Reference",":"),(f*info["gain"],green,"Reference corrected",":"),
                             (ring,gray,"Ring","-"),(ring*info["gain"],green,"Ring corrected","-")]:
        v = 100*(wave/np.median(wave[:5])-1)
        for idx,(a,b) in enumerate(tr["blocks"]):
            ax.plot(t[a:b],v[a:b],color=col,ls=ls,label=lab if idx==0 else None,lw=2)
        print(lab,"end drift (%)",drift(wave))
    ax.legend(ncol=2,loc="upper right",frameon=False,fontsize=9.5,columnspacing=1.)
    ax.set_ylim(-18,27)
    style(bx,"B    The same ring can give different angles","Apparent phase (degrees)")
    timeaxis(bx)
    for k,col,lab,mark,sz in [("Input",green,"Corrected","o",32),("FAST",orange,"+ FAST","x",37)]:
        bx.scatter(t[keep],angle(z[k][keep]),color=col,label=lab,marker=mark,s=sz,zorder=3,lw=1.7)
    bx.set_ylim(-10,372)
    bx.set_yticks([0,90,180,270,360])
    bx.legend(frameon=False,loc="upper left",ncol=2,fontsize=10)
    late = keep & (t>=1.)
    for k in ["Gaussian","FAST"]:
        print(k,"shift after first second",np.median(circular_distance(z[k],z["Input"])[late]),late.sum())
    def paired(a,s1,s2,la,lb,ca,cb,ylim):
        labels = ["Corrected","Gaussian","Mean3","FAST","FAST+LF"]
        if len(s1) == 6:
            labels.insert(0, "Raw")
        pos = np.arange(len(labels))
        for sign,data,lab,color in [(-1,s1,la,ca),(1,s2,lb,cb)]:
            bars = a.bar(pos+sign*.177,data,width=.34,color=color,label=lab)
            a.bar_label(bars,labels=[f"{v:.1f}" if abs(v)>.05 else "0" for v in data],
                        padding=3,fontsize=9.5,color=INK)
        a.set_xticks(pos, labels, fontsize=9.5 if len(labels)==6 else 10)
        a.set_ylim(0,ylim)
        a.legend(loc="upper center",ncol=2,fontsize=10,frameon=False,borderaxespad=.1)
    style(cx,"C    Angle disagreement between pixel halves","Median difference (degrees)")
    paired(cx,split_angles("median_split_angle_upper_deg",1),split_angles("median_split_angle_lower_deg",0),
           "Stronger 24 frames","Weaker 24 frames",green,"#a6bac5",32)
    style(dx,"D    A 0.5 s decay can appear before onset","Fraction of added peak (%)")
    paired(dx,metric("decay_500ms_onset_pct"),metric("decay_500ms_one_frame_early_pct"),
           "At onset","One frame early",purple,orange,132)
    fig.text(.031,.052,"Gold marks the first second. Gray marks missing stacks. B shows the 24 stronger vectors. All filters in C and D use corrected images.",fontsize=10.5,color=INK)
    fig.text(.031,.026,"Angles describe image intensity. No behavioral heading or electrical spike times were recorded as a reference for this test.",fontsize=10.5,color=INK)
    fig.savefig(results/"validation.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scratch",type=Path)
    ap.add_argument("--output",type=Path,default=Path("reproduced"))
    a=ap.parse_args()
    data=tracking(a.scratch)
    summary(data,a.output)
    movie(data,a.output/"EB_tracking.mp4")
