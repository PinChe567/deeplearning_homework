"""Recreate the English figures. All images come from the measured or simulated series."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Ellipse
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from analyze import (METHODS, load_recording, variant, ring_sectors, harmonic,
                     circular_distance, region, dff, simulate)

INK, MUTE, PALE = "#102f43", "#4a6373", "#d8e3e7"
TEAL, ORANGE, BLUE, VIOLET = "#007e73", "#c85620", "#386ac3", "#7d6197"
COLORS = dict(zip(METHODS, ["#657b89", VIOLET, BLUE, ORANGE, TEAL]))
SHOW = ["Input", "FAST", "FAST+LF"]
HEAT = LinearSegmentedColormap.from_list("activity",["#2450a0","#f7f5ea","#ae341a"])
plt.rcParams.update({"font.size":12, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.edgecolor":PALE, "axes.labelcolor":INK, "text.color":INK,
                     "xtick.color":MUTE, "ytick.color":MUTE, "font.family":"DejaVu Sans",
                     "axes.titleweight":"bold", "axes.titlelocation":"left", "axes.titlepad":10,
                     "xtick.major.size":0, "ytick.major.size":0, "axes.axisbelow":True})


def canvas(number, title, note):
    fig = plt.figure(figsize=(15.6,9),facecolor="white")
    fig.text(.052,.944,f"FAST    /    FLY LIGHT-SHEET IMAGING                                        {number}",
             color=TEAL,weight="bold",fontsize=12)
    fig.text(.052,.879,title,fontsize=25.5,weight="bold")
    fig.text(.052,.827,note,fontsize=13.4,color=MUTE)
    return fig


def save(fig,dest,name,foot):
    fig.text(.052,.038,foot,color=MUTE,fontsize=11.5)
    fig.savefig(dest/name,dpi=145,facecolor="white")
    plt.close(fig)


def image_panel(ax, a, limits):
    ax.imshow(a, cmap="gray",vmin=limits[0],vmax=limits[1],interpolation="nearest")
    ax.set_axis_off()


def linekey(fig, names, y, left=.055):
    fig.legend([Line2D([],[],color=COLORS[n],lw=2.8) for n in names],
               names,ncol=len(names),frameon=False,bbox_to_anchor=(left,y),loc="lower left",
               columnspacing=1.7,handlelength=2,borderaxespad=0,fontsize=12)


def ring_plot(cache, dest):
    m,raw,fast,blocks=load_recording(cache,"L01")
    fig=canvas("01    /    R60D05","How much does the apparent ring signal move?",
               "Held-out recording L01, 21 Jan 2026. The same crop at 1.33 s is shown above each 16-sector time course.")
    lim=np.percentile(raw[:,64:176,44:188],[.1,99.9])
    series=[]
    for name in SHOW:
        a=variant(raw,fast,blocks,name)
        f=ring_sectors(a,(116,120),(35,26))
        z=100*(f/np.percentile(f,20,axis=0)-1)
        filled=np.full((50,16),np.nan)
        filled[m["ids"]]=z
        series.append((a,filled,harmonic(z)))
    upper=np.ceil(np.percentile(np.abs(series[0][1][m['ids']]),98))
    for j,(name,(a,z,phasor)) in enumerate(zip(SHOW,series)):
        x=.068+j*.302
        ax=fig.add_axes([x,.452,.26,.30])
        image_panel(ax,a[7,64:176,44:188],lim)
        ax.set_title(["Input projection","FAST","FAST + low-frequency recovery"][j],
                     fontsize=14,color=COLORS[name])
        if not j:
            for s in (.68,1.30):
                ax.add_patch(Ellipse((72,56),70*s,52*s,fill=False,ls="--",ec="#65ffe4",lw=1.2))
        ax=fig.add_axes([x,.226,.26,.192])
        heat=ax.imshow(z.T,aspect="auto",interpolation="nearest",origin="lower",cmap=HEAT,
                       vmin=-upper,vmax=upper,extent=[-.095,9.412,.5,16.5])
        ax.set_facecolor("#b3c0c6")
        ax.set(yticks=[1,5,9,13,16],xticks=[0,2,4,6,8],xlabel="Time (s)")
        if j==0:
            ax.set_ylabel("Sector")
        base=series[0][2]
        strong=np.abs(base)>=np.median(np.abs(base))
        shift=np.median(circular_distance(phasor[strong],base[strong]))
        title="Angle relative to input" if j==0 else f"Median shift   {shift:.1f}°"
        fig.text(x+.13,.118,title,ha="center",weight="bold",color=COLORS[name],fontsize=14)
    cax=fig.add_axes([.944,.226,.011,.192])
    fig.colorbar(heat,cax=cax,ticks=[-upper,0,upper],format="%.0f%%")
    save(fig,dest,"ring.png","Gray gap = two missing stacks. Colors show sector change from its 20th percentile. Angle shifts use the 24 strongest input frames. No heading labels were used.")


def control_plot(dest, rows, example):
    clean,_,phase=simulate(21)
    fig=canvas("02    /    KNOWN ANGLES","An abrupt turn exposes temporal smoothing",
               "A simulated fluorescent spot jumps 90° every 20 frames. Each image shows the first frame after the first jump, on one intensity scale.")
    names=["Target"]+METHODS
    for j,n in enumerate(names):
        ax=fig.add_axes([.048+.152*j,.532,.139,.226])
        image_panel(ax,(clean if n=="Target" else example[n])[20],(.10,.80))
        ax.set_title(n,fontsize=14,color=COLORS.get(n,INK))
    ax=fig.add_axes([.069,.157,.447,.276])
    frames=np.arange(14,28)
    ax.plot(frames,np.unwrap(np.angle(phase[frames]))*180/np.pi,color=INK,lw=2.1,ls="--",label="Target")
    for name in ["Input","FAST","FAST+LF"]:
        z=harmonic(ring_sectors(example[name],(63.5,63.5),(38,30)))
        ax.plot(frames,np.unwrap(np.angle(z[frames]))*180/np.pi,color=COLORS[name],lw=2,marker="o",ms=4,label=name)
    ax.axvline(20,ls=":",color=MUTE,lw=1.1)
    ax.set(xticks=range(14,28,2),xlabel="Frame index",ylabel="Angle (°)")
    ax.set_title("First turn in one noise realization",fontsize=14)
    ax.grid(axis="y",color=PALE,lw=.75)
    ax=fig.add_axes([.603,.157,.354,.276])
    values=[np.mean([r["jump_mae_deg"] for r in rows if r["method"]==n]) for n in METHODS]
    ax.barh(METHODS,values,height=.59,color=[COLORS[n] for n in METHODS])
    ax.set(xlim=(0,34),xlabel="Mean absolute error (°)",xticks=[0,10,20,30])
    ax.set_title("First frame after each turn",fontsize=14)
    for i,v in enumerate(values):
        ax.text(v+.5,i,f"{v:.1f}°",va="center",weight="bold",fontsize=12)
    ax.invert_yaxis()
    ax.grid(axis="x",color=PALE,lw=.75)
    save(fig,dest,"turns.png","Four turns × three independent noise draws. FAST+LF adds a spatially smoothed input residual to FAST. The Gaussian baseline acts on each frame separately.")


def public_plot(cache,dest):
    fig=canvas("03    /    AEROSENSE","How well does the video track the measured signal?",
               "Video brightness and ImageJ intensity use separate axes. Each trace is relative to its own 8–16 s mean. Shading marks odor delivery.")
    linekey(fig,SHOW,.753,.272)
    fig.text(.731,.764,"ImageJ reference",weight="bold",color=INK,fontsize=14)
    for i,(key,roi) in enumerate([("V1","center"),("V2","middle"),("V3","middle")]):
        m,x,y,blocks=load_recording(cache,key)
        t=np.array(m["ms"])/1000
        bot=.565-.225*i
        ax=fig.add_axes([.048,bot,.103,.171])
        image_panel(ax,x[60],(0,np.percentile(x[60],99.96)))
        u,v,w,h=np.rint(np.array(m["boxes"][roi])/4)
        ax.add_patch(Rectangle((u,v),w-u,h-v,fill=False,ec="#54ffcb",lw=1.55))
        fig.text(.161,bot+.117,f"Video {i+1}",weight="bold",fontsize=14)
        fig.text(.161,bot+.078,["TH-GFP","GH146","GH146"][i],fontsize=12)
        fig.text(.161,bot+.042,roi+" ROI",color=MUTE,fontsize=11)
        fig.text(.161,bot+.008,["3 odors","3 odors","4 odors"][i],color=MUTE,fontsize=11)
        for k in range(2):
            a=fig.add_axes([[.282,.737][k],bot+.004,[.377,.165][k],.153])
            a.axhline(0,color="#9dafb3",lw=.9)
            for event in m["events"]:
                a.axvspan(event["start"],event["end"],color="#e2eff5",lw=0)
            if not k:
                for name in SHOW:
                    f=region(variant(x,y,blocks,name),m["boxes"][roi])
                    a.plot(t,dff(f,t),color=COLORS[name],lw=1 if name!="FAST" else 1.5,
                           alpha=.87 if name!="FAST+LF" else .73)
                a.set_ylabel("Video (%)")
            else:
                a.plot(t,dff(np.array(m["reference"][roi]),t),color=INK,lw=1.35)
                a.set_ylabel("ΔF/F₀ (%)")
            a.set(xlim=(0,132),xticks=[0,30,60,90,120])
            if i==2:
                a.set_xlabel("Time (s)")
        del x,y
    save(fig,dest,"videos.png","Huang et al., Zenodo 23469212 (CC BY 4.0). TH-GFP is a structural marker. Videos 2 and 3 are recordings from the same GH146-GCaMP6f fly.")


def summary_plot(dest, rows):
    fig=canvas("04    /    RECORDING-LEVEL CHECKS","Does a quieter movie preserve its local signals?",
               "Each row represents one recording. Positive values at left mean less variation between frames. The right panel checks agreement with the input.")
    linekey(fig,METHODS[1:],.739)
    keys=[r["id"] for r in rows if r["method"]=="Input"]
    for j,(metric,label) in enumerate([("step_reduction_pct","Reduction in frame-to-frame RMS (%)"),
                                       ("median_grid_r","Median regional correlation with input")]):
        ax=fig.add_axes([.138+j*.467,.146,.348,.532])
        for i,key in enumerate(keys):
            if i%2==0:
                ax.axhspan(i-.5,i+.5,color="#f0f5f6",ec="none")
        for k,name in enumerate(METHODS[1:]):
            a=[r for r in rows if r["method"]==name]
            ax.scatter([r[metric] for r in a],np.arange(len(keys))+(k-1.5)*.155,
                       c=COLORS[name],s=47,marker=["s","^","o","D"][k],lw=.5,edgecolors="white",zorder=3)
        ax.set(yticks=np.arange(len(keys)),ylim=(len(keys)-.5,-.5),xlabel=label)
        labels=[k+("   fit" if any(r["split"]=="fit" and r["id"]==k for r in rows) else "") for k in keys]
        ax.set_yticklabels(labels if not j else keys,fontsize=11)
        ax.grid(axis="x",color=PALE,lw=.8)
        if not j:
            ax.set_xlim(min(0,ax.get_xlim()[0]),max(80,ax.get_xlim()[1]))
        else:
            ax.set_xlim(min(.6,ax.get_xlim()[0]),1.025)
    save(fig,dest,"overview.png","The 49 regions are fixed squares in the central field. Real movement and noise both contribute to frame differences. Agreement with the input does not establish accuracy.")


def plots(cache,dest,rows,events):
    keys={r["id"] for r in rows}
    if "L01" in keys:
        ring_plot(cache,dest)
    if {"V1","V2","V3"}.issubset(keys):
        public_plot(cache,dest)
    summary_plot(dest,rows)
