"""Generate the README figure using only the two exported central-plane tables."""
import csv,argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

def plot(root,out):
    plt.rcParams.update({'font.size':10.6,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
        'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelcolor':'#274453','xtick.color':'#526673','ytick.color':'#526673','text.color':'#112f40'})
    fig,axs=plt.subplots(3,2,figsize=(12.6,7.2),gridspec_kw={'height_ratios':[1,1,.78]})
    fig.subplots_adjust(left=.066,right=.985,bottom=.105,top=.835,wspace=.165,hspace=.485)
    fig.text(.035,.949,"How often does AQuA yield an EB direction?",weight='bold',size=19)
    fig.text(.035,.904,"May 26   /   Central plane (Z3)   /   One point per accepted frame   /   0° is rightward, increasing clockwise",color='#526673',size=11.5)
    for col,k in enumerate(('L08','L09')):
        with (root/f'{k}_frames.csv').open() as fh:
            table=[r for r in csv.DictReader(fh) if int(r['z'])==3 and r['status']!='missing']
        bymode=[[r for r in table if r['source']==m] for m in ['raw','fast']]
        t=np.array([float(a['time_s'])for a in bymode[0]])
        raw,fast=[np.array([float(a['aqua_deg'] or 'nan')for a in row]) for row in bymode]
        diff=abs((raw-fast+180)%360-180)
        for row,(vals,label,color) in enumerate(zip([raw,fast,diff],['Registered raw + AQuA','FAST + AQuA','Absolute circular difference'],['#53699d','#007969','#c65121'])):
            ax=axs[row,col]
            n=int(np.isfinite(vals).sum())
            tag=(f'Movie {col+1:02d}   ·   ' if row==0 else '')+label
            ax.set_title(tag,loc='left',pad=6,fontsize=11.6,weight='bold')
            anno=f'{n}/{len(t)}  ({n/len(t):.1%})' if row!=2 else f'Median {np.nanmedian(vals):.1f}°   ·   {n} pairs'
            ax.set_title(anno,loc='right',pad=6,fontsize=10.1,color=color,weight='bold')
            ax.grid(axis='y',color='#dbe5e9',lw=.7,zorder=0)
            if col:ax.axvspan(3.70,3.90,color='#acbdc4',alpha=.8)
            ax.scatter(t,vals,c=color,s=(10 if row==1 else 17),linewidths=0,alpha=.86,zorder=3)
            if row==2:
                ax.axhline(np.nanmedian(vals),color=color,ls='--',lw=1.15)
                ax.set_xlabel('Time (s)',fontsize=10.5)
                ax.set_ylim(-7,187);ax.set_yticks([0,90,180])
            else:
                ax.set_ylim(-12,372);ax.set_yticks([0,90,180,270,360])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{int(v)}°'))
            ax.tick_params(length=0,pad=4,labelsize=9.5)
            ax.set_xticks(np.arange(0,121,20));ax.set_xlim(-1,135)
    fig.savefig(out,dpi=170,facecolor='white')
    plt.close(fig)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path,nargs='?',default=Path(__file__).resolve().parents[1]/'results/eb')
    ap.add_argument('--out',type=Path,default=Path('reproduced/coverage.png'))
    args=ap.parse_args();args.out.parent.mkdir(exist_ok=True,parents=True)
    plot(args.root,args.out)

