"""IEEE-sized rendering and verified read-only access to the audited study."""
import hashlib
import json
import math
from pathlib import Path
from functools import lru_cache

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures"
R = ROOT / "reports/extended_v3_nine_models_audited"
DS = ("trashnet", "realwaste")
LABEL = dict(zip(DS, ("TrashNet", "RealWaste")))
COL = dict(zip(DS, ("#0072B2", "#C34E00")))
MARK = dict(zip(DS, ("o", "^")))
SEEDS = range(42, 47)
W = 7.16
FILES = set()
for d in ("main", "supplementary", "preview", "source_data"):
    (OUT/d).mkdir(parents=True, exist_ok=True)
mpl.rcParams.update({"font.family":"serif", "font.serif":["Times New Roman","DejaVu Serif"],
                     "mathtext.fontset":"stix", "font.size":8.5, "axes.labelsize":8.5,
                     "axes.titlesize":9.5,"axes.titleweight":"bold","axes.titlepad":5,
                     "legend.fontsize":7.5,"legend.frameon":False,"xtick.labelsize":8,"ytick.labelsize":8,
                     "pdf.fonttype":42,"svg.fonttype":"path","svg.hashsalt":"WasteColorEnsemble-v3",
                     "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.65,
                     "axes.edgecolor":"#586268","lines.linewidth":1.3,"savefig.facecolor":"white"})
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
@lru_cache(None)
def ledger():
    p=R/'freeze_manifest.csv'
    assert sha(p)==json.loads((R/'FREEZE.json').read_text())['manifest_sha256']
    return pd.read_csv(p).set_index('path').sha256
@lru_cache(None)
def verified(rel):
    p=R/rel
    if sha(p)!=ledger().at[rel]: raise ValueError(f"Release hash differs: {rel}")
    return p
def source(rel):
    FILES.add(rel)
    return verified(rel)
def read(rel): return pd.read_csv(source(rel),float_precision="round_trip")
def datafile(stem,df):
    df.to_csv(OUT/'source_data'/(stem+'.csv'),index=False)
def config():
    return json.loads(source('experiment_config.json').read_text())
def names(): return list(read('checkpoint_registry.csv').name)
def full(): return '+'.join(names())
def panel(ax,tag,title):
    ax.set_title(f"({tag})  {title}",loc="left")
def grid(ax,axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis,linewidth=.45,color="#d5dbdf")
def dataset_legend(ax):
    ax.legend(handles=[Line2D([],[],marker=MARK[d],ls='none',color=COL[d],label=LABEL[d]) for d in DS],loc='best')
def photo(ds,row):
    path=ROOT/'data'/('trashnet' if ds=='trashnet' else 'realwaste/images')/row.relpath
    if sha(path)!=row.sha256: raise ValueError(f"Image hash differs: {path}")
    with Image.open(path) as im:
        rgb=im.convert('RGB')
        rgb.thumbnail((880,880),Image.Resampling.LANCZOS)
    return rgb
def save(fig,stem):
    sub="supplementary" if stem.startswith("FigS") else "main"
    for ext,dpi in [('pdf',300),('svg',300),('png',600)]:
        fig.savefig(OUT/sub/f'{stem}.{ext}',dpi=dpi)
    fig.savefig(OUT/'preview'/f'{stem}.png',dpi=145)
    plt.close(fig)
def box(ax,x,y,w,h,text,fc='#eef4f7',fontsize=8.5):
    ax.add_patch(patches.FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.004,rounding_size=0.012',facecolor=fc,edgecolor='#667986',linewidth=.65))
    ax.text(x,y,text,ha='center',va='center',fontsize=fontsize,linespacing=1.15)
def arrow(ax,x,y,u,v,dash=False):
    ax.annotate('',xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',lw=.85,mutation_scale=8,color='#526976',linestyle='--' if dash else '-',shrinkA=1,shrinkB=1))
def figure(rows=1,cols=1,height=3.1,**kwargs):
    return plt.subplots(rows,cols,figsize=(W,height),layout='constrained',**kwargs)
def method_bins():
    keys=[full(),'weighted__full','stacking__full']; bins=[]
    for ds in DS:
        for s in SEEDS:
            d=read(f'{ds}/seed_{s}/bins.csv')
            bins.append(d[d.config.isin(keys)].assign(dataset=ds,seed=s))
    rows=pd.concat(bins);rows['correct']=rows.accuracy*rows['count'];rows['conf_sum']=rows.confidence*rows['count']
    grouped=rows.groupby(['dataset','config','bin'],as_index=False)[['count','correct','conf_sum']].sum()
    grouped['accuracy']=grouped.correct/grouped['count'];grouped['confidence']=grouped.conf_sum/grouped['count']
    return keys,rows,grouped
METHOD=['Equal voting','Weighted voting','Stacking']

