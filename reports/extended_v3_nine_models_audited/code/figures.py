import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageOps,ImageDraw
from settings import *
FIG=OUT/'figures'
FULL='+'.join(NAMES)
def savefig(fig,name):
    fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(FIG/f'{name}.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
def main():
    FIG.mkdir(exist_ok=True)
    scores=pd.read_csv(OUT/'repeated_performance.csv')
    marg=pd.read_csv(OUT/'repeated_marginal.csv')
    oracle=pd.read_csv(OUT/'repeated_oracle.csv').merge(scores[['dataset','seed','config','accuracy']],on=['dataset','seed','config'])
    oracle['gap']=100*(oracle.any_correct/oracle.dataset.map({'trashnet':2527,'realwaste':4752})-oracle.accuracy)
    for name,frame,col,x,label,scale in [('accuracy_by_size',scores,'accuracy','size','OOF accuracy (%)',100),('macro_f1_by_size',scores,'macro_f1','size','Macro-F1 (%)',100),('marginal_gain',marg,'delta_pp','size_before','Change in accuracy (pp)',1),('oracle_gap',oracle,'gap','size','Hard oracle minus soft voting (pp)',1)]:
        fig,axes=plt.subplots(1,2,figsize=(9,3.4),sharey=True)
        for ds,ax in zip(DATASETS,axes):
            g=frame[frame.dataset==ds].dropna(subset=[x])
            levels=sorted(g[x].unique())
            ax.boxplot([g.loc[g[x]==s,col]*scale for s in levels],tick_labels=[str(int(z)) for z in levels],showfliers=False)
            ax.set(title=({'trashnet':'TrashNet','realwaste':'RealWaste'}[ds]),xlabel='Members before addition' if x=='size_before' else 'Number of members')
        axes[0].set_ylabel(label);savefig(fig,name)
    bins=pd.concat([pd.read_csv(run_dir(ds,s)/'bins.csv').assign(dataset=ds,seed=s) for ds in DATASETS for s in SEEDS])
    fig,axes=plt.subplots(1,2,figsize=(8,3.6))
    for ds,ax in zip(DATASETS,axes):
        ax.plot([0,1],[0,1],'--',color='grey',lw=1)
        for name,display in [(FULL,'Equal'),('weighted__full','Weighted'),('stacking__full','Stacking')]:
            d=bins[(bins.dataset==ds)&(bins.config==name)].copy()
            d['a']=d.accuracy*d['count'];d['c']=d.confidence*d['count']
            g=d.groupby('bin')[['count','a','c']].sum()
            ax.plot(g.c/g['count'],g.a/g['count'],'o-',ms=3,label=display)
        ax.set(title=({'trashnet':'TrashNet','realwaste':'RealWaste'}[ds]),xlabel='Mean confidence',ylabel='Fraction correct',xlim=(0,1),ylim=(0,1))
        ax.legend(fontsize=8)
    savefig(fig,'reliability')
    pairs=pd.read_csv(OUT/'repeated_pairs.csv')
    for ds in DATASETS:
        fig,ax=plt.subplots(figsize=(6.2,5.2))
        matrix=np.eye(9)
        for (a,b),g in pairs[pairs.dataset==ds].groupby(['first','second']):
            i,j=NAMES.index(a),NAMES.index(b);matrix[i,j]=matrix[j,i]=g.overlap.mean()
        im=ax.imshow(matrix,vmin=0,vmax=1,cmap='Blues')
        ax.set(xticks=range(9),yticks=range(9),xticklabels=NAMES,yticklabels=NAMES,title='Error overlap · '+({'trashnet':'TrashNet','realwaste':'RealWaste'}[ds]))
        ax.tick_params(axis='x',labelrotation=55);fig.colorbar(im,ax=ax);savefig(fig,'error_overlap_'+ds)
        conf=np.load(run_dir(ds,42)/'confusion.npz')
        ix=list(conf['configs']).index(FULL)
        cm=np.mean([np.load(run_dir(ds,s)/'confusion.npz')['matrices'][ix] for s in SEEDS],axis=0)
        classes=pd.read_csv(run_dir(ds,42)/'manifest.csv').sort_values('label').kelas.unique()
        fig,ax=plt.subplots(figsize=(6.8,5.2))
        im=ax.imshow(cm/cm.sum(1)[:,None],vmin=0,vmax=1,cmap='Blues')
        ax.set(xticks=range(len(classes)),yticks=range(len(classes)),xticklabels=classes,yticklabels=classes,ylabel='True class',xlabel='Predicted class',title='Nine-member soft vote · '+({'trashnet':'TrashNet','realwaste':'RealWaste'}[ds]))
        ax.tick_params(axis='x',labelrotation=55);fig.colorbar(im,ax=ax,label='Recall by true class');savefig(fig,'confusion_'+ds)
    persist=pd.read_csv(OUT/'persistent_errors.csv')
    contacts=[]
    for ds in DATASETS:
        d=persist[(persist.dataset==ds)&persist.all_nine_all_five]
        ref=pd.read_csv(run_dir(ds,42)/'manifest.csv')
        class_names=ref.sort_values('label').kelas.unique()
        index=dict(zip(ref.relpath,ref.index))
        votes={}
        for seed in SEEDS:
            with np.load(run_dir(ds,seed)/'predictions.npz') as pred:
                for model in NAMES: votes[f'{seed}_{model}']=pred[model]
        for start in range(0,len(d),16):
            chunk=d.iloc[start:start+16]
            canvas=Image.new('RGB',(680,((len(chunk)+3)//4)*190),'white'); draw=ImageDraw.Draw(canvas)
            name=f'{ds}_persistent_{start:02}.jpg'
            for j,r in enumerate(chunk.itertuples()):
                x=(j%4)*170;y=(j//4)*190
                with Image.open(data(ds)[1]/r.relpath) as im: canvas.paste(ImageOps.contain(im.convert('RGB'),(160,105)),(x,y))
                draw.text((x,y+108),str(r.kelas),fill='black');draw.text((x,y+123),Path(r.relpath).name,fill='black')
                i=index[r.relpath]
                counts=np.bincount([v[i] for v in votes.values()],minlength=len(class_names))
                wrong=int(counts.sum()-counts[ref.at[i,'label']])
                top=int(counts.argmax())
                draw.text((x,y+138),f'{wrong}/45 errors',fill='black')
                draw.text((x,y+153),f'Top: {class_names[top]} ({counts[top]})',fill='black')
                contacts.append(dict(dataset=ds,figure=name,index=j,relpath=r.relpath,reference_label=r.kelas,wrong_of_45=wrong,**{key:class_names[v[i]] for key,v in votes.items()}))
            canvas.save(FIG/name,quality=90)
    pd.DataFrame(contacts).to_csv(OUT/'persistent_contact_index.csv',index=False)
    lat=pd.read_csv(OUT/'latency_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=False)
    for ds,ax in zip(DATASETS,axes):
        d=lat[(lat.dataset==ds)&(lat.stage=='end_to_end')&(lat.method=='equal')]
        for r in d.itertuples():
            names=r.members
            a=scores[(scores.dataset==ds)&(scores.config==names)].accuracy.mean()
            if r.label in ['selected_subset','selected_pair']:continue
            ax.scatter(r.median_ms,100*a,s=20)
            ax.annotate(r.label,(r.median_ms,100*a),fontsize=7,xytext=(2,2),textcoords='offset points')
        ax.set(title=({'trashnet':'TrashNet','realwaste':'RealWaste'}[ds]),xlabel='Batch-one end-to-end median (ms)',ylabel='OOF accuracy (%)')
    savefig(fig,'accuracy_latency')
if __name__=='__main__':main()

