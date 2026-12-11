import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from settings import *

def gather(file):
    return pd.concat([pd.read_csv(run_dir(ds,s)/(file+'.csv')).assign(dataset=ds,seed=s) for ds in DATASETS for s in SEEDS],ignore_index=True)
def write(name,df): df.to_csv(OUT/(name+'.csv'),index=False)
def aggregate(frame,keys,columns):
    result=frame.groupby(keys)[columns].agg(['mean','std','min','max'])
    result.columns=['_'.join(x) for x in result.columns]
    return result.reset_index()
def make():
    eq={'+'.join(c):c for c in SUBSETS}
    scores=gather('results')
    scores['size']=scores.config.map({k:len(v) for k,v in eq.items()})
    scores['paradigms']=scores.config.map({k:len({MODELS[m][1] for m in v}) for k,v in eq.items()})
    scores['families']=scores.config.map({k:len({MODELS[m][3] for m in v}) for k,v in eq.items()})
    write('repeated_performance',scores)
    write('performance_summary',aggregate(scores,['dataset','config'],['accuracy','macro_f1','balanced_accuracy','errors']))
    for name in ['choices','calibration','oracle','correlations','marginal','contrasts','pairs']:
        write('repeated_'+name,gather(name))
    by_size=scores.dropna(subset=['size']).groupby(['dataset','seed','size']).accuracy.agg(['count','mean','median','min','max']).reset_index()
    write('ensemble_size_distributions',by_size)
    strata=scores.dropna(subset=['size']).groupby(['dataset','seed','size','paradigms','families']).agg(subsets=('accuracy','size'),accuracy=('accuracy','mean'),macro_f1=('macro_f1','mean')).reset_index()
    write('matched_size_diversity',strata)
    pair=gather('pairs'); cols=['accuracy','macro_f1','gain_pp','overlap','disagreement','double_fault','jaccard']
    rows=[]
    for axis in ['pretraining','arch_pair','same_family_cross_pretraining','different_family_within_pretraining']:
        pp=pair.copy()
        if axis in ['same_family_cross_pretraining','different_family_within_pretraining']: pp=pp[pp[axis]]
        for (ds,seed,group),g in pp.groupby(['dataset','seed',axis]):
            rows.append(dict(dataset=ds,seed=seed,axis=axis,group=str(group),pairs=len(g),**g[cols].mean().to_dict()))
    groups=pd.DataFrame(rows)
    write('pair_strata_by_seed',groups)
    write('pair_strata_summary',aggregate(groups,['dataset','axis','group','pairs'],cols))
    write('member_selection_frequency',gather('choices').groupby(['dataset','policy','members']).size().reset_index(name='outer_folds'))
    reg=[]
    for name in NAMES:
        r=json.loads((OUT/DATASETS[0]/'features'/(name+'.json')).read_text())
        native=r['resolved_data_config']
        reg.append(dict(name=name,checkpoint='timm/'+MODELS[name][0],paradigm=MODELS[name][1],type=MODELS[name][2],family=MODELS[name][3],training_data=MODELS[name][4],parameters=r['parameters'],dimension=r['feature_dim'],pooling=r['global_pool'],timm_class=r['model_class'],sha256=r['checkpoint_sha256'],default_input=str(native.get('input_size')),default_interpolation=native.get('interpolation'),default_crop=native.get('crop_pct'),mean=str(native['mean']),std=str(native['std']),actual='RGB 224x224 bilinear with antialias; no crop; image pre-logits vector'))
    write('checkpoint_registry',pd.DataFrame(reg))
    err=[];transfer=[];per_image=[];class_tr=[]
    for ds in DATASETS:
        source=next(x for x in DATASETS if x!=ds)
        repeated=[]
        for seed in SEEDS:
            loc=run_dir(ds,seed);m=pd.read_csv(loc/'manifest.csv')
            z=np.load(loc/'predictions.npz')
            y=m.label.to_numpy()
            repeated.append(np.stack([z[x]!=y for x in NAMES],axis=1))
            for row in pd.read_csv(loc/'contrasts.csv').itertuples():
                a=z[row.reference]==y;b=z[row.candidate]==y
                for label,g in m.groupby('label'):
                    ix=g.index
                    class_tr.append(dict(dataset=ds,seed=seed,reference=row.reference,candidate=row.candidate,label=label,corrected=int((~a[ix]&b[ix]).sum()),introduced=int((a[ix]&~b[ix]).sum())))
            for policy,g in pd.read_csv(run_dir(source,seed)/'choices.csv').groupby('policy'):
                pred=np.full(len(m),-1)
                for r in g.itertuples():
                    indices=np.flatnonzero(m.fold.to_numpy()==r.outer)
                    pred[indices]=z[r.members][indices]
                assert np.all(pred>=0)
                transfer.append(dict(selection_dataset=source,evaluation_dataset=ds,seed=seed,policy=policy,accuracy=(pred==y).mean(),macro_f1=f1_score(y,pred,average='macro'),errors=int((pred!=y).sum())))
                per_image.extend(zip([source]*len(m),[ds]*len(m),[seed]*len(m),[policy]*len(m),m.relpath,pred))
        times=np.stack(repeated).sum(0)
        for i,r in enumerate(m.itertuples()):
            err.append(dict(dataset=ds,relpath=r.relpath,kelas=r.kelas,all_nine_all_five=bool(np.all(times[i]==5)),all_single_misses=int(times[i].sum()),**dict(zip(NAMES,times[i]))))
    write('persistent_errors',pd.DataFrame(err))
    write('class_error_transitions',pd.DataFrame(class_tr))
    write('cross_dataset_selection',pd.DataFrame(transfer))
    pd.DataFrame(per_image,columns=['source','target','seed','policy','relpath','prediction']).to_csv(OUT/'cross_dataset_predictions.csv.gz',index=False)
    hist=[]
    for name,path in [('v1',OUT.parent/'extended_v1'/'exhaustive_ensemble_results.csv'),('v2',OUT.parent/'extended_v2'/'repeated_exhaustive_results.csv')]:
        frame=pd.read_csv(path)
        for r in frame[frame.method=='equal'].itertuples():
            members=r.members.split('+')
            cfg='+'.join(z for z in NAMES if z in members)
            seed=getattr(r,'seed',42)
            new=scores.query('dataset==@r.dataset and seed==@seed and config==@cfg').iloc[0]
            hist.append(dict(source=name,dataset=r.dataset,seed=seed,config=cfg,old_accuracy=r.accuracy,new_accuracy=new.accuracy,delta_pp=100*(new.accuracy-r.accuracy),old_errors=r.errors,new_errors=new.errors,old_macro_f1=r.macro_f1,new_macro_f1=new.macro_f1))
    write('historical_vs_corrected_results',pd.DataFrame(hist))
if __name__=='__main__':make()

