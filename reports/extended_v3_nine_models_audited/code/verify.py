"""Reopen saved artifacts and check them independently of the estimator and ensemble code."""
from collections import Counter
from itertools import combinations
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from scipy.stats import binomtest,rankdata
from sklearn.metrics import balanced_accuracy_score,confusion_matrix,f1_score,log_loss
from sklearn.model_selection import StratifiedGroupKFold
from settings import *

def verify():
    checks=[]
    def record(name,observed,expected,detail=''):
        checks.append(dict(check=name,expected=expected,observed=observed,status='PASS' if observed==expected else 'INCOMPLETE',detail=detail))
    master=pd.read_csv(OUT/'image_manifest.csv')
    cand=pd.read_csv(OUT/'duplicate_candidates.csv')
    check_groups=all(master.iloc[int(r.left_id)].grup==master.iloc[int(r.right_id)].grup for r in cand.itertuples())
    record('Candidate edges in same component',int(check_groups),1,f'{len(cand)} edges')
    record('No decoded-identical pixels or identical files have split groups',sum(master.groupby(c).grup.nunique().max()==1 for c in ['sha256','pixels']),2)
    stats=Counter()
    for ds in DATASETS:
        data_rows=master[master.dataset==ds].reset_index(drop=True)
        k=data_rows.label.nunique()
        xs={};infos={}
        for name in NAMES:
            base=OUT/ds/'features'
            info=base/(name+'.json')
            if not info.exists(): continue
            infos[name]=json.loads(info.read_text())
            path=base/(name+'.npy')
            assert digest(path)==infos[name]['cache_sha256'] and infos[name]['ordered_paths_sha256']==hashlib.sha256('\n'.join(data_rows.relpath).encode()).hexdigest()
            xs[name]=np.load(path,mmap_mode='r')
            assert len(xs[name])==len(data_rows) and np.isfinite(xs[name]).all()
            stats['feature_files']+=1
        for seed in SEEDS:
            loc=run_dir(ds,seed); m=pd.read_csv(loc/'manifest.csv')
            assert m.relpath.equals(data_rows.relpath) and m.label.equals(data_rows.label) and m.grup.equals(data_rows.grup)
            y=m.label.to_numpy(); folds=m.fold.to_numpy()
            for f,(_,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(m,y,m.grup)):
                assert np.array_equal(np.flatnonzero(folds==f),te)
                assert not set(m.grup[folds==f])&set(m.grup[folds!=f])
            stats['manifests']+=1
            for name,X in xs.items():
                outer_coverage=np.zeros(len(m),int)
                for outer in range(5):
                    d=loc/name/f'outer_{outer}'
                    if not (d/'complete.json').exists(): continue
                    log=json.loads((d/'complete.json').read_text())
                    assert log['seed']==seed and log['outer']==outer and log['manifest_sha256']==digest(loc/'manifest.csv') and log['cache_sha256']==infos[name]['cache_sha256']
                    inner_coverage=np.zeros(len(m),int)
                    for a in log['fits']:
                        p=np.load(d/(a['stage']+'.npz'));rows=p['rows']
                        test=folds==outer;held=folds==a['held'];val=folds==a['tune']
                        fit=np.isin(folds,a['fit_folds']); refit=np.isin(folds,a['refit_folds'])
                        assert np.array_equal(refit,fit|val) and not (fit&val).any() and not ((refit|val|fit)&held).any() and not (refit&test).any()
                        assert np.array_equal(np.flatnonzero(held),rows) and set(m.grup[refit]).isdisjoint(m.grup[held])
                        if a['stage']=='outer': outer_coverage[rows]+=1
                        else:
                            assert set(rows).isdisjoint(np.flatnonzero(test))
                            inner_coverage[rows]+=1
                        assert all(np.array_equal(p[key],v) for key,v in [('mean',X[refit].mean(0)),('scale',X[refit].std(0)+1e-6),('selection_mean',X[fit].mean(0)),('selection_scale',X[fit].std(0)+1e-6)])
                        probs=p['prob']; assert probs.shape==(len(rows),k) and np.isfinite(probs).all() and probs.min()>=0 and np.allclose(probs.sum(1),1,atol=2e-6)
                        h=torch.nn.Sequential(torch.nn.LayerNorm(X.shape[1]),torch.nn.Linear(X.shape[1],k))
                        h.load_state_dict(torch.load(d/(a['stage']+'.pt'),weights_only=True,map_location='cpu'))
                        with torch.inference_mode(): replay=h(torch.tensor((X[rows]-p['mean'])/p['scale'])).softmax(1).numpy()
                        assert np.allclose(replay,probs,atol=1e-5,rtol=1e-5)
                        stats['verified_heads']+=1
                    assert np.array_equal(inner_coverage,(folds!=outer).astype(int))
                    stats['verified_outer_blocks']+=1
                if (outer_coverage==1).all(): stats['outer_coverage']+=1
            if not (loc/'predictions.npz').exists(): continue
            raw=np.load(loc/'raw_probabilities.npz')
            P=raw['base']; assert list(raw['rows'])==list(m.relpath) and list(raw['models'])==NAMES
            results=pd.read_csv(loc/'results.csv').set_index('config')
            oracle=pd.read_csv(loc/'oracle.csv').set_index('config')
            calibration=pd.read_csv(loc/'calibration.csv').set_index('config')
            stored=np.load(loc/'predictions.npz'); cms=np.load(loc/'confusion.npz')
            for j,key in enumerate(cms['configs']):
                if key in raw: prob=raw[key]
                else:
                    indices=[NAMES.index(z) for z in key.split('+')]
                    prob=sum(P[:,idx,:] for idx in indices)/len(indices)
                    votes=P[:,indices,:].argmax(-1)==y[:,None]
                    assert (votes.sum(1)>0).sum()==oracle.at[key,'any_correct']
                pred=prob.argmax(1); assert np.array_equal(pred,stored[key])
                row=results.loc[key]
                assert row.errors==sum(pred!=y) and np.isclose(row.accuracy,(pred==y).mean())
                assert np.isclose(row.macro_f1,f1_score(y,pred,average='macro')) and np.isclose(row.balanced_accuracy,balanced_accuracy_score(y,pred))
                assert np.array_equal(confusion_matrix(y,pred),cms['matrices'][j])
                cr=calibration.loc[key]
                assert np.isclose(log_loss(y,prob/prob.sum(1,keepdims=True)),cr.nll)
                assert np.isclose(np.mean(np.sum(prob**2,axis=1)-2*prob[np.arange(len(y)),y]+1),cr.brier)
                conf=prob.max(1); borders=np.linspace(0,1,16); ids=np.searchsorted(borders[1:-1],conf,side='right')
                ece=sum(abs(np.sum(conf[ids==g])-np.sum((pred==y)[ids==g])) for g in range(15))/len(y)
                assert np.isclose(ece,cr.ece)
                stats['verified_metrics']+=1
            contrasts=pd.read_csv(loc/'contrasts.csv')
            for r in contrasts.itertuples():
                a=stored[r.reference]==y;b=stored[r.candidate]==y
                assert sum(a&~b)==r.introduced and sum(~a&b)==r.corrected
                assert np.isclose(r.p_exact,binomtest(min(r.introduced,r.corrected),r.introduced+r.corrected).pvalue if r.introduced+r.corrected else 1)
            sorted_rows=contrasts.sort_values('p_exact')
            assert np.allclose(sorted_rows.p_holm,np.minimum(1,np.maximum.accumulate(sorted_rows.p_exact.to_numpy()*np.arange(len(contrasts),0,-1))))
            stats['complete_evaluations']+=1
    for key,expected in [('manifests',10),('feature_files',18),('verified_outer_blocks',450),('verified_heads',2250),('outer_coverage',90),('complete_evaluations',10),('verified_metrics',5220)]:
        record(key,stats[key],expected)
    save(OUT/'verification.json',dict(status='partial' if any(c['status']!='PASS' for c in checks) else 'quantitative_checks_passed',checks=checks))
if __name__=='__main__': verify()

