"""Reconstruct every inner comparison, set of weights, and outer aggregate from saved fold predictions."""
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from settings import *

def verify():
    counts=dict(selected_policies=0,inner_candidate_scores=0,learned_aggregates=0,correlations=0,feature_weights=0)
    for name in NAMES:
        a=json.loads((OUT/DATASETS[0]/'features'/(name+'.json')).read_text())
        assert digest(Path(a['weight_path']))==a['checkpoint_sha256']
        counts['feature_weights']+=1
    for ds in DATASETS:
        for seed in SEEDS:
            loc=run_dir(ds,seed)
            m=pd.read_csv(loc/'manifest.csv')
            raw=np.load(loc/'raw_probabilities.npz')
            sel=pd.read_csv(loc/'choices.csv')
            metrics=pd.read_csv(loc/'results.csv').set_index('config')
            for f in range(5):
                training=np.flatnonzero(m.fold.to_numpy()!=f)
                test=np.flatnonzero(m.fold.to_numpy()==f)
                y=m.label.to_numpy()[training]; k=m.label.nunique(); ix=np.arange(k)
                inner=np.zeros((len(m),9,k))
                for j,z in enumerate(NAMES):
                    b=loc/z/f'outer_{f}'
                    for h in set(range(5))-{f}:
                        with np.load(b/f'inner_{h}.npz') as v: inner[v['rows'],j]=v['prob']
                assert not inner[test].any() and np.allclose(inner[training].sum(-1),1,atol=2e-6)
                I=inner[training];P=raw['base'][test]; scores=[]
                for c in SUBSETS:
                    ids=[NAMES.index(z) for z in c]
                    pred=sum(I[:,j] for j in ids).argmax(1)
                    scores.append((int(np.count_nonzero(y!=pred)),len(ids),tuple(sorted(c)),c))
                counts['inner_candidate_scores']+=len(scores)
                for policy,sz in [('nested_single',1),('nested_pair',2),('nested_subset',0)]:
                    error,_,_,chosen=min(s for s in scores if not sz or s[1]==sz)
                    row=sel[(sel.outer==f)&(sel.policy==policy)].iloc[0]
                    assert list(chosen)==row.members.split('+') and error==row.inner_errors
                    ids=[NAMES.index(z) for z in chosen]
                    assert np.allclose(raw[policy][test],np.mean(P[:,ids],axis=1))
                    counts['selected_policies']+=1
                for label in ['full','historical_pair','selected_pair','selected_subset']:
                    with np.load(loc/f'aggregation_{label}_{f}.npz') as v:
                        ids=[NAMES.index(z) for z in v['members']]
                        votes=I[:,ids,:].argmax(-1)
                        weights=[]
                        for j in range(len(ids)):
                            cm=np.bincount(k*y+votes[:,j],minlength=k*k).reshape(k,k)
                            weights.append(np.mean(2*cm.diagonal()/np.maximum(1,cm.sum(0)+cm.sum(1))))
                        weights=np.array(weights)/sum(weights)
                        assert np.allclose(v['weights'],weights) and np.array_equal(v['classes'],ix)
                        wr=np.average(P[:,ids,:],axis=1,weights=weights)
                        assert np.allclose(wr,raw['weighted__'+label][test])
                        lr=LogisticRegression(C=1,tol=1e-4,max_iter=1000,solver='lbfgs').fit(I[:,ids,:].reshape(len(y),-1),y)
                        assert np.allclose(lr.coef_,v['coef']) and np.allclose(lr.intercept_,v['intercept'])
                        pr=softmax(P[:,ids,:].reshape(len(test),-1)@v['coef'].T+v['intercept'],axis=1)
                        assert np.allclose(pr,raw['stacking__'+label][test])
                        counts['learned_aggregates']+=2
            pairs=pd.read_csv(loc/'pairs.csv',float_precision='round_trip').set_index('members')
            corr=pd.read_csv(loc/'correlations.csv')
            for field in ['overlap','jaccard','double_fault','disagreement']:
                for scope in ['pairs','all_subsets']:
                    gs=[]; vs=[]
                    for c in SUBSETS:
                        if len(c)<2 or (scope=='pairs' and len(c)!=2):continue
                        ms='+'.join(c)
                        gs.append(min(metrics.at[z,'errors'] for z in c)-metrics.at[ms,'errors'])
                        vs.append(round(float(np.mean([round(pairs.at['+'.join(v),field],12) for v in combinations(c,2)])),12))
                    actual=np.corrcoef(rankdata(np.round(vs,12)),rankdata(np.round(gs,12)))[0,1]
                    expected=corr[(corr.scope==scope)&(corr.variable==field)].rho.item()
                    assert np.isclose(actual,expected,atol=1e-10),(ds,seed,scope,field,actual,expected)
                    counts['correlations']+=1
    save(OUT/'selection_verification.json',counts)
if __name__=='__main__': verify()

