from itertools import combinations
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import spearmanr,binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from settings import *

def ratio(numerator,denominator):
    return numerator/denominator if denominator else np.nan

def tag(c): return '+'.join(c)
def cm_for(y,p,k): return np.bincount(k*y+p,minlength=k*k).reshape(k,k)
def summarize(cm):
    tp=cm.diagonal(); true=cm.sum(1); guessed=cm.sum(0)
    f1=2*tp/np.maximum(1,true+guessed)
    return dict(accuracy=tp.sum()/true.sum(),errors=int(true.sum()-tp.sum()),macro_f1=f1.mean(),
                balanced_accuracy=(tp/np.maximum(1,true)).mean(),macro_precision=(tp/np.maximum(1,guessed)).mean(),
                weighted_f1=np.average(f1,weights=true))
def run(ds,seed):
    loc=run_dir(ds,seed)
    df=pd.read_csv(loc/'manifest.csv')
    y=df.label.to_numpy(); fold=df.fold.to_numpy(); n=len(y); k=df.label.nunique()
    P=np.full((n,9,k),np.nan); S={}
    historical=('siglip2','dinov3')
    full=tuple(NAMES)
    policies=['nested_single','nested_pair','nested_subset']
    subindex={c:[NAMES.index(m) for m in c] for c in SUBSETS}
    choices=[]; extra={}
    for f in range(5):
        tr=fold!=f;te=~tr
        I=np.full_like(P,np.nan)
        for j,m in enumerate(NAMES):
            dest=loc/m/f'outer_{f}'
            info=json.loads((dest/'complete.json').read_text())
            for z in info['fits']:
                a=np.load(dest/(z['stage']+'.npz'))
                rows=a['rows']; assert np.array_equal(rows,np.flatnonzero(fold==z['held']))
                if z['stage']=='outer': P[rows,j]=a['prob']
                else: I[rows,j]=a['prob']
        assert np.isfinite(I[tr]).all() and np.isnan(I[te]).all() and np.isfinite(P[te]).all()
        inner=I[tr]; ty=y[tr]
        ranks=[]
        for c,idx in subindex.items():
            scores=inner[:,idx,:].mean(1)
            ranks.append((int((scores.argmax(1)!=ty).sum()),len(c),tuple(sorted(c)),c))
        selected={}
        for policy,sz in zip(policies,[1,2,0]):
            err,size,_,c=min(r for r in ranks if sz==0 or r[1]==sz)
            selected[policy]=c
            choices.append(dict(outer=f,policy=policy,members=tag(c),inner_errors=err,inner_n=len(ty)))
            S.setdefault(policy,np.full((n,k),np.nan))[te]=P[te][:,subindex[c]].mean(1)
        for label,c in [('historical_pair',historical),('full',full),('selected_pair',selected['nested_pair']),('selected_subset',selected['nested_subset'])]:
            idx=[NAMES.index(m) for m in c]
            x=inner[:,idx]; test=P[te][:,idx]
            score=np.array([f1_score(ty,x[:,j].argmax(1),average='macro') for j in range(len(c))])
            weights=score/score.sum()
            assert np.isclose(weights.sum(),1) and min(weights)>=0
            inputs=x.reshape(len(x),-1)
            lr=LogisticRegression(C=1.,solver='lbfgs',max_iter=1000,tol=1e-4).fit(inputs,ty)
            assert np.array_equal(lr.classes_,np.arange(k)) and lr.n_iter_.max()<1000
            for name,p in [('weighted',(test*weights[None,:,None]).sum(1)),('stacking',lr.predict_proba(test.reshape(len(test),-1)))]:
                S.setdefault(name+'__'+label,np.full((n,k),np.nan))[te]=p
            np.savez(loc/f'aggregation_{label}_{f}.npz',members=np.array(c),weights=weights,coef=lr.coef_,intercept=lr.intercept_,classes=lr.classes_)
    np.savez_compressed(loc/'raw_probabilities.npz',models=np.array(NAMES),rows=df.relpath.to_numpy(dtype=str),base=P,**S)
    pred=P.argmax(2); correct=pred==y[:,None]
    res=[]; foldrows=[]; classrows=[]; bins=[]; calibration=[]; cms=[]; oracle=[]; pairs=[]; marginal=[]; stats=[]; correlations=[]
    outputs={}; accuracies={}
    def measure(name,prob):
        assert np.isfinite(prob).all() and prob.min()>=0 and prob.max()<=1+1e-6 and np.allclose(prob.sum(1),1,atol=2e-6)
        p=prob.argmax(1); outputs[name]=p.astype('uint8')
        cm=cm_for(y,p,k)
        met=summarize(cm); accuracies[name]=met['accuracy']
        res.append(dict(config=name,**met))
        for f in range(5): foldrows.append(dict(config=name,outer=f,**summarize(cm_for(y[fold==f],p[fold==f],k))))
        for i in range(k):
            tp=cm[i,i]; a=cm[i].sum(); b=cm[:,i].sum()
            classrows.append((name,i,a,tp/max(b,1),tp/a,2*tp/max(1,a+b)))
        cms.append(cm)
        conf=prob.max(1); ix=np.minimum(14,(15*conf).astype(int)); ece=0.
        for b in range(15):
            mask=ix==b
            if mask.any():
                c=conf[mask].mean(); a=(p[mask]==y[mask]).mean()
                bins.append((name,b,int(mask.sum()),c,a))
                ece+=mask.mean()*abs(c-a)
        calibration.append((name,float(-np.log(np.clip(prob[np.arange(n),y],1e-15,1)).mean()),float(((prob-np.eye(k)[y])**2).sum(1).mean()),ece))
        return p
    for c,idx in subindex.items():
        name=tag(c)
        p=measure(name,P[:,idx].mean(1))
        cc=correct[:,idx]
        best=sorted(idx,key=lambda j:(-int(correct[:,j].sum()),NAMES[j]))[0]
        fixed=int(((~correct[:,best])&(p==y)).sum())
        introduced=int((correct[:,best]&(p!=y)).sum())
        oracle.append(dict(config=name,size=len(c),best_member=NAMES[best],any_correct=int(cc.any(1).sum()),all_wrong=int((~cc.any(1)).sum()),all_correct=int(cc.all(1).sum()),correct_when_all_wrong=int(((p==y)&~cc.any(1)).sum()),corrected=fixed,introduced=introduced,net=fixed-introduced))
        if len(c)==2:
            a,b=c; ia,ib=idx; ea,eb=~cc[:,0],~cc[:,1]; common=(ea&eb).sum()
            pa,aa,fa=MODELS[a][1:4]; pb,ab,fb=MODELS[b][1:4]
            grp='within' if pa==pb else 'cross'
            shape=' vs '.join(sorted([aa,ab]))
            gain=(accuracies[name]-accuracies[NAMES[best]])
            pairs.append(dict(members=name,pretraining=grp,arch_pair=shape,same_family=fa==fb,same_family_cross_pretraining=(fa==fb and pa!=pb),different_family_within_pretraining=(fa!=fb and pa==pb),first=a,second=b,accuracy=accuracies[name],macro_f1=res[-1]['macro_f1'],gain_pp=100*gain,relative_error_reduction=ratio(fixed-introduced,int((~correct[:,best]).sum())),overlap=ratio(common,min(ea.sum(),eb.sum())),jaccard=ratio(common,(ea|eb).sum()),double_fault=common/n,disagreement=(pred[:,ia]!=pred[:,ib]).mean(),shared_errors=common,corrected=fixed,introduced=introduced))
    for name,prob in S.items(): measure(name,prob)
    for c in SUBSETS:
        for m in NAMES:
            if m in c: continue
            nxt=tag([s for s in NAMES if s in c or s==m])
            a=outputs[tag(c)]==y;b=outputs[nxt]==y
            marginal.append((tag(c),m,len(c),int((~a&b).sum()),int((a&~b).sum()),100*(b.mean()-a.mean())))
    contrasts=[('nested_single','nested_pair'),('nested_pair','nested_subset'),('nested_pair',tag(full)),('nested_subset',tag(full)),('nested_single',tag(full)),('nested_pair',tag(historical))]
    contrasts += [(tag(full),key+'__full') for key in ['weighted','stacking']]
    for a,b in contrasts:
        good=outputs[a]==y; other=outputs[b]==y
        fixed=int((~good&other).sum()); lost=int((good&~other).sum())
        stats.append(dict(reference=a,candidate=b,corrected=fixed,introduced=lost,both_correct=int((good&other).sum()),both_wrong=int((~good&~other).sum()),delta_pp=100*(fixed-lost)/n,relative_error_reduction=ratio(fixed-lost,sum(~good)),p_exact=binomtest(fixed,fixed+lost,.5).pvalue if fixed+lost else 1.))
    high=0
    for i,r in enumerate(sorted(stats,key=lambda rr:rr['p_exact'])):
        high=max(high,min(1,(len(stats)-i)*r['p_exact']));r['p_holm']=high
    pairdf=pd.DataFrame(pairs).set_index('members')
    assert len(pairdf)==36 and (pairdf.pretraining=='within').sum()==9
    for filename,records,cols in [('results',res,None),('per_fold',foldrows,None),('per_class',classrows,['config','label','support','precision','recall','f1']),('calibration',calibration,['config','nll','brier','ece']),('bins',bins,['config','bin','count','confidence','accuracy']),('oracle',oracle,None),('pairs',pairs,None),('marginal',marginal,['parent','added','size_before','corrected','introduced','delta_pp']),('contrasts',stats,None),('choices',choices,None)]:
        pd.DataFrame(records,columns=cols).to_csv(loc/(filename+'.csv'),index=False)
    from correlations import calculate
    calculate(loc)
    np.savez_compressed(loc/'predictions.npz',**outputs)
    np.savez_compressed(loc/'confusion.npz',configs=np.array(list(outputs)),matrices=np.stack(cms))
if __name__=='__main__':
    for ds in DATASETS:
        for seed in SEEDS: run(ds,seed)

