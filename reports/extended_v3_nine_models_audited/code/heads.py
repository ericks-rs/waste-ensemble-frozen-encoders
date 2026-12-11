import argparse
import importlib
import numpy as np
import pandas as pd
import torch
from settings import *
sys.path.insert(0,str(ROOT/'src'))
train=importlib.import_module('02_latih_probe')

def run(ds,name):
    features=OUT/ds/'features'
    info=json.loads((features/(name+'.json')).read_text())
    path=features/(name+'.npy')
    assert digest(path)==info['cache_sha256']
    X=np.load(path)
    train.KELAS=pd.read_csv(data(ds)[0]).sort_values('label').kelas.unique().tolist()
    for seed in SEEDS:
        train.SEED=seed
        loc=run_dir(ds,seed)
        m=pd.read_csv(loc/'manifest.csv')
        assert hashlib.sha256('\n'.join(m.relpath).encode()).hexdigest()==info['ordered_paths_sha256']
        y=m.label.to_numpy(); f=m.fold.to_numpy()
        assert m.groupby('grup').fold.nunique().max()==1
        modeldir=loc/name
        modeldir.mkdir(exist_ok=True)
        for outer in range(5):
            directory=modeldir/f'outer_{outer}'
            directory.mkdir(exist_ok=True)
            done=directory/'complete.json'
            if done.exists():
                prior=json.loads(done.read_text())
                assert prior['manifest_sha256']==digest(loc/'manifest.csv') and prior['cache_sha256']==info['cache_sha256']
                continue
            rem=sorted(set(range(5))-{outer})
            detail=[]
            for stage,hold,tune in [('outer',outer,(outer+1)%5)]+[(f'inner_{h}',h,rem[(i+1)%4]) for i,h in enumerate(rem)]:
                refit=f!=outer
                if stage!='outer': refit &= f!=hold
                val=f==tune
                fit=refit & ~val
                pred=f==hold
                assert np.all(~val | refit) and not np.any((fit|val|refit)&pred)
                assert stage=='outer' or not np.any((fit|val|refit|pred)&(f==outer))
                def tensors(mask,other):
                    mean=X[mask].mean(0); std=X[mask].std(0)+1e-6
                    return mean,std,*[torch.as_tensor((X[s]-mean)/std,device=train.DEV) for s in [mask,other]]
                mu,sd,xt,xv=tensors(fit,val)
                _,ep=train.latih_head(xt,y[fit],train.EPOCH,(xv,y[val]))
                assert 1<=ep<=train.EPOCH
                mean,scale,xt,xv=tensors(refit,pred)
                head,_=train.latih_head(xt,y[refit],ep)
                torch.save({k:v.detach().cpu() for k,v in head.state_dict().items()},directory/(stage+'.pt'))
                with torch.inference_mode(): probs=head(xv).softmax(1).cpu().numpy()
                assert np.isfinite(probs).all() and np.allclose(probs.sum(1),1,atol=2e-6)
                np.savez_compressed(directory/(stage+'.npz'),rows=np.flatnonzero(pred),prob=probs,selection_mean=mu,selection_scale=sd,mean=mean,scale=scale)
                detail.append(dict(stage=stage,epoch=ep,held=hold,tune=tune,fit_folds=sorted(map(int,set(f[fit]))),refit_folds=sorted(map(int,set(f[refit])))))
            save(done,dict(seed=seed,outer=outer,cache_sha256=info['cache_sha256'],manifest_sha256=digest(loc/'manifest.csv'),fits=detail))
        print(ds,name,seed,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('models',nargs='*',default=NAMES)
    for name in parser.parse_args().models:
        for ds in DATASETS: run(ds,name)

