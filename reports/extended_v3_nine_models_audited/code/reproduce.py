import importlib
import numpy as np
import pandas as pd
import torch
from settings import *

def main():
    sys.path.insert(0,str(ROOT/'src'))
    t=importlib.import_module('02_latih_probe')
    result=[]
    for ds,m,seed,outer,stage in [('trashnet','convnext',42,0,'outer'),('realwaste','clip',45,2,'inner_0')]:
        loc=run_dir(ds,seed);df=pd.read_csv(loc/'manifest.csv')
        t.KELAS=df.sort_values('label').kelas.unique().tolist(); t.SEED=seed
        d=loc/m/f'outer_{outer}'
        cfg=next(x for x in json.loads((d/'complete.json').read_text())['fits'] if x['stage']==stage)
        X=np.load(OUT/ds/'features'/(m+'.npy')); y=df.label.to_numpy();fold=df.fold.to_numpy()
        def inputs(fit,hold):
            ref=X[fit]; mu=ref.mean(0); sd=ref.std(0)+1e-6
            return [torch.as_tensor((X[idx]-mu)/sd,device=t.DEV) for idx in (fit,hold)]
        fit=np.isin(fold,cfg['fit_folds']);val=fold==cfg['tune'];refit=np.isin(fold,cfg['refit_folds']);hold=fold==cfg['held']
        xt,xv=inputs(fit,val)
        _,epoch=t.latih_head(xt,y[fit],t.EPOCH,(xv,y[val]))
        xt,xv=inputs(refit,hold)
        h,_=t.latih_head(xt,y[refit],epoch)
        with torch.inference_mode(): p=h(xv).softmax(1).cpu().numpy()
        ref=np.load(d/(stage+'.npz'))['prob']
        error=float(abs(p-ref).max())
        assert epoch==cfg['epoch'] and np.allclose(p,ref,rtol=0,atol=1e-6) and np.array_equal(p.argmax(1),ref.argmax(1))
        result.append(dict(dataset=ds,model=m,seed=seed,outer=outer,stage=stage,epoch=epoch,rows=len(p),max_abs_difference=error))
    save(OUT/'training_reproduction.json',result)
if __name__=='__main__': main()

