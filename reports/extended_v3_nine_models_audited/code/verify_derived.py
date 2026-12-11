import json
import numpy as np
import pandas as pd
from settings import *
def main():
    persist=pd.read_csv(OUT/'persistent_errors.csv')
    transfer=pd.read_csv(OUT/'cross_dataset_predictions.csv.gz')
    totals=dict(pair_rows=0,marginal_rows=0,transfer_vectors=0,persistent_images=0)
    for ds in DATASETS:
        source=next(x for x in DATASETS if x!=ds)
        counts=None
        for seed in SEEDS:
            loc=run_dir(ds,seed); meta=pd.read_csv(loc/'manifest.csv'); y=meta.label.to_numpy();n=len(y)
            with np.load(loc/'predictions.npz') as reader: p={key:reader[key] for key in reader.files}
            error=np.stack([p[z]!=y for z in NAMES],1)
            if counts is None:counts=error.astype(int)
            else:counts+=error
            for r in pd.read_csv(loc/'pairs.csv').itertuples():
                a=p[r.first]!=y;b=p[r.second]!=y; common=int((a&b).sum())
                assert common==r.shared_errors and np.isclose(r.overlap,common/min(a.sum(),b.sum()))
                assert np.isclose(common/(a|b).sum(),r.jaccard) and np.isclose(common/n,r.double_fault)
                best=min(a.sum(),b.sum())
                assert np.isclose(r.gain_pp,100*(best-(p[r.members]!=y).sum())/n)
                assert np.isclose(r.relative_error_reduction,(best-(p[r.members]!=y).sum())/best)
                totals['pair_rows']+=1
            for r in pd.read_csv(loc/'marginal.csv').itertuples():
                old=set(r.parent.split('+')); subset='+'.join(x for x in NAMES if x in old or x==r.added)
                a=p[r.parent]==y;b=p[subset]==y
                assert np.count_nonzero(b&~a)==r.corrected and np.count_nonzero(a&~b)==r.introduced
                assert np.isclose(r.delta_pp,100*(r.corrected-r.introduced)/n)
                totals['marginal_rows']+=1
            for pol,g in pd.read_csv(run_dir(source,seed)/'choices.csv').groupby('policy'):
                expected=np.full(n,-1)
                for r in g.itertuples():
                    test=meta.fold.to_numpy()==r.outer;expected[test]=p[r.members][test]
                frame=transfer.query('source==@source and target==@ds and seed==@seed and policy==@pol')
                assert frame.relpath.to_list()==meta.relpath.to_list() and np.array_equal(expected,frame.prediction)
                totals['transfer_vectors']+=1
        g=persist[persist.dataset==ds]
        assert g.relpath.to_list()==meta.relpath.to_list() and np.array_equal(g[NAMES].to_numpy(),counts)
        assert np.array_equal(g.all_nine_all_five,(counts==len(SEEDS)).all(1))
        totals['persistent_images']+=n
    assert totals==dict(pair_rows=360,marginal_rows=22950,transfer_vectors=30,persistent_images=7279),totals
    save(OUT/'derived_verification.json',totals)
if __name__=='__main__':main()

