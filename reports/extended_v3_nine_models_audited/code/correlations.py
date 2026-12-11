"""Rank accuracy gains by integer errors corrected. Canonicalize printed diversity before averaging."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from settings import *

def calculate(loc):
    pair_rows=pd.read_csv(loc/'pairs.csv',float_precision='round_trip').set_index('members')
    errors=pd.read_csv(loc/'results.csv').set_index('config').errors.to_dict()
    variables=['overlap','jaccard','double_fault','disagreement']
    rows=[]
    for c in SUBSETS:
        if len(c)<2:continue
        name='+'.join(c)
        sub=pair_rows.loc[['+'.join(p) for p in combinations(c,2)]]
        rows.append(dict(members=name,size=len(c),net_correct_vs_strongest=min(int(errors[z]) for z in c)-int(errors[name]),**{field:round(float(np.mean(sub[field].round(12).to_numpy())),12) for field in variables}))
    d=pd.DataFrame(rows);d.to_csv(loc/'correlation_inputs.csv',index=False)
    records=[]
    for scope,s in [('pairs',d[d['size']==2]),('all_subsets',d)]:
        for field in variables:
            valid=s[[field,'net_correct_vs_strongest']].dropna()
            defined=len(valid)==len(s) and valid.nunique().min()>1
            rho=spearmanr(valid[field],valid.net_correct_vs_strongest).statistic if defined else np.nan
            records.append(dict(scope=scope,variable=field,rho=rho,defined=bool(defined),observations=len(valid)))
    pd.DataFrame(records).to_csv(loc/'correlations.csv',index=False)
if __name__=='__main__':
    for ds in DATASETS:
        for seed in SEEDS:calculate(run_dir(ds,seed))

