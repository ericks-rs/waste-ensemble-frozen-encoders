"""Carry forward the seven comparisons from v2 with the final nine-member full ensemble."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from settings import *
from evaluate import ratio

def main():
    full='+'.join(NAMES);pair='siglip2+dinov3'
    contrasts=[('dinov3',pair),('dinov3',full),(pair,full)]+[(c,method+'__'+tag) for c,tag in [(pair,'historical_pair'),(full,'full')] for method in ['weighted','stacking']]
    rows=[]
    for ds in DATASETS:
        for seed in SEEDS:
            loc=run_dir(ds,seed);df=pd.read_csv(loc/'manifest.csv'); y=df.label.to_numpy()
            values=[]
            with np.load(loc/'predictions.npz') as z:
                for a,b in contrasts:
                    good=z[a]==y;better=z[b]==y
                    gain=int((~good&better).sum());lost=int((good&~better).sum());discordant=gain+lost
                    values.append(dict(dataset=ds,seed=seed,reference=a,candidate=b,corrected=gain,introduced=lost,delta_pp=100*(gain-lost)/len(y),relative_error_reduction=ratio(gain-lost,(~good).sum()),p_exact=binomtest(gain,discordant).pvalue if discordant else 1.0))
            high=0
            for j,r in enumerate(sorted(values,key=lambda x:x['p_exact'])):
                high=max(high,min(1.,(7-j)*r['p_exact']));r['p_holm']=high
            rows.extend(values)
    pd.DataFrame(rows).to_csv(OUT/'historical_reference_contrasts.csv',index=False)
if __name__=='__main__':main()

