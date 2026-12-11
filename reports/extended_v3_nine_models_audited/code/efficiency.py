import io
import numpy as np
import pandas as pd
from PIL import Image
import torch
from features import backbone
from settings import *

def main():
    records=[]; trace=[]; sessions=[]; agg=[]
    for path in sorted((OUT/'benchmark').glob('session_*/*/complete.json')):
        info=json.loads(path.read_text())
        key={k:info[k] for k in ['dataset','session','order','method','label']}
        key['members']='+'.join(info['members'])
        timings=pd.read_csv(path.parent/'timings.csv')
        assert len(timings)==800 and (timings.ms>0).all() and timings.groupby('stage').rep.nunique().eq(100).all()
        records.append(timings.assign(**key))
        eq=pd.read_csv(path.parent/'equivalence.csv');assert len(eq)==info['checked'] and (eq.live==eq.reference).sum()==info['matching']
        trace.append(eq.assign(**key))
        sessions.append({**key,**{k:info[k] for k in ['params','heads','peak_bytes','resident_bytes','stack_parameters','matching','checked','telemetry_before','telemetry_after']}})
    assert len(records)==102
    raw=pd.concat(records,ignore_index=True);raw.to_csv(OUT/'raw_latency.csv.gz',index=False)
    audit=pd.concat(trace,ignore_index=True);audit.to_csv(OUT/'benchmark_equivalence.csv',index=False)
    info=pd.DataFrame(sessions)
    info.to_csv(OUT/'benchmark_blocks.csv',index=False)
    keys=['dataset','members','method','label','stage']
    by=raw.groupby(keys+['session']).ms.agg(median_ms='median',p95_ms=lambda s:s.quantile(.95),n='size').reset_index()
    by.to_csv(OUT/'latency_sessions.csv',index=False)
    summary=raw.groupby(keys).ms.agg(median_ms='median',p95_ms=lambda s:s.quantile(.95),n='size').reset_index()
    summary=summary.merge(info.groupby(keys[:-1]).agg(peak_bytes=('peak_bytes','max'),params=('params','first'),stack_parameters=('stack_parameters','first')).reset_index(),on=keys[:-1])
    summary.to_csv(OUT/'latency_summary.csv',index=False)
    perf=pd.read_csv(OUT/'performance_summary.csv')
    for ds,group in summary[(summary.stage=='end_to_end')&(~summary.label.isin(['selected_pair','selected_subset']))].groupby('dataset'):
        local=[]
        for r in group.itertuples():
            cfg=r.members if r.method=='equal' else r.method+'__'+r.label
            accuracy=perf.query('dataset==@ds and config==@cfg').accuracy_mean.item()
            local.append(dict(dataset=ds,config=cfg,accuracy=accuracy,median_ms=r.median_ms,p95_ms=r.p95_ms,params=r.params,stack_parameters=r.stack_parameters,peak_mib=r.peak_bytes/2**20))
        for a in local:
            a['pareto_accuracy_latency']=not any(b['accuracy']>=a['accuracy'] and b['median_ms']<=a['median_ms'] and (b['accuracy']>a['accuracy'] or b['median_ms']<a['median_ms']) for b in local)
        agg.extend(local)
    pd.DataFrame(agg).to_csv(OUT/'measured_pareto.csv',index=False)
    # Recreate the cached reference for each label mismatch at the original extraction batch size.
    bad=audit[audit.live!=audit.reference].drop_duplicates(['dataset','row','label','method'])
    cases=[]
    for r in bad.itertuples():
        ds=r.dataset;root=run_dir(ds,42); df=pd.read_csv(root/'manifest.csv')
        start=(r.row//48)*48; batch=df.iloc[start:start+48]
        ix=r.row-start
        maxdelta=0; out=[]
        for name in r.members.split('+'):
            b,t,_=backbone(name);xs=[]
            for rel in batch.relpath:
                with Image.open(data(ds)[1]/rel) as im:xs.append(t(im.convert('RGB')))
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16): z=b(torch.stack(xs).cuda()).float()[ix:ix+1]
            ref=np.load(OUT/ds/'features'/(name+'.npy'),mmap_mode='r')[r.row]
            maxdelta=max(maxdelta,float(np.abs(z.cpu().numpy()[0]-ref).max()))
            with np.load(root/name/'outer_0'/'outer.npz') as sc:
                mean,scale=[torch.tensor(sc[q],device='cuda') for q in ['mean','scale']]
            h=torch.nn.Sequential(torch.nn.LayerNorm(len(mean)),torch.nn.Linear(len(mean),df.label.nunique())).eval().cuda()
            h.load_state_dict(torch.load(root/name/'outer_0'/'outer.pt',weights_only=True,map_location='cpu'))
            with torch.inference_mode():out.append(h((z-mean)/scale).softmax(1).cpu().numpy()[0].astype(float))
            del b
        probs=np.stack(out)
        if r.method=='equal': pred=int(probs.mean(0).argmax())
        else:
            with np.load(root/f'aggregation_{r.label}_0.npz') as w:
                x=probs.reshape(-1)@w['coef'].T+w['intercept'] if r.method=='stacking' else (probs*w['weights'][:,None]).sum(0)
                pred=int(x.argmax())
        assert pred==r.reference,(r.image,pred,r.reference)
        cases.append(dict(dataset=ds,row=r.row,image=r.image,method=r.method,label=r.label,batch_one=int(r.live),cached_reference=int(r.reference),original_batch_replay=pred,max_feature_delta=maxdelta))
    save(OUT/'benchmark_validation.json',dict(blocks=len(info),sessions=int(info.session.nunique()),stage_measurements=len(raw),comparisons=len(audit),matching=int((audit.live==audit.reference).sum()),mismatch_cases=cases))
if __name__=='__main__':main()

