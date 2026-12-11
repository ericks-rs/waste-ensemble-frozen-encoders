"""Batch-one deployment measurements, from JPEG bytes in RAM to a class on the host."""
import gc
import io
import time
import subprocess
import pandas as pd
import numpy as np
from PIL import Image
import torch
from features import backbone
from settings import *

def clock():
    return subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,temperature.gpu,clocks.gr,pstate','--format=csv,noheader'],capture_output=True,text=True).stdout.strip()

@torch.inference_mode()
def block(ds,members,method,label,session,order,loc):
    seed=42; fold=0
    root=run_dir(ds,seed)
    df=pd.read_csv(root/'manifest.csv')
    y=df.label.to_numpy(); k=df.label.nunique()
    rng=np.random.default_rng(869+session)
    rows=np.concatenate([rng.choice(g.index,3,replace=False) for _,g in df[df.fold==fold].groupby('label')])
    rng.shuffle(rows)
    encoded=[(data(ds)[1]/df.relpath[i]).read_bytes() for i in rows]
    modules=[]; transforms=[]; heads=[]; scalers=[]; reference=[]
    for m in members:
        b,t,_=backbone(m)
        modules.append(b);transforms.append(t)
        path=root/m/'outer_0'
        with np.load(path/'outer.npz') as z:
            mu,sd=[torch.tensor(z[key],device='cuda') for key in ['mean','scale']]
            ix=np.searchsorted(z['rows'],rows)
            assert np.array_equal(z['rows'][ix],rows)
            reference.append(z['prob'][ix])
        h=torch.nn.Sequential(torch.nn.LayerNorm(mu.numel()),torch.nn.Linear(mu.numel(),k))
        h.load_state_dict(torch.load(path/'outer.pt',weights_only=True,map_location='cpu'))
        heads.append(h.cuda().eval());scalers.append((mu,sd))
    if method!='equal':
        with np.load(root/f'aggregation_{label}_{fold}.npz') as z:
            assert list(z['members'])==list(members)
            w,coef,bias=[torch.tensor(z[key],device='cuda',dtype=torch.float64) for key in ['weights','coef','intercept']]
    def prep(i):
        with Image.open(io.BytesIO(encoded[i])) as im:
            rgb=im.convert('RGB')
            return [t(rgb).unsqueeze(0) for t in transforms]
    def to_gpu(xs):return [x.to('cuda') for x in xs]
    def extract(xs):
        with torch.autocast('cuda',dtype=torch.float16): return [b(x).float() for b,x in zip(modules,xs)]
    def classify(xs):
        return [h((x-mu)/sd).softmax(1) for h,x,(mu,sd) in zip(heads,xs,scalers)]
    def vote(ps):
        if method=='stacking':return torch.nn.functional.linear(torch.cat(ps,1).double(),coef,bias).softmax(1)
        v=torch.stack(ps).double()
        return (v*w[:,None,None]).sum(0) if method=='weighted' else v.mean(0)
    def infer(xs):return vote(classify(extract(xs))).argmax(1).item()
    def full(i): return infer(to_gpu(prep(i)))
    def measured(fn,stage,raw):
        for j in range(20): fn(j%len(rows))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline=torch.cuda.memory_allocated()
        for j in range(100):
            i=j%len(rows)
            start=time.perf_counter_ns()
            fn(i)
            if stage!='decode_preprocess': torch.cuda.synchronize()
            raw.append((stage,j,int(rows[i]),(time.perf_counter_ns()-start)/1e6))
        return int(torch.cuda.max_memory_allocated()),int(baseline)
    raw=[];telemetry=clock()
    peak,baseline=measured(full,'end_to_end',raw)
    cpu=[prep(i) for i in range(len(rows))]
    gpu=[to_gpu(x) for x in cpu]
    feats=[extract(x) for x in gpu];probs=[classify(x) for x in feats]
    fixed=[torch.zeros_like(v) for v in gpu[0]]
    for stage,fn in [('fixed_input',lambda i: infer(fixed)),('decode_preprocess',prep),('host_to_device',lambda i:to_gpu(cpu[i])),('backbone',lambda i:extract(gpu[i])),('head',lambda i:classify(feats[i])),('aggregation',lambda i:vote(probs[i]).argmax(1).item()),('cached_features',lambda i:vote(classify(feats[i])).argmax(1).item())]:
        measured(fn,stage,raw)
    live=np.concatenate([vote(p).cpu().numpy() for p in probs])
    ref=vote([torch.tensor(p,device='cuda') for p in reference]).cpu().numpy()
    audit=pd.DataFrame(dict(row=rows,image=df.relpath.iloc[rows].to_list(),live=live.argmax(1),reference=ref.argmax(1),max_abs_prob=np.max(abs(live-ref),axis=1)))
    loc.mkdir(parents=True,exist_ok=True)
    audit.to_csv(loc/'equivalence.csv',index=False)
    pd.DataFrame(raw,columns=['stage','rep','row','ms']).to_csv(loc/'timings.csv',index=False)
    save(loc/'complete.json',dict(dataset=ds,members=list(members),method=method,label=label,session=session,order=int(order),params=sum(p.numel() for module in modules+heads for p in module.parameters()),heads=sum(p.numel() for module in heads for p in module.parameters()),peak_bytes=peak,resident_bytes=baseline,stack_parameters=int(coef.numel()+bias.numel()) if method=='stacking' else 0,telemetry_before=telemetry,telemetry_after=clock(),matching=int((audit.live==audit.reference).sum()),checked=len(rows)))

def main(session):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    jobs=[]
    for ds in DATASETS:
        loc=run_dir(ds,42)
        for m in NAMES: jobs.append((ds,[m],'equal',m))
        for label in ['historical_pair','full','selected_pair','selected_subset']:
            with np.load(loc/f'aggregation_{label}_0.npz') as z: members=list(z['members'])
            for method in (['equal','weighted','stacking'] if label in ['full','historical_pair'] else ['equal']):
                jobs.append((ds,members,method,label))
    for order,i in enumerate(np.random.default_rng(12300+session).permutation(len(jobs))):
        ds,members,method,label=jobs[i]
        out=OUT/'benchmark'/f'session_{session}'/f'{ds}_{method}_{label}'
        if (out/'complete.json').exists():continue
        gc.collect();torch.cuda.empty_cache()
        block(ds,members,method,label,session,order,out)
        print(session,order,ds,method,label,flush=True)
if __name__=='__main__': main(int(sys.argv[1]))

