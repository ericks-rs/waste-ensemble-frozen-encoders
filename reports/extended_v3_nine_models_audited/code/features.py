from pathlib import Path
import argparse
import gc
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torchvision import transforms as T
from torch.utils.data import Dataset, DataLoader
from settings import *

def weightfile(name):
    tag=MODELS[name][0]
    directory=Path.home()/'.cache/huggingface/hub'/('models--timm--'+tag)
    ref=directory/'refs/main'
    if ref.is_file():
        for filename in ['model.safetensors','pytorch_model.bin']:
            path=directory/'snapshots'/ref.read_text().strip()/filename
            if path.is_file(): return path
    local=OUT/'weights'/name/'model.safetensors'
    if local.is_file(): return local
    info=OUT/'trashnet'/'features'/(name+'.json')
    if info.exists():
        saved=json.loads(info.read_text())
        recorded=Path(saved['weight_path'])
        if recorded.is_file() and digest(recorded)==saved['checkpoint_sha256']: return recorded
    raise FileNotFoundError(f'{tag}: {local}')

def backbone(name):
    path=weightfile(name)
    opts={'pretrained_cfg_overlay':{'file':str(path)},'num_classes':0,'pretrained':True}
    if MODELS[name][2]=='ViT': opts['img_size']=224
    model=timm.create_model(MODELS[name][0],**opts).eval().requires_grad_(False).cuda()
    cfg=timm.data.resolve_model_data_config(model)
    trans=T.Compose([T.Resize((224,224),interpolation=T.InterpolationMode.BILINEAR,antialias=True),T.ToTensor(),T.Normalize(cfg['mean'],cfg['std'])])
    return model,trans,cfg

class Images(Dataset):
    def __init__(self,paths,transform): self.paths,self.transform=paths,transform
    def __len__(self): return len(self.paths)
    def __getitem__(self,i):
        with Image.open(self.paths[i]) as im: return i,self.transform(im.convert('RGB'))

def extract(name):
    path=weightfile(name)
    h=digest(path)
    if name=='deit3': assert h=='408c1eb6cef049d90ee2615a6df47a879385be42e69763e290ddafc23daeb84b'
    if name=='dinov3conv': assert h=='afa69ae6094b5b04a48810de78c52c92d4cbb6d9436462f07bf36defb09e26c1'
    model,transform,cfg=backbone(name)
    params=sum(p.numel() for p in model.parameters())
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    for ds in DATASETS:
        loc=OUT/ds/'features'
        loc.mkdir(parents=True,exist_ok=True)
        target=loc/(name+'.npy')
        index,images=data(ds)
        paths=pd.read_csv(index).relpath.tolist()
        info=loc/(name+'.json')
        if info.exists():
            record=json.loads(info.read_text())
            assert record['checkpoint_sha256']==h and record['source_manifest_sha256']==digest(index) and record['cache_sha256']==digest(target)
            continue
        arrays=[]
        loader=DataLoader(Images([images/r for r in paths],transform),batch_size=48,shuffle=False,num_workers=2,pin_memory=True)
        count=0
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            for indices,t in loader:
                assert indices.tolist()==list(range(count,count+len(indices)))
                arrays.append(model(t.cuda(non_blocking=True)).float().cpu().numpy())
                count+=len(t)
        X=np.concatenate(arrays)
        assert X.ndim==2 and count==len(paths) and np.isfinite(X).all()
        np.save(target,X)
        prior=index.parent/'fitur'/(name+'.npy')
        difference=None if not prior.exists() else float(np.max(np.abs(X-np.load(prior))))
        save(info,dict(checkpoint=MODELS[name][0],checkpoint_sha256=h,weight_path=str(path),parameters=params,model_class=type(model).__name__,global_pool=str(getattr(model,'global_pool',getattr(getattr(model,'head',None),'global_pool','forward_head'))),feature_dim=X.shape[1],rows=len(X),resolved_data_config=cfg,actual_transform=str(transform),mode='eval, frozen; autocast FP16, cached FP32',source_manifest_sha256=digest(index),ordered_paths_sha256=hashlib.sha256('\n'.join(paths).encode()).hexdigest(),cache_sha256=digest(target),max_abs_delta_vs_historical=difference))
        print(ds,name,params,X.shape,difference,flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('models',nargs='*',default=NAMES)
    for name in parser.parse_args().models: extract(name)

