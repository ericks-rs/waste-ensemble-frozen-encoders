from pathlib import Path
import hashlib
import json
import os
import sys
from itertools import combinations

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]
SEEDS = list(range(42,47))
DATASETS = ['trashnet','realwaste']
# name, checkpoint, pretraining paradigm, morphology, architecture family, source corpus
MODELS = {
 'convnext': ('convnext_base.fb_in22k_ft_in1k','supervised','CNN','ConvNeXt','ImageNet-22k to ImageNet-1k'),
 'effnetv2': ('tf_efficientnetv2_m.in21k_ft_in1k','supervised','CNN','EfficientNetV2','ImageNet-21k to ImageNet-1k'),
 'deit3': ('deit3_base_patch16_224.fb_in22k_ft_in1k','supervised','ViT','ViT','ImageNet-22k to ImageNet-1k'),
 'clip': ('vit_base_patch16_clip_224.openai','image-text','ViT','ViT','OpenAI WIT 400M'),
 'siglip2': ('vit_base_patch16_siglip_224.v2_webli','image-text','ViT','ViT','WebLI'),
 'openclipconv': ('convnext_base.clip_laion2b','image-text','CNN','ConvNeXt','LAION-2B English'),
 'dinov2': ('vit_base_patch14_dinov2.lvd142m','self-supervised','ViT','ViT','LVD-142M'),
 'dinov3': ('vit_base_patch16_dinov3.lvd1689m','self-supervised','ViT','ViT','LVD-1689M'),
 'dinov3conv': ('convnext_base.dinov3_lvd1689m','self-supervised','CNN','ConvNeXt','LVD-1689M'),
}
NAMES=list(MODELS)
SUBSETS=[c for k in range(1,10) for c in combinations(NAMES,k)]
def data(ds):
    base=ROOT/'data'
    if ds=='realwaste': base=base/ds
    return base/'folds.csv',base/('images' if ds=='realwaste' else ds)
def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,default=str),encoding='utf8')
    tmp.replace(path)
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def run_dir(ds,seed): return OUT/ds/f'seed_{seed}'

