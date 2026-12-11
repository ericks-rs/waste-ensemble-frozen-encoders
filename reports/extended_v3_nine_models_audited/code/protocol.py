from itertools import combinations
from collections import Counter
import platform
import numpy as np
import pandas as pd
import sklearn, scipy, torch, timm, torchvision, PIL
from settings import *

def main():
    pairs=[]
    for a,b in combinations(NAMES,2):
        x,y=MODELS[a],MODELS[b]
        pairs.append(dict(first=a,second=b,within_pretraining=x[1]==y[1],architecture=' vs '.join(sorted((x[2],y[2]))),same_family=x[3]==y[3],same_family_cross_pretraining=x[3]==y[3] and x[1]!=y[1],different_family_within_pretraining=x[3]!=y[3] and x[1]==y[1]))
    assert len(SUBSETS)==511 and len(pairs)==36 and sum(row['within_pretraining'] for row in pairs)==9
    df=pd.DataFrame(pairs);df.to_csv(OUT/'model_pair_design.csv',index=False)
    save(OUT/'experiment_config.json',{
        'design':'Nine frozen encoders. Six-model archives are exploratory. All results are retrospective.',
        'models':{name:dict(zip(['timm_id','pretraining','morphology','family','training_data'],row)) for name,row in MODELS.items()},
        'seeds':SEEDS,'datasets':DATASETS,'outer_folds':5,'inner_folds_per_outer':4,
        'duplicates':'Global connected components of file or decoded RGB SHA-256 identity or both 64-bit dHash and pHash distances at most three. All class labels retained.',
        'folds':'Build shuffled StratifiedGroupKFold from scratch separately for each dataset and seed. Same manifest for every encoder. Inner partitions rotate through the four outer-training folds.',
        'input':'All images opened in RGB. Controlled 224x224 bilinear resize and antialias, no crop; checkpoint-specific means and SD. Native transforms recorded separately. Image-only pooled outputs; remove classification heads. Autocast FP16, FP32 cache.',
        'head':dict(module='LayerNorm -> Linear',scaling='fit mean and population standard deviation + 1e-6 on training partition',optimizer='AdamW',lr=0.001,wd=0.0001,batch=128,max_epochs=60,schedule='CosineAnnealingLR(T_max=60)',patience=8,selection='first best validation macro-F1',refit='fresh initialization; selected epochs on all permitted training rows'),
        'equal_subsets':511,'pairs':dict(within=9,cross=27,architecture=dict(Counter(df.architecture))),
        'selection':'Minimize integer errors on inner OOF, ties smaller size then lexicographically sorted model keys. Reassess all nine. Outer scores are descriptive unless evaluating an inner-selected policy.',
        'historical_pair':'siglip2+dinov3 originally selected on TrashNet; previous RealWaste outcomes known.',
        'learned_aggregation':'Historical pair, full pool, inner-selected pair and inner-selected subset. Weights proportional to inner OOF single macro-F1. Multinomial logistic regression C=1, lbfgs on inner OOF vectors.',
        'stats':'Within each dataset and repeat compute predefined eight paired two-sided exact McNemar contrasts, Holm within family. Individual images with duplicate dependence and dependence induced by CV limit inferences. Across repeats report sample SD, never pool repeats as independent.',
        'software':dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,timm=timm.__version__,numpy=np.__version__,scikit_learn=sklearn.__version__,scipy=scipy.__version__,torchvision=torchvision.__version__,pillow=PIL.__version__,gpu=torch.cuda.get_device_name()),
        'provenance':{'trashnet':'https://github.com/garythung/trashnet','realwaste':'https://doi.org/10.24432/C5SS4G','deit3':'https://huggingface.co/timm/deit3_base_patch16_224.fb_in22k_ft_in1k','openclipconv':'https://huggingface.co/timm/convnext_base.clip_laion2b','openclip_original':'https://huggingface.co/laion/CLIP-convnext_base_w-laion2B-s13B-b82K','dinov3conv':'https://huggingface.co/timm/convnext_base.dinov3_lvd1689m','dinov3conv_original':'https://huggingface.co/facebook/dinov3-convnext-base-pretrain-lvd1689m'},
        'historical_directories':{'../extended_v1':'preliminary, retain in place','../extended_v2':'preliminary, retain in place'}
    })
if __name__=='__main__': main()

