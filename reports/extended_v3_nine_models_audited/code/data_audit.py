from collections import Counter
from itertools import combinations
import zipfile
import imagehash
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw,ImageOps
from sklearn.model_selection import StratifiedGroupKFold
from settings import *

def main():
    rows=[]
    sources={}
    for ds in DATASETS:
        manifest,images=data(ds)
        df=pd.read_csv(manifest)
        files={p.relative_to(images).as_posix() for p in images.rglob('*') if p.suffix.lower() in ['.png','.jpg','.jpeg']}
        assert set(df.relpath)==files and df.relpath.is_unique
        assert sorted(df.kelas.unique())==df.sort_values('label').kelas.unique().tolist()
        assert all(r.relpath.split('/')[0]==r.kelas for r in df.itertuples())
        sources[ds]=dict(source_manifest=digest(manifest),images=len(df),classes=df.kelas.nunique())
        for r in df.itertuples():
            path=images/r.relpath
            with Image.open(path) as im:
                im.load()
                rgb=im.convert('RGB')
                pixel=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
                rows.append((ds,r.relpath,r.kelas,r.label,digest(path),pixel,int(str(imagehash.dhash(im)),16),int(str(imagehash.phash(im)),16)))
    df=pd.DataFrame(rows,columns=['dataset','relpath','kelas','label','sha256','pixels','dhash','phash'])
    roots=list(range(len(rows)))
    def root(i):
        while roots[i]!=i:
            roots[i]=roots[roots[i]]
            i=roots[i]
        return i
    candidates=[]
    for a,b in combinations(range(len(rows)),2):
        x,y=rows[a],rows[b]
        exact=x[4]==y[4] or x[5]==y[5]
        d=(x[6]^y[6]).bit_count()
        if not exact and d>3: continue
        p=(x[7]^y[7]).bit_count()
        if not exact and p>3: continue
        candidates.append((a,b,x[0],x[1],y[0],y[1],d,p,exact))
        ra,rb=root(a),root(b)
        roots[max(ra,rb)]=min(ra,rb)
    df['grup']=[root(i) for i in range(len(df))]
    for col in ['sha256','pixels']: assert df.groupby(col).grup.nunique().max()==1
    df.to_csv(OUT/'image_manifest.csv',index=False)
    cand=pd.DataFrame(candidates,columns=['left_id','right_id','dataset_a','image_a','dataset_b','image_b','dhash_distance','phash_distance','exact'])
    cand.to_csv(OUT/'duplicate_candidates.csv',index=False)
    sheets=OUT/'duplicate_evidence'
    sheets.mkdir(exist_ok=True)
    for j in range(0,len(cand),10):
        block=cand.iloc[j:j+10]
        sheet=Image.new('RGB',(680,len(block)*100),'white');draw=ImageDraw.Draw(sheet)
        for k,r in enumerate(block.itertuples()):
            for side,(ds,rel) in enumerate([(r.dataset_a,r.image_a),(r.dataset_b,r.image_b)]):
                with Image.open(data(ds)[1]/rel) as im:
                    sheet.paste(ImageOps.contain(im.convert('RGB'),(130,72)),(side*340,k*100))
                draw.text((side*340,k*100+73),f'{ds} {rel}',fill='black')
        sheet.save(sheets/f'candidates_{j:04}.jpg',quality=90)
    counts={}
    for ds in DATASETS:
        sub=df[df.dataset==ds].reset_index(drop=True)
        counts[ds]={'images':len(sub),'groups':sub.grup.nunique()}
        for seed in SEEDS:
            m=sub[['relpath','kelas','label','grup']].copy()
            m['fold']=-1
            for f,(_,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(m,m.label,m.grup)): m.loc[te,'fold']=f
            assert (m.fold>=0).all() and m.groupby('grup').fold.nunique().max()==1 and (pd.crosstab(m.label,m.fold)>0).all().all()
            loc=run_dir(ds,seed)
            loc.mkdir(exist_ok=True,parents=True)
            m.to_csv(loc/'manifest.csv',index=False)
    save(OUT/'data_audit.json',dict(sources=sources,counts=counts,compared_pairs=len(rows)*(len(rows)-1)//2,candidates=len(cand),exact_pairs=int(cand.exact.sum()),cross_dataset=int((cand.dataset_a!=cand.dataset_b).sum()),corrupt_images=0))
if __name__=='__main__': main()

