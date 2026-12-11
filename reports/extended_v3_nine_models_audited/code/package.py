"""Separate raw study results, trained heads and frozen features for download."""
import shutil
import zipfile
import pandas as pd
from settings import *
def main():
    seal=json.loads((OUT/'FREEZE.json').read_text())
    assert seal['status']=='frozen' and digest(OUT/'freeze_manifest.csv')==seal['manifest_sha256']
    ledger=pd.read_csv(OUT/'freeze_manifest.csv')
    dst=OUT/'delivery';dst.mkdir(exist_ok=True)
    buckets={'results':[],'checkpoints_trashnet':[],'checkpoints_realwaste':[],'features_trashnet':[],'features_realwaste':[]}
    for r in ledger.itertuples():
        p=OUT/r.path;rel=p.relative_to(OUT)
        assert p.stat().st_size==r.bytes and digest(p)==r.sha256
        key='results'
        if rel.parts[0] in DATASETS:
            if rel.parts[1]=='features' and p.suffix=='.npy':key='features_'+rel.parts[0]
            elif len(rel.parts)>3 and rel.parts[2] in NAMES:key='checkpoints_'+rel.parts[0]
        buckets[key].append(p)
    buckets['results'] += [OUT/'FREEZE.json',OUT/'freeze_manifest.csv']
    for key,files in buckets.items():
        path=dst/('WasteColorEnsemble_v3_'+key+'.zip')
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
            for p in files:z.write(p,p.relative_to(OUT).as_posix())
        with zipfile.ZipFile(path) as z:assert len(z.namelist())==len(files) and z.testzip() is None
        print(path.name,path.stat().st_size,len(files),flush=True)
    for src,alias in [('research_findings.md','findings.md'),('publication_ready_tables.md','tables.md')]:
        shutil.copyfile(OUT/src,dst/('WasteColorEnsemble_v3_'+alias))
if __name__=='__main__':main()

