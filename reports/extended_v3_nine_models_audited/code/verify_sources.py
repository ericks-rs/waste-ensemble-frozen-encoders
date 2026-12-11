import zipfile
import pandas as pd
from settings import *
def main():
    master=pd.read_csv(OUT/'image_manifest.csv')
    options=[('trashnet',ROOT/'data/dataset-original.zip','dataset-original/'),('realwaste',Path(os.environ.get('WCE_REALWASTE_ARCHIVE',str(ROOT.parent/'WasteColor/data/RealWaste/RealWaste.zip'))),'realwaste-main/RealWaste/')]
    results=[]
    for ds,path,prefix in options:
        df=master[master.dataset==ds].set_index('relpath')
        with zipfile.ZipFile(path) as z:
            runs={n[len(prefix):]:n for n in z.namelist() if n.startswith(prefix) and n.lower().endswith(('.jpg','.jpeg','.png')) and not Path(n).name.startswith('._')}
            assert set(runs)==set(df.index)
            for name,member in runs.items():
                assert hashlib.sha256(z.read(member)).hexdigest()==df.at[name,'sha256']==digest(data(ds)[1]/name)
        results.append(dict(dataset=ds,distribution=path.name,source_sha256=digest(path),expected=len(df),verified=len(runs)))
    save(OUT/'source_verification.json',results)
if __name__=='__main__':main()

