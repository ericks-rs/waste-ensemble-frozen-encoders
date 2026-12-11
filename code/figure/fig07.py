from common import *
import textwrap

STEM='Fig07_Persistent_Errors'
def persistent():
    master=read('image_manifest.csv');models=names();records=[]
    for ds in DS:
        ref=master[master.dataset==ds].reset_index(drop=True); votes=[]
        labels=ref.drop_duplicates('label').sort_values('label').kelas.to_numpy()
        for s in SEEDS:
            loc=f'{ds}/seed_{s}/';manifest=read(loc+'manifest.csv')
            assert manifest.relpath.equals(ref.relpath) and manifest.label.equals(ref.label)
            with np.load(source(loc+'predictions.npz')) as z:votes.extend(z[m] for m in models)
        votes=np.stack(votes,axis=1);bad=np.flatnonzero((votes!=ref.label.to_numpy()[:,None]).all(1));assert len(bad)==(7 if ds=='trashnet' else 14)
        for i in bad:
            row=ref.iloc[i];counts=np.bincount(votes[i],minlength=len(labels))
            rank=hashlib.sha256(f'WCE-Fig07-v1|{ds}|{row.relpath}'.encode()).hexdigest()
            records.append(dict(dataset=ds,relpath=row.relpath,sha256=row.sha256,truth=row.kelas,modal_prediction=labels[counts.argmax()],modal_count=counts.max(),total=45,selection_key=rank,
                                class_counts=json.dumps(dict(zip(labels,map(int,counts))))))
    out=pd.DataFrame(records).sort_values(['dataset','selection_key'])
    idx=read('persistent_contact_index.csv');assert set(zip(idx.dataset,idx.relpath))==set(zip(out.dataset,out.relpath))
    return out
def sheet(frame,stem,ncols):
    counts=[len(frame[frame.dataset==ds]) for ds in DS];rows=[math.ceil(n/ncols) for n in counts]
    fig=plt.figure(figsize=(W,0.45*2+sum(rows)*(1.37 if ncols==3 else 1.25)),layout='constrained')
    sections=fig.subfigures(2,1,height_ratios=[n+.16 for n in rows])
    for j,(ds,sf) in enumerate(zip(DS,sections)):
        sf.suptitle(f'({"ab"[j]})  {LABEL[ds]}',fontsize=10,fontweight='bold')
        items=frame[frame.dataset==ds].sort_values('relpath')
        gs=sf.add_gridspec(rows[j],ncols)
        for i,r in enumerate(items.itertuples()):
            cell=gs[i//ncols,i%ncols].subgridspec(2,1,height_ratios=[2.5,1.3],hspace=0)
            ax=sf.add_subplot(cell[0]);ax.imshow(photo(ds,r));ax.axis('off')
            ax=sf.add_subplot(cell[1]);ax.axis('off')
            ident=Path(r.relpath).stem
            label=f'{ident}\n{r.truth} → {r.modal_prediction}\n({r.modal_count}/45)'
            if ncols>3:
                label=ident+'\n'+'\n'.join(textwrap.wrap(f'{r.truth} → {r.modal_prediction} ({r.modal_count}/45)',27))
            ax.text(.5,.5,label,ha='center',va='center',fontsize=7.1,linespacing=1.04)
    datafile(stem,frame);save(fig,stem)
def make():
    sample=persistent().groupby('dataset').head(3);sheet(sample,STEM,3)
if __name__=='__main__':make()

