from common import *

STEM='Fig01_Dataset_Characteristics'
def make():
    master=read('image_manifest.csv')
    # Rank paths independently inside each dataset/class with a fixed hash salt.
    master['rank_key']=[hashlib.sha256(f'WCE-Fig01-v1|{d}|{p}'.encode()).hexdigest() for d,p in zip(master.dataset,master.relpath)]
    selected=master.sort_values(['dataset','label','rank_key']).groupby(['dataset','label']).head(2)
    assert len(selected)==30 and selected.groupby('dataset').size().to_dict()=={'trashnet':12,'realwaste':18}
    datafile(STEM,selected[['dataset','label','kelas','relpath','sha256','rank_key']])
    fig=plt.figure(figsize=(W,2.85))
    for tag,ds,start,ncols in zip('ab',DS,[0,2],[2,3]):
        fig.text((start+ncols/2)/5,.97,f'({tag})  {LABEL[ds]}',fontsize=10,fontweight='bold',ha='center',va='top')
        group=selected[selected.dataset==ds]
        for i,(_,rows) in enumerate(group.groupby('label')):
            left=(start+i%ncols)/5+.008
            bottom=.67-.30*(i//ncols)
            for j,r in enumerate(rows.itertuples()):
                ax=fig.add_axes([left+j*.094,bottom,.091,.21]);ax.imshow(photo(ds,r));ax.axis('off')
            fig.text(left+.092,bottom-.011,rows.kelas.iloc[0],ha='center',va='top',fontsize=8)
    save(fig,STEM)
if __name__=='__main__': make()

