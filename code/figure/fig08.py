from common import *

STEM='Fig08_Reliability_Diagrams'
def make():
    keys,rows,g=method_bins();datafile(STEM+'_bins',g)
    raw=rows.assign(part=lambda d:d['count']*abs(d.confidence-d.accuracy)).groupby(['dataset','config','seed'],as_index=False).agg(part=('part','sum'),n=('count','sum'))
    raw['ece']=raw.part/raw.n
    saved=read('repeated_calibration.csv');q=raw.merge(saved[['dataset','config','seed','ece']],on=['dataset','config','seed'],validate='one_to_one',suffixes=('','_release'))
    np.testing.assert_allclose(q.ece,q.ece_release,atol=1e-12);datafile(STEM+'_ece',q)
    fig,axes=figure(2,3,height=4.35,sharex=True,sharey=True)
    for i,ds in enumerate(DS):
        for j,key in enumerate(keys):
            ax=axes[i,j];p=g[(g.dataset==ds)&(g.config==key)]; e=q[(q.dataset==ds)&(q.config==key)].ece.mean()
            assert round(e,4)==[[.0506,.0507,.0071],[.0726,.0720,.0076]][i][j]
            ax.plot([0,1],[0,1],ls='--',color='#758189',lw=.8);ax.plot(p.confidence,p.accuracy,color=COL[ds],marker=MARK[ds],ms=3)
            panel(ax,'abcdef'[i*3+j],METHOD[j]);ax.text(.97,.06,f'{LABEL[ds]}\nMean ECE {e:.4f}',va='bottom',ha='right',transform=ax.transAxes,fontsize=7.8)
            ax.set(xlim=(-.02,1.02),ylim=(-.02,1.02),xticks=[0,.5,1],yticks=[0,.5,1],aspect='equal')
            if j==0:ax.set_ylabel('Observed accuracy')
            if i==1:ax.set_xlabel('Mean confidence')
    save(fig,STEM)
if __name__=='__main__':make()

