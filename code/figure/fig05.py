from common import *

STEM='Fig05_Absolute_Accuracy_vs_Ensemble_Gain'
def make():
    pairs=read('repeated_pairs.csv');parts=[]
    for axis in ['arch_pair','pretraining']:
        g=pairs.groupby(['dataset','seed',axis]).agg(accuracy_pct=('accuracy',lambda s:100*s.mean()),gain_pp=('gain_pp','mean'),pairs=('members','size')).reset_index().rename(columns={axis:'category'})
        parts.append(g.groupby(['dataset','category'],as_index=False)[['accuracy_pct','gain_pp','pairs']].mean().assign(axis=axis))
    data=pd.concat(parts);datafile(STEM,data)
    fig,axes=figure(2,2,height=3.8,sharex='col')
    for row,(cats,counts) in enumerate([(['CNN vs CNN','CNN vs ViT','ViT vs ViT'],[6,20,10]),(['within','cross'],[9,27])]):
        for col,(stat,label) in enumerate([('accuracy_pct','Pair accuracy (%)'),('gain_pp','Gain over stronger member (pp)')]):
            ax=axes[row,col]
            for j,ds in enumerate(DS):
                q=data[data.dataset==ds].set_index('category').loc[cats]
                assert list(q.pairs)==counts
                ax.plot(q[stat],np.arange(len(q))+(-.14 if j==0 else .14),ls='none',marker=MARK[ds],color=COL[ds],ms=6,label=LABEL[ds])
            labels=[f"{c.replace(' vs ','–').capitalize() if c in ['cross','within'] else c.replace(' vs ','–')} ({n})" for c,n in zip(cats,counts)]
            ax.set_yticks(range(len(cats)),labels);ax.set_ylim(len(cats)-.55,-.55);ax.set_xlabel(label);ax.set_xlim((93.5,96.5) if col==0 else (0,1.7));grid(ax,'x')
            panel(ax,'abcd'[row*2+col],['Architecture','Pretraining'][row]+' · '+['accuracy','gain'][col])
    axes[0,0].legend(loc='lower left',bbox_to_anchor=(0,1.16),ncol=2)
    ref={'trashnet':[[95.40,1],[95.67,.76],[96,.46],[95.51,.81],[95.79,.68]],'realwaste':[[94,1.50],[94.27,1.40],[94.59,1.04],[94.01,1.42],[94.42,1.28]]}
    for ds in DS:
        q=data[data.dataset==ds].set_index('category').loc[['CNN vs CNN','CNN vs ViT','ViT vs ViT','within','cross']]
        np.testing.assert_array_equal(q[['accuracy_pct','gain_pp']].round(2),ref[ds])
    save(fig,STEM)
if __name__=='__main__':make()

