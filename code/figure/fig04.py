from common import *

STEM='Fig04_Ensemble_Size_and_Marginal_Gain'
def make():
    rep=read('repeated_performance.csv').dropna(subset=['size'])
    assert rep.groupby(['dataset','config']).seed.nunique().eq(5).all()
    subsets=rep.groupby(['dataset','size','config'],as_index=False).accuracy.mean()
    subsets['accuracy_pct']=100*subsets.accuracy
    edges=read('repeated_marginal.csv')
    assert edges.groupby(['dataset','seed']).size().eq(2295).all()
    marg=edges.groupby(['dataset','seed','size_before'],as_index=False).delta_pp.mean().groupby(['dataset','size_before'],as_index=False).delta_pp.mean()
    datafile(STEM+'_subsets',subsets);datafile(STEM+'_transitions',marg)
    fig,axes=figure(2,2,height=4.65,sharey='row');sizes=np.arange(1,10)
    for j,ds in enumerate(DS):
        ax=axes[0,j];p=subsets[subsets.dataset==ds];groups=[p.loc[p['size']==s,'accuracy_pct'] for s in sizes]
        assert [len(g) for g in groups]==[math.comb(9,s) for s in sizes]
        ax.boxplot(groups[:-1],positions=sizes[:-1],widths=.52,patch_artist=True,boxprops={'facecolor':'#e6ebee','edgecolor':'#53636b'},medianprops={'color':'#263b47'},flierprops={'markersize':2,'markeredgewidth':.5})
        means=np.array([g.mean() for g in groups])
        ax.plot(sizes,means,color=COL[ds],marker=MARK[ds],ms=3,label='Size mean')
        ax.legend(loc='lower right');ax.set_xticks(sizes,[f'{s}\n({len(g)})' for s,g in zip(sizes,groups)])
        ax.set(xlabel='Members (number of subsets)',xlim=(.4,9.6));panel(ax,'ab'[j],LABEL[ds]);grid(ax)
        ax=axes[1,j];g=marg[marg.dataset==ds].delta_pp.to_numpy()
        np.testing.assert_allclose(g,np.diff(means),atol=1e-10,rtol=0)
        np.testing.assert_array_equal(g.round(2),[[1.68,.48,.25,.15,.09,.06,.04,-.01],[2.60,.82,.43,.26,.17,.13,.10,.11]][j])
        ax.axhline(0,color='#59676c',lw=.7);ax.plot(sizes[:-1],g,color=COL[ds],marker=MARK[ds],ms=4)
        ax.annotate(f'+{g[0]:.2f}',(1,g[0]),xytext=(7,0),textcoords='offset points',color=COL[ds],va='bottom')
        ax.set_xticks(sizes[:-1],[f'{s}→{s+1}' for s in sizes[:-1]],fontsize=7.5);ax.set(xlabel='Addition of one member',ylim=(-.17,2.95))
        panel(ax,'cd'[j],LABEL[ds]);grid(ax)
    axes[0,0].set_ylabel('Subset accuracy (%)');axes[1,0].set_ylabel('Mean marginal gain (pp)')
    save(fig,STEM)
if __name__=='__main__':make()

