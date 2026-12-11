from common import *
from scipy.stats import spearmanr

STEM='Fig06_Error_Overlap_and_Ensemble_Gain'
def make():
    pairs=read('repeated_pairs.csv')
    p=pairs.groupby(['dataset','members','pretraining'],as_index=False)[['overlap','gain_pp']].mean()
    datafile(STEM+'_pairs',p)
    corr=[]
    for (ds,seed),g in pairs.groupby(['dataset','seed']):
        assert len(g)==36
        corr.append((ds,seed,spearmanr(g.overlap.round(12),g.corrected-g.introduced).statistic))
    rho=pd.DataFrame(corr,columns=['dataset','seed','rho']);datafile(STEM+'_rho',rho)
    fig,axes=figure(1,2,height=2.75,sharex=True,sharey=True)
    for j,(ds,ax) in enumerate(zip(DS,axes)):
        sample=p[p.dataset==ds];assert len(sample)==36;mean=rho.loc[rho.dataset==ds,'rho'].mean()
        assert round(mean,3)==[-.710,-.785][j]
        for key,c,m in [('within','#007F67','o'),('cross','#775A92','^')]:
            q=sample[sample.pretraining==key];ax.scatter(q.overlap,q.gain_pp,s=20,marker=m,edgecolor=c,facecolor='none',label=key.capitalize()+' paradigm')
        ax.axhline(0,color='#697579',lw=.65);grid(ax)
        panel(ax,'ab'[j],LABEL[ds]);ax.set_xlabel('Error overlap');ax.text(.03,.96,f'Mean per-repeat ρ = {mean:.3f}',transform=ax.transAxes,va='top',fontsize=8)
        ax.margins(y=.19)
    axes[0].set_ylabel('Gain over stronger member (pp)');axes[1].legend(loc='upper right',bbox_to_anchor=(1,1.25),ncol=2)
    save(fig,STEM)
if __name__=='__main__':make()

