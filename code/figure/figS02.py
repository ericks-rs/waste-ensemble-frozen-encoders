from common import *

STEM='FigS02_Diversity_Correlations'
def make():
    r=read('repeated_correlations.csv').query("scope=='pairs'").copy()
    assert len(r)==40 and r.defined.all()
    datafile(STEM,r)
    fig,ax=figure(height=2.3);variables=['disagreement','double_fault','jaccard','overlap']
    for j,ds in enumerate(DS):
        for i,v in enumerate(variables):
            values=r[(r.dataset==ds)&(r.variable==v)].rho
            y=i+[-.12,.12][j]
            ax.plot([min(values),max(values)],[y,y],color=COL[ds])
            ax.scatter(values.mean(),y,marker=MARK[ds],color=COL[ds],s=22)
    ax.set_yticks(range(4),['Disagreement','Double fault','Jaccard','Error overlap']);ax.invert_yaxis();ax.axvline(0,lw=.7,color='grey')
    ax.set(xlim=(-1,1),xlabel='Spearman correlation with pair gain');grid(ax,'x')
    ax.legend(handles=[Line2D([],[],marker=MARK[d],color=COL[d],label=LABEL[d]) for d in DS],loc='lower right')
    save(fig,STEM)
if __name__=='__main__':make()

