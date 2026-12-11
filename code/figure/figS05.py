from common import *

STEM='FigS05_Confidence_Distributions'
def make():
    keys,_,g=method_bins();records=[]
    fig,axes=figure(1,2,height=2.6,sharex=True,sharey=True)
    for j,(ds,ax) in enumerate(zip(DS,axes)):
        for i,key in enumerate(keys):
            vals=g[(g.dataset==ds)&(g.config==key)].set_index('bin')['count'].reindex(range(15),fill_value=0)
            pct=100*vals/vals.sum();edges=np.arange(16)/15
            records.extend((ds,key,b,edges[b],edges[b+1],int(vals[b]),pct[b]) for b in range(15))
            ax.stairs(pct,edges,baseline=None,color=['#0072B2','#C34E00','#007F67'][i],linestyle=['-','--',':'][i],label=METHOD[i])
        panel(ax,'ab'[j],LABEL[ds]);ax.set(xlabel='Maximum class probability',xlim=(0,1),ylim=(0,100));grid(ax)
    axes[0].set_ylabel('OOF decisions per bin (%)');axes[1].legend(loc='upper left')
    datafile(STEM,pd.DataFrame(records,columns=['dataset','config','bin','left','right','count','percent']));save(fig,STEM)
if __name__=='__main__':make()

