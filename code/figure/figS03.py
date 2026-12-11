from common import *

STEM='FigS03_Nested_Member_Selection'
SHORT=['ConvNeXt','EffNetV2','DeiT III','CLIP','SigLIP 2','OpenCLIP-C','DINOv2','DINOv3-V','DINOv3-C']
def make():
    choices=read('repeated_choices.csv');models=names();records=[]
    policies=['nested_single','nested_pair','nested_subset']
    for (ds,pol),g in choices.groupby(['dataset','policy']):
        assert len(g)==25 and not g.duplicated(['seed','outer']).any()
        for m in models:records.append((ds,pol,m,sum(m in c.split('+') for c in g.members)))
    t=pd.DataFrame(records,columns=['dataset','policy','model','folds']);datafile(STEM,t)
    fig,axes=figure(1,2,height=3.25,sharey=True)
    for j,(ds,ax) in enumerate(zip(DS,axes)):
        for i,pol in enumerate(policies):
            vals=t[(t.dataset==ds)&(t.policy==pol)].set_index('model').loc[models].folds
            ax.scatter(vals,np.arange(9)+(i-1)*.19,marker=['o','^','s'][i],s=19,color=['#0072B2','#C34E00','#007F67'][i],label=['Single','Pair','Any subset'][i])
        ax.set_yticks(range(9),SHORT);ax.set(xlabel='Outer folds containing member',xlim=(-1,26),xticks=range(0,26,5));panel(ax,'ab'[j],LABEL[ds]);grid(ax,'x')
    axes[0].invert_yaxis();axes[1].legend(loc='upper right',ncol=3,bbox_to_anchor=(1,1.18))
    save(fig,STEM)
if __name__=='__main__':make()

