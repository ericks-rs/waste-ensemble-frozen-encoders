from common import *
from matplotlib.colors import ListedColormap,BoundaryNorm
from figS03 import SHORT

STEM='FigS04_Pairwise_Gain'
def make():
    p=read('repeated_pairs.csv').groupby(['dataset','first','second'],as_index=False).gain_pp.mean();datafile(STEM,p);models=names()
    bins=[-5,0,.5,1,1.5,2,5];cmap=ListedColormap(['#edd6bb','#f1f4f5','#d9e6ea','#abced7','#74acba','#43879a']);norm=BoundaryNorm(bins,cmap.N)
    fig,axes=figure(1,2,height=3.15)
    for j,(ds,ax) in enumerate(zip(DS,axes)):
        mat=np.full((9,9),np.nan)
        for r in p[p.dataset==ds].itertuples():mat[models.index(r.second),models.index(r.first)]=r.gain_pp
        ax.imshow(np.ma.masked_invalid(mat),norm=norm,cmap=cmap,interpolation='nearest')
        for y,x in zip(*np.where(np.isfinite(mat))):ax.text(x,y,f'{mat[y,x]:.2f}',ha='center',va='center',fontsize=7)
        panel(ax,'ab'[j],LABEL[ds]);ax.set_xticks(range(8),SHORT[:8],rotation=48,ha='right',fontsize=7);ax.set_yticks(range(1,9),SHORT[1:],fontsize=7);ax.set(xlim=(-.5,7.5),ylim=(8.5,.5))
        ax.tick_params(length=0);ax.spines[['left','bottom']].set_visible(False)
    save(fig,STEM)
if __name__=='__main__':make()

