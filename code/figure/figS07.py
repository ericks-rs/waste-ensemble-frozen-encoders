from common import *

STEM='FigS07_Per_Class_F1'
def make():
    configs=['siglip2+dinov3',full(),'stacking__full'];records=[]
    fig,axes=figure(1,2,height=3.2,sharex=True)
    for j,(ds,ax) in enumerate(zip(DS,axes)):
        pool=[]
        for s in SEEDS:
            m=read(f'{ds}/seed_{s}/manifest.csv').drop_duplicates('label').set_index('label')
            r=read(f'{ds}/seed_{s}/per_class.csv');r=r[r.config.isin(configs)].copy();r['class_name']=r.label.map(m.kelas);pool.append(r)
        q=pd.concat(pool).groupby(['config','label','class_name'],as_index=False).f1.mean();q['f1_pct']=100*q.f1;records.append(q.assign(dataset=ds))
        for i,k in enumerate(configs):
            p=q[q.config==k].sort_values('label');ax.scatter(p.f1_pct,p.label+(i-1)*.17,s=18,marker=['o','^','s'][i],color=['#0072B2','#C34E00','#007F67'][i],label=['Fixed pair','Nine · equal','Nine · stacking'][i])
        ax.set_yticks(p.label,p.class_name,fontsize=7.5);ax.invert_yaxis();ax.set_xlabel('Mean class F1 (%)');panel(ax,'ab'[j],LABEL[ds]);grid(ax,'x')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3);datafile(STEM,pd.concat(records));save(fig,STEM)
if __name__=='__main__':make()

