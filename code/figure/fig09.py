from common import *

STEM='Fig09_Accuracy_Efficiency_Tradeoff'
STAGE='fixed_input'  # model execution: encoders, heads and aggregation from a GPU-resident input tensor
def make():
    fixed=read('measured_pareto.csv');models=names();all9=full();hist='siglip2+dinov3'
    latency=read('latency_summary.csv');performance=read('performance_summary.csv')
    source_rows=[]
    for r in fixed.itertuples():
        method,role=(r.config.split('__') if '__' in r.config else ('equal',None))
        members=(all9 if role=='full' else hist) if role else r.config
        rows=latency[(latency.dataset==r.dataset)&(latency.members==members)&(latency.method==method)&~latency.label.str.startswith('selected_')]
        e2e=rows[rows.stage=='end_to_end'];run=rows[rows.stage==STAGE];dec=rows[rows.stage=='decode_preprocess']
        assert len(e2e)==1 and len(run)==1 and len(dec)==1;np.testing.assert_allclose(e2e.median_ms.iloc[0],r.median_ms)
        acc=performance[(performance.dataset==r.dataset)&(performance.config==r.config)].accuracy_mean.item()
        np.testing.assert_allclose(acc,r.accuracy)
        source_rows.append(dict(dataset=r.dataset,config=r.config,members=members,method=method,accuracy_pct=100*acc,
                                execution_ms=run.median_ms.iloc[0],decode_preprocess_ms=dec.median_ms.iloc[0],
                                end_to_end_ms=r.median_ms,peak_mib=r.peak_mib))
    data=pd.DataFrame(source_rows);datafile(STEM,data)
    fig,axes=figure(1,2,height=3.0,sharey=True,sharex=True)
    # values printed in Table X (model execution) and Table VI (accuracy)
    numbers=[[(96.41,6.73),(96.89,11.53),(96.76,69.92)],[(94.28,6.89),(95.65,11.60),(96.34,69.25)]]
    for i,(ds,ax) in enumerate(zip(DS,axes)):
        q=data[data.dataset==ds].set_index('config');assert len(q)==15 and all(m in q.index for m in models)
        rest=q.drop(['dinov3',hist,all9])
        for group,mark,desc in [(rest.loc[[m for m in models if m!='dinov3']],'o','Other single'),(rest[rest.method!='equal'],'x','Weighted / stacked')]:
            ax.scatter(group.execution_ms,group.accuracy_pct,s=21,color='#747f85',marker=mark,label=desc)
        for j,(key,m,desc,color) in enumerate([('dinov3','s','DINOv3 ViT','#0072B2'),(hist,'^','Fixed pair','#C34E00'),(all9,'D','All nine','#007F67')]):
            r=q.loc[key];ax.scatter(r.execution_ms,r.accuracy_pct,marker=m,s=33,color=color,label=desc,zorder=4)
            np.testing.assert_allclose([r.accuracy_pct,r.execution_ms],numbers[i][j],atol=0.0051)
        ax.set_xscale('log');xticks=[5,10,20,40,80]
        ax.set_xticks(xticks,xticks);ax.minorticks_off();ax.set_xlabel('Median model execution time (ms, log scale)');panel(ax,'ab'[i],LABEL[ds]);grid(ax)
    axes[0].set_ylabel('Mean outer OOF accuracy (%)')
    handles,labels=axes[1].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=5)
    save(fig,STEM)
if __name__=='__main__':make()
