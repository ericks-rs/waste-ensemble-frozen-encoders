from common import *

STEM='FigS06_Latency_and_Memory'
def make():
    lat=read('latency_summary.csv').query("stage=='end_to_end'").copy()
    lat['peak_mib']=lat.peak_bytes/2**20
    labels={'convnext':'ConvNeXt','effnetv2':'EfficientNetV2','deit3':'DeiT III','clip':'CLIP','siglip2':'SigLIP 2','openclipconv':'OpenCLIP ConvNeXt','dinov2':'DINOv2','dinov3':'DINOv3 ViT','dinov3conv':'DINOv3 ConvNeXt','full':'Nine','historical_pair':'Fixed pair','selected_pair':'Inner pair realization','selected_subset':'Inner subset realization'}
    lat['display']=[labels[r.label]+(' · '+r.method if r.label in ('full','historical_pair') else '') for r in lat.itertuples()]
    datafile(STEM,lat[['dataset','display','members','method','median_ms','p95_ms','peak_mib']])
    order=lat[lat.dataset=='realwaste'].sort_values('median_ms').display.tolist();assert len(order)==17
    fig,axes=figure(1,2,height=4.45,sharey=True)
    for i,(ds,axpos) in enumerate(zip(DS,[-.14,.14])):
        q=lat[lat.dataset==ds].set_index('display').loc[order];y=np.arange(len(order))+axpos
        axes[0].hlines(y,q.median_ms,q.p95_ms,color=COL[ds],lw=1);axes[0].scatter(q.median_ms,y,color=COL[ds],marker=MARK[ds],s=13,label=LABEL[ds])
        axes[1].scatter(q.peak_mib,y,color=COL[ds],marker=MARK[ds],s=13)
    axes[0].set_yticks(np.arange(len(order)),order,fontsize=7.5);axes[0].invert_yaxis()
    for j,ax in enumerate(axes):grid(ax,'x');panel(ax,'ab'[j],['End-to-end latency','Peak GPU allocation'][j])
    axes[0].set_xscale('log');axes[0].set_xlabel('Median to P95 (ms, log scale)');axes[1].set_xlabel('Peak allocated memory (MiB)')
    axes[0].legend(loc='upper right',bbox_to_anchor=(1,1.13),ncol=2);save(fig,STEM)
if __name__=='__main__':make()

