"""Render manuscript tables and Indonesian findings from the verified v3 CSVs."""
import numpy as np
import pandas as pd
from settings import *
FULL='+'.join(NAMES);HIST='siglip2+dinov3'
LABEL={'convnext':'ConvNeXt Base','effnetv2':'EfficientNetV2-M','deit3':'DeiT III Base','clip':'CLIP ViT-B/16','siglip2':'SigLIP 2 ViT-B/16','openclipconv':'OpenCLIP ConvNeXt Base','dinov2':'DINOv2 ViT-B/14','dinov3':'DINOv3 ViT-B/16','dinov3conv':'DINOv3 ConvNeXt Base',FULL:'All nine',HIST:'SigLIP 2 ViT-B/16 + DINOv3 ViT-B/16','nested_single':'Inner-selected single','nested_pair':'Inner-selected pair','nested_subset':'Inner-selected subset','weighted__full':'All nine · weighted','stacking__full':'All nine · stacking'}
DS={'trashnet':'TrashNet','realwaste':'RealWaste'}
def read(name):return pd.read_csv(OUT/(name+'.csv'))
def table(headers,rows):
    render=lambda row:'| '+' | '.join(str(x).replace('|','/') for x in row)+' |'
    return '\n'.join([render(headers),render(['---']*len(headers)),*[render(r) for r in rows]])
def pretty(x):return LABEL.get(x,' + '.join(LABEL.get(i,i) for i in x.split('+')))
def pm(m,s,scale=100):return f'{m*scale:.2f} ± {s*scale:.2f}'
def report():
    perf=read('performance_summary').set_index(['dataset','config'])
    rep=read('repeated_performance');pair=read('repeated_pairs');lat=read('latency_summary');g=read('pair_strata_summary');cal=read('repeated_calibration');persist=read('persistent_errors')
    freq=read('member_selection_frequency');corr=read('repeated_correlations');trans=read('cross_dataset_selection')
    meta=read('checkpoint_registry').set_index('name')
    ver=json.loads((OUT/'verification.json').read_text());assert ver['status'] in ('verified','quantitative_checks_passed')
    eqcheck=json.loads((OUT/'benchmark_validation.json').read_text())
    def value(ds,c,field='accuracy'):
        r=perf.loc[(ds,c)];return pm(r[field+'_mean'],r[field+'_std'])
    rows=[[pretty(c),*[value(ds,c,q) for ds in DATASETS for q in ['accuracy','macro_f1']]] for c in NAMES]
    out=['# Nine frozen backbones for waste image classification','Each value summarizes outer out-of-fold predictions on the observed dataset for one split seed. Entries with ± show mean and sample SD across five repetitions. The two datasets were previously explored.','## 1. Individual frozen representations',table(['Image encoder','TrashNet accuracy (%)','TrashNet macro-F1 (%)','RealWaste accuracy (%)','RealWaste macro-F1 (%)'],rows)]
    configs=['nested_single','nested_pair','nested_subset',HIST,FULL,'weighted__full','stacking__full']
    out+=['## 2. Ensemble selection and aggregation',table(['Policy or configuration','TrashNet accuracy (%)','TrashNet macro-F1 (%)','RealWaste accuracy (%)','RealWaste macro-F1 (%)'],[[pretty(c),*[value(ds,c,q) for ds in DATASETS for q in ['accuracy','macro_f1']]] for c in configs]),'The historical pair uses SigLIP 2 and DINOv3 ViT. Membership of the three inner-selected policies can vary by dataset, seed and outer fold.']
    rows=[]; top={}
    for ds in DATASETS:
        ranks=pair[pair.dataset==ds].groupby('members').agg(accuracy=('accuracy','mean'),sd=('accuracy','std'),f1=('macro_f1','mean'),gain=('gain_pp','mean')).sort_values(['accuracy','f1'],ascending=False)
        top[ds]=ranks.iloc[0].name
        for c,r in ranks.head(3).iterrows(): rows.append([DS[ds],pretty(c),pm(r.accuracy,r.sd),f'{100*r.f1:.2f}',f'{r.gain:+.2f}'])
    out+=['## 3. Leading retrospective pairs',table(['Dataset','Pair','Accuracy (%)','Macro-F1 (%)','Gain over stronger member (pp)'],rows),'Ranks use outer predictions across all five repetitions and are descriptive.']
    rows=[]
    for r in g.itertuples(): rows.append([DS[r.dataset],r.axis,r.group,r.pairs,pm(r.accuracy_mean,r.accuracy_std),f'{r.gain_pp_mean:+.2f}',f'{r.overlap_mean:.3f}'])
    out+=['## 4. Architecture and pretraining comparisons',table(['Dataset','Grouping variable','Stratum','Pairs','Mean pair accuracy (%)','Gain (pp)','Error overlap'],rows),'Within each seed, values are averaged over the pairs in each stratum before the across-seed summary. Strata on different axes can overlap.']
    rows=[]
    for ds in DATASETS:
        for c in [FULL,'weighted__full','stacking__full','nested_pair','nested_subset']:
            d=cal[(cal.dataset==ds)&(cal.config==c)]
            rows.append([DS[ds],pretty(c),f'{d.nll.mean():.4f}',f'{d.brier.mean():.4f}',f'{d.ece.mean():.4f}'])
    out+=['## 5. Calibration',table(['Dataset','Configuration','NLL','Multiclass Brier','ECE (15 bins)'],rows)]
    rows=[]
    for ds in DATASETS:
        d=lat[(lat.dataset==ds)&(lat.stage=='end_to_end')&(lat.method=='equal')]
        for r in d.itertuples():
            rows.append([DS[ds],r.label,pretty(r.members),f'{r.median_ms:.2f}',f'{r.p95_ms:.2f}',f'{r.peak_bytes/2**20:.1f}'])
    out+=['## 6. Measured batch-one efficiency',table(['Dataset','Benchmark role','Members','Median (ms)','P95 (ms)','Peak allocated (MiB)'],rows),'Each estimate pools 300 synchronized measurements from three independently ordered sessions. The deployment reference uses seed 42, outer fold 0. The full raw timing and session-level summaries cover eight stages.']
    rows=[]
    for r in trans.groupby(['selection_dataset','evaluation_dataset','policy']).agg(acc=('accuracy','mean'),sd=('accuracy','std'),f1=('macro_f1','mean')).reset_index().itertuples():rows.append([DS[r.selection_dataset],DS[r.evaluation_dataset],pretty(r.policy),pm(r.acc,r.sd),f'{r.f1*100:.2f}'])
    out+=['## 7. Retrospective transfer of inner-selected membership',table(['Source of inner selection','Outer test dataset','Policy','Accuracy (%)','Macro-F1 (%)'],rows)]
    rows=[]
    for ds in DATASETS:
        for pol in ['nested_single','nested_pair','nested_subset']:
            ordered=freq[(freq.dataset==ds)&(freq.policy==pol)].sort_values(['outer_folds','members'],ascending=[False,True])
            row=ordered.iloc[0];rows.append([DS[ds],pretty(pol),len(ordered),pretty(row.members),row.outer_folds])
    out+=['## 8. Variation in inner selection',table(['Dataset','Policy','Distinct choices','Most frequent choice (first alphabetical tie)','Folds out of 25'],rows)]
    oracle=read('repeated_oracle')
    rows=[]
    for ds in DATASETS:
        n=int(json.loads((OUT/'data_audit.json').read_text())['counts'][ds]['images'])
        o=oracle[(oracle.dataset==ds)&(oracle.config==FULL)]
        persistent=int(persist[(persist.dataset==ds)&persist.all_nine_all_five].shape[0])
        rho=corr[(corr.dataset==ds)&(corr.scope=='pairs')&(corr.variable=='overlap')].rho.mean()
        rows.append([DS[ds],f'{100*o.any_correct.mean()/n:.2f}',f'{o.all_wrong.mean():.1f}',persistent,f'{rho:.3f}'])
    out+=['## 9. Complementarity and persistent errors',table(['Dataset','Hard oracle accuracy (%)','All nine wrong per repeat','All nine wrong in all five repeats','Mean pairwise overlap–gain Spearman rho'],rows)]
    (OUT/'publication_ready_tables.md').write_text('\n\n'.join(out)+'\n',encoding='utf8')
    findings=['# Hasil final WasteColorEnsemble','Dua dataset publik dievaluasi dengan sembilan encoder frozen pada lima pengulangan. Seluruh angka akurasi di bawah merupakan persentase. Lima pengulangan menggunakan citra yang sama dengan pembagian grup dan seed pelatihan yang berbeda.','## Hasil utama',out[3],out[5]]
    for ds in DATASETS:
        singles=perf.loc[ds].loc[NAMES].sort_values(['accuracy_mean','macro_f1_mean'],ascending=False)
        best=singles.index[0]; best_pair=top[ds]
        d=rep[rep.dataset==ds].pivot(index='seed',columns='config',values='accuracy')
        diff=(d[FULL]-d['nested_pair'])*100
        findings.append(f"Pada {DS[ds]}, {pretty(best)} memperoleh akurasi individual rata-rata tertinggi ({value(ds,best)}%). Pasangan dengan rata-rata outer OOF tertinggi adalah {pretty(best_pair)} ({value(ds,best_pair)}%). Pemilihan pasangan dari inner OOF menghasilkan {value(ds,'nested_pair')}%. Ensemble sembilan berbobot sama mencapai {value(ds,FULL)}%. Selisih sembilan anggota terhadap kebijakan pasangan adalah {diff.mean():+.2f} pp dengan rentang {diff.min():+.2f} sampai {diff.max():+.2f} pp, dan sembilan anggota unggul pada {int((diff>0).sum())}/5 seed.")
    findings+=['## Arsitektur dan paradigma']
    for ds in DATASETS:
        def result(c):return f'{100*perf.loc[(ds,c),"accuracy_mean"]:.2f}%'
        findings.append(f"Di {DS[ds]}, tiga ConvNeXt menghasilkan {result('convnext')} untuk supervised, {result('openclipconv')} untuk image-text, dan {result('dinov3conv')} untuk self-supervised. Pada keluarga ViT, DeiT III mencapai {result('deit3')}, CLIP {result('clip')}, SigLIP 2 {result('siglip2')}, DINOv2 {result('dinov2')}, dan DINOv3 ViT {result('dinov3')}.")
        strata=g[(g.dataset==ds)&g.axis.isin(['pretraining','arch_pair'])]
        findings.append('Rata-rata gain pasangan terhadap anggota terkuat pada masing-masing seed di '+DS[ds]+' adalah '+', '.join(f'{r.group} {r.gain_pp_mean:+.2f} pp' for r in strata.itertuples())+'.')
    findings+=['Hasil tersebut menggambarkan checkpoint yang diuji. Perbedaan kapasitas, data pralatih, objective, pooling dan resep training membatasi penjelasan kausal.','## Kalibrasi, error dan biaya']
    for ds in DATASETS:
        c=cal[cal.dataset==ds].groupby('config').mean(numeric_only=True)
        p=lat[(lat.stage=='end_to_end')&(lat.dataset==ds)&(lat.method=='equal')].set_index('label')
        rho=corr[(corr.dataset==ds)&(corr.scope=='pairs')&(corr.variable=='overlap')].rho
        ct=int(persist[(persist.dataset==ds)&persist.all_nine_all_five].shape[0])
        findings.append(f"Di {DS[ds]}, ECE sembilan model adalah {c.at[FULL,'ece']:.4f} untuk voting rata-rata dan {c.at['stacking__full','ece']:.4f} untuk stacking. Akurasi stacking mencapai {value(ds,'stacking__full')}%. Rata-rata korelasi Spearman antara error overlap dan gain pasangan adalah {rho.mean():.3f}. Ada {ct} citra yang salah pada kesembilan model di semua seed. Median latensi dari byte JPEG di RAM sampai label CPU adalah {p.at['historical_pair','median_ms']:.2f} ms untuk pasangan historis dan {p.at['full','median_ms']:.2f} ms untuk sembilan model.")
    findings+=['## Validitas dan ruang lingkup',f"Sebanyak {eqcheck['matching']:,} dari {eqcheck['comparisons']:,} perbandingan label benchmark batch satu cocok dengan prediksi evaluasi. Penelusuran per kasus beserta replay pada batch asli disimpan di benchmark_validation.json. Angka akurasi laporan selalu memakai prediksi outer OOF.",'Audit menemukan tiga pasang citra identik berlabel berbeda di TrashNet. Kelompok duplikat tetap utuh pada seluruh fold luar dan dalam. Seluruh label asal dipertahankan. Pencarian near-duplicate berbasis dua hash perseptual memiliki keterbatasan untuk objek yang difoto dari sudut berbeda.','Gunakan hasil nested untuk klaim performa kebijakan pemilihan anggota. Peringkat 511 subset menggambarkan pola retrospektif pada dua dataset ini. Transfer ke RealWaste juga retrospektif karena hasil awal sudah diketahui. Uji McNemar dilaporkan per seed, dengan Holm pada delapan kontras dan ketergantungan antar-citra atau fold sebagai keterbatasan inferensi.']
    (OUT/'research_findings.md').write_text('\n\n'.join(findings)+'\n',encoding='utf8')
if __name__=='__main__':report()

