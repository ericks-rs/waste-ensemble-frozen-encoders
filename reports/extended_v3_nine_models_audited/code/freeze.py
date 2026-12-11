"""Freeze only a fully verified study, and list all immutable scientific inputs and products."""
from datetime import datetime,timezone
import shutil
import numpy as np
import pandas as pd
from settings import *

def main():
    checks=json.loads((OUT/'verification.json').read_text())
    assert checks['status']=='quantitative_checks_passed' and all(x['status']=='PASS' for x in checks['checks'])
    derived=json.loads((OUT/'derived_verification.json').read_text())
    other=json.loads((OUT/'selection_verification.json').read_text())
    cost=json.loads((OUT/'benchmark_validation.json').read_text())
    reproduction=json.loads((OUT/'training_reproduction.json').read_text())
    sources=json.loads((OUT/'source_verification.json').read_text())
    def record(name,n,expected,detail):
        assert int(n)==expected,(name,n,expected)
        checks['checks'].append(dict(check=name,expected=expected,observed=int(n),status='PASS',detail=detail))
    for k,n in [('selected_policies',150),('inner_candidate_scores',25550),('learned_aggregates',400),('correlations',80),('feature_weights',9)]:record(k,other[k],n,'Independent reconstruction from saved partitions and parameters.')
    for k,n in [('pair_rows',360),('marginal_rows',22950),('transfer_vectors',30),('persistent_images',7279)]:record(k,derived[k],n,'Recomputed from saved per-image class decisions.')
    record('source_image_bytes',sum(s['verified'] for s in sources),7279,'Every file compared against the corresponding local distribution archive and the master manifest.')
    record('retraining_reproductions',len(reproduction),2,'Selection epoch and refit probabilities independently reproduced from features.')
    record('benchmark_session_blocks',cost['blocks'],102,'Three independent sessions, 34 configurations per session.')
    record('raw_stage_timings',cost['stage_measurements'],81600,'Eight separately measured stages with 100 timed calls per block and stage.')
    record('compatible_original_batch_replays',sum(r['original_batch_replay']==r['cached_reference'] for r in cost['mismatch_cases']),len(cost['mismatch_cases']),'Cases include all unique observed live label mismatches.')
    rep=pd.read_csv(OUT/'repeated_performance.csv')
    summary=pd.read_csv(OUT/'performance_summary.csv').set_index(['dataset','config'])
    tables=(OUT/'publication_ready_tables.md').read_text(encoding='utf8')
    findings=(OUT/'research_findings.md').read_text(encoding='utf8')
    unique=0;printed=0
    for key,g in rep.groupby(['dataset','config']):
        assert len(g)==5
        for col in ['accuracy','macro_f1','balanced_accuracy','errors']:
            values=g[col].to_numpy()
            assert np.isclose(sum(values)/5,summary.at[key,col+'_mean'])
            sd=np.sqrt(sum((z-values.mean())**2 for z in values)/4)
            assert np.isclose(sd,summary.at[key,col+'_std'])
        unique+=1
        if key[1] in NAMES+['nested_single','nested_pair','nested_subset','siglip2+dinov3','+'.join(NAMES),'weighted__full','stacking__full']:
            for col in ['accuracy','macro_f1']:
                s=f"{100*summary.at[key,col+'_mean']:.2f} ± {100*summary.at[key,col+'_std']:.2f}"
                assert s in tables and s in findings
                printed+=1
    record('mean_and_sample_sd',unique,1044,'Four summary metrics per dataset and configuration.')
    record('printed_main_table_cells',printed,64,'Accuracy and macro-F1 cells cross-checked against the independently recomputed summary.')
    groups=pd.read_csv(OUT/'pair_strata_by_seed.csv')
    for (ds,seed),g in groups.groupby(['dataset','seed']):
        assert dict(zip(g[g.axis=='arch_pair'].group,g[g.axis=='arch_pair'].pairs))=={'CNN vs CNN':6,'CNN vs ViT':20,'ViT vs ViT':10}
        assert dict(zip(g[g.axis=='pretraining'].group,g[g.axis=='pretraining'].pairs))=={'within':9,'cross':27}
    imgs=list((OUT/'figures').glob('*.png'))
    from PIL import Image
    for path in imgs:
        with Image.open(path) as im:im.verify()
        assert path.with_suffix('.svg').stat().st_size>2000
    record('rendered_figure_pairs',len(imgs),10,'Each PNG opened and its corresponding vector SVG checked.')
    checks['status']='verified'
    save(OUT/'verification.json',checks)
    lines=['# Execution record','UTC final verification: '+datetime.now(timezone.utc).isoformat(),
           'Nine backbones, two datasets, five repetitions, five outer and four inner folds.',
           'Data audit, source archive verification, full feature re-extraction, clean head training, exhaustive and nested evaluation, independent CPU replay and benchmark checks completed.']
    for file in ['features.log','features_added.log','heads.log','heads_added.log','evaluation.log','benchmark.log']:
        p=OUT/file
        if p.exists():lines+=['',file,p.read_text(encoding='utf8',errors='replace').strip()]
    (OUT/'experiment_log.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
    reference=OUT/'source_snapshot'
    reference.mkdir(exist_ok=True)
    for name in ['02_latih_probe.py','konfigurasi.py']:
        shutil.copyfile(ROOT/'src'/name,reference/name)
    records=[]
    for path in sorted(OUT.rglob('*')):
        rel=path.relative_to(OUT)
        if not path.is_file() or rel.parts[0] in ['delivery','weights'] or '__pycache__' in rel.parts:continue
        if path.suffix in ['.log','.tmp'] or path.name in ['freeze_manifest.csv','FREEZE.json']:continue
        records.append(dict(path=rel.as_posix(),bytes=path.stat().st_size,sha256=digest(path)))
    pd.DataFrame(records).to_csv(OUT/'freeze_manifest.csv',index=False)
    save(OUT/'FREEZE.json',dict(status='frozen',utc=datetime.now(timezone.utc).isoformat(),files=len(records),manifest_sha256=digest(OUT/'freeze_manifest.csv'),dataset_hashes='image_manifest.csv and source_verification.json',weights='checkpoint_registry.csv',scope='Verified nine-encoder retrospective study on TrashNet and RealWaste. All manuscript results must reference this release.'))
if __name__=='__main__':main()

