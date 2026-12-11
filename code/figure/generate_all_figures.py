"""Run with Python from any directory within the WasteColorEnsemble project checkout."""
import importlib
from common import *
from captions import FIGURES
import xml.etree.ElementTree as ET
import re
import subprocess
import shutil

def main():
    manifest=[];captions=[];tex=[];checks=[]
    for mod,objective,caption in FIGURES:
        module=importlib.import_module(mod)
        FILES.clear()
        module.make()
        stem=module.STEM;fid=stem.split('_')[0];supp=fid.startswith('FigS')
        sub='supplementary' if supp else 'main';prefix=OUT/sub/stem
        with Image.open(prefix.with_suffix('.png')) as im:
            w,h=im.size; dpi=im.info['dpi'][0];im.verify()
        assert abs(dpi-600)<.1 and abs(w/600-W)<.002
        with Image.open(OUT/'preview'/(stem+'.png')) as im:im.verify()
        tree=ET.parse(prefix.with_suffix('.svg'));assert tree.getroot().tag.endswith('svg')
        # Verify TrueType font programs using the exported PDF bytes.
        pdf=prefix.with_suffix('.pdf').read_bytes()
        if b'/FontFile2' not in pdf or b'/Subtype /Type3' in pdf:raise ValueError(stem+' Font embedding')
        if shutil.which('pdffonts'):
            fonts=subprocess.run(['pdffonts',str(prefix.with_suffix('.pdf'))],text=True,capture_output=True,check=True).stdout
            lines=fonts.splitlines()[2:]
            if not lines or not all(re.search(r'\byes\s+(?:yes|no)\s+(?:yes|no)\s+\d+\s+\d+\s*$',ln) for ln in lines):raise ValueError(fonts)
        csvs=sorted(p.name for p in (OUT/'source_data').glob(stem+'*.csv'))
        assert csvs
        manifest.append(dict(figure_id=fid,filename=stem,objective=objective,source_experimental_files=' | '.join(sorted(FILES)),script=f'code/figure/{mod}.py',width_in=W,height_in=round(h/600,3),png_width_px=w,png_height_px=h,export_formats='PDF (embedded fonts), SVG, PNG 600 dpi, preview PNG',plotted_data=' | '.join(csvs),validation='Passed source-hash, content and export checks'))
        captions.append(f'## {fid}\n\n{caption}')
        checks.append(f'| {fid} | {w} × {h} | {len(csvs)} | Pass |')
        if not supp:
            tex.append(r'\begin{figure*}[t]'+'\n'+r'\centering'+'\n'+r'\includegraphics[width=\textwidth]{../figures/main/'+stem+'.pdf}\n'+r'\caption{'+caption.replace('%',r'\%')+'}\n'+r'\label{fig:'+mod+'}\n'+r'\end{figure*}')
        print(fid,flush=True)
    pd.DataFrame(manifest).to_csv(OUT/'FIGURE_MANIFEST.csv',index=False)
    (OUT/'FIGURE_CAPTIONS.md').write_text('# WasteColorEnsemble figure captions\n\n'+'\n\n'.join(captions)+'\n',encoding='utf8')
    (OUT/'figure_blocks.tex').write_text('% Suggested LaTeX floats for the generated figures.\n'+'\n\n'.join(tex)+'\n',encoding='utf8')
    notes=['# Figure validation','All scientific inputs come from extended_v3_nine_models_audited. Each consumed experimental file was checked against the sealed SHA-256 ledger. Displayed image bytes were checked against image_manifest.csv. No model training or prediction was performed.','| Figure | 600 dpi pixels | Source CSVs | Automated validation |','|---|---:|---:|---|',*checks,'',
    'All figures use a 7.16-inch double-column width. Text is vectorized in SVG and TrueType fonts are embedded in PDF. Publication PNGs use 600 dpi. Preview PNGs use 145 dpi. Orange triangles and blue circles distinguish datasets in between-dataset comparisons. Grouped-method figures identify category markers locally.',
    'Figure 1 ranks SHA-256 of WCE-Fig01-v1|dataset|relative_path within each class. Figure 7 ranks WCE-Fig07-v1|dataset|relative_path within each persistent-error set. Both rankings use ascending hexadecimal order. The full persistent-error sheet and CSV retain all 21 cases. Source images preserve the original field of view and aspect ratio.',
    'Figure 4 checks all 511 five-repeat subset means, the eight mean directed gains on each dataset, and equality to the difference between adjacent unrounded size means (absolute tolerance 1e-10 pp). Figure 5 checks all ten category means for both accuracy and gain at report precision. Figure 6 checks the five separately ranked Spearman coefficients per dataset. Figure 8 recomputes each repeat ECE from occupied bins and compares with the released metric at absolute tolerance 1e-12. The six quoted means match at four decimal places. Figure 9 joins all 15 fixed configurations per dataset to matching measured latency and accuracy and verifies the six highlighted coordinates at report precision.',
    'S02 ranges describe five repetitions. S03 counts membership, so the counts per policy can sum to more than 25. S04 prints rounded numbers while the color bins use full precision. S05 empty confidence bins have zero frequency. S06 includes the two concrete nested-policy realizations for cost reporting alone. S07 uses class identities from the applicable dataset manifest.',
    'The scripts assume the audited release and original image directories are available under the project root. The suggested LaTeX floats are supplied separately. The final layout and manuscript page count depend on float placement.']
    review=OUT/'visual_review.md'
    if review.exists():notes+=['',review.read_text(encoding='utf8').strip()]
    (OUT/'FIGURE_VALIDATION_REPORT.md').write_text('\n\n'.join(notes[:2])+'\n\n'+'\n'.join(notes[2:21])+'\n\n'+'\n\n'.join(notes[21:])+'\n',encoding='utf8')
if __name__=='__main__':main()

