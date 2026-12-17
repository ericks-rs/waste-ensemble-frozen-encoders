<img src="assets/banner.png" alt="When Does Ensembling Help?" width="100%">

# When Does Ensembling Help? Frozen Pretrained Vision Models for Waste Image Classification

[![Status: manuscript in preparation](https://img.shields.io/badge/Status-Manuscript%20in%20preparation-lightgrey)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)](requirements.txt)
[![PyTorch 2.8.0](https://img.shields.io/badge/PyTorch-2.8.0-EE4C2C)](requirements.txt)

**Authors**<br>
![Astie Darmayantie](https://img.shields.io/badge/Astie%20Darmayantie-5C2D91)<br>
![Ericks Rachmat Swedia](https://img.shields.io/badge/Ericks%20Rachmat%20Swedia-5C2D91)<br>
![Guntur Eka Saputra](https://img.shields.io/badge/Guntur%20Eka%20Saputra-5C2D91)<br>
![Maulana Mujahidin](https://img.shields.io/badge/Maulana%20Mujahidin-5C2D91)<br>
![Nani Mintarsih](https://img.shields.io/badge/Nani%20Mintarsih-5C2D91)

Reproducibility code for the paper **"When Does Ensembling Help? An Empirical Study of Frozen Pretrained Vision Models for Waste Image Classification"** (manuscript in preparation for IEEE Access).

This repository contains the code, configurations, random seeds, per-seed results, and analysis scripts that reproduce every table and figure in the paper. The trained classification heads are included. The images (TrashNet and RealWaste), the nine pretrained checkpoints and the cached feature arrays are not tracked here. See [Datasets](#datasets) and [Checkpoints](#checkpoints).

## What the study does

Nine pretrained image encoders from `timm` are kept frozen. Each encoder produces one pooled feature vector per image, and a small classification head (LayerNorm followed by a linear layer) is trained on top. We then combine the heads in every possible subset, 511 equal-weight subsets of the nine models, and add weighted soft voting, a logistic-regression stacker and nested member selection. The evaluation is group-aware 5-fold cross-validation with 4 inner folds per outer fold, repeated with five seeds (42 to 46) on two datasets. Near-duplicate images are grouped before splitting, so copies of the same object never sit on both sides of a split. Latency and peak GPU memory were measured on the same GPU for the deployable configurations.

| Key | timm checkpoint | Pretraining | Type |
|---|---|---|---|
| `convnext` | `convnext_base.fb_in22k_ft_in1k` | supervised, ImageNet-22k to ImageNet-1k | CNN |
| `effnetv2` | `tf_efficientnetv2_m.in21k_ft_in1k` | supervised, ImageNet-21k to ImageNet-1k | CNN |
| `deit3` | `deit3_base_patch16_224.fb_in22k_ft_in1k` | supervised, ImageNet-22k to ImageNet-1k | ViT |
| `clip` | `vit_base_patch16_clip_224.openai` | image-text, OpenAI WIT 400M | ViT |
| `siglip2` | `vit_base_patch16_siglip_224.v2_webli` | image-text, WebLI | ViT |
| `openclipconv` | `convnext_base.clip_laion2b` | image-text, LAION-2B English | CNN |
| `dinov2` | `vit_base_patch14_dinov2.lvd142m` | self-supervised, LVD-142M | ViT |
| `dinov3` | `vit_base_patch16_dinov3.lvd1689m` | self-supervised, LVD-1689M | ViT |
| `dinov3conv` | `convnext_base.dinov3_lvd1689m` | self-supervised, LVD-1689M | CNN |

The paper labels these models M1 to M9 in the order of this table. Parameter counts, feature dimensions, pooling and SHA-256 of each checkpoint file are in `checkpoint_registry.csv`. The full protocol, including the head optimizer, early-stopping rule, selection tie-breaks and statistical tests, is in `experiment_config.json`.

## Repository layout

The layout mirrors the original project, so the pipeline scripts run without path changes.

```
.
├── data/                                   # images go here (gitignored), see data/README.md
│   ├── folds.csv                           # TrashNet source row order, labels, duplicate groups
│   └── realwaste/folds.csv                 # RealWaste source row order, labels, duplicate groups
├── src/
│   ├── 02_latih_probe.py                   # classification-head training routine imported by heads.py
│   └── konfigurasi.py                      # shared settings imported by 02_latih_probe.py
├── reports/extended_v3_nine_models_audited/   # the frozen release behind every number in the paper
│   ├── run.ps1                             # pipeline runner (stage order below)
│   ├── code/                               # pipeline stages
│   ├── experiment_config.json              # protocol, seeds, runtime versions
│   ├── checkpoint_registry.csv             # nine checkpoints + SHA-256
│   ├── repeated_*.csv, *_summary.csv, ...  # aggregate results (source of the tables)
│   ├── trashnet/seed_<s>/, realwaste/seed_<s>/   # per-seed manifests, metrics, predictions
│   │   └── <model>/outer_<k>/                # trained heads (.pt) and their standardization (.npz)
│   ├── benchmark/                          # raw latency and memory measurements, three sessions
│   ├── freeze_manifest.csv, FREEZE.json    # SHA-256 ledger of the complete release
├── code/figure/                            # paper figures (fig01.py ... figS07.py)
├── tools/
│   ├── verify_release.py                   # check committed release files against the ledger
│   ├── stripped_code.csv                   # ledger and committed hashes of the eleven edited scripts
│   ├── table_individual.py                 # rebuild the individual-model table from the CSVs
│   ├── load_head.py                        # load a trained head and predict from encoder features
│   └── fetch_checkpoints.py                # download the nine checkpoints and check SHA-256
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

The per-seed folders keep the fold manifests, every reported class decision (`predictions.npz`), confusion matrices, aggregation weights and stacker parameters, and the per-subset, per-fold, per-class and calibration-bin metrics. The model sub-folders hold the trained heads, described in [Trained heads](#trained-heads). The raw probability arrays (`raw_probabilities.npz`) and the feature caches are part of the full release and are listed in `freeze_manifest.csv` but not included here.

## Setup

Built and run on Windows 11 with one NVIDIA GeForce RTX 5080 Laptop GPU (Blackwell, sm_120, 16 GB), Python 3.10.20, PyTorch 2.8.0 + CUDA 12.8.

The versions of torch, torchvision, timm, NumPy, SciPy, scikit-learn and Pillow in `requirements.txt` are the ones recorded in `experiment_config.json` at run time. pandas, Matplotlib, ImageHash, safetensors and huggingface_hub are the versions installed in the same conda environment, which the run record does not list. Install the CUDA 12.8 build of torch and torchvision first (RTX 50-series GPUs need it), then the rest:

```bash
conda create -n wastecolorensemble python=3.10
conda activate wastecolorensemble
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

A different GPU generation may need a different CUDA build of PyTorch. The analysis and figure scripts need only NumPy, pandas, SciPy and Matplotlib and run on CPU.

## Datasets

Both datasets are public.

- **TrashNet** (6 classes, 2,527 images): https://github.com/garythung/trashnet
- **RealWaste** (9 classes, 4,752 images): UCI Machine Learning Repository, https://doi.org/10.24432/C5SS4G

Placement and the archive check are described in [data/README.md](data/README.md).

## Checkpoints

The nine encoders are public `timm` checkpoints on Hugging Face. The loader reads the standard Hugging Face cache or `reports/<run>/weights/<model key>/model.safetensors`, and `run.ps1` sets `HF_HUB_OFFLINE=1`, so download them before a run:

```bash
python tools/fetch_checkpoints.py
```

The script prints whether each downloaded file matches the SHA-256 in `checkpoint_registry.csv`. Hugging Face repositories can be updated after our run, so a mismatch means the current file is not the one we used. Some checkpoints may require accepting the model licence on Hugging Face first.

The cached features are not included because they can be regenerated from these checkpoints with `reports/extended_v3_nine_models_audited/code/features.py`.

## Trained heads

Every head trained in the study is committed, 2,250 in total: two datasets, five seeds, nine models, five outer folds, and for each outer fold one outer head and four inner heads. Each head sits in `reports/extended_v3_nine_models_audited/<dataset>/seed_<s>/<model>/outer_<k>/` as a pair of files.

| File | Contents |
|---|---|
| `outer.pt`, `inner_<h>.pt` | `state_dict` of `nn.Sequential(nn.LayerNorm(d), nn.Linear(d, classes))`, where `d` is the feature dimension of the encoder |
| `outer.npz`, `inner_<h>.npz` | `mean` and `scale` used to standardize the features before the head, the fold rows the head predicted (`rows`) and the predicted probabilities (`prob`) |
| `complete.json` | for each head, the epoch count chosen by early stopping, the folds used for training and the fold it predicted |

The `outer` head of outer fold `k` was trained on the other four folds and predicts fold `k`. The `inner_<h>` heads feed nested member selection and never see fold `k`.

```bash
python tools/load_head.py --dataset realwaste --model dinov2 --seed 44 --outer 3
```

`load_head(dataset, seed, model, outer)` returns the head with its `mean` and `scale`, and `predict(head, mean, scale, features)` returns class probabilities for pooled features from the matching encoder. Class order follows the sorted class labels in `data/folds.csv` and `data/realwaste/folds.csv`. Before committing, we fed the cached features of every head's predicted rows through all 2,250 heads on CPU. The largest difference from the stored `prob` arrays was 2.2e-6.

## Verifying the committed release

```bash
python tools/verify_release.py
```

This checks the seal of `freeze_manifest.csv` against `FREEZE.json`, then checks the size and SHA-256 of every committed release file. Ledger entries for files that are only in the full release are counted as not included.

Comments and docstrings were removed from the code in this repository. Eleven of the sealed release scripts had comments, so their bytes no longer match the ledger. `tools/stripped_code.csv` lists each of them with the SHA-256 from the ledger and the SHA-256 of the committed file. Before committing, we parsed every edited file and the sealed original and confirmed that both give the same Python syntax tree, so the code that runs is unchanged.

## Reproducing the results

### Tables and figures from the committed results (no GPU, no images needed)

The individual model performance table, with means and sample SD over five seeds:

```bash
python tools/table_individual.py
```

All result tables as Markdown. `report.py` runs from the release folder and writes `publication_ready_tables.md` and `research_findings.md` there:

```bash
cd reports/extended_v3_nine_models_audited
python code/report.py
cd ../..
```

All figures (PDF, SVG and 600 dpi PNG) into `figures/`, with the plotted values in `figures/source_data/`:

```bash
python code/figure/generate_all_figures.py
```

Each figure script checks the SHA-256 of every release file it reads against the ledger before plotting. `fig01.py`, `fig07.py` and `figS01.py` show dataset images, so they also need the images under `data/` (each image is checked against `image_manifest.csv`). The other thirteen figures need only the committed results. A single figure runs with, for example, `python code/figure/fig05.py`.

### The full pipeline (GPU and images needed)

The runner refuses to overwrite a frozen release. Copy `run.ps1` and `code/` into a new folder next to the committed release, place the images and checkpoints as described above, and run it in PowerShell:

```powershell
New-Item -ItemType Directory reports/rerun
Copy-Item reports/extended_v3_nine_models_audited/run.ps1 reports/rerun/
Copy-Item -Recurse reports/extended_v3_nine_models_audited/code reports/rerun/
$env:WCE_REALWASTE_ARCHIVE = "<path to the RealWaste zip>"
./reports/rerun/run.ps1 -Python python
```

The stages run in this order.

| Stage | Script | What it does |
|---|---|---|
| 1 | `protocol.py` | writes `experiment_config.json` and the pair design, records the runtime versions |
| 2 | `data_audit.py` | hashes every image, groups exact and near duplicates (dHash and pHash, distance at most 3), builds the outer folds for each seed |
| 3 | `verify_sources.py` | checks every image against the original dataset archives |
| 4 | `features.py` | extracts frozen pooled features for the nine encoders (224x224 bilinear resize, no crop, FP16 autocast, FP32 cache) |
| 5 | `heads.py` | trains the inner and outer classification heads for every model, seed and fold |
| 6 | `reproduce.py` | retrains a representative fold and compares it with the stored head |
| 7 | `finish_evaluations.py`, `evaluate.py` | scores the 511 subsets, weighted voting, stacking and nested selection |
| 8 | `summaries.py`, `correlations.py` | aggregates over seeds into the `repeated_*.csv` files |
| 9 | `historical_contrasts.py` | contrasts with the pair chosen in the preliminary study |
| 10 | `benchmark.py` (three sessions) | batch-one latency and peak memory per stage |
| 11 | `verify.py`, `verify_selection.py`, `verify_derived.py` | independent checks of metrics, selections and derived values |
| 12 | `efficiency.py`, `figures.py`, `report.py` | latency summaries, quick-look figures, tables |
| 13 | `freeze.py`, `package.py` | writes the SHA-256 ledger and the archives |

The heads are trained with fixed seeds. Two representative folds were retrained from scratch during the run and matched the stored heads exactly (`training_reproduction.json`). Latency and memory depend on the GPU, clock state and driver, so the absolute times will differ on other hardware.

## Outputs map (paper table or figure to file)

| Paper | Source file(s) in `reports/extended_v3_nine_models_audited/` | Produced by |
|---|---|---|
| Table I (class distributions) | `image_manifest.csv`, `data_audit.json` | `data_audit.py` |
| Table II (pretrained vision models) | `checkpoint_registry.csv` | `features.py`, `summaries.py` |
| Table III (head training configuration) | `experiment_config.json` | `protocol.py`, `src/02_latih_probe.py` |
| Table IV (diversity measures) | computed per pair in `code/evaluate.py`, stored in `repeated_pairs.csv` | `evaluate.py` |
| Table V (individual model performance) | `repeated_performance.csv` | `summaries.py`, `tools/table_individual.py` |
| Table VI (ensemble size and marginal gain) | `repeated_performance.csv`, `repeated_marginal.csv`, `ensemble_size_distributions.csv` | `summaries.py` |
| Table VII (ensemble and member selection) | `repeated_performance.csv`, `repeated_choices.csv`, `cross_dataset_selection.csv` | `evaluate.py`, `summaries.py` |
| Table VIII (pairwise performance by category) | `repeated_pairs.csv`, `pair_strata_summary.csv` | `summaries.py` |
| Table IX (diversity and gain correlations) | `repeated_correlations.csv` | `correlations.py` |
| Table X (probability quality) | `repeated_calibration.csv` | `evaluate.py`, `summaries.py` |
| Table XI (end-to-end inference cost) | `latency_summary.csv`, `latency_sessions.csv`, `benchmark/` | `benchmark.py`, `efficiency.py` |
| Fig. 1 | `image_manifest.csv` + images | `code/figure/fig01.py` |
| Fig. 2, Fig. 3 | schematic diagrams | `code/figure/fig02.py`, `fig03.py` |
| Fig. 4 | `repeated_performance.csv`, `repeated_marginal.csv` | `code/figure/fig04.py` |
| Fig. 5 | `repeated_pairs.csv` | `code/figure/fig05.py` |
| Fig. 6 | `repeated_pairs.csv` | `code/figure/fig06.py` |
| Fig. 7 | `<dataset>/seed_<s>/predictions.npz`, `persistent_contact_index.csv` + images | `code/figure/fig07.py` |
| Fig. 8 | `<dataset>/seed_<s>/bins.csv`, `repeated_calibration.csv` | `code/figure/fig08.py` |
| Fig. 9 | `measured_pareto.csv`, `latency_summary.csv`, `performance_summary.csv` | `code/figure/fig09.py` |
| Supplementary Figs. S1 to S7 | see `code/figure/figS01.py` to `figS07.py` | `code/figure/` |

Table numbers follow the current manuscript and may shift in the final version. Differences between values are computed from unrounded results and then rounded once, so they can differ by 0.01 from the difference of two printed table values.

## Citation

If you use this code, please cite the paper. A BibTeX entry will be added once the paper has a DOI. For now:

```
Astie Darmayantie, Ericks Rachmat Swedia, Guntur Eka Saputra, Maulana Mujahidin, and Nani Mintarsih,
"When Does Ensembling Help? An Empirical Study of Frozen Pretrained Vision Models for Waste Image
Classification," manuscript in preparation for IEEE Access, 2026.
```

## License

The code is released under the MIT License. See [LICENSE](LICENSE). The datasets and checkpoints keep their own licences.
