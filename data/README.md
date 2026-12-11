# Data

The images are not stored in this repository. Both datasets are public.

| Dataset | Classes | Source |
|---|---|---|
| TrashNet | 6 | https://github.com/garythung/trashnet (file `data/dataset-original.zip` in that repository) |
| RealWaste | 9 | UCI Machine Learning Repository, CC BY 4.0, https://doi.org/10.24432/C5SS4G |

## Expected layout

```
data/
├── folds.csv                    # tracked: TrashNet source row order, labels and groups
├── dataset-original.zip         # TrashNet archive, used only by the archive check
├── trashnet/
│   ├── cardboard/  glass/  metal/  paper/  plastic/  trash/
└── realwaste/
    ├── folds.csv                # tracked: RealWaste source row order, labels and groups
    └── images/
        ├── Cardboard/  Food Organics/  Glass/  Metal/  Miscellaneous Trash/
        └── Paper/  Plastic/  Textile Trash/  Vegetation/
```

TrashNet: unzip `dataset-original.zip` and rename the extracted `dataset-original/` folder to `data/trashnet/`. Keep the zip at `data/dataset-original.zip`.

RealWaste: copy the nine class folders from `RealWaste/` in the downloaded archive to `data/realwaste/images/`. Set `WCE_REALWASTE_ARCHIVE` to the path of the downloaded zip before running the pipeline. The archive check expects the members under `realwaste-main/RealWaste/`.

## The two `folds.csv` files

Each file lists every image once by relative path, with the class name (`kelas`), integer label, duplicate group and a preliminary fold. The pipeline uses these files for the source row order and labels. The outer and inner folds of the reported study are rebuilt from scratch for each dataset and seed by `code/data_audit.py`, and the resulting per-seed assignment is stored in `reports/extended_v3_nine_models_audited/<dataset>/seed_<seed>/manifest.csv`.

`code/verify_sources.py` runs before feature extraction and checks that every image in `data/` has the same bytes as the matching archive member. The committed `reports/extended_v3_nine_models_audited/image_manifest.csv` records the SHA-256 of each file and of its decoded RGB pixels, so the manifest written by a rerun can be compared with the original file by file.
