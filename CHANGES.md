# Changes made for the public release

The analysis code was **not** changed. This file lists every edit made when the project folder was turned into this
repository (December 2026).

## Edits inside code

| File | Edit | Why |
|---|---|---|
| `notebooks/project_config.py` | `DATASET_ROOT` and `PROJECT_DIR` now point inside the repository (`DATASET_ROOT` can also be set with the environment variable `DS004504_ROOT`); `import os` added | the original paths were absolute Windows paths on the authors' laptop |
| `notebooks/01_dataset_manifest.ipynb`, code cell 1 | the same change, because this cell writes `project_config.py` | keep the two copies identical |
| `notebooks/09_caueeg_external_validation_cau0-cau7.ipynb`, 7 cells | `ROOT` of the CAUEEG folder: absolute path → `../datasets/caueeg-dataset` | same |
| `notebooks/ext01_brainlat_manifest.ipynb`, 4 cells | BrainLat paths: absolute → `../datasets/…` | same |
| `manuscript_figures/make_figs.py`, `make_figs4.py`, `make_figs5.py` | the line that adds the style modules to `sys.path` now points to `notebooks/` | these scripts were first run on another machine |
| `manuscript_figures/fix_figs_5_7_20_27_28.py` | output folder → `outputs/figures/manuscript/revised/`; usage note in the docstring | same |

All other code cells and all `.py` modules are byte-identical to the versions that were run. The SHA-256 hashes of
`modeling.py`, `modeling_v3.py` and `evaluation.py` match those recorded in `outputs/logs/protocol_*.json` at run time.

## Edits that are not code

- A markdown header cell was added at the top of every notebook, and a short note above each cell of the CAUEEG notebook.
- Empty, never-run code cells at the end of `03_feature_engineering`, `03b_additional_features`, `05_v3s2_stage2_report`
  and `ext01_brainlat_manifest` were removed.
- One printed output line in the CAUEEG notebook (a single CAUEEG record: serial number, age, diagnosis codes) was replaced
  by a note, because CAUEEG data may not be redistributed. No other saved output was changed.
- In `notebooks/results_cau1/summary_cau1.txt` the absolute output path in the last line was shortened.

## Renamed files

| Original name | Name here |
|---|---|
| `caueeg_screen_cau0.ipynb` (it holds all CAUEEG runs cau0–cau7) | `09_caueeg_external_validation_cau0-cau7.ipynb` |
| `06_v3s1_stability_calibration.ipynb.ipynb` | `06_v3s1_stability_calibration.ipynb` |
| `06b_v3s1_recalibration.ipynb.ipynb` | `06b_v3s1_recalibration.ipynb` |
| `ext01_brainlat_manifest.ipynb.ipynb` | `ext01_brainlat_manifest.ipynb` |
| laptop folder `eeg_duration_paper/` | `outputs/` |

## Moved

`archive_old_03.ipynb` (an early exploratory notebook that wrote no files) is kept unchanged in `archive/`.

## Not included

| Item | Reason |
|---|---|
| `Untitled.ipynb` | scratch notebook: a quick look at candidate external datasets that were not used, and the cells that first wrote the figure-style modules (the modules themselves are included) |
| `Untitled1.ipynb`, `Untitled2.ipynb` | one-line runner for the figure fixes; a file-listing cell made for this release |
| `paper_style.py` | first figure-style module, not used by any figure in the paper |
| CAUEEG recordings, cleaned files, features, per-recording lists and logs | CAUEEG terms of use |
| `outputs/data/features_car_30s.csv`, `features_extended_30s.csv`, `features_extra_car_30s.csv`, `features_derived_car_30s.csv` (about 290 MB) | too large for GitHub; rebuilt by notebooks 03 and 03b |
| `outputs/data/bootstrap_v2.npz`, `stage2_chunks/`, `permutation_chunks/` | intermediate files of the runs; their results are in the saved tables and predictions |
