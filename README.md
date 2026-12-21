# EEG recording duration and Alzheimer's disease classification

Code, saved results and logs for the paper:

> A. Talebi, H. Khani, K. Shirini, S. Samadi Gharehveran. *Effect of Resting-State EEG Recording Duration on
> Alzheimer's Disease Classification: Stability, Calibration and External Validation.* (submitted)

The study asks how the length of a resting-state EEG recording (30, 60, 120 or 240 s) affects the classification of
Alzheimer's disease (AD) against cognitively normal controls (CN). It looks at discrimination, the stability of the
predictions and the calibration of the predicted probabilities. Development data are 36 AD and 29 CN participants of
OpenNeuro ds004504; the external test set is 88 AD and 88 CN recordings from CAUEEG.

## What this repository is

This is **the code that produced the results in the paper, as it was run**. It has not been rewritten or refactored.
The notebooks keep their saved outputs, so you can see what each step printed. For the public release we made only
these changes, listed in full in [`CHANGES.md`](CHANGES.md):

- the dataset and output paths now point inside the repository;
- a header cell was added to each notebook (purpose, inputs, outputs, and where it is used in the paper);
- some files were renamed (a double `.ipynb.ipynb` extension, and a clearer name for the CAUEEG notebook);
- empty cells at the end of four notebooks were removed;
- one printed line with a CAUEEG record was removed, because CAUEEG data may not be shared.

Every number in the paper can be checked against the saved result files without running anything. See
[`PAPER_MAP.md`](PAPER_MAP.md) for which file each table and figure comes from.

## Layout

```
notebooks/            all code, in run order (01 … 09), plus the shared modules (*.py)
  results_cau1/ cau6/ cau7/   aggregate CAUEEG results (no CAUEEG data)
outputs/
  tables/             every result table the code wrote (CSV); INDEX.csv lists each one
  tables/paper/       formatted tables (CSV + LaTeX) used for the paper
  figures/            every figure the code wrote; figures/paper/nature/ = paper style
  figures/manuscript/ figures drawn for the manuscript (and revised/ = final layout fixes)
  logs/               protocol files (pipelines, seeds, SHA-256 of the modelling code), environment logs
  data/               manifests, base features, and all segment-level predictions
manuscript_figures/   scripts that drew the manuscript figures in outputs/figures/manuscript/
environment/          full package list of the environment that ran the code
archive/              an early exploratory notebook (no results used)
datasets/             put the downloaded EEG data here (not included)
```

## Run order and run tags

Each analysis run has a **run tag**. Every output file carries its tag, and no run overwrote an earlier one.

| Order | Notebook | Run tag | What it does |
|---|---|---|---|
| 1 | `01_dataset_manifest` | – | participant and 30-s segment manifests; raw vs preprocessed check |
| 2 | `02_feature_extraction` | – | 247 base features per segment; feature audit; artifact flags |
| 3 | `03_feature_engineering`, `03b_additional_features` | – | CAR feature tables (spectral, connectivity, complexity, derived) |
| 4 | `04_primary_experiment`, `05_duration_analysis`, `06_stability_calibration` | v2 | first design, kept for reference only |
| 5 | `04b_v3_stage1`, `05_v3s1_outer_fold_report`, `06_v3s1_…`, `06b_v3s1_…` | v3s1 | stage 1: 35 pipelines, nested selection, declaration of the primary pipeline |
| 6 | `04c_v3_stage2`, `05_v3s2_stage2_report`, `06_v3s2_…`, `06b_v3s2_…` | v3s2 | stage 2: three finalists, 50 repetitions; stability, calibration, recalibration (**primary analysis**) |
| 7 | `04d_v3_permutation_primary` | v3perm | label-permutation test |
| 8 | `07a_…`, `07b_…` | v3s2 | feature reliability, univariate effects, block-draw variability; importance |
| 9 | `07c_artifact_sensitivity` | v3s2c | artifact sensitivity |
| 10 | `08_v3s2d_sufficient_duration_and_confounds` | v3s2d | shortest sufficient duration; demographic checks |
| 11 | `ext01_brainlat_manifest` | – | screening of a rejected external dataset (QC gate) |
| 12 | `09_caueeg_external_validation_cau0-cau7` | cau0–cau7 | external test on CAUEEG (cau2 is the invalid run disclosed in the paper) |
| 13 | `fig_*`, `tables_*`, `manuscript_figures/*` | – | figures and formatted tables from the saved results |

The headline estimate in the paper is the **nested-selection** estimate. Single-pipeline results are optimistic upper bounds.
All analyses are exploratory.

## Data

The EEG data are not part of this repository.

- **ds004504** (CC0), version 1.0.9: <https://openneuro.org/datasets/ds004504/versions/1.0.9>
  (doi:10.18112/openneuro.ds004504.v1.0.9). Put it in `datasets/ds004504/`, or set the environment variable
  `DS004504_ROOT` to its folder.
- **CAUEEG** is available to researchers on application to its data holders (Kim et al., 2023, NeuroImage,
  doi:10.1016/j.neuroimage.2023.120054). Put it in `datasets/caueeg-dataset/`. Under its terms we share only the code
  and aggregate results, not recordings, features or per-recording outputs.
- **BrainLat** (screening only): put the files in `datasets/brainlat_pilot/` and `datasets/six_files/`.

`outputs/data/` contains the participant and segment manifests, the 247 base features (`features_247.csv`), the fold
assignments, and all segment-level predictions (`segment_predictions__<set>__<model>__<tag>.csv.gz`) and inner
out-of-fold predictions (`inner_oof__…`). The larger CAR feature tables (about 290 MB) are not included; notebooks 03 and
03b rebuild them from ds004504.

## Environment

The code was run with Python 3.11.4 on Windows 11 (Intel Core i7-12700H, 32 GB RAM; CPU only, at most 12 parallel jobs).

```
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

`requirements.txt` pins the packages the code imports. The complete list from the original environment is in
`environment/pip_freeze_full.txt`; each notebook also wrote its versions to `outputs/logs/environment_<notebook>.json`.
Start Jupyter **inside the `notebooks/` folder**, because the notebooks import the modules from there.

## How to reproduce

**1. Check the numbers (no computation).** Every table and figure in the paper is in `outputs/` (see `PAPER_MAP.md`).

**2. Rebuild the formatted tables and the figures (minutes).** Run `tables_paper`, `fig_results`,
`fig_methods_schematics`, and the scripts in `manuscript_figures/` (`make_figs.py` takes the `outputs` folder and an
output folder as arguments; `make_figs4.py` and `make_figs5.py` take an output folder). These read only the saved
results. `fig_schematics` and `fix_figs_5_7_20_27_28.py` also read one ds004504 recording. Small visual differences are
expected on systems without the Arial font.

**3. Recompute the statistics from the saved predictions (no model training).** Notebooks `05_*`, `06_*`, `06b_*`, `07a_feature_reliability…`
and `08_*` work from the saved predictions and `features_247.csv` in `outputs/data/`.

**4. Full rerun.** Download ds004504, then run 01 → 03b to build the features and 04b → 08 to train and evaluate.
This takes many hours on a laptop. The measured times are in Table 19 of the paper (for example, one stage-2 chunk of
five repetitions for three pipelines took 9.4–10.9 min with 12 workers, and the permutation test about 3.6 h). The time
for a full rerun was not measured end to end.

**Overwrite guards.** The notebooks refuse to overwrite existing result files. To rerun a step, use a new run tag or move
the old outputs aside first. In `fig_results`, the second code cell writes `paper_style3.py` and `paper_fig2.py` and stops
with "already exists" if they are present (they are included here); skip that cell.

## Things to know when reading the notebooks

- `04_primary_experiment` and `06_stability_calibration` (v2) were run out of cell order; the execution counts show this.
  They are kept exactly as run.
- In `07a_feature_reliability_and_windows`, code cell 2 ended with a `TypeError` in the last plot (a Matplotlib
  argument that was renamed) after its tables had been saved; code cell 3 redraws that plot.
- v2 was the first design. v3 was designed after v2 had been run; the paper discloses this. The v2 outputs are included
  because the paper compares v3 with v2 (Table 40).
- cau2 was an invalid cleaning run (ASR applied to whole recordings at once). It is kept for transparency and nothing
  from it is used.
- `outputs/logs/protocol_v3s1.json`, `protocol_v3s2.json` and `protocol_v3perm.json` record the SHA-256 hashes of
  `modeling.py`, `modeling_v3.py` and `evaluation.py` at run time. The files in this repository match those hashes.
- Saved outputs and logs contain the original Windows paths of the machine that ran the code.

## Checks done for this release

On a fresh environment with the versions in `requirements.txt` (Linux, Python 3.13; December 2026):

- `tables_paper` rebuilt all 49 formatted tables in `outputs/tables/paper/t1/` identically (apart from line endings).
- `08_v3s2d_sufficient_duration_and_confounds` was rerun from the saved predictions and reproduced
  `tableD1` and `tableD2` identically (765 s on 4 CPU cores).
- `manuscript_figures/make_figs.py`, `make_figs4.py` and `make_figs5.py` redrew their 12 figures pixel-identical.
- `fig_results` redrew its figures from the saved tables with the same data (fonts differ without Arial).
- The SHA-256 hashes of the modelling code match the protocol logs.

The model-training notebooks (04b, 04c, 04d, 07b, 07c) and the CAUEEG notebook were not rerun for this release.

## Citation

Please cite the paper (see `CITATION.cff`), the ds004504 dataset and its descriptor, and CAUEEG if you use the external
test code.

## License

Code: MIT (see `LICENSE`). Result tables, figures and derived ds004504 files in `outputs/`: CC BY 4.0.
ds004504 itself is CC0. CAUEEG data are not included and remain under their own terms.
