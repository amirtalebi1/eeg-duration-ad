# Where each table and figure of the paper comes from

Paths are relative to the repository root. `outputs/tables/X` means `outputs/tables/X.csv`.
"Formatted" files in `outputs/tables/paper/t2/` (CSV and LaTeX) were made from the raw tables by
`notebooks/tables_paper.ipynb` and `notebooks/tables_fix_layout.ipynb`. The Word tables were typed from these files.

Tables 2, 7–17 describe the data, the methods or the setup; they have no result file.

## Tables

| Paper | Content | Made by | Result file(s) |
|---|---|---|---|
| Table 1 | Participant profile | `01_dataset_manifest` | `outputs/tables/table1_participant_characteristics` (p-values printed in the notebook) |
| Table 3 | Data available per duration | `01_dataset_manifest` | `outputs/tables/table2_segment_availability` |
| Table 4 | Development vs external dataset | `01_dataset_manifest`, `09_caueeg…` (cau1) | `table1_participant_characteristics`, `notebooks/results_cau1/summary_cau1.txt` |
| Table 5 | Raw vs preprocessed inter-channel correlation | `01_dataset_manifest` | `tableS1_preprocessing_correlation_paired`, `tableS2_preprocessing_correlation_group_comparison` |
| Table 6 | Cleaning of the external test set; ASR check | `09_caueeg…` (cau3, cau3b) | printed in the notebook; per-recording logs are not shared (CAUEEG terms) |
| Table 18 | Software environment | all notebooks | `outputs/logs/environment_*.json`, `environment/pip_freeze_full.txt` |
| Table 19 | Measured run times | `07a_timing_probe_v3s1`, `04c`, `04d` | `timing_probe_v3s1`; chunk times printed in `04c` and `04d` |
| Table 20 | Stage 1, all 35 pipelines | `04b_v3_stage1`, `05_v3s1_outer_fold_report` | `table_pipeline_overview_v3s1`, `tableF1_v3s1_all_pipelines_by_duration` (formatted: `TabS02_pipeline_overview`) |
| Table 21 | Nested-selection frequency | `05_v3s1_outer_fold_report` | `tableF5_v3s1_nested_selection_frequency` (formatted: `TabS03`) |
| Table 22 | Headline performance by duration | `05_v3s2_stage2_report`, `05_v3s1_outer_fold_report` | `tableS2_1_by_duration_v3s2`, `tableF1_v3s1_…` (formatted: `Tab06_headline_performance`) |
| Table 23 | All metrics, every duration | same as Table 22 | formatted: `TabS01_all_metrics` |
| Table 24 | Duration contrasts (Holm) | `05_v3s2_stage2_report`, `05_v3s1_outer_fold_report` | `tableS2_2_duration_contrasts_v3s2`, `tableF2_v3s1_duration_contrasts` (formatted: `Tab07`) |
| Tables 25, 26 | Shortest sufficient duration; differences from 240 s | `08_v3s2d…` | `tableD1_shortest_sufficient_v3s2d` |
| Table 27 | Pairwise finalist differences | `05_v3s2_stage2_report` | `tableS2_3_finalist_comparison_v3s2` (formatted: `TabS12`) |
| Table 28 | AUC variability (repetitions, block draws) | `05_v3s2_stage2_report`, `07a_feature_reliability…` | `tableS2_4_per_repeat_auc_v3s2`, `tableM4_window_draw_variability_v3s2` (formatted: `TabS13`) |
| Table 29 | Prediction stability | `06_v3s2_stability_calibration` | `table8_stability_v3s2` (formatted: `Tab08_stability`) |
| Table 30 | Calibration slope and CITL, raw and recalibrated | `06_v3s2…`, `06b_v3s2…`, `06b_v3s1…` | `table9_calibration_v3s2`, `tableR4_recal_calibration_v3s2` / `_v3s1` (formatted: `TabS11`) |
| Table 31 | Effect of in-fold recalibration | `06b_v3s2_recalibration`, `06b_v3s1_recalibration` | `tableR3_recal_paired_v3s2` / `_v3s1` (formatted: `Tab10`) |
| Table 32 | Duration effect before/after recalibration | `06b_v3s2_recalibration` | `tableR5_recal_duration_contrasts_v3s2` |
| Table 33 | Feature ICC by duration and family | `07a_feature_reliability…` | `tableM2_family_icc_v3s2` (formatted: `TabS07`) |
| Table 34 | Top 20 univariate features | `07a_feature_reliability…` | `tableM3_univariate_auc_v3s2` (formatted: `TabS10`) |
| Table 35 | Importance shares | `07b_importance_primary` | `tableI2_…`, `tableI3_…_v3s2` (formatted: `TabS09`) |
| Table 36 | Top 20 features by importance | `07b_importance_primary` | `tableI1_importance_features_v3s2` (formatted: `TabS08`) |
| Table 37 | Artifact sensitivity | `07c_artifact_sensitivity` | `tableC2_sensitivity_paired_v3s2c` (formatted: `TabS05`) |
| Table 38 | Duration effect, all vs clean blocks | `07c_artifact_sensitivity` | `tableC3_sensitivity_duration_contrasts_v3s2c` (formatted: `TabS06`) |
| Table 39 | Demographic checks | `08_v3s2d…` | `tableD2_confound_checks_v3s2d` |
| Table 40 | v3 minus v2 | `05_v3s1_outer_fold_report` | `tableF3_v3s1_vs_v2` |
| Table 41 | Label-free QC gate | `ext01_brainlat_manifest`, `09_caueeg…` (cau1) | formatted `outputs/tables/paper/t2/TabS14_dataset_qc_gate` (ds004504, BrainLat); `notebooks/results_cau1/qc_gate_cau1.csv` (CAUEEG) |
| Table 42 | Dataset shift per feature block | `09_caueeg…` (cau6) | `notebooks/results_cau6/domain_shift_cau6.csv` |
| Table 43 | External performance | `09_caueeg…` (cau6) | `notebooks/results_cau6/external_by_duration_cau6.csv`; internal: `tableS2_1_by_duration_v3s2` |
| Table 44 | External duration contrasts | `09_caueeg…` (cau6) | `notebooks/results_cau6/external_contrasts_cau6.csv` |
| Table 45 | External calibration | `09_caueeg…` (cau6) | `notebooks/results_cau6/external_calibration_cau6.csv`; internal: `table9_calibration_v3s2` |
| Table 46 | External window-arm stability | `09_caueeg…` (cau6) | `notebooks/results_cau6/external_stability_cau6.csv`; internal: `table8_stability_v3s2` |
| Table 47 | External sensitivity analyses | `09_caueeg…` (cau6, cau7) | `results_cau6/external_sensitivity_cau6.csv`, `external_seeds_cau6.csv`, `results_cau7/sa1_asr20_cau7.csv`, `sa4_age_check_cau7.csv` (AD vs smi-only and the probability correlation are printed in the cau7 cell) |
| Table 48 | Permutation test | `04d_v3_permutation_primary` | `tableP2_permutation_summary_v3perm`, `tableP1_permutation_null_v3perm` (formatted: `TabS04`) |
| Table 49 | Summary of the main tests | — | collected from the files listed for Tables 1, 5, 24, 26, 29, 31, 32, 37–40, 44, 48 |

## Figures

The final image files are in `outputs/figures/`. Figures 5, 7, 20, 27 and 28 were redrawn with layout-only fixes by `manuscript_figures/fix_figs_5_7_20_27_28.py`.

| Paper | Made by | Image file |
|---|---|---|
| Figure 1 | `fig_schematics` | `outputs/figures/paper/nature/FigS01_participant_flow_s1` |
| Figure 2 | `manuscript_figures/make_figs.py` | `outputs/figures/manuscript/FigM_cohort` |
| Figure 3 | `manuscript_figures/make_figs5.py` | `outputs/figures/manuscript/FigE_flow` |
| Figure 4 | `01_dataset_manifest` | `outputs/figures/figS1_example_eeg_and_psd` (smaller copy: `manuscript/FigM_example_eeg`) |
| Figure 5 | `make_figs.py`, then `fix_figs…` | `manuscript/FigM_preprocessing` → final: `manuscript/revised/fig5` |
| Figure 6 | `make_figs.py` | `manuscript/FigM_raw_vs_preproc` |
| Figure 7 | `fig_schematics`, then `fix_figs…` | `paper/nature/Fig01_workflow_s1` → final: `manuscript/revised/fig7` |
| Figure 8 | `make_figs.py` | `manuscript/FigM_feature_sets` |
| Figure 9 | `fig_methods_schematics` | `paper/nature/fig02_evaluation_design_v1` |
| Figure 10 | `fig_schematics` | `paper/nature/Fig02_evaluation_design_s1` |
| Figure 11 | `fig_results` | `paper/nature/FigS03_pipeline_grid_r2` |
| Figure 12 | `fig_results` | `paper/nature/FigS04_nested_selection_r2` |
| Figure 13 | `fig_results` | `paper/nature/Fig03_discrimination_r2` |
| Figure 14 | `manuscript_figures/make_figs4.py` | `manuscript/FigR_sufficient_demographic` |
| Figure 15 | `fig_results` | `paper/nature/FigS06_finalist_comparison_r2` |
| Figure 16 | `fig_results` | `paper/nature/Fig09_variability_r2` |
| Figure 17 | `fig_results` | `paper/nature/Fig04_stability_r2` |
| Figure 18 | `fig_results` | `paper/nature/Fig05_calibration_r2` |
| Figure 19 | `fig_results` | `paper/nature/Fig06_recalibration_r2` |
| Figure 20 | `fig_results`, then `fix_figs…` | `paper/nature/Fig07_feature_reliability_r2` → final: `manuscript/revised/fig20` |
| Figure 21 | `fig_results` | `paper/nature/Fig08_importance_r2` |
| Figure 22 | `fig_results` | `paper/nature/FigS08_importance_type_band_r2` |
| Figure 23 | `fig_results` | `paper/nature/FigS05_artifact_sensitivity_r2` |
| Figure 24 | `fig_results` | `paper/nature/FigS07_v3s1_vs_v2_r2` |
| Figure 25 | `make_figs5.py` | `manuscript/FigE_qcgate` |
| Figure 26 | `make_figs5.py` | `manuscript/FigE_shift` |
| Figure 27 | `make_figs5.py`, then `fix_figs…` | `manuscript/FigE_discrimination` → final: `manuscript/revised/fig27` |
| Figure 28 | `make_figs5.py`, then `fix_figs…` | `manuscript/FigE_calibration` → final: `manuscript/revised/fig28` |
| Figure 29 | `make_figs5.py` | `manuscript/FigE_stability` |
| Figure 30 | `make_figs5.py` | `manuscript/FigE_sensitivity` |
| Figure 31 | `fig_results` | `paper/nature/FigS02_permutation_r2` |

**Hard-coded values.** `make_figs4.py`, `make_figs5.py` and the Figure 27/28 parts of `fix_figs…` contain the plotted numbers
as literals (they were typed from the run outputs). Every literal with two or more decimals in `make_figs4.py` and
`make_figs5.py` was checked against the saved result files or the printed notebook output; all of them matched,
apart from layout coordinates.
