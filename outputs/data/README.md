# outputs/data

- `dataset_manifest.csv`, `segment_manifest.csv`, `segment_availability_per_participant.csv` – participants and 30-s segments (notebook 01)
- `cv_splits_test_participants.csv` – test participants of each outer split
- `raw_vs_preprocessed_correlation.csv` – raw vs preprocessed check (notebook 01)
- `features_247.csv` – 247 base features per segment (notebook 02)
- `segment_predictions__<feature set>__<model>__<run tag>.csv.gz` – out-of-fold predicted probability for every test segment, outer split and repetition
- `inner_oof__<feature set>__<model>__<run tag>.csv.gz` – inner out-of-fold predictions used for nested selection and in-fold recalibration
- `predictions_sens_cleantrain__…__v3s2c.csv.gz` – predictions of the artifact-sensitivity run

Not included (rebuilt by notebooks 03 and 03b): `features_car_30s.csv`, `features_extended_30s.csv`, `features_extra_car_30s.csv`, `features_derived_car_30s.csv`.
