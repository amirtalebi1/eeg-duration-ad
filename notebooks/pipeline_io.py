"""Loading saved segment predictions, nested pipeline selection, window arrays."""

import hashlib
import re

import numpy as np
import pandas as pd

import evaluation as ev

PREDECLARED_SETS = ["S0_base247", "S1_base_spectral", "S2_full",
                    "C0_car_base247", "C1_car_spectral", "C2_car_full"]
PREDECLARED_MODELS = ["lr", "rf", "xgb"]
PRIMARY = ("C2_car_full", "xgb")
NESTED = ("NESTED_SELECTION", "selected")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_participants(data_dir):
    seg = pd.read_csv(data_dir / "features_247.csv",
                      usecols=["subject", "label", "segment_duration_sec", "segment_index"])
    seg = seg[seg["segment_duration_sec"] == 30]
    participants = np.array(sorted(seg["subject"].unique()))
    y = seg.groupby("subject")["label"].first().loc[participants].to_numpy().astype(int)
    n_segments = seg.groupby("subject").size().loc[participants].to_numpy()
    return participants, y, n_segments // ev.SEGMENTS_PER_BLOCK


def load_predictions(data_dir, tables_dir, run_tag):
    pattern = re.compile(r"segment_predictions__(?P<set>.+?)__(?P<model>.+?)__"
                         + run_tag + r"\.csv\.gz")
    pred, digests = {}, {}
    for path in sorted(data_dir.glob(f"segment_predictions__*__{run_tag}.csv.gz")):
        match = pattern.fullmatch(path.name)
        key = (match.group("set"), match.group("model"))
        tune_path = tables_dir / f"tuning_log__{key[0]}__{key[1]}__{run_tag}.csv"
        assert tune_path.exists(), f"Missing tuning log for {key}"
        pred[key] = pd.read_csv(path)
        digests[path.name] = sha(path)
        digests[tune_path.name] = sha(tune_path)
    return pred, digests


def nested_predictions(pred, tables_dir, run_tag):
    """Per outer split, take the pre-declared pipeline with the best inner AUC."""
    pool = [(s, m) for s in PREDECLARED_SETS for m in PREDECLARED_MODELS]
    assert all(k in pred for k in pool), "A pre-declared pipeline is missing."
    rows = []
    for key in pool:
        tune = pd.read_csv(tables_dir / f"tuning_log__{key[0]}__{key[1]}__{run_tag}.csv")
        tune = tune[["repeat", "fold", "inner_auc"]].copy()
        tune["feature_set"], tune["model"] = key
        rows.append(tune)
    inner = pd.concat(rows, ignore_index=True)
    chosen = inner.loc[inner.groupby(["repeat", "fold"])["inner_auc"].idxmax()
                       ].reset_index(drop=True)
    pieces = []
    for row in chosen.itertuples():
        frame = pred[(row.feature_set, row.model)]
        pieces.append(frame[(frame["repeat"] == row.repeat) & (frame["fold"] == row.fold)])
    nested = pd.concat(pieces, ignore_index=True)
    assert not nested.duplicated(["repeat", "subject", "segment_index"]).any()
    assert len(nested) == len(pred[PRIMARY])
    return nested, chosen


def window_array(predictions, participants, max_blocks):
    """Array (participants, blocks, repetitions, durations); NaN where a block is missing."""
    index = {s: i for i, s in enumerate(participants)}
    t_index = {30: 0, 60: 1, 120: 2, 240: 3}
    n_rep = predictions["repeat"].nunique()
    windows = ev.window_predictions(predictions)
    W = np.full((len(participants), max_blocks, n_rep, 4), np.nan)
    W[windows["subject"].map(index).to_numpy(),
      windows["block"].to_numpy(),
      windows["repeat"].to_numpy() - 1,
      windows["duration_sec"].map(t_index).to_numpy()] = windows["p_ad"].to_numpy()
    return W
