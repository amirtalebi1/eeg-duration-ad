"""Segment-level training with participant-level evaluation.

Training uses every 30-s segment of the training participants. Hyperparameters
are tuned with inner cross-validation grouped by participant. Test
participants are never seen during tuning, scaling or feature selection.
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

EPS = 1e-6


def transform_features(frame):
    """Fixed, label-free transforms of skewed features (no fitted parameters)."""
    out = frame.astype(np.float64).copy()
    for column in out.columns:
        if column.endswith("hjorth_activity") or column.endswith("hjorth_mobility"):
            out[column] = np.log10(out[column])
        elif column.endswith("_relative_power") or column.endswith("_coh"):
            clipped = out[column].clip(EPS, 1 - EPS)
            out[column] = np.log(clipped / (1 - clipped))
    return out


# Grids are ordered from most to least regularized: ties go to the first.
MODEL_SPECS = {
    "lr": {
        "estimator": lambda seed: LogisticRegression(solver="lbfgs", max_iter=5000),
        "scale": True,
        "grid": {"clf__C": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]},
    },
    "rf": {
        "estimator": lambda seed: RandomForestClassifier(
            n_estimators=500, min_samples_leaf=5, max_features="sqrt",
            n_jobs=1, random_state=seed),
        "scale": False,
        "grid": {"clf__max_depth": [3, 6, None]},
    },
    "xgb": {
        "estimator": lambda seed: XGBClassifier(
            n_estimators=300, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.5, min_child_weight=2, n_jobs=1,
            eval_metric="logloss", random_state=seed),
        "scale": False,
        "grid": {"clf__max_depth": [2, 4]},
    },
}


def make_pipeline(model_name, seed, use_selection=False):
    spec = MODEL_SPECS[model_name]
    steps = []
    if spec["scale"]:
        steps.append(("scaler", StandardScaler()))
    if use_selection:
        steps.append(("select", SelectKBest(f_classif, k=100)))
    steps.append(("clf", spec["estimator"](seed)))
    return Pipeline(steps)


def parameter_grid(model_name, use_selection=False):
    grid = dict(MODEL_SPECS[model_name]["grid"])
    if use_selection:
        grid = {"select__k": [50, 150, 400], **grid}
    return list(ParameterGrid(grid))


def _resolve(params, n_features):
    params = dict(params)
    if "select__k" in params and params["select__k"] >= n_features:
        params["select__k"] = "all"
    return params


def participant_weights(groups):
    """Weight each segment by 1 / (segments of its participant), mean 1."""
    series = pd.Series(groups)
    counts = series.map(series.value_counts()).to_numpy()
    weights = 1.0 / counts
    return weights / weights.mean()


def participant_auc(groups, y, p):
    """ROC-AUC of participant-level mean probabilities."""
    frame = pd.DataFrame({"g": groups, "y": y, "p": p})
    agg = frame.groupby("g").agg(y=("y", "first"), p=("p", "mean"))
    if agg["y"].nunique() < 2:
        return np.nan
    return roc_auc_score(agg["y"], agg["p"])


def fit_pipeline(pipe, params, X, y, weights):
    model = clone(pipe).set_params(**params)
    model.fit(X, y, clf__sample_weight=weights)
    return model


def tune_hyperparameters(pipe, candidates, X, y, groups, seed, n_splits=5):
    """Pick the candidate with the best participant-level inner-CV AUC."""
    if len(candidates) == 1:
        return candidates[0], float("nan")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(X, y, groups))
    scores = []
    for params in candidates:
        resolved = _resolve(params, X.shape[1])
        p_oof = np.full(len(y), np.nan)
        for train, valid in folds:
            model = fit_pipeline(pipe, resolved, X[train], y[train],
                                 participant_weights(groups[train]))
            p_oof[valid] = model.predict_proba(X[valid])[:, 1]
        assert not np.isnan(p_oof).any()
        scores.append(participant_auc(groups, y, p_oof))
    best = int(np.nanargmax(scores))
    return candidates[best], float(scores[best])


def fit_predict_split(model_name, features, labels, subjects, train_subjects,
                      test_subjects, seed, use_selection=False, inner_splits=5):
    """Train on all segments of the training participants, predict the test ones."""
    train_mask = np.isin(subjects, train_subjects)
    test_mask = np.isin(subjects, test_subjects)
    assert not (train_mask & test_mask).any(), "Participant overlap."

    X_train, y_train, g_train = features[train_mask], labels[train_mask], subjects[train_mask]
    pipe = make_pipeline(model_name, seed, use_selection)
    candidates = parameter_grid(model_name, use_selection)
    best, score = tune_hyperparameters(pipe, candidates, X_train, y_train,
                                       g_train, seed, inner_splits)
    model = fit_pipeline(pipe, _resolve(best, X_train.shape[1]), X_train, y_train,
                         participant_weights(g_train))
    rows = np.where(test_mask)[0]
    return rows, model.predict_proba(features[test_mask])[:, 1], best, score


def run_cv(model_name, features, meta, splits, participants, n_splits=5, seed=42,
           use_selection=False, n_jobs=-1, inner_splits=5):
    """Run all participant-level splits; return segment predictions and tuning log."""
    X = features.to_numpy(dtype=np.float64)
    y = meta["label"].to_numpy().astype(int)
    subjects = meta["subject"].to_numpy()

    jobs = (
        delayed(fit_predict_split)(
            model_name, X, y, subjects,
            participants[train_idx], participants[test_idx],
            seed + k, use_selection, inner_splits)
        for k, (train_idx, test_idx) in enumerate(splits)
    )
    results = Parallel(n_jobs=n_jobs)(jobs)

    frames, tuning = [], []
    for k, (rows, p, best, score) in enumerate(results):
        repeat, fold = k // n_splits + 1, k % n_splits + 1
        frame = meta.iloc[rows][["subject", "label", "segment_index", "block"]].copy()
        frame["p_ad"] = p
        frame.insert(0, "fold", fold)
        frame.insert(0, "repeat", repeat)
        frames.append(frame)
        record = {"repeat": repeat, "fold": fold, "inner_auc": score}
        record.update(best)
        tuning.append(record)

    predictions = pd.concat(frames, ignore_index=True)
    assert len(predictions) == len(meta) * (len(splits) // n_splits)
    assert not predictions.duplicated(["repeat", "subject", "segment_index"]).any()
    return predictions, pd.DataFrame(tuning)
