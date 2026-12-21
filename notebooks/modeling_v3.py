"""Segment-level training, version 3.

Differences from modeling.py: feature selection inside every pipeline, wider
hyperparameter grids, repeated inner cross-validation, two more model families,
and export of inner out-of-fold probabilities (for recalibration inside the
training folds). Test participants never influence tuning, scaling, feature
selection or model fitting.
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import modeling as md   # v2 helpers (weights, participant AUC), unchanged

SELECT_K = [100, 300, 800]
INNER_SPLITS = 5
INNER_REPEATS = 2
LOG_SUFFIXES = ("hjorth_activity", "hjorth_mobility")
LOGIT_SUFFIXES = ("_relative_power", "_coh", "_icoh", "_scoh", "_coh2s")


def transform_features_v3(frame):
    """Fixed, label-free transforms of skewed features (no fitted parameters)."""
    out = frame.astype(np.float64).copy()
    for column in out.columns:
        if column.endswith(LOG_SUFFIXES):
            out[column] = np.log10(out[column])
        elif column.endswith(LOGIT_SUFFIXES):
            clipped = out[column].clip(md.EPS, 1 - md.EPS)
            out[column] = np.log(clipped / (1 - clipped))
    return out


# Grids are listed from most to least regularized; ties go to the first.
MODEL_SPECS = {
    "lr": {
        "estimator": lambda seed: LogisticRegression(solver="lbfgs", max_iter=5000),
        "scale": True, "weights": True,
        "grid": {"clf__C": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]},
    },
    "lda": {
        "estimator": lambda seed: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        "scale": True, "weights": False,      # sklearn's LDA has no sample weights
        "grid": {},
    },
    "xgb": {
        "estimator": lambda seed: XGBClassifier(
            n_estimators=300, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
            min_child_weight=2, n_jobs=1, eval_metric="logloss", random_state=seed),
        "scale": False, "weights": True,
        "grid": {"clf__max_depth": [2, 3, 4]},
    },
    "et": {
        "estimator": lambda seed: ExtraTreesClassifier(
            n_estimators=500, min_samples_leaf=5, max_features="sqrt",
            n_jobs=1, random_state=seed),
        "scale": False, "weights": True,
        "grid": {"clf__max_depth": [3, 6, None]},
    },
    "rf": {
        "estimator": lambda seed: RandomForestClassifier(
            n_estimators=500, min_samples_leaf=5, max_features="sqrt",
            n_jobs=1, random_state=seed),
        "scale": False, "weights": True,
        "grid": {"clf__max_depth": [3, 6, None]},
    },
}


def make_pipeline(model_name, seed):
    spec = MODEL_SPECS[model_name]
    steps = []
    if spec["scale"]:
        steps.append(("scaler", StandardScaler()))
    steps.append(("select", SelectKBest(f_classif, k=100)))
    steps.append(("clf", spec["estimator"](seed)))
    return Pipeline(steps)


def parameter_grid(model_name):
    grid = {"select__k": SELECT_K, **MODEL_SPECS[model_name]["grid"]}
    return list(ParameterGrid(grid))


def fit_pipeline(pipe, params, X, y, weights, use_weights):
    model = clone(pipe).set_params(**params)
    if use_weights:
        model.fit(X, y, clf__sample_weight=weights)
    else:
        model.fit(X, y)
    return model


def tune(pipe, candidates, X, y, groups, seed, use_weights,
         n_splits=INNER_SPLITS, n_repeats=INNER_REPEATS):
    """Best candidate by mean participant-level inner-CV AUC; also returns its
    inner out-of-fold probabilities (averaged over the inner repetitions)."""
    fold_sets = []
    for r in range(n_repeats):
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                        random_state=seed + 1000 * r)
        fold_sets.append(list(splitter.split(X, y, groups)))

    scores, oofs = [], []
    for params in candidates:
        resolved = md._resolve(params, X.shape[1])
        per_repeat, aucs = [], []
        for folds in fold_sets:
            p_oof = np.full(len(y), np.nan)
            for train, valid in folds:
                model = fit_pipeline(pipe, resolved, X[train], y[train],
                                     md.participant_weights(groups[train]), use_weights)
                p_oof[valid] = model.predict_proba(X[valid])[:, 1]
            assert not np.isnan(p_oof).any()
            per_repeat.append(p_oof)
            aucs.append(md.participant_auc(groups, y, p_oof))
        scores.append(float(np.mean(aucs)))
        oofs.append(np.mean(per_repeat, axis=0))
    best = int(np.nanargmax(scores))
    return candidates[best], scores[best], oofs[best]


def fit_predict_split(model_name, features, labels, subjects, train_subjects,
                      test_subjects, seed, inner_splits=INNER_SPLITS,
                      inner_repeats=INNER_REPEATS):
    spec = MODEL_SPECS[model_name]
    train_mask = np.isin(subjects, train_subjects)
    test_mask = np.isin(subjects, test_subjects)
    assert not (train_mask & test_mask).any(), "Participant overlap."

    X_train, y_train, g_train = features[train_mask], labels[train_mask], subjects[train_mask]
    pipe = make_pipeline(model_name, seed)
    best, score, oof = tune(pipe, parameter_grid(model_name), X_train, y_train, g_train,
                            seed, spec["weights"], inner_splits, inner_repeats)
    model = fit_pipeline(pipe, md._resolve(best, X_train.shape[1]), X_train, y_train,
                         md.participant_weights(g_train), spec["weights"])
    return (np.where(test_mask)[0], model.predict_proba(features[test_mask])[:, 1],
            best, score, np.where(train_mask)[0], oof)


def run_cv(model_name, features, meta, splits, participants, n_splits=5, seed=42,
           n_jobs=-1, inner_splits=INNER_SPLITS, inner_repeats=INNER_REPEATS):
    """Returns segment predictions, inner out-of-fold probabilities, tuning log."""
    X = features.to_numpy(dtype=np.float64)
    y = meta["label"].to_numpy().astype(int)
    subjects = meta["subject"].to_numpy()

    jobs = (
        delayed(fit_predict_split)(model_name, X, y, subjects, participants[tr],
                                   participants[te], seed + k, inner_splits, inner_repeats)
        for k, (tr, te) in enumerate(splits)
    )
    results = Parallel(n_jobs=n_jobs)(jobs)

    frames, inner_frames, tuning = [], [], []
    cols = ["subject", "label", "segment_index", "block"]
    for k, (rows, p, best, score, train_rows, oof) in enumerate(results):
        repeat, fold = k // n_splits + 1, k % n_splits + 1
        frame = meta.iloc[rows][cols].copy()
        frame["p_ad"] = p
        frame.insert(0, "fold", fold)
        frame.insert(0, "repeat", repeat)
        frames.append(frame)

        inner = meta.iloc[train_rows][cols].copy()
        inner["p_inner"] = oof
        inner.insert(0, "fold", fold)
        inner.insert(0, "repeat", repeat)
        inner_frames.append(inner)

        record = {"repeat": repeat, "fold": fold, "inner_auc": score}
        record.update(best)
        tuning.append(record)

    predictions = pd.concat(frames, ignore_index=True)
    assert len(predictions) == len(meta) * (len(splits) // n_splits)
    assert not predictions.duplicated(["repeat", "subject", "segment_index"]).any()
    return predictions, pd.concat(inner_frames, ignore_index=True), pd.DataFrame(tuning)
