import pickle
from pathlib import Path

import numpy as np

from baseline import tune_thresholds
from boosting_trial import candidate_indices, check_scores, fit_predict, score_estimator
from refusal import make_records
from round2 import apply_policy, as_best, bucket, digest


K = 3
SALT = "cb-cal-crossfit-v1:"


def row_folds(rows, k=K, salt=SALT):
    rows = list(rows)
    if k < 2:
        raise ValueError("Cross-fit needs at least two folds")
    folds = [[] for _ in range(k)]
    for index, row in enumerate(rows):
        folds[bucket(row["group"], salt, k)].append(index)
    if any(not fold for fold in folds):
        raise ValueError("Empty cross-fit fold")
    groups = [{rows[index]["group"] for index in fold} for fold in folds]
    seen = set()
    for group_set in groups:
        if seen & group_set:
            raise ValueError("Cross-fit group appears in multiple holdouts")
        seen |= group_set
    if seen != {row["group"] for row in rows}:
        raise ValueError("Cross-fit holdouts do not cover all groups")
    return folds


def crossfit_oof(features, labels, data, folds, model="catboost", fitter=fit_predict):
    features = np.asarray(features)
    labels = np.asarray(labels)
    total = len(features)
    if len(labels) != total:
        raise ValueError("Cross-fit feature and label counts differ")
    if not folds:
        raise ValueError("Cross-fit folds are empty")
    candidate_folds = [candidate_indices(data, fold) for fold in folds]
    assigned = set()
    for fold in candidate_folds:
        if not fold:
            raise ValueError("Cross-fit holdout has no candidates")
        for index in fold:
            if index in assigned:
                raise ValueError("Cross-fit candidate appears in multiple holdouts")
            assigned.add(index)
    if assigned != set(range(total)):
        raise ValueError("Cross-fit holdouts do not cover all candidates")
    group_folds = [
        {data.rows[index]["group"] for index in fold}
        for fold in folds
    ]
    oof = [None] * total
    models = []
    for fold, holdout in enumerate(candidate_folds):
        fit_indices = [
            index for other, rows in enumerate(candidate_folds) if other != fold for index in rows
        ]
        if not fit_indices:
            raise ValueError("Cross-fit fold has no training candidates")
        fit_groups = {
            data.rows[index]["group"] for other, rows in enumerate(folds)
            if other != fold for index in rows
        }
        if fit_groups & group_folds[fold]:
            raise ValueError("Cross-fit training and holdout groups overlap")
        estimator, scores = fitter(
            model, features[fit_indices], labels[fit_indices], features[holdout])
        values = check_scores(scores, len(holdout), f"cross-fit holdout {fold}")
        for index, value in zip(holdout, values):
            oof[index] = value
        models.append(estimator)
    if any(value is None for value in oof):
        raise ValueError("Cross-fit OOF scores are incomplete")
    return oof, models


def shift_diagnostic(in_sample, oof):
    in_sample = np.asarray(in_sample, dtype=np.float64)
    oof = np.asarray(oof, dtype=np.float64)
    if in_sample.size == 0 or oof.size == 0:
        raise ValueError("Score shift needs non-empty scores")
    return {
        "oof_mean": float(oof.mean()), "in_sample_mean": float(in_sample.mean()),
        "mean_shift": float(in_sample.mean() - oof.mean()),
        "oof_std": float(oof.std()), "in_sample_std": float(in_sample.std()),
    }


def crossfit_calibration(features, labels, data, evaluation_features, evaluation_data,
                         model="catboost", fitter=fit_predict):
    folds = row_folds(data.rows)
    oof, models = crossfit_oof(features, labels, data, folds, model=model, fitter=fitter)
    thresholds = tune_thresholds(as_best(make_records(data, oof)))
    estimator, evaluation_scores = fitter(
        model, features, labels, evaluation_features)
    in_sample_scores = score_estimator(estimator, features)
    records = make_records(evaluation_data, evaluation_scores)
    texts, _ = apply_policy(records, None, thresholds)
    return {
        "row_folds": folds, "oof_scores": oof, "models": models,
        "thresholds": thresholds, "in_sample_scores": in_sample_scores,
        "evaluation_scores": evaluation_scores, "records": records, "texts": texts,
        "estimator": estimator, "diagnostic": shift_diagnostic(in_sample_scores, oof),
    }


def save_model(path, estimator):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as stream:
        pickle.dump(estimator, stream)
    return digest(path)


def check_model_hash(path, expected):
    if digest(path) != expected:
        raise ValueError("Frozen cross-fit model changed")
