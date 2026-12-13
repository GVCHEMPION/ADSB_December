import numpy as np

from baseline import tune_thresholds
from boosting_trial import (
    candidate_indices, candidate_labels, check_scores, fit_predict, slice_data, take_rows,
)
from cb_crossfit import crossfit_oof, row_folds
from refusal import fit_rejector, make_records, reject_scores
from round2 import as_best


K = 2
SALT = "chain-cb-inner-v1:"
SEED = 731
MODEL = "catboost"


def positive_count(labels, indices):
    return sum(int(labels[index]) for index in indices)


def record_label_counts(records):
    training = [record for record in records if record["text"] != "NONE"]
    positive = sum(
        1 for record in training
        if record["target"] == record["text"] and record["target"] != "NONE")
    return {
        "rows": len(records), "training": len(training), "positive": positive,
        "negative": len(training) - positive, "none": len(records) - len(training),
    }


def holdout_folds(rows):
    return row_folds(rows, k=K, salt=SALT)


def complement_rows(total, holdout_rows):
    holdout = set(holdout_rows)
    if len(holdout) != len(holdout_rows):
        raise ValueError("Chain head holdout rows repeat")
    rows = [index for index in range(total) if index not in holdout]
    if not rows:
        raise ValueError("Chain head holdout leaves no training rows")
    return rows


def check_holdout_partition(calibration, holdout_rows):
    flat = sorted(index for rows in holdout_rows for index in rows)
    if flat != list(range(len(calibration.rows))):
        raise ValueError("Chain head holdouts must cover every row exactly once")
    groups = [{calibration.rows[index]["group"] for index in rows} for rows in holdout_rows]
    seen = set()
    for group_set in groups:
        if seen & group_set:
            raise ValueError("Chain head holdout groups overlap")
        seen |= group_set
    if seen != {row["group"] for row in calibration.rows}:
        raise ValueError("Chain head holdout groups do not cover all rows")


def check_holdout_exclusion(calibration, holdout_rows, training_data):
    holdout_groups = {calibration.rows[index]["group"] for index in holdout_rows}
    training_groups = {row["group"] for row in training_data.rows}
    if holdout_groups & training_groups:
        raise ValueError("Chain inner training contains a head holdout group")
    if len(training_data.rows) != len(calibration.rows) - len(holdout_rows):
        raise ValueError("Chain inner training row count differs")


def check_inner_group_split(training_data, folds):
    groups = [{training_data.rows[index]["group"] for index in fold} for fold in folds]
    seen = set()
    for group_set in groups:
        if seen & group_set:
            raise ValueError("Chain inner fold groups overlap")
        seen |= group_set
    if seen != {row["group"] for row in training_data.rows}:
        raise ValueError("Chain inner folds do not cover all training groups")


def inner_crossfit(features, calibration, holdout_rows, model=MODEL, fitter=fit_predict):
    training_rows = complement_rows(len(calibration.rows), holdout_rows)
    training_data = slice_data(calibration, training_rows)
    check_holdout_exclusion(calibration, holdout_rows, training_data)
    training_features = take_rows(np.asarray(features), calibration, training_rows)
    labels = candidate_labels(training_data)
    folds = holdout_folds(training_data.rows)
    oof, models = crossfit_oof(
        training_features, labels, training_data, folds, model=model, fitter=fitter)
    check_inner_group_split(training_data, folds)
    return {
        "training_rows": training_rows, "data": training_data,
        "features": training_features, "labels": labels, "folds": folds,
        "oof": oof, "models": models,
    }


def head_records(training_data, oof):
    records = make_records(training_data, oof)
    if len(records) != len(training_data.rows):
        raise ValueError("Chain head training records are not row aligned")
    return records


def holdout_records(calibration, holdout_rows, a_oof):
    if len(a_oof) != len(calibration.candidates):
        raise ValueError("Chain A out-of-fold score count differs")
    holdout_data = slice_data(calibration, holdout_rows)
    indices = candidate_indices(calibration, holdout_rows)
    scores = [a_oof[index] for index in indices]
    records = make_records(holdout_data, scores)
    if len(records) != len(holdout_rows):
        raise ValueError("Chain holdout records are not row aligned")
    return holdout_data, records, scores


def assemble_row_probabilities(total_rows, parts):
    probabilities = [None] * total_rows
    for part in parts:
        rows = part["rows"]
        values = part["probabilities"]
        if len(rows) != len(values):
            raise ValueError("Chain holdout row and probability counts differ")
        for row, value in zip(rows, values):
            if row < 0 or row >= total_rows:
                raise ValueError("Chain holdout row is out of range")
            if probabilities[row] is not None:
                raise ValueError("Chain holdout row is assigned more than once")
            probabilities[row] = float(value)
    if any(value is None for value in probabilities):
        raise ValueError("Chain row probabilities are incomplete")
    return probabilities


def chain_thresholds(frame_records, row_probabilities):
    return tune_thresholds(as_best(frame_records, row_probabilities))


def final_head(calibration, a_oof, seed=SEED, fitter=fit_rejector):
    if len(a_oof) != len(calibration.candidates):
        raise ValueError("Chain final A out-of-fold score count differs")
    records = make_records(calibration, a_oof)
    return records, fitter(records, seed=seed)


def chain_fold(calibration, features, a_oof, holdout_rows, seed=SEED, model=MODEL,
               inner_fitter=fit_predict, head_fitter=fit_rejector, scorer=reject_scores):
    if len(a_oof) != len(calibration.candidates):
        raise ValueError("Chain A out-of-fold score count differs")
    check_holdout_partition(calibration, holdout_rows)
    frame = make_records(calibration, a_oof)
    parts = []
    details = []
    for number, rows in enumerate(holdout_rows):
        inner = inner_crossfit(
            features, calibration, rows, model=model, fitter=inner_fitter)
        training_records = head_records(inner["data"], inner["oof"])
        head = head_fitter(training_records, seed=seed)
        holdout_data, records, scores = holdout_records(calibration, rows, a_oof)
        expected = [frame[index] for index in rows]
        if records != expected:
            raise ValueError("Chain holdout records differ from the shared A out-of-fold frame")
        probabilities = check_scores(
            scorer(head, records), len(records), f"chain head holdout {number}")
        parts.append({"rows": rows, "probabilities": probabilities})
        details.append({
            "index": number, "holdout_rows": rows,
            "training_rows": inner["training_rows"],
            "holdout_candidates": candidate_indices(calibration, rows),
            "training_candidates": candidate_indices(calibration, inner["training_rows"]),
            "folds": inner["folds"], "oof": inner["oof"], "models": inner["models"],
            "head": head, "training_records": training_records,
            "holdout_records": records, "holdout_scores": scores,
            "holdout_probabilities": probabilities,
            "labels": record_label_counts(training_records),
        })
    row_probabilities = assemble_row_probabilities(len(calibration.rows), parts)
    thresholds = chain_thresholds(frame, row_probabilities)
    frame_records, full_head = final_head(calibration, a_oof, seed=seed, fitter=head_fitter)
    return {
        "frame": frame_records, "row_probabilities": row_probabilities,
        "thresholds": thresholds, "details": details, "full_head": full_head,
    }
