import hashlib
import importlib.metadata
import json
import math
import pickle
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from baseline import Encoded, VERTICALS, clean_train, load_rows, tune_thresholds
from fusion import blend_scores
from fusion_trial import check_sources
from refusal import make_records
from round2 import apply_policy, as_best, digest, metrics, outer_split, paired_interval, predictions
from structural_features import (
    NUMERIC_KEYS, SEMANTIC_DIM, STACK_DIM, STACK_KEYS, STRUCTURAL_DIM, matrix,
)


OUTPUT = Path("artifacts/boosting")
FUSION = Path("artifacts/fusion")
ROUND2 = Path("artifacts/round2")
FOLDS = 5
SEED = 2841
SPLIT_SALT = "boosting-calfit-v1:"
CONFIDENCE = 99
REPETITIONS = 5000
HISTORICAL_CV = "0.8179066987"
MODELS = ("catboost", "lightgbm", "xgboost")
FEATURE_SETS = ("structural", "stacked")
CONFIGS = tuple(f"{model}_{features}" for model in MODELS for features in FEATURE_SETS)
SOURCE_FILES = (
    "baseline.py", "candidates.py", "semantic_features.py", "refusal.py", "round2.py",
    "fusion.py", "fusion_trial.py", "encoder.py", "encoder_trial.py",
    "structural_features.py", "boosting_trial.py",
)
PARAMS = {
    "catboost": {
        "iterations": 300, "depth": 4, "learning_rate": 0.05, "loss_function": "Logloss",
        "random_seed": SEED, "thread_count": 4, "verbose": False, "allow_writing_files": False,
    },
    "lightgbm": {
        "n_estimators": 300, "num_leaves": 15, "learning_rate": 0.05, "random_state": SEED,
        "n_jobs": 4, "verbosity": -1, "deterministic": True, "force_col_wise": True,
    },
    "xgboost": {
        "objective": "binary:logistic", "n_estimators": 300, "max_depth": 4,
        "learning_rate": 0.05, "tree_method": "hist", "random_state": SEED, "n_jobs": 4,
    },
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def source_hashes():
    return {name: digest(name) for name in SOURCE_FILES}


def environment_versions():
    result = {"python": ".".join(map(str, __import__("sys").version_info[:3]))}
    for name in ("catboost", "lightgbm", "xgboost", "scikit-learn", "numpy"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "missing"
    return result


def load_score_cache():
    cache = {}
    for fold in range(FOLDS):
        path = FUSION / f"fold_{fold}/score_vectors.json"
        payload = read_json(path)
        expected = {"calibration_base", "calibration_encoder", "evaluation_base", "evaluation_encoder"}
        if set(payload) != expected:
            raise ValueError(f"Unexpected score vector keys in {path}")
        cache[fold] = payload
    return cache


def load_context():
    plan = read_json(FUSION / "plan.json")
    check_sources(plan)
    rows, cleaning = clean_train(load_rows("train.csv"), load_rows("val.csv"))
    return {
        "fusion_plan": plan, "rows": rows, "cleaning": cleaning,
        "report": read_json(FUSION / "report.json"),
        "historical": read_json(FUSION / "outer_predictions.json"),
        "cache": load_score_cache(),
    }


def check_scores(scores, expected, label):
    if not isinstance(scores, (list, tuple)):
        raise ValueError(f"{label} scores must be a sequence")
    if len(scores) != expected:
        raise ValueError(f"{label} score count does not match candidate count")
    result = []
    for value in scores:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{label} score is not numeric")
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError(f"{label} score must be finite and within [0, 1]")
        result.append(number)
    return result


def candidate_indices(data, row_indices):
    result = []
    for index in row_indices:
        start, end = data.row_ranges[index]
        result.extend(range(start, end))
    return result


def take_rows(values, data, row_indices):
    indices = candidate_indices(data, row_indices)
    if not indices:
        return np.empty((0, values.shape[1]), dtype=values.dtype)
    return values[indices]


def slice_data(data, row_indices):
    rows = []
    candidates = []
    ranges = []
    for index in row_indices:
        rows.append(data.rows[index])
        start, end = data.row_ranges[index]
        offset = len(candidates)
        candidates.extend(data.candidates[start:end])
        ranges.append((offset, len(candidates)))
    return SimpleNamespace(rows=rows, candidates=candidates, row_ranges=ranges)


def candidate_labels(data):
    labels = []
    for row, (start, end) in zip(data.rows, data.row_ranges):
        for candidate in data.candidates[start:end]:
            labels.append(1 if candidate.text == row.get("target", "NONE") else 0)
    return np.asarray(labels, dtype=np.int8)


def candidate_signature(data):
    payload = []
    for row, (start, end) in zip(data.rows, data.row_ranges):
        for candidate in data.candidates[start:end]:
            payload.append([row["chat_id"], candidate.message, candidate.start, candidate.end,
                            candidate.text, candidate.amount])
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()


def verify_spans(data):
    for row, (start, end) in zip(data.rows, data.row_ranges):
        for candidate in data.candidates[start:end]:
            message = row["messages"][candidate.message]
            if message.get("side") is not False:
                raise ValueError("Candidate does not come from a buyer message")
            if message["text"][candidate.start:candidate.end] != candidate.text:
                raise ValueError("Candidate is not the original buyer source slice")


def verify_records(actual, path, label):
    expected = read_json(path)
    if actual != expected:
        raise ValueError(f"Reconstructed {label} records differ from cached records")


def split_calibration(rows, salt=SPLIT_SALT):
    fit = []
    tune = []
    for index, row in enumerate(rows):
        bucket = int(hashlib.sha256((salt + row["group"]).encode()).hexdigest()[:12], 16) % 2
        (fit if bucket == 0 else tune).append(index)
    fit_groups = {rows[index]["group"] for index in fit}
    tune_groups = {rows[index]["group"] for index in tune}
    if not fit or not tune:
        raise ValueError("Empty calibration booster split")
    if fit_groups & tune_groups:
        raise ValueError("Calibration booster split groups overlap")
    if fit_groups | tune_groups != {row["group"] for row in rows}:
        raise ValueError("Calibration booster split does not cover all groups")
    return fit, tune


def assert_partition(parts):
    names = tuple(parts)
    sets = {name: {row["group"] for row in parts[name]} for name in names}
    for index, name in enumerate(names):
        if not sets[name]:
            raise ValueError(f"Empty {name} partition")
        for other in names[:index]:
            if sets[name] & sets[other]:
                raise ValueError("Outer partition groups overlap")


def historical_reproduction(context):
    pooled = []
    historical_predictions = []
    matched_predictions = []
    fold_thresholds = []
    matched_thresholds = []
    for fold in range(FOLDS):
        parts = outer_split(context["rows"], fold)
        assert_partition(parts)
        calibration = Encoded(parts["calibration"])
        evaluation = Encoded(parts["evaluation"])
        verify_spans(calibration)
        verify_spans(evaluation)
        cached = context["cache"][fold]
        calibration_base = check_scores(cached["calibration_base"], len(calibration.candidates),
                                        f"fold {fold} calibration baseline")
        calibration_encoder = check_scores(cached["calibration_encoder"], len(calibration.candidates),
                                           f"fold {fold} calibration encoder")
        evaluation_base = check_scores(cached["evaluation_base"], len(evaluation.candidates),
                                       f"fold {fold} evaluation baseline")
        evaluation_encoder = check_scores(cached["evaluation_encoder"], len(evaluation.candidates),
                                          f"fold {fold} evaluation encoder")
        verify_records(make_records(calibration, calibration_base),
                       ROUND2 / f"fold_{fold}/base/calibration.json", "calibration baseline")
        verify_records(make_records(evaluation, evaluation_base),
                       ROUND2 / f"fold_{fold}/base/evaluation.json", "evaluation baseline")
        calibration_blend = blend_scores(calibration_base, calibration_encoder, "probability")
        evaluation_blend = blend_scores(evaluation_base, evaluation_encoder, "probability")
        calibration_records = make_records(calibration, calibration_blend)
        thresholds = tune_thresholds(as_best(calibration_records))
        saved = context["report"]["folds"][fold]["variants"]["probability_all"]["thresholds"]
        if thresholds != saved:
            raise ValueError("Historical full-calibration thresholds differ")
        evaluation_records = make_records(evaluation, evaluation_blend)
        texts, _ = apply_policy(evaluation_records, None, thresholds)
        start = len(pooled)
        stop = start + len(evaluation.rows)
        expected_texts = context["historical"]["predictions"]["probability_all"][start:stop]
        if texts != expected_texts:
            raise ValueError("Historical predictions differ")
        expected_rows = context["historical"]["records"][start:stop]
        keys = ("chat_id", "group", "vertical", "target")
        for record, expected in zip(evaluation_records, expected_rows):
            if {key: record[key] for key in keys} != expected:
                raise ValueError("Historical record metadata or row order differs")
        fold_metric = metrics(evaluation_records, texts)
        if fold_metric != context["report"]["folds"][fold]["variants"]["probability_all"]["metrics"]:
            raise ValueError("Historical fold metrics differ")
        fit_rows, tune_rows = split_calibration(parts["calibration"])
        tune_data = slice_data(calibration, tune_rows)
        tune_indices = candidate_indices(calibration, tune_rows)
        tune_scores = [calibration_blend[index] for index in tune_indices]
        tune_thresholds_value = tune_thresholds(as_best(make_records(tune_data, tune_scores)))
        matched_texts, _ = apply_policy(evaluation_records, None, tune_thresholds_value)
        pooled.extend(evaluation_records)
        historical_predictions.extend(texts)
        matched_predictions.extend(matched_texts)
        fold_thresholds.append(thresholds)
        matched_thresholds.append(tune_thresholds_value)
    result = metrics(pooled, historical_predictions)
    saved = context["report"]["results"]["probability_all"]["metrics"]
    if result != saved:
        raise ValueError("Historical aggregate metrics differ")
    if f"{result['macro_f1']:.10f}" != HISTORICAL_CV:
        raise ValueError("Historical CV macro-F1 differs")
    if [row["chat_id"] for row in pooled] != [row["chat_id"] for row in context["historical"]["records"]]:
        raise ValueError("Historical row order differs")
    return {
        "records": pooled, "predictions": historical_predictions, "metrics": result,
        "matched_predictions": matched_predictions, "matched_metrics": metrics(pooled, matched_predictions),
        "fold_thresholds": fold_thresholds, "matched_thresholds": matched_thresholds,
    }


class ConstantClassifier:
    def __init__(self, value):
        self.value = float(value)

    def fit(self, features, labels):
        return self

    def predict_proba(self, features):
        count = len(features)
        return np.column_stack([np.full(count, 1.0 - self.value), np.full(count, self.value)])


def make_estimator(name):
    if name == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(**PARAMS["catboost"])
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**PARAMS["lightgbm"])
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(**PARAMS["xgboost"])
    raise ValueError(f"Unknown booster: {name}")


def score_estimator(estimator, features):
    if len(features) == 0:
        raise ValueError("Cannot score an empty candidate matrix")
    probabilities = estimator.predict_proba(features)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError("Classifier did not return two-class probabilities")
    scores = [float(value) for value in probabilities[:, 1]]
    for score in scores:
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("Classifier returned an invalid probability")
    return scores


def fit_predict(name, fit_features, fit_labels, predict_features):
    if len(fit_features) == 0 or len(fit_labels) == 0:
        raise ValueError("Empty training candidate rows")
    if len(fit_features) != len(fit_labels):
        raise ValueError("Training feature and label counts differ")
    classes = np.unique(fit_labels)
    if len(classes) < 2:
        estimator = ConstantClassifier(float(classes[0]))
    else:
        estimator = make_estimator(name)
        estimator.fit(fit_features, fit_labels)
    return estimator, score_estimator(estimator, predict_features)


def fit_config(model, fit_matrix, labels, tune_matrix, tune_data, evaluation_matrix, evaluation_data):
    estimator, tune_scores = fit_predict(model, fit_matrix, labels, tune_matrix)
    threshold = tune_thresholds(as_best(make_records(tune_data, tune_scores)))
    scores = score_estimator(estimator, evaluation_matrix)
    records = make_records(evaluation_data, scores)
    texts = predictions(records, scores, threshold)
    return estimator, threshold, scores, records, texts


def train_fold(context, fold, output=OUTPUT):
    parts = outer_split(context["rows"], fold)
    assert_partition(parts)
    calibration = Encoded(parts["calibration"])
    evaluation = Encoded(parts["evaluation"])
    verify_spans(calibration)
    verify_spans(evaluation)
    if not calibration.candidates or not evaluation.candidates:
        raise ValueError("Outer fold has no candidates")
    cached = context["cache"][fold]
    calibration_base = check_scores(cached["calibration_base"], len(calibration.candidates),
                                    f"fold {fold} calibration baseline")
    calibration_encoder = check_scores(cached["calibration_encoder"], len(calibration.candidates),
                                       f"fold {fold} calibration encoder")
    evaluation_base = check_scores(cached["evaluation_base"], len(evaluation.candidates),
                                   f"fold {fold} evaluation baseline")
    evaluation_encoder = check_scores(cached["evaluation_encoder"], len(evaluation.candidates),
                                      f"fold {fold} evaluation encoder")
    fit_rows, tune_rows = split_calibration(parts["calibration"])
    fit_data = slice_data(calibration, fit_rows)
    tune_data = slice_data(calibration, tune_rows)
    if not fit_data.candidates or not tune_data.candidates:
        raise ValueError("Calibration split has no candidates")
    fit_groups = {row["group"] for row in fit_data.rows}
    tune_groups = {row["group"] for row in tune_data.rows}
    evaluation_groups = {row["group"] for row in evaluation.rows}
    if fit_groups & tune_groups or fit_groups & evaluation_groups or tune_groups & evaluation_groups:
        raise ValueError("Booster and evaluation groups overlap")
    labels = candidate_labels(fit_data)
    if len(labels) != len(fit_data.candidates):
        raise ValueError("Training labels are not aligned with candidates")
    calibration_structural = matrix(calibration)
    calibration_stacked = matrix(calibration, calibration_base, calibration_encoder, stacked=True)
    evaluation_structural = matrix(evaluation)
    evaluation_stacked = matrix(evaluation, evaluation_base, evaluation_encoder, stacked=True)
    folder = Path(output) / f"fold_{fold}"
    folder.mkdir(parents=True, exist_ok=True)
    thresholds = {}
    config_metrics = {}
    evaluation_scores = {}
    evaluation_texts = {}
    records = {}
    for model in MODELS:
        for features in FEATURE_SETS:
            config = f"{model}_{features}"
            full_calibration = calibration_structural if features == "structural" else calibration_stacked
            full_evaluation = evaluation_structural if features == "structural" else evaluation_stacked
            fit_matrix = take_rows(full_calibration, calibration, fit_rows)
            tune_matrix = take_rows(full_calibration, calibration, tune_rows)
            evaluation_matrix = take_rows(full_evaluation, evaluation, range(len(evaluation.rows)))
            estimator, threshold, scores, config_records, texts = fit_config(
                model, fit_matrix, labels, tune_matrix, tune_data, evaluation_matrix, evaluation)
            with open(folder / f"{config}.pkl", "wb") as stream:
                pickle.dump(estimator, stream)
            thresholds[config] = threshold
            evaluation_scores[config] = scores
            evaluation_texts[config] = texts
            records[config] = config_records
            config_metrics[config] = metrics(config_records, texts)
    report = {
        "fold": fold,
        "rows": {name: len(parts[name]) for name in ("fit", "calibration", "evaluation")},
        "split_rows": {"fit": len(fit_data.rows), "tune": len(tune_data.rows)},
        "train_candidates": len(fit_data.candidates),
        "train_positive_candidates": int(labels.sum()),
        "tune_candidates": len(tune_data.candidates),
        "evaluation_candidates": len(evaluation.candidates),
        "thresholds": thresholds,
        "historical_thresholds": context["report"]["folds"][fold]["variants"]["probability_all"]["thresholds"],
        "metrics": config_metrics,
        "candidate_signature": candidate_signature(evaluation),
        "calibration_candidate_signature": candidate_signature(calibration),
    }
    write_json(folder / "fold.json", report)
    write_json(folder / "fold_predictions.json", {
        "records": records[CONFIGS[0]], "scores": evaluation_scores, "texts": evaluation_texts,
    })
    return report, records[CONFIGS[0]], evaluation_texts


def freeze_state(context):
    cache = {str(FUSION / f"fold_{fold}/score_vectors.json"): digest(FUSION / f"fold_{fold}/score_vectors.json")
             for fold in range(FOLDS)}
    return {
        "source_sha256": source_hashes(),
        "data_sha256": {name: digest(name) for name in ("train.csv", "val.csv")},
        "cache_sha256": cache,
        "reference_sha256": {
            "artifacts/fusion/plan.json": digest("artifacts/fusion/plan.json"),
            "artifacts/fusion/report.json": digest("artifacts/fusion/report.json"),
            "artifacts/fusion/outer_predictions.json": digest("artifacts/fusion/outer_predictions.json"),
            "artifacts/round2/screen_report.json": digest("artifacts/round2/screen_report.json"),
        },
        "answer_sha256": {
            "answer.csv": digest("answer.csv"),
            "artifacts/submission_v1/answer.csv": digest("artifacts/submission_v1/answer.csv"),
            "artifacts/submission_v2/answer.csv": digest("artifacts/submission_v2/answer.csv"),
        },
    }


def check_state(state, context):
    if freeze_state(context) != state:
        raise ValueError("Frozen input or source state changed during boosting")
    check_sources(context["fusion_plan"])


def build_plan(context, historical, state):
    return {
        "protocol": "boosting-cv-v1",
        "folds": FOLDS,
        "seed": SEED,
        "split_salt": SPLIT_SALT,
        "models": list(MODELS),
        "feature_sets": list(FEATURE_SETS),
        "features": {
            "structural_keys": list(NUMERIC_KEYS),
            "stack_keys": list(STACK_KEYS),
            "semantic_dim": SEMANTIC_DIM,
            "structural_dim": STRUCTURAL_DIM,
            "stack_dim": STACK_DIM,
            "vertical_one_hot": list(VERTICALS),
        },
        "configs": list(CONFIGS),
        "params": PARAMS,
        "confidence": CONFIDENCE,
        "repetitions": REPETITIONS,
        "historical_cv": HISTORICAL_CV,
        "historical_metrics": historical["metrics"],
        "matched_metrics": historical["matched_metrics"],
        "environment": environment_versions(),
        "state": state,
        "cleaning": context["cleaning"],
        "cache_span_signatures": "not signed; reconstructed with make_records and cached records",
        "tokenized_alignment": "not re-tokenized; deterministic Encoded from hash-verified source",
        "phase": "cv_only",
    }


def prepare_output(output):
    output = Path(output)
    if (output / "report.json").exists():
        raise ValueError("Boosting experiment already completed")
    if (output / "plan.json").exists():
        raise ValueError("Boosting experiment already started")


def summarize(historical, records, prediction_sets):
    results = {}
    eligible = []
    for config, texts in prediction_sets.items():
        if len(texts) != len(records):
            raise ValueError("Prediction and record counts differ")
        result = metrics(records, texts)
        interval = paired_interval(records, historical["predictions"], texts,
                                   CONFIDENCE, REPETITIONS)
        matched_interval = paired_interval(records, historical["matched_predictions"], texts,
                                           CONFIDENCE, REPETITIONS)
        passed = interval["low"] > 0 and result["macro_f1"] > historical["metrics"]["macro_f1"]
        results[config] = {
            "metrics": result, "interval": interval, "matched_interval": matched_interval,
            "macro_delta": result["macro_f1"] - historical["metrics"]["macro_f1"],
            "matched_macro_delta": result["macro_f1"] - historical["matched_metrics"]["macro_f1"],
            "eligible": bool(passed),
        }
        if passed:
            eligible.append(config)
    winner = max(eligible, key=lambda name: results[name]["metrics"]["macro_f1"]) if eligible else None
    return results, winner


def main(output=OUTPUT):
    prepare_output(output)
    started = time.monotonic()
    context = load_context()
    historical = historical_reproduction(context)
    state = freeze_state(context)
    plan = build_plan(context, historical, state)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "plan.json", plan)
    fold_reports = []
    records = []
    prediction_sets = {config: [] for config in CONFIGS}
    for fold in range(FOLDS):
        report, fold_records, texts = train_fold(context, fold, output)
        fold_reports.append(report)
        records.extend(fold_records)
        for config in CONFIGS:
            prediction_sets[config].extend(texts[config])
    check_state(state, context)
    results, winner = summarize(historical, records, prediction_sets)
    report = {
        "plan": plan,
        "historical": {
            "metrics": historical["metrics"], "predictions": historical["predictions"],
            "matched_metrics": historical["matched_metrics"],
            "matched_predictions": historical["matched_predictions"],
            "fold_thresholds": historical["fold_thresholds"],
            "matched_thresholds": historical["matched_thresholds"],
        },
        "folds": fold_reports,
        "records": records,
        "predictions": prediction_sets,
        "results": results,
        "winner": winner,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    check_state(state, context)
    write_json(output / "outer_predictions.json", {
        "records": records, "historical": historical["predictions"],
        "matched": historical["matched_predictions"], "predictions": prediction_sets,
    })
    write_json(output / "report.json", report)
    print(json.dumps({"winner": winner, "results": results, "elapsed_seconds": report["elapsed_seconds"]}),
          flush=True)


if __name__ == "__main__":
    main()
