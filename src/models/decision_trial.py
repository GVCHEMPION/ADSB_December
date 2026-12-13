import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from baseline import VERTICALS, Encoded, tune_thresholds
from boosting_trial import (
    CONFIDENCE, FOLDS, REPETITIONS, assert_partition, candidate_indices, candidate_labels,
    candidate_signature, check_scores, environment_versions, load_context, read_json, slice_data,
    split_calibration, verify_spans,
)
from cb_crossfit_trial import (
    MAX_CATEGORY_DROP, MIN_FOLD_IMPROVEMENTS, V3_CV_MACRO, check_pooled_alignment,
    cv_state as core_cv_state, load_v3_control,
)
from llm_rewriting import load_annotations
from llm_rewriting_trial import check_llm_rewrite_state
from llm_stack_trial import group_hash, load_llm_cache, verify_llm_reference
from refusal import N_FEATURES, fit_rejector, make_records, reject_scores
from round2 import as_best, bucket, digest, metrics, outer_split, paired_interval, predictions
from timeline_trial import exclusive_write


OUTPUT = Path("artifacts/decision_head")
STACK = Path("artifacts/llm_stack")
LLM_CV = Path("artifacts/llm_rewriting_cv")
GENERATION = Path("artifacts/llm_rewriting")
V3_AUDIT = STACK / "audit.json"
WINNER = "catboost"
VARIANT = "catboost_decision_head"
PROTOCOL = "decision-head-cv-v1"
K = 3
SALT = "decision-head-v1:"
SEED = 731
DECISION_SOURCES = ("decision_trial.py", "test_decision_trial.py")
PLAN_KEYS = (
    "protocol", "phase", "variant", "k", "salt", "seed", "folds", "model", "head", "gate",
    "control", "features", "annotations", "state", "environment", "cleaning", "limitations",
)
REPORT_KEYS = (
    "protocol", "phase", "complete", "passed", "winner", "variant", "gates", "metrics",
    "control", "interval", "fold_improvements", "category_deltas", "folds", "limitations",
    "elapsed_seconds", "state_sha256",
)
LIMITATIONS = (
    "One decision-head variant only; no feature, loss, seed, or parameter search is used.",
    "The head learns only from raw CatBoost tune-split probabilities; CatBoost itself is frozen.",
    "Head thresholds come from head cross-fit probabilities inside the tune split only.",
    "Saved v3 CatBoost thresholds are never read into head features, labels, or decisions.",
    "The 99% interval is a per-comparison paired group interval, not a familywise guarantee.",
    "Only CV is run in this phase; final fit, validation, and submission are separate guarded stages.",
)


def digest_map(payload):
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def source_hashes():
    return {path: digest(path) for path in DECISION_SOURCES}


def reference_hashes():
    result = {}
    for fold in range(FOLDS):
        folder = STACK / f"fold_{fold}"
        for name in (
            "score_vectors.json", "split.json", "fold.json", "fold_predictions.json",
            "catboost.pkl",
        ):
            result[str(folder / name)] = digest(folder / name)
    return result


def cv_state(context, reference_plan):
    state = core_cv_state(context, reference_plan)
    state["decision_source_sha256"] = source_hashes()
    state["decision_reference_sha256"] = reference_hashes()
    return state


def check_cv_state(state, context, reference_plan):
    if cv_state(context, reference_plan) != state:
        raise ValueError("Frozen decision-head input or source state changed")


def prepare_cv(cv_root):
    cv_root = Path(cv_root)
    if (cv_root / "report.json").exists():
        raise ValueError("Decision-head CV already completed")
    if (cv_root / "plan.json").exists():
        raise ValueError("Decision-head CV already started")
    if (cv_root / "fold_0").exists():
        raise ValueError("Decision-head CV folds already exist")
    cv_root.mkdir(parents=True, exist_ok=True)


def load_catboost_scores(payload, fold, tune_count, evaluation_count):
    if set(payload) != {"tune", "evaluation", "thresholds"}:
        raise ValueError(f"Unexpected CatBoost score vector keys in fold {fold}")
    tune = check_scores(payload["tune"], tune_count, f"fold {fold} catboost tune")
    evaluation = check_scores(
        payload["evaluation"], evaluation_count, f"fold {fold} catboost evaluation")
    return tune, evaluation


def head_folds(records, k=K, salt=SALT):
    records = list(records)
    if k < 2:
        raise ValueError("Decision head cross-fit needs at least two folds")
    folds = [[] for _ in range(k)]
    for index, record in enumerate(records):
        folds[bucket(record["group"], salt, k)].append(index)
    if any(not fold for fold in folds):
        raise ValueError("Empty decision head cross-fit fold")
    groups = [{records[index]["group"] for index in fold} for fold in folds]
    seen = set()
    for group_set in groups:
        if seen & group_set:
            raise ValueError("Decision head group appears in multiple holdouts")
        seen |= group_set
    if seen != {record["group"] for record in records}:
        raise ValueError("Decision head holdouts do not cover all groups")
    return folds


def head_label_counts(records):
    training = [record for record in records if record["text"] != "NONE"]
    if any("target" not in record for record in training):
        raise ValueError("Training records need targets")
    positive = sum(
        record["target"] == record["text"] and record["target"] != "NONE"
        for record in training)
    return {
        "rows": len(records), "training": len(training), "positive": positive,
        "negative": len(training) - positive, "none": len(records) - len(training),
    }


def oof_head(records, folds, fitter=fit_rejector, scorer=reject_scores):
    records = list(records)
    assigned = sorted(index for fold in folds for index in fold)
    if assigned != list(range(len(records))):
        raise ValueError("Decision head holdouts do not cover every row exactly once")
    group_sets = [{records[index]["group"] for index in fold} for fold in folds]
    seen = set()
    for group_set in group_sets:
        if seen & group_set:
            raise ValueError("Decision head groups overlap")
        seen |= group_set
    if seen != {record["group"] for record in records}:
        raise ValueError("Decision head holdouts do not cover all groups")
    probabilities = [None] * len(records)
    models = []
    for fold, holdout in enumerate(folds):
        holdout_set = set(holdout)
        train = [record for index, record in enumerate(records) if index not in holdout_set]
        if not train:
            raise ValueError("Decision head fold has no training rows")
        model = fitter(train, seed=SEED)
        values = check_scores(
            scorer(model, [records[index] for index in holdout]), len(holdout),
            f"decision head holdout {fold}")
        for index, value in zip(holdout, values):
            probabilities[index] = value
        models.append(model)
    if any(value is None for value in probabilities):
        raise ValueError("Decision head OOF scores are incomplete")
    return probabilities, models


def head_thresholds(records, probabilities):
    return tune_thresholds(as_best(records, probabilities))


def decision_texts(records, probabilities, thresholds):
    texts = predictions(records, probabilities, thresholds)
    for record, text in zip(records, texts):
        if text not in (record["text"], "NONE"):
            raise ValueError("Decision changed the best candidate")
    return texts


def confusion_counts(result):
    return {
        vertical: {key: int(result[vertical][key]) for key in ("T", "P", "C")}
        for vertical in VERTICALS
    }


def positive_count(labels, indices):
    return sum(int(labels[index]) for index in indices)


def check_split_source(calibration, evaluation, split, fold):
    fit_rows, tune_rows = split_calibration(calibration.rows)
    fit_indices = candidate_indices(calibration, fit_rows)
    tune_indices = candidate_indices(calibration, tune_rows)
    fit_groups = {calibration.rows[index]["group"] for index in fit_rows}
    tune_groups = {calibration.rows[index]["group"] for index in tune_rows}
    if fit_groups & tune_groups:
        raise ValueError(f"Fold {fold} CatBoost fit and tune groups overlap")
    expected = {
        "fit_rows": fit_rows,
        "tune_rows": tune_rows,
        "fit_candidate_indices": fit_indices,
        "tune_candidate_indices": tune_indices,
        "fit_groups_sha256": group_hash([calibration.rows[index] for index in fit_rows]),
        "tune_groups_sha256": group_hash([calibration.rows[index] for index in tune_rows]),
        "fit_group_count": len(fit_groups),
        "tune_group_count": len(tune_groups),
        "fit_candidates": len(fit_indices),
        "tune_candidates": len(tune_indices),
        "calibration_candidate_signature": candidate_signature(calibration),
        "evaluation_candidate_signature": candidate_signature(evaluation),
    }
    labels = candidate_labels(calibration)
    positive = positive_count(labels, fit_indices)
    expected["fit_positive_candidates"] = positive
    expected["fit_labels"] = {
        "positive": positive, "negative": len(fit_indices) - positive,
    }
    for key, value in expected.items():
        if split.get(key) != value:
            raise ValueError(f"Fold {fold} CatBoost split field {key} differs")
    return {
        "fit_rows": fit_rows, "tune_rows": tune_rows, "fit_indices": fit_indices,
        "tune_indices": tune_indices, "fit_group_count": len(fit_groups),
        "tune_group_count": len(tune_groups),
        "tune_groups_sha256": expected["tune_groups_sha256"],
        "calibration_candidate_signature": expected["calibration_candidate_signature"],
        "evaluation_candidate_signature": expected["evaluation_candidate_signature"],
    }


def check_fold_metadata(fold, calibration, evaluation, info, metadata, fit_count):
    if metadata.get("fold") != fold:
        raise ValueError(f"Fold {fold} metadata number differs")
    rows = metadata.get("rows", {})
    expected_rows = {
        "fit": fit_count, "calibration": len(calibration.rows),
        "evaluation": len(evaluation.rows),
    }
    for name, value in expected_rows.items():
        if rows.get(name) != value:
            raise ValueError(f"Fold {fold} metadata {name} rows differ")
    split_rows = metadata.get("split_rows", {})
    if split_rows.get("fit") != len(info["fit_rows"]):
        raise ValueError(f"Fold {fold} metadata fit rows differ")
    if split_rows.get("tune") != len(info["tune_rows"]):
        raise ValueError(f"Fold {fold} metadata tune rows differ")
    split_groups = metadata.get("split_groups", {})
    if split_groups.get("fit") != info["fit_group_count"]:
        raise ValueError(f"Fold {fold} metadata fit groups differ")
    if split_groups.get("tune") != info["tune_group_count"]:
        raise ValueError(f"Fold {fold} metadata tune groups differ")
    split_candidates = metadata.get("split_candidates", {})
    expected_candidates = {
        "fit": len(info["fit_indices"]), "tune": len(info["tune_indices"]),
        "evaluation": len(evaluation.candidates),
    }
    for name, value in expected_candidates.items():
        if split_candidates.get(name) != value:
            raise ValueError(f"Fold {fold} metadata {name} candidates differ")
    if metadata.get("candidate_signatures") != {
        "calibration": info["calibration_candidate_signature"],
        "evaluation": info["evaluation_candidate_signature"],
    }:
        raise ValueError(f"Fold {fold} metadata candidate signatures differ")


def check_model_provenance(fold, audit, stack=STACK):
    matches = [
        value for key, value in audit.get("saved_models", {}).items()
        if key.replace("\\", "/").endswith(f"llm_stack/fold_{fold}/catboost.pkl")
    ]
    if len(matches) != 1:
        raise ValueError(f"Fold {fold} CatBoost model audit entry differs")
    entry = matches[0]
    model_sha = digest(Path(stack) / f"fold_{fold}" / "catboost.pkl")
    if entry.get("sha256") != model_sha:
        raise ValueError(f"Fold {fold} CatBoost model hash differs")
    if entry.get("tune_and_eval_prediction_exact") is not True:
        raise ValueError(f"Fold {fold} CatBoost model prediction audit differs")
    fold_audits = audit.get("folds", [])
    if len(fold_audits) != FOLDS:
        raise ValueError("CatBoost audit fold count differs")
    fold_audit = fold_audits[fold]
    if fold_audit.get("fold") != fold:
        raise ValueError(f"Fold {fold} audit number differs")
    for key in (
        "groups_disjoint", "split_and_signatures_match", "thresholds_recomputed",
        "all_saved_boosters_reloaded_and_prediction_exact",
        "all_config_records_and_metrics_match",
    ):
        if fold_audit.get(key) is not True:
            raise ValueError(f"Fold {fold} audit field {key} differs")
    return model_sha


def save_head(path, model):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as stream:
        torch.save(model.state_dict(), stream)
    return digest(path)


def build_plan(context, control, state, annotation_count):
    return {
        "protocol": PROTOCOL, "phase": "cv_plan", "variant": VARIANT,
        "k": K, "salt": SALT, "seed": SEED, "folds": FOLDS, "model": WINNER,
        "head": {
            "module": "refusal.RejectionModel", "features": N_FEATURES,
            "normalization": "train-only mean and standard deviation",
            "loss": "binary_cross_entropy_with_logits",
            "optimizer": {"name": "AdamW", "lr": 0.03, "weight_decay": 0.1, "steps": 200},
            "labels": "best text equals gold text and gold is not NONE",
            "none_rows": "excluded from head fit and fixed to NONE with score zero",
            "thresholds": "head OOF probabilities only",
        },
        "gate": {
            "primary": f"99% paired group interval low > 0 and macro-F1 > v3 {V3_CV_MACRO}",
            "fold_improvements": "at least 3 of 5 outer fold macro-F1 deltas > 0",
            "category_drop": "no pooled category F1 drop greater than 0.02",
            "one_variant": True, "familywise_99_guarantee": False,
            "adaptive_series": False, "validation": "not read for new metrics",
        },
        "control": {
            "name": control["name"], "macro_f1": control["macro_f1"],
            "fold_metrics": control["fold_metrics"],
            "report_sha256": control["report_sha256"],
        },
        "features": {
            "input": "raw catboost tune and evaluation probabilities",
            "source": "artifacts/llm_stack/fold_*/score_vectors.json boosters.catboost",
            "split": "artifacts/llm_stack/fold_*/split.json tune_rows",
            "reference_thresholds_used": False,
        },
        "annotations": {"directory": str(GENERATION), "rows": annotation_count},
        "state": state, "environment": environment_versions(),
        "cleaning": context["cleaning"], "limitations": list(LIMITATIONS),
    }


def summarize(records, texts, control, folds):
    check_pooled_alignment(records, texts, control)
    result = metrics(records, texts)
    interval = paired_interval(
        records, control["texts"], texts, CONFIDENCE, REPETITIONS)
    macro_delta = result["macro_f1"] - control["macro_f1"]
    primary = bool(interval["low"] > 0 and macro_delta > 0)
    fold_deltas = [
        entry["metrics"]["macro_f1"] - entry["control"]["fold_metric"]["macro_f1"]
        for entry in folds
    ]
    improved = sum(delta > 0 for delta in fold_deltas)
    fold_ok = improved >= MIN_FOLD_IMPROVEMENTS
    category_deltas = {
        vertical: result[vertical]["f1"] - control["metrics"][vertical]["f1"]
        for vertical in VERTICALS
    }
    category_ok = all(delta >= -MAX_CATEGORY_DROP for delta in category_deltas.values())
    passed = primary and fold_ok and category_ok
    return {
        "passed": bool(passed), "winner": VARIANT if passed else None,
        "metrics": result, "interval": interval, "fold_improvements": improved,
        "category_deltas": category_deltas,
        "gates": {
            "primary_macro_interval": {
                "criterion": f"99% paired group interval low > 0 and macro-F1 > v3 {V3_CV_MACRO}",
                "low": interval["low"], "high": interval["high"],
                "macro_delta": macro_delta, "passed": primary,
            },
            "fold_improvements": {
                "criterion": "at least 3 of 5 outer fold macro-F1 deltas > 0",
                "improved": improved, "total": len(folds), "deltas": fold_deltas,
                "passed": fold_ok,
            },
            "category_drop": {
                "criterion": "no pooled category F1 drop greater than 0.02",
                "deltas": category_deltas, "passed": category_ok,
            },
        },
    }


def build_report(started, folds, summary, control, state):
    return {
        "protocol": PROTOCOL, "phase": "cv_complete", "complete": True,
        "passed": summary["passed"], "winner": summary["winner"], "variant": VARIANT,
        "gates": summary["gates"], "metrics": summary["metrics"], "control": {
            "name": control["name"], "macro_f1": control["macro_f1"],
            "fold_metrics": control["fold_metrics"],
        },
        "interval": summary["interval"], "fold_improvements": summary["fold_improvements"],
        "category_deltas": summary["category_deltas"], "folds": folds,
        "limitations": list(LIMITATIONS),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "state_sha256": digest_map(state),
    }


def run_fold(context, audit, fold, cv_root, control):
    parts = outer_split(context["rows"], fold)
    assert_partition(parts)
    calibration = Encoded(parts["calibration"])
    evaluation = Encoded(parts["evaluation"])
    verify_spans(calibration)
    verify_spans(evaluation)
    if not calibration.candidates or not evaluation.candidates:
        raise ValueError("Outer fold has no candidates")
    split = read_json(STACK / f"fold_{fold}" / "split.json")
    info = check_split_source(calibration, evaluation, split, fold)
    check_fold_metadata(
        fold, calibration, evaluation, info, read_json(STACK / f"fold_{fold}" / "fold.json"),
        len(parts["fit"]))
    model_sha = check_model_provenance(fold, audit)
    payload = read_json(STACK / f"fold_{fold}" / "score_vectors.json")["boosters"][WINNER]
    tune_scores, evaluation_scores = load_catboost_scores(
        payload, fold, len(info["tune_indices"]), len(evaluation.candidates))
    tune_data = slice_data(calibration, info["tune_rows"])
    tune_records = make_records(tune_data, tune_scores)
    if len(tune_records) != len(tune_data.rows):
        raise ValueError("Decision head tune records are not row aligned")
    labels = head_label_counts(tune_records)
    inner_folds = head_folds(tune_records)
    oof, inner_models = oof_head(tune_records, inner_folds)
    thresholds = head_thresholds(tune_records, oof)
    full_model = fit_rejector(tune_records, seed=SEED)
    evaluation_records = make_records(evaluation, evaluation_scores)
    evaluation_probabilities = reject_scores(full_model, evaluation_records)
    texts = decision_texts(evaluation_records, evaluation_probabilities, thresholds)
    result_metrics = metrics(evaluation_records, texts)
    folder = Path(cv_root) / f"fold_{fold}"
    folder.mkdir(parents=True, exist_ok=False)
    model_hashes = {}
    for index, model in enumerate(inner_models):
        model_hashes[f"inner_{index}.pt"] = save_head(folder / f"inner_{index}.pt", model)
    model_hashes["full.pt"] = save_head(folder / "full.pt", full_model)
    entry = {
        "fold": fold,
        "rows": {name: len(parts[name]) for name in ("fit", "calibration", "evaluation")},
        "groups": {name: len({row["group"] for row in parts[name]})
                   for name in ("fit", "calibration", "evaluation")},
        "split": {
            "fit_rows": len(info["fit_rows"]), "tune_rows": len(info["tune_rows"]),
            "tune_candidates": len(info["tune_indices"]),
            "tune_group_count": info["tune_group_count"],
            "tune_groups_sha256": info["tune_groups_sha256"],
            "tune_candidate_indices_sha256": digest_map(info["tune_indices"]),
            "catboost_fit_tune_groups_disjoint": True,
        },
        "inner": {
            "row_folds": inner_folds,
            "holdout_group_counts": [
                len({tune_records[index]["group"] for index in holdout})
                for holdout in inner_folds
            ],
            "holdout_groups_sha256": [
                group_hash([tune_records[index] for index in holdout])
                for holdout in inner_folds
            ],
            "holdout_candidates": [
                candidate_indices(tune_data, holdout) for holdout in inner_folds
            ],
        },
        "labels": labels,
        "tune_records": tune_records,
        "tune_scores": tune_scores,
        "head_oof": oof,
        "thresholds": thresholds,
        "evaluation_records": evaluation_records,
        "evaluation_scores": evaluation_scores,
        "head_scores": evaluation_probabilities,
        "predictions": texts,
        "metrics": result_metrics,
        "confusion": confusion_counts(result_metrics),
        "control": {
            "fold_metric": control["fold_metrics"][fold],
            "delta": result_metrics["macro_f1"] - control["fold_metrics"][fold]["macro_f1"],
        },
        "models": model_hashes,
        "catboost_model_sha256": model_sha,
        "candidate_signatures": {
            "calibration": info["calibration_candidate_signature"],
            "evaluation": info["evaluation_candidate_signature"],
        },
        "model_buffers": {
            "names": ["mean", "std"], "width": N_FEATURES,
            "source": "saved state_dict of each fitted head",
        },
    }
    exclusive_write(folder / "fold.json", entry)
    return entry, {"records": evaluation_records, "texts": texts}


def cv(output=OUTPUT):
    output = Path(output)
    cv_root = output / "cv"
    prepare_cv(cv_root)
    torch.set_num_threads(4)
    started = time.monotonic()
    context = load_context()
    reference_plan = read_json(LLM_CV / "plan.json")
    reference_report = read_json(LLM_CV / "report.json")
    check_llm_rewrite_state(reference_plan["state"], context)
    annotations = load_annotations(GENERATION, context["rows"])
    cache = load_llm_cache()
    verify_llm_reference(context, cache, reference_plan, reference_report)
    control = load_v3_control(context)
    state = cv_state(context, reference_plan)
    check_cv_state(state, context, reference_plan)
    plan = build_plan(context, control, state, len(annotations))
    if tuple(plan) != PLAN_KEYS:
        raise ValueError("Decision-head CV plan schema differs")
    exclusive_write(cv_root / "plan.json", plan)
    audit = read_json(V3_AUDIT)
    folds = []
    records = []
    texts = []
    for fold in range(FOLDS):
        entry, result = run_fold(context, audit, fold, cv_root, control)
        folds.append(entry)
        records.extend(result["records"])
        texts.extend(result["texts"])
        print(json.dumps({"fold": fold, "macro_f1": entry["metrics"]["macro_f1"]}), flush=True)
    check_cv_state(state, context, reference_plan)
    summary = summarize(records, texts, control, folds)
    report = build_report(started, folds, summary, control, state)
    if tuple(report) != REPORT_KEYS:
        raise ValueError("Decision-head CV report schema differs")
    exclusive_write(cv_root / "report.json", report)
    check_cv_state(state, context, reference_plan)
    print(json.dumps({
        "passed": report["passed"], "winner": report["winner"],
        "gates": report["gates"], "elapsed_seconds": report["elapsed_seconds"],
    }), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args(argv)
    cv(args.output)


if __name__ == "__main__":
    main()
