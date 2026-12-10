import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import chain_crossfit as chain
import chain_final
import nested_base
import reserve_common
from baseline import Encoded
from boosting_trial import (
    CONFIDENCE, FOLDS, PARAMS, REPETITIONS, assert_partition, candidate_indices,
    candidate_labels, candidate_signature, environment_versions, fit_predict,
    load_context, read_json, verify_spans,
)
from cb_crossfit import K as OUTER_K, SALT as OUTER_SALT, row_folds, save_model
from chain_crossfit_trial import (
    GENERATION, LLM_CV, a_reference_hashes, checked_scores, cv_state as core_cv_state,
    load_a_documents, load_llm_cache, verify_llm_reference,
)
from decision_trial import save_head
from llm_rewriting import load_annotations
from llm_rewriting_trial import check_llm_rewrite_state
from llm_stack import LLM_DIM, matrix as extended_matrix
from refusal import fit_rejector, make_records, reject_scores
from round2 import apply_policy, digest, metrics, outer_split
from timeline_trial import exclusive_write, validate_encoder_cache


OUTPUT = Path("artifacts/nested_base")
PROTOCOL = "nested-base-cv-v1"
VARIANT = "catboost_chain_crossfit_nested"
WINNER = "catboost"
SEED = chain.SEED
NESTED_K = nested_base.K
NESTED_SALT = nested_base.SALT
NESTED_SOURCES = (
    "nested_base.py", "nested_trial.py", "test_nested_base.py", "test_nested_trial.py",
    "reserve_common.py", "test_reserve_common.py", "chain_final.py", "test_chain_final.py",
    "chain_crossfit.py",
)
PLAN_KEYS = (
    "protocol", "phase", "variant", "outer_folds", "outer_k", "outer_salt", "inner_k",
    "inner_salt", "nested_k", "nested_salt", "seed", "folds", "model", "params", "confidence",
    "repetitions", "gate", "control", "features", "base", "anchors", "annotations",
    "a_reference", "state", "environment", "cleaning", "limitations",
)
REPORT_KEYS = (
    "protocol", "phase", "complete", "passed", "winner", "variant", "gates", "metrics",
    "metrics_detail", "control", "interval", "fold_improvements", "category_deltas", "folds",
    "limitations", "elapsed_seconds", "state_sha256",
)
LIMITATIONS = (
    "One nested-base augmentation only; no grid, seed, threshold, or feature search is used.",
    "The extra fit block is the nested 2-fold out-of-fold feature matrix of the three base models inside each outer fit partition; it is prepended to body training only.",
    "Calibration and evaluation features still come from the frozen outer base caches; outer base models are not retrained.",
    "Head training and threshold frames stay on outer calibration rows only, and the evaluation partition is excluded from every fit.",
    "The nested base models are trained on fit-partition halves with the existing settings and the outer seed; no new weights or dependencies are used.",
    "The 99% interval is a per-comparison paired group interval, not a familywise guarantee.",
    "Only CV is run in this phase; final fit, validation, and submission are separate guarded stages.",
)


def digest_map(payload):
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def source_hashes():
    return {path: digest(path) for path in NESTED_SOURCES}


def control_hashes():
    names = ("plan.json", "report.json", "audit.json")
    result = {str(reserve_common.CONTROL / name): digest(reserve_common.CONTROL / name)
              for name in names}
    for fold in range(FOLDS):
        relative = f"fold_{fold}/evaluation.json"
        result[str(reserve_common.CONTROL / relative)] = digest(
            reserve_common.CONTROL / relative)
    return result


def base_reference_hashes():
    result = {}
    for fold in range(FOLDS):
        for path in (
            f"artifacts/round2/fold_{fold}/base/ranker.pt",
            f"artifacts/encoder/fold_{fold}/ranker.pt",
            f"artifacts/llm_rewriting_cv/fold_{fold}/ranker.pt",
            f"artifacts/fusion/fold_{fold}/score_vectors.json",
            f"artifacts/llm_rewriting_cv/fold_{fold}/score_vectors.json",
        ):
            result[path] = digest(path)
    return result


def cv_state(context, reference_plan):
    state = core_cv_state(context, reference_plan)
    state["nested_source_sha256"] = source_hashes()
    state["nested_control_sha256"] = control_hashes()
    state["nested_base_reference_sha256"] = base_reference_hashes()
    state["nested_environment"] = environment_versions()
    return state


def check_cv_state(state, context, reference_plan):
    if cv_state(context, reference_plan) != state:
        raise ValueError("Frozen nested input, source, cache, or checkpoint state changed")


def prepare_cv(cv_root):
    cv_root = Path(cv_root)
    if (cv_root / "report.json").exists():
        raise ValueError("Nested CV already completed")
    if (cv_root / "plan.json").exists():
        raise ValueError("Nested CV already started")
    if (cv_root / "fold_0").exists():
        raise ValueError("Nested CV folds already exist")
    cv_root.mkdir(parents=True, exist_ok=True)


def prepend_fitter(extra_features, extra_labels, fitter=fit_predict):
    features = np.asarray(extra_features)
    labels = np.asarray(extra_labels)
    if features.ndim != 2:
        raise ValueError("Extra fit features must be a matrix")
    if len(features) != len(labels):
        raise ValueError("Extra fit feature and label counts differ")
    if not features.shape[0]:
        raise ValueError("Extra fit block is empty")

    def wrapped(name, fit_features, fit_labels, predict_features):
        fit_features = np.asarray(fit_features)
        fit_labels = np.asarray(fit_labels)
        if fit_features.ndim != 2 or len(fit_features) != len(fit_labels):
            raise ValueError("Body fit feature and label counts differ")
        if fit_features.shape[1] != features.shape[1]:
            raise ValueError("Extra and body feature widths differ")
        combined = np.concatenate([features, fit_features], axis=0)
        combined_labels = np.concatenate([labels, fit_labels])
        return fitter(name, combined, combined_labels, predict_features)

    return wrapped


def check_extra_disjoint(parts):
    names = ("fit", "calibration", "evaluation")
    sets = {name: {row["group"] for row in parts[name]} for name in names}
    for name in names:
        if not sets[name]:
            raise ValueError(f"Empty {name} partition")
    for index, name in enumerate(names):
        for other in names[:index]:
            if sets[name] & sets[other]:
                raise ValueError("Extra fit and outer partition groups overlap")


def check_extra_alignment(features, labels):
    features = np.asarray(features)
    labels = np.asarray(labels)
    if features.ndim != 2 or len(features) != len(labels):
        raise ValueError("Extra fit block is not aligned")
    if not features.shape[0]:
        raise ValueError("Extra fit block is empty")
    return features, labels


def run_chain(calibration, features, extra_features, extra_labels, holdouts=None,
              fitter=fit_predict, head_fitter=fit_rejector, scorer=reject_scores):
    extra_features, extra_labels = check_extra_alignment(extra_features, extra_labels)
    if holdouts is None:
        holdouts = row_folds(calibration.rows)
    wrapped = prepend_fitter(extra_features, extra_labels, fitter=fitter)
    body_scores, body_entries = chain_final.body_oof(
        calibration, features, holdouts, fitter=wrapped)
    result = chain.chain_fold(
        calibration, features, body_scores, holdouts, seed=SEED,
        inner_fitter=wrapped, head_fitter=head_fitter, scorer=scorer)
    return {
        "wrapped": wrapped, "holdouts": holdouts, "body_scores": body_scores,
        "body_entries": body_entries, "result": result,
    }


def build_plan(context, control, state, annotation_count, a_documents):    return {
        "protocol": PROTOCOL, "phase": "cv_plan", "variant": VARIANT,
        "outer_folds": FOLDS, "outer_k": OUTER_K, "outer_salt": OUTER_SALT,
        "inner_k": chain.K, "inner_salt": chain.SALT,
        "nested_k": NESTED_K, "nested_salt": NESTED_SALT,
        "seed": SEED, "folds": FOLDS, "model": WINNER, "params": PARAMS[WINNER],
        "confidence": CONFIDENCE, "repetitions": REPETITIONS,
        "gate": {
            "primary": "99% paired group interval low > 0 and exact macro-F1 > frozen v4 chain",
            "fold_improvements": "at least 3 of 5 outer fold macro-F1 deltas > 0",
            "category_drop": "no pooled category F1 drop greater than 0.02",
            "one_augmentation_variable": True, "familywise_99_guarantee": False,
            "adaptive_series": False, "validation": "not read for new metrics",
        },
        "control": {
            "name": control["name"], "macro_f1": control["macro_f1"],
            "fold_metrics": control["fold_metrics"],
            "report_sha256": control["report_sha256"],
        },
        "features": {
            "width": LLM_DIM, "matrix": "llm_stack.matrix",
            "calibration_evaluation": "frozen outer base and llm score caches",
            "extra": "nested base OOF on the outer fit partition only",
        },
        "base": {
            "models": list(nested_base.MODELS), "k": NESTED_K, "salt": NESTED_SALT,
            "seed": "SETTINGS.seed + outer fold for every inner fold",
            "sparse": {"epochs": 10, "learning_rate": 0.003},
            "encoder": {
                "epochs": 3, "batch_size": 32, "max_length": 256,
                "encoder_lr": 0.00002, "head_lr": 0.0003, "weight_decay": 0.01,
            },
        },
        "anchors": {
            "a_models_verified": a_documents[2]["models_verified"],
            "new_base_models": FOLDS * NESTED_K * len(nested_base.MODELS),
            "new_inner_cb_models": FOLDS * OUTER_K * chain.K,
            "new_cb_models": FOLDS * (OUTER_K * (chain.K + 1) + 1),
            "new_head_models": FOLDS * (OUTER_K + 1),
        },
        "annotations": {"directory": str(GENERATION), "rows": annotation_count},
        "a_reference": a_reference_hashes(),
        "state": state, "environment": environment_versions(),
        "cleaning": context["cleaning"], "limitations": list(LIMITATIONS),
    }


def build_report(started, folds, summary, control, state):
    return {
        "protocol": PROTOCOL, "phase": "cv_complete", "complete": True,
        "passed": summary["passed"], "winner": summary["winner"], "variant": VARIANT,
        "gates": summary["gates"],
        "metrics": reserve_common.metric_line(summary["metrics"]),
        "metrics_detail": summary["metrics"],
        "control": {
            "name": control["name"], "macro_f1": control["macro_f1"],
            "metrics": reserve_common.metric_line(control["metrics"]),
            "fold_metrics": control["fold_metrics"],
        },
        "interval": summary["interval"], "fold_improvements": summary["fold_improvements"],
        "category_deltas": summary["category_deltas"], "folds": folds,
        "limitations": list(LIMITATIONS),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "state_sha256": digest_map(state),
    }


def extra_identity(base):
    return {
        "rows": len(base["data"].rows), "candidates": len(base["data"].candidates),
        "matrix_shape": list(base["matrix"].shape),
        "matrix_sha256": base["matrix_sha256"],
        "candidate_signature": base["candidate_signature"],
        "labels_sha256": hashlib.sha256(base["labels"].tobytes()).hexdigest(),
        "salt": NESTED_SALT, "k": NESTED_K, "seed": base["seed"],
    }


def run_fold(context, cache, annotations, fold, cv_root, control):
    parts = outer_split(context["rows"], fold)
    assert_partition(parts)
    check_extra_disjoint(parts)
    calibration = Encoded(parts["calibration"])
    evaluation = Encoded(parts["evaluation"])
    verify_spans(calibration)
    verify_spans(evaluation)
    if not calibration.candidates or not evaluation.candidates:
        raise ValueError("Outer fold has no candidates")
    scores = checked_scores(
        fold, calibration, evaluation, context["cache"][fold], cache[fold])
    validate_encoder_cache(fold, calibration, evaluation, context["cache"][fold])
    calibration_matrix = extended_matrix(
        calibration, scores["calibration_base"], scores["calibration_legacy"],
        scores["calibration_llm"], annotations)
    evaluation_matrix = extended_matrix(
        evaluation, scores["evaluation_base"], scores["evaluation_legacy"],
        scores["evaluation_llm"], annotations)
    if calibration_matrix.shape[1] != LLM_DIM or evaluation_matrix.shape[1] != LLM_DIM:
        raise ValueError("Extended feature width differs")
    base = nested_base.base_oof(parts["fit"], annotations, fold)
    labels = candidate_labels(calibration)
    chain_result = run_chain(
        calibration, calibration_matrix, base["matrix"], base["labels"])
    full_body, evaluation_scores = chain_result["wrapped"](
        WINNER, calibration_matrix, labels, evaluation_matrix)
    result = chain_result["result"]
    evaluation_records = make_records(evaluation, evaluation_scores)
    evaluation_texts, _ = apply_policy(
        evaluation_records, result["full_head"], result["thresholds"])
    evaluation_metrics = metrics(evaluation_records, evaluation_texts)
    folder = Path(cv_root) / f"fold_{fold}"
    folder.mkdir(parents=True, exist_ok=False)
    base_hashes = nested_base.save_base_artifacts(folder / "base", base)
    model_hashes = {}
    for entry in chain_result["body_entries"]:
        name = f"body_inner_{entry['index']}.pkl"
        model_hashes[name] = save_model(folder / name, entry["model"])
    model_hashes["body_full.pkl"] = save_model(folder / "body_full.pkl", full_body)
    for detail in result["details"]:
        for number, estimator in enumerate(detail["models"]):
            name = f"crossfit_{detail['index']}_{number}.pkl"
            model_hashes[name] = save_model(folder / name, estimator)
        name = f"head_inner_{detail['index']}.pt"
        model_hashes[name] = save_head(folder / name, detail["head"])
    model_hashes["head_full.pt"] = save_head(folder / "head_full.pt", result["full_head"])
    full_head_calibration = reject_scores(result["full_head"], result["frame"])
    exclusive_write(folder / "scores.json", {
        "body_oof": chain_result["body_scores"],
        "nested_body_oof": [detail["oof"] for detail in result["details"]],
        "head_chain_oof": result["row_probabilities"],
        "full_head_calibration": full_head_calibration,
        "evaluation_scores": evaluation_scores,
        "evaluation_predictions": evaluation_texts,
        "thresholds": result["thresholds"],
    })
    entry = {
        "fold": fold,
        "rows": {name: len(parts[name]) for name in ("fit", "calibration", "evaluation")},
        "groups": {name: len({row["group"] for row in parts[name]})
                   for name in ("fit", "calibration", "evaluation")},
        "extra": extra_identity(base),
        "base": {"models": base_hashes, "scores": {
            name: {"candidates": len(base["oof"][name]),
                   "assigned": sum(value is not None for value in base["oof"][name]),
                   "mean": float(np.mean(base["oof"][name]))}
            for name in nested_base.MODELS
        }},
        "candidate_signatures": {
            "fit": base["candidate_signature"],
            "calibration": candidate_signature(calibration),
            "evaluation": candidate_signature(evaluation),
        },
        "body": {
            "holdout_rows": chain_result["holdouts"],
            "holdout_candidates": [candidate_indices(calibration, rows)
                                   for rows in chain_result["holdouts"]],
            "fit_candidates": [
                [index for other, rows in enumerate(chain_result["holdouts"]) if other != item
                 for index in candidate_indices(calibration, rows)]
                for item in range(len(chain_result["holdouts"]))
            ],
            "extra_candidates": len(base["labels"]),
            "inner": [
                {
                    "index": body["index"], "holdout_rows": body["holdout_rows"],
                    "training_rows": body["training_rows"],
                    "training_candidates": body["training_candidates"],
                    "holdout_candidates": body["holdout_candidates"],
                    "holdout_scores": body["holdout_scores"],
                    "extra_candidates": len(base["labels"]),
                    "model_sha256": model_hashes[f"body_inner_{body['index']}.pkl"],
                }
                for body in chain_result["body_entries"]
            ],
            "oof": {
                "candidates": len(chain_result["body_scores"]),
                "assigned": sum(value is not None for value in chain_result["body_scores"]),
                "mean": float(np.mean(chain_result["body_scores"])),
            },
        },
        "inner": [
            {
                "index": detail["index"], "holdout_rows": detail["holdout_rows"],
                "training_rows": detail["training_rows"],
                "holdout_candidates": detail["holdout_candidates"],
                "training_candidates": detail["training_candidates"],
                "fold_rows": [
                    [detail["training_rows"][index] for index in fold_rows]
                    for fold_rows in detail["folds"]
                ],
                "fold_candidates": [
                    candidate_indices(
                        calibration, [detail["training_rows"][index] for index in fold_rows])
                    for fold_rows in detail["folds"]
                ],
                "oof_scores": detail["oof"],
                "holdout_probabilities": detail["holdout_probabilities"],
                "labels": detail["labels"],
                "extra_candidates": len(base["labels"]),
                "model_sha256": {
                    f"crossfit_{detail['index']}_{number}.pkl":
                        model_hashes[f"crossfit_{detail['index']}_{number}.pkl"]
                    for number in range(len(detail["models"]))
                },
                "head_sha256": model_hashes[f"head_inner_{detail['index']}.pt"],
            }
            for detail in result["details"]
        ],
        "thresholds": result["thresholds"],
        "metrics": reserve_common.metric_line(evaluation_metrics),
        "control": {
            "fold_metric": control["fold_metrics"][fold],
            "delta": evaluation_metrics["macro_f1"] - control["fold_metrics"][fold]["macro_f1"],
        },
        "evaluation": {
            "records": len(evaluation_records), "scores": len(evaluation_scores),
            "metrics": evaluation_metrics,
        },
        "models": model_hashes,
    }
    exclusive_write(folder / "fold.json", entry)
    return entry, evaluation_records, evaluation_texts


def cv(output=OUTPUT):
    cv_root = Path(output) / "cv"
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
    control = reserve_common.load_control(context)
    a_documents = load_a_documents(context, reference_plan)
    state = cv_state(context, reference_plan)
    check_cv_state(state, context, reference_plan)
    plan = build_plan(context, control, state, len(annotations), a_documents)
    if tuple(plan) != PLAN_KEYS:
        raise ValueError("Nested CV plan schema differs")
    exclusive_write(cv_root / "plan.json", plan)
    folds = []
    records = []
    texts = []
    for fold in range(FOLDS):
        entry, evaluation_records, evaluation_texts = run_fold(
            context, cache, annotations, fold, cv_root, control)
        folds.append(entry)
        records.extend(evaluation_records)
        texts.extend(evaluation_texts)
        check_cv_state(state, context, reference_plan)
        print(json.dumps({"fold": fold, "metrics": entry["metrics"]}), flush=True)
    summary = reserve_common.summarize(records, texts, control, folds, VARIANT)
    report = build_report(started, folds, summary, control, state)
    if tuple(report) != REPORT_KEYS:
        raise ValueError("Nested CV report schema differs")
    exclusive_write(cv_root / "report.json", report)
    check_cv_state(state, context, reference_plan)
    print(json.dumps({
        "passed": report["passed"], "winner": report["winner"],
        "metrics": report["metrics"], "gates": report["gates"],
        "elapsed_seconds": report["elapsed_seconds"],
    }), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args(argv)
    cv(args.output)


if __name__ == "__main__":
    main()
