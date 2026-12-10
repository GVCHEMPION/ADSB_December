import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from baseline import Encoded
from boosting_trial import (
    CONFIDENCE, FOLDS, PARAMS, REPETITIONS, assert_partition, candidate_indices,
    candidate_signature, check_scores, environment_versions, load_context, read_json,
    verify_spans,
)
from cb_crossfit import K as OUTER_K, SALT as OUTER_SALT, row_folds, save_model
from cb_crossfit_trial import (
    MAX_CATEGORY_DROP, MIN_FOLD_IMPROVEMENTS, V3_CV_MACRO, cv_state as core_cv_state,
    load_v3_control, summarize as core_summarize,
)
from decision_trial import decision_texts, save_head
from llm_rewriting import load_annotations
from llm_rewriting_trial import check_llm_rewrite_state
from llm_stack import LLM_DIM, matrix as extended_matrix
from llm_stack_trial import (
    checked_scores, group_hash, load_llm_cache, verify_llm_reference,
)
from refusal import make_records, reject_scores
from round2 import digest, metrics, outer_split
from timeline_trial import exclusive_write, validate_encoder_cache

import chain_crossfit as chain


OUTPUT = Path("artifacts/chain_crossfit")
A_CV = Path("artifacts/cb_crossfit/cv")
LLM_CV = Path("artifacts/llm_rewriting_cv")
GENERATION = Path("artifacts/llm_rewriting")
WINNER = chain.MODEL
VARIANT = "catboost_chain_crossfit"
PROTOCOL = "chain-crossfit-cv-v1"
SEED = chain.SEED
INNER_K = chain.K
INNER_SALT = chain.SALT
CHAIN_SOURCES = (
    "chain_crossfit.py", "chain_crossfit_trial.py",
    "test_chain_crossfit.py", "test_chain_crossfit_trial.py", "decision_trial.py",
)
A_MODEL_NAMES = ("inner_0.pkl", "inner_1.pkl", "inner_2.pkl", "full.pkl")
A_AUDIT_TRUE = (
    "all_inner_predictions_are_group_out_of_sample",
    "all_candidate_oof_assignments_exactly_once",
    "thresholds_recomputed_from_oof_only",
    "all_saved_models_and_predictions_exact_after_reload",
    "all_metrics_gates_and_interval_recomputed",
    "all_sources_data_caches_annotations_answers_unchanged",
)
A_AUDIT_FALSE = ("val_evaluated", "test_predictions_generated", "platform_upload_performed")
PLAN_KEYS = (
    "protocol", "phase", "variant", "outer_folds", "outer_k", "outer_salt", "inner_k",
    "inner_salt", "seed", "folds", "model", "params", "confidence", "repetitions", "gate",
    "control", "features", "anchors", "annotations", "a_reference", "state", "environment",
    "cleaning", "limitations",
)
REPORT_KEYS = (
    "protocol", "phase", "complete", "passed", "winner", "variant", "gates", "metrics",
    "control", "interval", "fold_improvements", "category_deltas", "folds", "limitations",
    "elapsed_seconds", "state_sha256",
)
LIMITATIONS = (
    "One joint chain configuration only; no grid, seed, threshold, or feature search is used.",
    "The inner CatBoost body is cross-fitted within each outer calibration training partition with two folds; head holdout groups are excluded from every inner fit and prediction.",
    "Head thresholds are tuned on whole-chain out-of-fold probabilities only; in-sample or saved reference thresholds are not used.",
    "The final head consumes the already audited full-calibration A out-of-fold CatBoost scores; the A body CatBoost models are reused without retraining.",
    "The 99% interval is a per-comparison paired group interval, not a familywise guarantee.",
    "Only CV is run in this phase; final fit, validation, and submission are separate guarded stages.",
)


def digest_map(payload):
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def source_hashes():
    return {path: digest(path) for path in CHAIN_SOURCES}


def a_reference_hashes():
    result = {
        "artifacts/cb_crossfit/cv/plan.json": digest(A_CV / "plan.json"),
        "artifacts/cb_crossfit/cv/report.json": digest(A_CV / "report.json"),
        "artifacts/cb_crossfit/cv/audit.json": digest(A_CV / "audit.json"),
    }
    for fold in range(FOLDS):
        folder = A_CV / f"fold_{fold}"
        for name in ("fold.json", "score_vectors.json", *A_MODEL_NAMES):
            result[f"artifacts/cb_crossfit/cv/fold_{fold}/{name}"] = digest(folder / name)
    return result


def cv_state(context, reference_plan):
    state = core_cv_state(context, reference_plan)
    state["chain_source_sha256"] = source_hashes()
    state["chain_a_reference_sha256"] = a_reference_hashes()
    return state


def check_cv_state(state, context, reference_plan):
    if cv_state(context, reference_plan) != state:
        raise ValueError("Frozen chain input or source state changed")


def prepare_cv(cv_root):
    cv_root = Path(cv_root)
    if (cv_root / "report.json").exists():
        raise ValueError("Chain CV already completed")
    if (cv_root / "plan.json").exists():
        raise ValueError("Chain CV already started")
    if (cv_root / "fold_0").exists():
        raise ValueError("Chain CV folds already exist")
    cv_root.mkdir(parents=True, exist_ok=True)


def load_a_documents(context, reference_plan):
    plan = read_json(A_CV / "plan.json")
    report = read_json(A_CV / "report.json")
    audit = read_json(A_CV / "audit.json")
    if plan.get("protocol") != "cb-crossfit-cv-v1" or plan.get("phase") != "cv_plan":
        raise ValueError("A plan protocol differs")
    if plan.get("state") != core_cv_state(context, reference_plan):
        raise ValueError("A plan input state differs")
    if digest_map(plan["state"]) != report.get("state_sha256"):
        raise ValueError("A report state hash differs")
    if report.get("protocol") != "cb-crossfit-cv-v1" or report.get("complete") is not True:
        raise ValueError("A report protocol differs")
    if report.get("variant") != "catboost_crossfit":
        raise ValueError("A report variant differs")
    if audit.get("report_sha256") != digest(A_CV / "report.json"):
        raise ValueError("A audit report hash differs")
    if audit.get("models_verified") != 20:
        raise ValueError("A audit verified model count differs")
    if len(audit.get("model_sha256", {})) != 20:
        raise ValueError("A audit model hash count differs")
    for key in A_AUDIT_TRUE:
        if audit.get(key) is not True:
            raise ValueError(f"A audit flag {key} differs")
    for key in A_AUDIT_FALSE:
        if audit.get(key) is not False:
            raise ValueError(f"A audit flag {key} differs")
    if report.get("metrics") != audit.get("metrics"):
        raise ValueError("A report and audit metrics differ")
    if report.get("control", {}).get("macro_f1") != audit.get("control_metrics", {}).get("macro_f1"):
        raise ValueError("A report and audit control differ")
    if report.get("passed") != audit.get("passed"):
        raise ValueError("A report and audit gate result differ")
    return plan, report, audit


def check_a_model_hashes(fold, folder, models, audit):
    if set(models) != set(A_MODEL_NAMES):
        raise ValueError(f"A fold {fold} body model names differ")
    entries = audit.get("model_sha256", {})
    for name in A_MODEL_NAMES:
        path = Path(folder) / name
        actual = digest(path)
        if models[name] != actual:
            raise ValueError(f"A fold {fold} body model hash differs")
        suffix = f"cb_crossfit/cv/fold_{fold}/{name}"
        matches = [
            value for key, value in entries.items()
            if str(key).replace("\\", "/").endswith(suffix)
        ]
        if len(matches) != 1 or matches[0] != actual:
            raise ValueError(f"A fold {fold} audit body model entry differs")


def check_a_holdouts(calibration, inner):
    holdouts = row_folds(calibration.rows)
    if inner.get("holdout_rows") != holdouts:
        raise ValueError("A row folds differ")
    holdout_candidates = [candidate_indices(calibration, rows) for rows in holdouts]
    if inner.get("holdout_candidates") != holdout_candidates:
        raise ValueError("A holdout candidates differ")
    fit_candidates = [
        [index for other, rows in enumerate(holdout_candidates) if other != item
         for index in rows]
        for item in range(len(holdout_candidates))
    ]
    if inner.get("fit_candidates") != fit_candidates:
        raise ValueError("A fit candidates differ")
    counts = [len({calibration.rows[index]["group"] for index in rows}) for rows in holdouts]
    if inner.get("holdout_group_counts") != counts:
        raise ValueError("A holdout group counts differ")
    hashes = [group_hash([calibration.rows[index] for index in rows]) for rows in holdouts]
    if inner.get("holdout_groups_sha256") != hashes:
        raise ValueError("A holdout group hashes differ")
    return {"holdout_rows": holdouts, "holdout_candidates": holdout_candidates}


def load_a_fold(calibration, evaluation, fold, audit):
    folder = A_CV / f"fold_{fold}"
    metadata = read_json(folder / "fold.json")
    vectors = read_json(folder / "score_vectors.json")
    if metadata.get("fold") != fold:
        raise ValueError(f"A fold {fold} number differs")
    if metadata.get("rows", {}).get("calibration") != len(calibration.rows):
        raise ValueError(f"A fold {fold} calibration rows differ")
    if metadata.get("rows", {}).get("evaluation") != len(evaluation.rows):
        raise ValueError(f"A fold {fold} evaluation rows differ")
    if metadata.get("groups", {}).get("calibration") != len(
            {row["group"] for row in calibration.rows}):
        raise ValueError(f"A fold {fold} calibration groups differ")
    if metadata.get("groups", {}).get("evaluation") != len(
            {row["group"] for row in evaluation.rows}):
        raise ValueError(f"A fold {fold} evaluation groups differ")
    if metadata.get("candidate_signatures") != {
        "calibration": candidate_signature(calibration),
        "evaluation": candidate_signature(evaluation),
    }:
        raise ValueError(f"A fold {fold} candidate signatures differ")
    inner = check_a_holdouts(calibration, metadata.get("inner", {}))
    check_a_model_hashes(fold, folder, metadata.get("models", {}), audit)
    if set(vectors) != {"oof", "in_sample", "evaluation", "thresholds", "diagnostic"}:
        raise ValueError(f"A fold {fold} score vector keys differ")
    oof = check_scores(vectors["oof"], len(calibration.candidates), f"A fold {fold} oof")
    in_sample = check_scores(
        vectors["in_sample"], len(calibration.candidates), f"A fold {fold} in-sample")
    evaluation_scores = check_scores(
        vectors["evaluation"], len(evaluation.candidates), f"A fold {fold} evaluation")
    return {
        "holdout_rows": inner["holdout_rows"],
        "holdout_candidates": inner["holdout_candidates"],
        "oof": oof, "in_sample": in_sample, "evaluation": evaluation_scores,
        "models": metadata["models"],
        "fold_sha256": digest(folder / "fold.json"),
        "scores_sha256": digest(folder / "score_vectors.json"),
    }


def build_plan(context, control, state, annotation_count, a_documents):
    a_plan, a_report, a_audit = a_documents
    return {
        "protocol": PROTOCOL, "phase": "cv_plan", "variant": VARIANT,
        "outer_folds": FOLDS, "outer_k": OUTER_K, "outer_salt": OUTER_SALT,
        "inner_k": INNER_K, "inner_salt": INNER_SALT, "seed": SEED, "folds": FOLDS,
        "model": WINNER, "params": PARAMS[WINNER], "confidence": CONFIDENCE,
        "repetitions": REPETITIONS,
        "gate": {
            "primary": f"99% paired group interval low > 0 and exact macro-F1 > v3 {V3_CV_MACRO}",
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
            "width": LLM_DIM, "matrix": "llm_stack.matrix",
            "base": "artifacts/fusion/fold_*/score_vectors.json",
            "llm": "artifacts/llm_rewriting_cv/fold_*/score_vectors.json",
            "annotations": str(GENERATION),
        },
        "anchors": {
            "a_protocol": a_plan["protocol"], "a_variant": a_report["variant"],
            "a_report_sha256": digest(A_CV / "report.json"),
            "a_audit_sha256": digest(A_CV / "audit.json"),
            "a_state_sha256": a_report["state_sha256"],
            "a_models_verified": a_audit["models_verified"],
            "a_body_source": "A inner_i body models trained on calibration minus A head holdout i",
            "new_inner_cb_models": FOLDS * OUTER_K * INNER_K,
            "new_head_models": FOLDS * (OUTER_K + 1),
        },
        "annotations": {"directory": str(GENERATION), "rows": annotation_count},
        "a_reference": a_reference_hashes(),
        "state": state, "environment": environment_versions(),
        "cleaning": context["cleaning"], "limitations": list(LIMITATIONS),
    }


def summarize(records, texts, control, folds):
    result = core_summarize(records, texts, control, folds)
    result["winner"] = VARIANT if result["passed"] else None
    return result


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


def save_chain_fold(folder, fold, parts, calibration, evaluation, a_fold, result, control):
    model_hashes = {}
    head_entries = []
    for detail in result["details"]:
        head_folder = folder / f"head_{detail['index']}"
        head_folder.mkdir(parents=True, exist_ok=False)
        inner_hashes = {}
        for number, estimator in enumerate(detail["models"]):
            name = f"cb_{number}.pkl"
            inner_hashes[name] = save_model(head_folder / name, estimator)
        head_hash = save_head(head_folder / "head.pt", detail["head"])
        fold_rows = [
            [detail["training_rows"][index] for index in fold]
            for fold in detail["folds"]
        ]
        fold_candidates = [
            candidate_indices(
                calibration,
                [detail["training_rows"][index] for index in fold],
            )
            for fold in detail["folds"]
        ]
        exclusive_write(head_folder / "inner.json", {
            "holdout_rows": detail["holdout_rows"],
            "training_rows": detail["training_rows"],
            "holdout_candidates": detail["holdout_candidates"],
            "training_candidates": detail["training_candidates"],
            "folds": detail["folds"],
            "fold_rows": fold_rows,
            "fold_candidates": fold_candidates,
            "oof_scores": detail["oof"],
            "labels": detail["labels"],
            "models": inner_hashes,
        })
        exclusive_write(head_folder / "holdout.json", {
            "records": detail["holdout_records"],
            "a_oof_scores": detail["holdout_scores"],
            "probabilities": detail["holdout_probabilities"],
        })
        head_entries.append({
            "index": detail["index"], "holdout_rows": detail["holdout_rows"],
            "training_rows": detail["training_rows"],
            "holdout_candidates": detail["holdout_candidates"],
            "training_candidates": detail["training_candidates"],
            "folds": detail["folds"],
            "fold_rows": fold_rows, "fold_candidates": fold_candidates,
            "holdout_group_count": len(
                {calibration.rows[index]["group"] for index in detail["holdout_rows"]}),
            "holdout_groups_sha256": group_hash(
                [calibration.rows[index] for index in detail["holdout_rows"]]),
            "training_group_count": len(
                {calibration.rows[index]["group"] for index in detail["training_rows"]}),
            "training_groups_sha256": group_hash(
                [calibration.rows[index] for index in detail["training_rows"]]),
            "holdout_groups_excluded": True,
            "labels": detail["labels"], "models": inner_hashes,
            "head_sha256": head_hash,
            "source_a_model": f"artifacts/cb_crossfit/cv/fold_{fold}/inner_{detail['index']}.pkl",
            "source_a_oof": str(A_CV / f"fold_{fold}/score_vectors.json"),
        })
        model_hashes[f"head_{detail['index']}/head.pt"] = head_hash
    full_hash = save_head(folder / "full.pt", result["full_head"])
    model_hashes["full.pt"] = full_hash
    evaluation_records = make_records(evaluation, a_fold["evaluation"])
    evaluation_scores = reject_scores(result["full_head"], evaluation_records)
    texts = decision_texts(evaluation_records, evaluation_scores, result["thresholds"])
    result_metrics = metrics(evaluation_records, texts)
    exclusive_write(folder / "chain_oof.json", {
        "frame": result["frame"], "row_probabilities": result["row_probabilities"],
        "thresholds": result["thresholds"],
    })
    exclusive_write(folder / "evaluation.json", {
        "records": evaluation_records, "a_cb_scores": a_fold["evaluation"],
        "scores": evaluation_scores, "predictions": texts, "metrics": result_metrics,
    })
    entry = {
        "fold": fold,
        "rows": {name: len(parts[name]) for name in ("fit", "calibration", "evaluation")},
        "groups": {name: len({row["group"] for row in parts[name]})
                   for name in ("fit", "calibration", "evaluation")},
        "a_source": {
            "fold_sha256": a_fold["fold_sha256"], "scores_sha256": a_fold["scores_sha256"],
            "models": a_fold["models"],
        },
        "candidate_signatures": {
            "calibration": candidate_signature(calibration),
            "evaluation": candidate_signature(evaluation),
        },
        "inner": head_entries,
        "chain_oof": {
            "rows": len(result["row_probabilities"]),
            "assigned": sum(value is not None for value in result["row_probabilities"]),
            "mean": sum(result["row_probabilities"]) / len(result["row_probabilities"]),
        },
        "thresholds": result["thresholds"],
        "metrics": result_metrics,
        "evaluation": {"records": len(evaluation_records), "scores": len(evaluation_scores)},
        "control": {
            "fold_metric": control["fold_metrics"][fold],
            "delta": result_metrics["macro_f1"] - control["fold_metrics"][fold]["macro_f1"],
        },
        "models": model_hashes,
    }
    exclusive_write(folder / "fold.json", entry)
    return entry, evaluation_records, texts


def run_fold(context, cache, annotations, fold, cv_root, control, a_documents):
    parts = outer_split(context["rows"], fold)
    assert_partition(parts)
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
    a_fold = load_a_fold(calibration, evaluation, fold, a_documents[2])
    result = chain.chain_fold(
        calibration, calibration_matrix, a_fold["oof"], a_fold["holdout_rows"], seed=SEED)
    folder = Path(cv_root) / f"fold_{fold}"
    folder.mkdir(parents=True, exist_ok=False)
    return save_chain_fold(
        folder, fold, parts, calibration, evaluation, a_fold, result, control)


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
    control = load_v3_control(context)
    a_documents = load_a_documents(context, reference_plan)
    state = cv_state(context, reference_plan)
    check_cv_state(state, context, reference_plan)
    plan = build_plan(context, control, state, len(annotations), a_documents)
    if tuple(plan) != PLAN_KEYS:
        raise ValueError("Chain CV plan schema differs")
    exclusive_write(cv_root / "plan.json", plan)
    folds = []
    records = []
    texts = []
    for fold in range(FOLDS):
        entry, evaluation_records, evaluation_texts = run_fold(
            context, cache, annotations, fold, cv_root, control, a_documents)
        folds.append(entry)
        records.extend(evaluation_records)
        texts.extend(evaluation_texts)
        check_cv_state(state, context, reference_plan)
        print(json.dumps({"fold": fold, "macro_f1": entry["metrics"]["macro_f1"]}), flush=True)
    summary = summarize(records, texts, control, folds)
    report = build_report(started, folds, summary, control, state)
    if tuple(report) != REPORT_KEYS:
        raise ValueError("Chain CV report schema differs")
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
