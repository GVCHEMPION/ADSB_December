import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import baseline
import chain_crossfit as chain
import chain_final
import cue_features
import llm_stack
import structural_features
from baseline import Encoded
from boosting_trial import (
    FOLDS, assert_partition, candidate_labels, candidate_signature, environment_versions,
    fit_predict, load_context, read_json, score_estimator, verify_spans,
)
from cb_crossfit import row_folds
from chain_crossfit import MODEL as CHAIN_MODEL, SEED as CHAIN_SEED
from chain_crossfit_trial import cv_state as chain_cv_state, digest_map
from decision_trial import decision_texts
from llm_rewriting import load_annotations
from llm_stack import LLM_DIM
from llm_stack_trial import checked_scores, load_llm_cache
from refusal import make_records, reject_scores
from reserve_common import CONTROL, load_control, metric_line, summarize
from round2 import digest, metrics, outer_split
from timeline_trial import exclusive_write, validate_encoder_cache


OUTPUT = Path("artifacts/cue_refinement")
GENERATION = Path("artifacts/llm_rewriting")
LLM_CV = Path("artifacts/llm_rewriting_cv")
PROTOCOL = "cue-refinement-cv-v1"
VARIANT = "corrected_lexical_cues"
CUE_SOURCES = (
    "cue_features.py", "cue_trial.py", "test_cue_features.py", "test_cue_trial.py",
)
LISTWISE_SOURCES = ("listwise_trial.py", "listwise_encoder.py")
RESERVE_SOURCES = ("reserve_common.py", "test_reserve_common.py")
CHAIN_FINAL_SOURCES = ("chain_final.py", "test_chain_final.py")
PLAN_KEYS = (
    "protocol", "phase", "variant", "outer_split", "folds", "chain", "features",
    "annotations", "control", "state", "environment", "cleaning", "limitations",
)
REPORT_KEYS = (
    "protocol", "phase", "complete", "passed", "winner", "variant", "gates", "metrics",
    "metric_line", "control", "interval", "fold_improvements", "category_deltas", "folds",
    "limitations", "elapsed_seconds", "state_sha256",
)
LIMITATIONS = (
    "One corrected cue configuration only; no grid, seed, threshold, or feature search is used.",
    "Only the four lexical cue behaviours change inside the 48-slot semantic block; all "
    "other matrix columns, frozen sparse and legacy scores, LLM scores and annotations "
    "are reused bit for bit.",
    "Cue presence is learned as features only; no cue, dialogue refusal flag, period rate, "
    "LLM tag, or Services filter forces a NONE decision.",
    "The inner CatBoost body and head are cross-fitted within each outer calibration split; "
    "head thresholds are tuned on whole-chain out-of-fold probabilities only.",
    "The 99% interval is a per-comparison paired group interval, not a familywise guarantee.",
    "Only CV is run in this phase on CPU; final fit, validation, and submission are separate "
    "stages.",
)


def source_hashes():
    return {path: digest(path) for path in CUE_SOURCES}


def listwise_hashes():
    return {path: digest(path) for path in LISTWISE_SOURCES}


def reserve_hashes():
    return {path: digest(path) for path in RESERVE_SOURCES}


def chain_final_hashes():
    return {path: digest(path) for path in CHAIN_FINAL_SOURCES}


def control_hashes(control):
    expected = dict(control["bindings"])
    result = {relative: digest(CONTROL / relative) for relative in expected}
    if result != expected:
        raise ValueError("Frozen chain control changed after load_control")
    return result


def cv_state(context, reference_plan, control):
    state = chain_cv_state(context, reference_plan)
    state["cue_source_sha256"] = source_hashes()
    state["listwise_source_sha256"] = listwise_hashes()
    state["reserve_common_sha256"] = reserve_hashes()
    state["chain_final_source_sha256"] = chain_final_hashes()
    state["control_bindings"] = control_hashes(control)
    state["feature_layout"] = {
        "width": LLM_DIM,
        "numeric": len(structural_features.NUMERIC_KEYS),
        "verticals": len(baseline.VERTICALS),
        "semantic_dim": structural_features.SEMANTIC_DIM,
        "semantic_start": len(structural_features.NUMERIC_KEYS) + len(baseline.VERTICALS),
        "semantic_hash": "sha256 first 4 bytes big endian modulo 48",
    }
    return state


def check_cv_state(state, context, reference_plan, control):
    if cv_state(context, reference_plan, control) != state:
        raise ValueError("Frozen cue refinement input or source state changed")


def check_cpu_only():
    if torch.cuda.is_available():
        raise RuntimeError(
            "Cue refinement CV is CPU-only; set CUDA_VISIBLE_DEVICES=-1 before running")


def prepare_output(cv_root):
    cv_root = Path(cv_root)
    if (cv_root / "report.json").exists():
        raise ValueError("Cue refinement CV already completed")
    if (cv_root / "plan.json").exists():
        raise ValueError("Cue refinement CV already started")
    if (cv_root / "fold_0").exists():
        raise ValueError("Cue refinement CV folds already exist")
    cv_root.mkdir(parents=True, exist_ok=True)


def matrix(data, base, legacy, llm, annotations=None):
    original = llm_stack.matrix(data, base, legacy, llm, annotations)
    expected = (len(data.candidates), LLM_DIM)
    if original.shape != expected:
        raise ValueError("Frozen LLM feature matrix width differs")
    block = cue_features.semantic_block(data)
    start = len(structural_features.NUMERIC_KEYS) + len(baseline.VERTICALS)
    stop = start + structural_features.SEMANTIC_DIM
    if block.shape != (len(data.candidates), structural_features.SEMANTIC_DIM):
        raise ValueError("Corrected semantic block width differs")
    result = np.array(original, dtype=np.float32, copy=True)
    result[:, start:stop] = block
    return result


def build_plan(context, control, state, annotation_count):
    return {
        "protocol": PROTOCOL, "phase": "cv_plan", "variant": VARIANT,
        "outer_split": "round2.outer_split", "folds": FOLDS,
        "chain": {
            "model": CHAIN_MODEL, "seed": CHAIN_SEED,
            "body_inner": 3, "body_full": 1, "head_inner": 3, "head_full": 1,
            "models_per_outer": {"cb": 10, "head": 4},
        },
        "features": {
            "width": LLM_DIM, "matrix": "cue_trial.matrix",
            "replaced": {
                "start": len(structural_features.NUMERIC_KEYS) + len(baseline.VERTICALS),
                "width": structural_features.SEMANTIC_DIM,
                "cues": "cue_features.semantic_features",
            },
            "base": "artifacts/fusion/fold_*/score_vectors.json calibration_base",
            "legacy": "artifacts/fusion/fold_*/score_vectors.json calibration_encoder",
            "llm": "artifacts/llm_rewriting_cv/fold_*/score_vectors.json calibration_encoder",
            "annotations": str(GENERATION),
        },
        "annotations": {"directory": str(GENERATION), "rows": annotation_count},
        "control": {
            "name": control["name"], "macro_f1": control["macro_f1"],
            "fold_metrics": control["fold_metrics"],
            "report_sha256": control["report_sha256"],
            "bindings": dict(control["bindings"]),
        },
        "state": state, "environment": environment_versions(),
        "cleaning": context["cleaning"], "limitations": list(LIMITATIONS),
    }


def build_report(started, folds, summary, control, state):
    return {
        "protocol": PROTOCOL, "phase": "cv_complete", "complete": True,
        "passed": summary["passed"], "winner": summary["winner"], "variant": VARIANT,
        "gates": summary["gates"], "metrics": summary["metrics"],
        "metric_line": metric_line(summary["metrics"]),
        "control": {
            "name": control["name"], "macro_f1": control["macro_f1"],
            "fold_metrics": control["fold_metrics"],
            "metric_line": metric_line(control["metrics"]),
        },
        "interval": summary["interval"], "fold_improvements": summary["fold_improvements"],
        "category_deltas": summary["category_deltas"], "folds": folds,
        "limitations": list(LIMITATIONS),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "state_sha256": digest_map(state),
    }


def run_fold(context, cache_payload, annotations, fold, cv_root, control):
    from listwise_trial import save_body, save_heads, save_chain

    parts = outer_split(context["rows"], fold)
    assert_partition(parts)
    calibration = Encoded(parts["calibration"])
    evaluation = Encoded(parts["evaluation"])
    verify_spans(calibration)
    verify_spans(evaluation)
    if not calibration.candidates or not evaluation.candidates:
        raise ValueError("Outer fold has no candidates")
    scores = checked_scores(
        fold, calibration, evaluation, context["cache"][fold], cache_payload)
    validate_encoder_cache(fold, calibration, evaluation, context["cache"][fold])
    calibration_matrix = matrix(
        calibration, scores["calibration_base"], scores["calibration_legacy"],
        scores["calibration_llm"], annotations)
    evaluation_matrix = matrix(
        evaluation, scores["evaluation_base"], scores["evaluation_legacy"],
        scores["evaluation_llm"], annotations)
    if calibration_matrix.shape[1] != LLM_DIM or evaluation_matrix.shape[1] != LLM_DIM:
        raise ValueError("Extended feature width differs")
    holdouts = row_folds(calibration.rows)
    body_scores, body_entries = chain_final.body_oof(
        calibration, calibration_matrix, holdouts)
    result = chain.chain_fold(
        calibration, calibration_matrix, body_scores, holdouts, seed=CHAIN_SEED)
    full_model, full_evaluation_scores = fit_predict(
        CHAIN_MODEL, calibration_matrix, candidate_labels(calibration), evaluation_matrix)
    full_calibration_scores = score_estimator(full_model, calibration_matrix)
    evaluation_records = make_records(evaluation, full_evaluation_scores)
    evaluation_scores = reject_scores(result["full_head"], evaluation_records)
    texts = decision_texts(evaluation_records, evaluation_scores, result["thresholds"])
    result_metrics = metrics(evaluation_records, texts)
    folder = Path(cv_root) / f"fold_{fold}"
    folder.mkdir(parents=True, exist_ok=False)
    model_hashes = {
        **save_body(
            folder, body_entries, body_scores, holdouts, full_model,
            full_calibration_scores, full_evaluation_scores),
        **save_heads(folder, result["details"], result["full_head"]),
    }
    save_chain(
        folder, result, evaluation_records, evaluation_scores, texts, result_metrics)
    entry = {
        "fold": fold,
        "rows": {name: len(parts[name]) for name in ("fit", "calibration", "evaluation")},
        "groups": {name: len({row["group"] for row in parts[name]})
                   for name in ("fit", "calibration", "evaluation")},
        "candidates": {
            "calibration": len(calibration.candidates),
            "evaluation": len(evaluation.candidates),
            "calibration_signature": candidate_signature(calibration),
            "evaluation_signature": candidate_signature(evaluation),
        },
        "holdouts": holdouts,
        "thresholds": result["thresholds"],
        "body_oof": body_scores,
        "evaluation": {
            "records": len(evaluation_records),
            "predictions": len(texts),
            "none_targets": sum(record["target"] == "NONE" for record in evaluation_records),
            "multi_candidate_rows": sum(
                record["n_candidates"] > 1 for record in evaluation_records),
        },
        "services": {
            key: int(result_metrics["Services"][key]) for key in ("T", "P", "C")
        },
        "metrics": result_metrics,
        "metric_line": metric_line(result_metrics),
        "control": {
            "fold_metric": control["fold_metrics"][fold],
            "delta": result_metrics["macro_f1"] - control["fold_metrics"][fold]["macro_f1"],
        },
        "models": model_hashes,
    }
    exclusive_write(folder / "fold.json", entry)
    return entry, evaluation_records, texts


def cv(output=OUTPUT):
    cv_root = Path(output) / "cv"
    check_cpu_only()
    prepare_output(cv_root)
    torch.set_num_threads(4)
    started = time.monotonic()
    context = load_context()
    reference_plan = read_json(LLM_CV / "plan.json")
    annotations = load_annotations(GENERATION, context["rows"])
    cache = load_llm_cache()
    control = load_control(context)
    state = cv_state(context, reference_plan, control)
    check_cv_state(state, context, reference_plan, control)
    plan = build_plan(context, control, state, len(annotations))
    if tuple(plan) != PLAN_KEYS:
        raise ValueError("Cue refinement CV plan schema differs")
    exclusive_write(cv_root / "plan.json", plan)
    folds = []
    records = []
    texts = []
    for fold in range(FOLDS):
        entry, evaluation_records, evaluation_texts = run_fold(
            context, cache[fold], annotations, fold, cv_root, control)
        folds.append(entry)
        records.extend(evaluation_records)
        texts.extend(evaluation_texts)
        check_cv_state(state, context, reference_plan, control)
        print(json.dumps({"fold": fold, "metric_line": entry["metric_line"]}), flush=True)
    summary = summarize(records, texts, control, folds, VARIANT)
    report = build_report(started, folds, summary, control, state)
    if tuple(report) != REPORT_KEYS:
        raise ValueError("Cue refinement CV report schema differs")
    exclusive_write(cv_root / "report.json", report)
    check_cv_state(state, context, reference_plan, control)
    print(json.dumps({
        "passed": report["passed"], "winner": report["winner"],
        "metric_line": report["metric_line"], "elapsed_seconds": report["elapsed_seconds"],
    }), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args(argv)
    cv(args.output)


if __name__ == "__main__":
    main()
