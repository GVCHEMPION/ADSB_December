import argparse
import hashlib
import json
import time
from pathlib import Path

from baseline import Encoded
from boosting_trial import (
    CONFIDENCE, FOLDS, PARAMS, REPETITIONS, assert_partition, candidate_indices,
    candidate_labels, candidate_signature, environment_versions, load_context, read_json,
    verify_spans,
)
from cb_crossfit import K, SALT, crossfit_calibration, save_model
from llm_rewriting import load_annotations
from llm_rewriting_trial import check_llm_rewrite_state
from llm_stack import LLM_DIM, matrix as extended_matrix
from llm_stack_trial import (
    GENERATION_FILES, LLM_STACK_SOURCES, checked_scores, group_hash, load_llm_cache,
    stack_state, verify_llm_reference,
)
from round2 import digest, metrics, outer_split, paired_interval
from timeline_trial import exclusive_write, validate_encoder_cache


OUTPUT = Path("artifacts/cb_crossfit")
STACK = Path("artifacts/llm_stack")
LLM_CV = Path("artifacts/llm_rewriting_cv")
GENERATION = Path("artifacts/llm_rewriting")
V3_REPORT = STACK / "report.json"
V3_AUDIT = STACK / "audit.json"
V3_OUTER = STACK / "outer_predictions.json"
WINNER = "catboost"
VARIANT = "catboost_crossfit"
V3_CV_MACRO = 0.8363727972656375
V3_CV_EXACT = "0.8363727973"
V3_VAL_MACRO = 0.8408875805844838
MAX_CATEGORY_DROP = 0.02
MIN_FOLD_IMPROVEMENTS = 3
CB_SOURCES = tuple(dict.fromkeys((
    "cb_crossfit.py", "cb_crossfit_trial.py", "test_cb_crossfit.py", "test_cb_crossfit_trial.py",
    *LLM_STACK_SOURCES,
)))
PLAN_KEYS = (
    "protocol", "phase", "variant", "k", "salt", "folds", "model", "params", "confidence",
    "repetitions", "gate", "control", "features", "annotations", "state", "environment",
    "cleaning", "limitations",
)
REPORT_KEYS = (
    "protocol", "phase", "complete", "passed", "winner", "variant", "gates", "metrics",
    "control", "interval", "fold_improvements", "category_deltas", "folds", "limitations",
    "elapsed_seconds", "state_sha256",
)
LIMITATIONS = (
    "One cross-fit CatBoost variant only; no grid, bagging, or hyperparameter search is used.",
    "Thresholds are tuned on calibration OOF scores only; full-calibration in-sample scores are diagnostic.",
    "The 99% interval is a per-comparison paired group interval, not a familywise guarantee.",
    "Encoder and LLM score caches are reused through source-pinned guards; no encoder or LLM is recomputed.",
    "Only CV is run in this phase; final fit, validation, and submission are separate guarded stages.",
)


def source_hashes():
    return {path: digest(path) for path in CB_SOURCES}


def answer_and_platform_hashes():
    paths = (
        "answer.csv",
        "artifacts/submission_v1/answer.csv",
        "artifacts/submission_v1/platform_result.json",
        "artifacts/submission_v2/answer.csv",
        "artifacts/submission_v2/platform_result.json",
        "artifacts/submission_v3_candidate/answer.csv",
        "artifacts/submission_v3_candidate/platform_result.json",
        "artifacts/submission_v3_candidate/candidate_report.json",
        "artifacts/submission_v3_candidate/audit.json",
        "artifacts/submission_v3_candidate/scores.json",
        "artifacts/submission_v3_candidate/records.json",
        "artifacts/submission_v3_candidate/predictions.json",
    )
    return {path: digest(path) for path in paths}


def cv_state(context, reference_plan):
    state = stack_state(context, reference_plan)
    state["cb_crossfit_source_sha256"] = source_hashes()
    state["cb_crossfit_reference_sha256"] = {
        "artifacts/llm_stack/plan.json": digest(STACK / "plan.json"),
        "artifacts/llm_stack/report.json": digest(V3_REPORT),
        "artifacts/llm_stack/audit.json": digest(V3_AUDIT),
        "artifacts/llm_stack/outer_predictions.json": digest(V3_OUTER),
    }
    state["annotation_sha256"] = {
        str(GENERATION / name): digest(GENERATION / name) for name in GENERATION_FILES
    }
    state["answer_platform_sha256"] = answer_and_platform_hashes()
    return state


def check_cv_state(state, context, reference_plan):
    if cv_state(context, reference_plan) != state:
        raise ValueError("Frozen cross-fit input or source state changed")


def check_v3_control(report, audit, outer, expected_order, report_sha, audit_sha):
    if audit.get("report_sha256") != report_sha:
        raise ValueError("v3 CV audit report hash differs")
    if audit.get("winner") != WINNER or WINNER not in audit.get("eligible", []):
        raise ValueError("v3 CV audit winner differs")
    if audit.get("sources_data_caches_annotations_environment_unchanged") is not True:
        raise ValueError("v3 CV audit input state differs")
    if report.get("winner") != WINNER or WINNER not in report.get("eligible", []):
        raise ValueError("v3 CV report winner differs")
    metrics_value = report["results"][WINNER]["metrics"]["macro_f1"]
    if f"{metrics_value:.10f}" != V3_CV_EXACT:
        raise ValueError("v3 CV macro-F1 differs")
    if outer.get("order") != expected_order:
        raise ValueError("v3 CV prediction order differs")
    records = outer["records"][WINNER]
    texts = outer["texts"][WINNER]
    if len(records) != len(texts):
        raise ValueError("v3 CV record and prediction counts differ")
    if [row["chat_id"] for row in records] != expected_order:
        raise ValueError("v3 CV record order differs")
    result = metrics(records, texts)
    if result != report["results"][WINNER]["metrics"]:
        raise ValueError("v3 CV reconstructed metrics differ")
    return {
        "name": "v3 llm_stack catboost", "macro_f1": result["macro_f1"],
        "metrics": result, "texts": texts, "records": records,
        "fold_metrics": [report["folds"][fold]["metrics"][WINNER] for fold in range(FOLDS)],
        "fold_thresholds": [report["folds"][fold]["thresholds"][WINNER] for fold in range(FOLDS)],
        "report_sha256": report_sha, "audit_sha256": audit_sha,
    }


def load_v3_control(context):
    report = read_json(V3_REPORT)
    audit = read_json(V3_AUDIT)
    outer = read_json(V3_OUTER)
    expected_order = [row["chat_id"] for row in context["historical"]["records"]]
    return check_v3_control(
        report, audit, outer, expected_order, digest(V3_REPORT), digest(V3_AUDIT))


def prepare_cv(cv_root):
    cv_root = Path(cv_root)
    if (cv_root / "report.json").exists():
        raise ValueError("Cross-fit CV already completed")
    if (cv_root / "plan.json").exists():
        raise ValueError("Cross-fit CV already started")
    if (cv_root / "fold_0").exists():
        raise ValueError("Cross-fit CV folds already exist")
    cv_root.mkdir(parents=True, exist_ok=True)


def build_plan(context, control, state, annotation_count):
    return {
        "protocol": "cb-crossfit-cv-v1", "phase": "cv_plan", "variant": VARIANT,
        "k": K, "salt": SALT, "folds": FOLDS, "model": WINNER,
        "params": PARAMS[WINNER], "confidence": CONFIDENCE, "repetitions": REPETITIONS,
        "gate": {
            "primary": "99% paired group interval low > 0 and exact macro-F1 > v3",
            "fold_improvements": "at least 3 of 5 outer fold macro-F1 deltas > 0",
            "category_drop": "no pooled category F1 drop greater than 0.02",
            "one_variant": True, "familywise_99_guarantee": False,
            "adaptive_series": False,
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
        "annotations": {"directory": str(GENERATION), "rows": annotation_count},
        "state": state, "environment": environment_versions(),
        "cleaning": context["cleaning"], "limitations": list(LIMITATIONS),
    }


def digest_map(payload):
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def build_report(started, folds, summary, control, state):
    return {
        "protocol": "cb-crossfit-cv-v1", "phase": "cv_complete", "complete": True,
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


def check_pooled_alignment(records, texts, control):
    if not (len(records) == len(texts) == len(control["records"])
            == len(control["texts"])):
        raise ValueError("Pooled cross-fit rows are not aligned with v3")
    for row, reference in zip(records, control["records"]):
        for key in ("chat_id", "group", "vertical", "target"):
            if key not in row or key not in reference or row[key] != reference[key]:
                raise ValueError(f"Pooled cross-fit {key} differs from v3")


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
        for vertical in ("Goods", "Transport", "Realty", "Services")
    }
    category_ok = all(delta >= -MAX_CATEGORY_DROP for delta in category_deltas.values())
    passed = primary and fold_ok and category_ok
    return {
        "passed": bool(passed), "winner": VARIANT if passed else None,
        "metrics": result, "interval": interval, "fold_improvements": improved,
        "category_deltas": category_deltas,
        "gates": {
            "primary_macro_interval": {
                "criterion": "99% paired group interval low > 0 and exact macro-F1 > v3",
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


def fold_entry(fold, parts, calibration, evaluation, result, control, model_hashes):
    fold_rows = result["row_folds"]
    holdout_candidates = [candidate_indices(calibration, rows) for rows in fold_rows]
    fit_candidates = [
        [index for other, rows in enumerate(holdout_candidates) if other != item for index in rows]
        for item in range(len(holdout_candidates))
    ]
    result_metrics = metrics(result["records"], result["texts"])
    return {
        "fold": fold,
        "rows": {name: len(parts[name]) for name in ("fit", "calibration", "evaluation")},
        "groups": {name: len({row["group"] for row in parts[name]})
                   for name in ("fit", "calibration", "evaluation")},
        "inner": {
            "holdout_rows": fold_rows,
            "holdout_candidates": holdout_candidates,
            "fit_candidates": fit_candidates,
            "holdout_group_counts": [len({calibration.rows[index]["group"] for index in rows})
                                     for rows in fold_rows],
            "holdout_groups_sha256": [group_hash([calibration.rows[index] for index in rows])
                                      for rows in fold_rows],
        },
        "oof": {
            "candidates": len(result["oof_scores"]),
            "assigned": sum(value is not None for value in result["oof_scores"]),
            "mean": result["diagnostic"]["oof_mean"],
        },
        "candidate_signatures": {
            "calibration": candidate_signature(calibration),
            "evaluation": candidate_signature(evaluation),
        },
        "thresholds": result["thresholds"],
        "metrics": result_metrics,
        "control": {
            "fold_metric": control["fold_metrics"][fold],
            "delta": result_metrics["macro_f1"] - control["fold_metrics"][fold]["macro_f1"],
        },
        "diagnostics": result["diagnostic"],
        "models": model_hashes,
    }


def run_fold(context, cache, annotations, fold, cv_root, control):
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
    labels = candidate_labels(calibration)
    result = crossfit_calibration(
        calibration_matrix, labels, calibration, evaluation_matrix, evaluation)
    folder = Path(cv_root) / f"fold_{fold}"
    folder.mkdir(parents=True, exist_ok=False)
    model_hashes = {}
    for index, estimator in enumerate(result["models"]):
        name = f"inner_{index}.pkl"
        model_hashes[name] = save_model(folder / name, estimator)
    model_hashes["full.pkl"] = save_model(folder / "full.pkl", result["estimator"])
    entry = fold_entry(
        fold, parts, calibration, evaluation, result, control, model_hashes)
    exclusive_write(folder / "score_vectors.json", {
        "oof": result["oof_scores"], "in_sample": result["in_sample_scores"],
        "evaluation": result["evaluation_scores"], "thresholds": result["thresholds"],
        "diagnostic": result["diagnostic"],
    })
    exclusive_write(folder / "fold_predictions.json", {
        "records": result["records"], "texts": result["texts"],
        "scores": result["evaluation_scores"],
    })
    exclusive_write(folder / "fold.json", entry)
    return entry, result


def cv(output=OUTPUT):
    output = Path(output)
    cv_root = output / "cv"
    prepare_cv(cv_root)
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
        raise ValueError("Cross-fit CV plan schema differs")
    exclusive_write(cv_root / "plan.json", plan)
    folds = []
    records = []
    texts = []
    for fold in range(FOLDS):
        entry, result = run_fold(context, cache, annotations, fold, cv_root, control)
        folds.append(entry)
        records.extend(result["records"])
        texts.extend(result["texts"])
        print(json.dumps({"fold": fold, "macro_f1": entry["metrics"]["macro_f1"]}), flush=True)
    check_cv_state(state, context, reference_plan)
    summary = summarize(records, texts, control, folds)
    report = build_report(started, folds, summary, control, state)
    if tuple(report) != REPORT_KEYS:
        raise ValueError("Cross-fit CV report schema differs")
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
