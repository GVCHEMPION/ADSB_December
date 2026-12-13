import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

import cheap_heads as heads
import semantic_head_trial as ht
from baseline import Encoded
from boosting_trial import assert_partition, environment_versions, load_context, read_json
from chain_crossfit import assemble_row_probabilities
from chain_crossfit_trial import load_a_documents, load_a_fold
from llm_rewriting import load_annotations
from llm_rewriting_trial import check_llm_rewrite_state
from llm_stack_trial import checked_scores, load_llm_cache, verify_llm_reference
from reserve_common import CONTROL_MACRO, load_control, metric_line, summarize
from round2 import digest, metrics, outer_split
from semantic_head import make_semantic_records
from timeline_trial import exclusive_write, validate_encoder_cache


FOLDS = ht.FOLDS
OUTER_K = ht.OUTER_K
INNER_K = ht.INNER_K
INNER_SALT = ht.INNER_SALT
SEED = ht.SEED
CHAIN_CV = ht.CHAIN_CV
A_CV = ht.A_CV
LLM_CV = ht.LLM_CV
GENERATION = ht.GENERATION
A_MODEL_NAMES = ht.A_MODEL_NAMES
OUTPUTS = {
    "nonlinear": Path("artifacts/nonlinear_head/cv"),
    "balanced": Path("artifacts/balanced_head/cv"),
}
SOURCES = (
    "cheap_heads.py", "cheap_head_trial.py",
    "test_cheap_heads.py", "test_cheap_head_trial.py",
    "semantic_head.py", "semantic_head_trial.py", "refusal.py",
    "reserve_common.py", "chain_final.py",
)
PLAN_KEYS = (
    "protocol", "phase", "name", "variant", "folds", "outer_k", "inner_k", "inner_salt",
    "seed", "features", "head", "gate", "control", "anchors", "replay", "annotations",
    "state", "environment", "cleaning", "limitations",
)
REPORT_KEYS = (
    "protocol", "phase", "complete", "passed", "winner", "name", "variant", "head", "gates",
    "metrics", "metric_line", "control", "interval", "fold_improvements", "category_deltas",
    "services_errors", "folds", "limitations", "elapsed_seconds", "state_sha256",
)
LIMITATIONS = (
    "One cheap head configuration only; no grid, seed, threshold, or feature search is used.",
    "Every reused body model is replayed on CPU from its local artifact before its scores are used; no CatBoost body is retrained.",
    "Inner head scores come from the saved two-fold chain body out-of-fold vectors, never from A scores sliced to the head training rows.",
    "Head thresholds are tuned on whole-chain out-of-fold probabilities only; saved reference thresholds are not used.",
    "The 99% interval is a per-comparison paired group interval, not a familywise guarantee.",
    "Only CV is run in this phase; final fit, validation, and submission are separate guarded stages.",
)
VARIANT_LIMITATIONS = {
    "nonlinear": (
        "The nonlinear head uses the 29 semantic inputs and a fixed 29-8-1 tanh MLP; it is not a grid.",
    ),
    "balanced": (
        "The balanced head uses only the 17 original refusal inputs; tags never enter its features or normalization.",
        "Category weights are N/(4*n_category) over fit rows after NONE exclusion, with no positive-class weighting.",
    ),
}


def digest_map(payload):
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def source_hashes(root=Path(".")):
    return {name: digest(Path(root) / name) for name in SOURCES}


def variant_config(name):
    if name not in OUTPUTS:
        raise ValueError("Unknown cheap head variant")
    return {
        "name": name,
        "protocol": f"cheap-{name}-head-cv-v1",
        "variant": f"catboost_chain_{name}_head",
        "cv": str(OUTPUTS[name]),
    }


def head_config(name):
    if name not in OUTPUTS:
        raise ValueError("Unknown cheap head variant")
    optimizer = {
        "name": "AdamW", "lr": heads.LR, "weight_decay": heads.WEIGHT_DECAY,
        "steps": heads.STEPS,
    }
    if name == "nonlinear":
        return {
            "module": "cheap_heads.NonlinearRejectionModel",
            "features": heads.NONLINEAR_FEATURES,
            "feature_function": "semantic_head.features",
            "hidden_width": heads.HIDDEN_WIDTH,
            "hidden_activation": "tanh",
            "output": "logit",
            "normalization": "train-only mean and standard deviation",
            "loss": "unweighted binary_cross_entropy_with_logits",
            "category_weighting": False,
            "positive_class_weighting": False,
            "optimizer": optimizer, "seed": heads.SEED,
            "labels": "raw best text equals gold text and gold is not NONE",
            "none_rows": "excluded from head fit and fixed to NONE with score zero",
        }
    return {
        "module": "refusal.RejectionModel",
        "features": heads.BALANCED_FEATURES,
        "feature_function": "refusal._features",
        "normalization": "unweighted train-only mean and standard deviation",
        "loss": "elementwise binary_cross_entropy_with_logits reduction none weighted by N/(4*n_category)",
        "category_weighting": True,
        "positive_class_weighting": False,
        "optimizer": optimizer, "seed": heads.SEED,
        "labels": "raw best text equals gold text and gold is not NONE",
        "none_rows": "excluded from head fit and fixed to NONE with score zero",
        "category_guard": "every category needs fit rows",
    }


def cv_state(context, reference_plan, variant):
    state = ht.cv_state(context, reference_plan)
    state["cheap_source_sha256"] = source_hashes()
    state["cheap_variant_sha256"] = digest_map(head_config(variant))
    return state


def check_cv_state(state, context, reference_plan, variant):
    if cv_state(context, reference_plan, variant) != state:
        raise ValueError("Frozen cheap head input or source state changed")


def check_cpu_only():
    if torch.cuda.is_available():
        raise RuntimeError(
            "Cheap head CV is CPU-only; set CUDA_VISIBLE_DEVICES=-1 before running")


def prepare_cv(cv_root):
    cv_root = Path(cv_root)
    if (cv_root / "report.json").exists():
        raise ValueError("Cheap head CV already completed")
    if (cv_root / "plan.json").exists():
        raise ValueError("Cheap head CV already started")
    if (cv_root / "fold_0").exists():
        raise ValueError("Cheap head CV folds already exist")
    cv_root.mkdir(parents=True, exist_ok=True)


def build_plan(context, control, state, annotation_count, variant):
    config = variant_config(variant)
    return {
        "protocol": config["protocol"], "phase": "cv_plan", "name": config["name"],
        "variant": config["variant"],
        "folds": FOLDS, "outer_k": OUTER_K, "inner_k": INNER_K, "inner_salt": INNER_SALT,
        "seed": SEED,
        "features": {
            "width": head_config(variant)["features"],
            "records": "semantic_head.make_semantic_records",
            "matrix": "chain_crossfit_trial extended matrix, 131 columns",
            "tags_used": variant == "nonlinear",
            "target_independent": True,
        },
        "head": head_config(variant),
        "gate": {
            "primary": f"99% paired group interval low > 0 and exact macro-F1 > frozen v4 chain {CONTROL_MACRO}",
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
        "anchors": {
            "a_report_sha256": digest(A_CV / "report.json"),
            "a_audit_sha256": digest(A_CV / "audit.json"),
            "chain_report_sha256": digest(CHAIN_CV / "report.json"),
            "chain_audit_sha256": digest(CHAIN_CV / "audit.json"),
            "a_models_verified": FOLDS * len(A_MODEL_NAMES),
            "chain_models_verified": FOLDS * OUTER_K * INNER_K,
        },
        "replay": {
            "a_body_models": FOLDS * len(A_MODEL_NAMES),
            "chain_body_models": FOLDS * OUTER_K * INNER_K,
            "new_head_models": FOLDS * (OUTER_K + 1),
            "a_folds": FOLDS, "chain_heads": FOLDS * OUTER_K,
            "device": "cpu",
        },
        "annotations": {"directory": str(GENERATION), "rows": annotation_count},
        "state": state, "environment": environment_versions(),
        "cleaning": context["cleaning"],
        "limitations": list(LIMITATIONS) + list(VARIANT_LIMITATIONS[variant]),
    }


def build_report(started, folds, summary, control, state, variant):
    config = variant_config(variant)
    return {
        "protocol": config["protocol"], "phase": "cv_complete", "complete": True,
        "passed": summary["passed"], "winner": summary["winner"],
        "name": config["name"], "variant": config["variant"],
        "head": head_config(variant),
        "gates": summary["gates"], "metrics": summary["metrics"],
        "metric_line": metric_line(summary["metrics"]),
        "control": {
            "name": control["name"], "macro_f1": control["macro_f1"],
            "metric_line": metric_line(control["metrics"]),
            "fold_metrics": control["fold_metrics"],
        },
        "interval": summary["interval"], "fold_improvements": summary["fold_improvements"],
        "category_deltas": summary["category_deltas"],
        "services_errors": ht.merge_service_counts(
            [fold["services_errors"] for fold in folds]),
        "folds": folds, "limitations": list(LIMITATIONS) + list(VARIANT_LIMITATIONS[variant]),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "state_sha256": digest_map(state),
    }


def save_variant_fold(folder, fold, parts, calibration, evaluation, a_fold, replay, details,
                      result, control, variant):
    entry, records, texts = ht.save_fold(
        folder, fold, parts, calibration, evaluation, a_fold, replay, details, result, control)
    if variant != "balanced":
        return entry, records, texts
    folder = Path(folder)
    metadata_hashes = {}
    for detail in details:
        name = f"head_{detail['index']}"
        path = folder / name / "balanced_weights.json"
        exclusive_write(path, heads.fit_metadata(detail["training_records"]))
        metadata_hashes[name] = digest(path)
    path = folder / "balanced_weights.json"
    exclusive_write(path, heads.fit_metadata(result["frame_records"]))
    metadata_hashes["full"] = digest(path)
    entry = dict(entry, balanced_weights_sha256=metadata_hashes)
    (folder / "fold.json").write_text(
        json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
    return entry, records, texts


def run_fold(context, cache, annotations, fold, cv_root, control, a_documents, variant,
             fit=None, score=None):
    fit = heads.fit_head if fit is None else fit
    score = heads.head_scores if score is None else score
    parts = outer_split(context["rows"], fold)
    assert_partition(parts)
    calibration = Encoded(parts["calibration"])
    evaluation = Encoded(parts["evaluation"])
    ht.verify_spans(calibration)
    ht.verify_spans(evaluation)
    if not calibration.candidates or not evaluation.candidates:
        raise ValueError("Outer fold has no candidates")
    scores = checked_scores(
        fold, calibration, evaluation, context["cache"][fold], cache[fold])
    validate_encoder_cache(fold, calibration, evaluation, context["cache"][fold])
    calibration_matrix = ht.checked_matrix(
        calibration, scores["calibration_base"], scores["calibration_legacy"],
        scores["calibration_llm"], annotations, fold)
    evaluation_matrix = ht.checked_matrix(
        evaluation, scores["evaluation_base"], scores["evaluation_legacy"],
        scores["evaluation_llm"], annotations, fold)
    a_fold = load_a_fold(calibration, evaluation, fold, a_documents[2])
    chain_doc = ht.chain_documents(fold, calibration, evaluation, a_fold)
    replay = ht.verify_a_bodies(
        calibration, evaluation, calibration_matrix, evaluation_matrix, fold, a_fold)
    if replay["a_evaluation"] != chain_doc["a_evaluation"]:
        raise ValueError("Chain A evaluation scores differ from body replay")
    entries = chain_doc["entry"]["inner"]
    if len(entries) != len(a_fold["holdout_rows"]):
        raise ValueError("Chain head count differs from A holdouts")
    parts_by_head = []
    details = []
    for number, entry in enumerate(entries):
        inner = ht.verify_inner_head(
            calibration, calibration_matrix, annotations, fold, number, entry, a_fold)
        head = fit(inner["training_records"], variant, seed=SEED)
        probabilities = score(head, inner["holdout_records"], variant)
        parts_by_head.append({
            "rows": inner["holdout_rows"], "probabilities": probabilities})
        details.append({
            "index": number, "head": head, "probabilities": probabilities,
            "training_rows": inner["training_rows"], "holdout_rows": inner["holdout_rows"],
            "training_candidates": inner["training_candidates"],
            "holdout_candidates": inner["holdout_candidates"], "folds": inner["folds"],
            "labels": inner["labels"], "models": inner["models"], "oof": inner["oof"],
            "a_oof_scores": inner["a_oof_scores"],
            "training_records": inner["training_records"],
            "holdout_records": inner["holdout_records"],
        })
    row_probabilities = assemble_row_probabilities(len(calibration.rows), parts_by_head)
    frame_records = make_semantic_records(calibration, replay["a_oof"], annotations)
    thresholds = ht.fold_thresholds(frame_records, row_probabilities)
    full_head = fit(frame_records, variant, seed=SEED)
    evaluation_records = make_semantic_records(
        evaluation, replay["a_evaluation"], annotations)
    evaluation_probabilities = score(full_head, evaluation_records, variant)
    texts = ht.fold_texts(evaluation_records, evaluation_probabilities, thresholds)
    result = {
        "full_head": full_head, "frame_records": frame_records,
        "row_probabilities": row_probabilities, "thresholds": thresholds,
        "evaluation_records": evaluation_records,
        "evaluation_probabilities": evaluation_probabilities, "texts": texts,
        "metrics": metrics(evaluation_records, texts),
        "services_errors": ht.service_counts(evaluation, evaluation_records, texts),
    }
    return save_variant_fold(
        Path(cv_root) / f"fold_{fold}", fold, parts, calibration, evaluation, a_fold, replay,
        details, result, control, variant)


def cv(variant, output=None):
    config = variant_config(variant)
    check_cpu_only()
    cv_root = Path(output) if output is not None else Path(config["cv"])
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
    control = load_control(context)
    a_documents = load_a_documents(context, reference_plan)
    state = cv_state(context, reference_plan, variant)
    check_cv_state(state, context, reference_plan, variant)
    plan = build_plan(context, control, state, len(annotations), variant)
    if tuple(plan) != PLAN_KEYS:
        raise ValueError("Cheap head CV plan schema differs")
    exclusive_write(cv_root / "plan.json", plan)
    folds = []
    records = []
    texts = []
    for fold in range(FOLDS):
        entry, evaluation_records, evaluation_texts = run_fold(
            context, cache, annotations, fold, cv_root, control, a_documents, variant)
        folds.append(entry)
        records.extend(evaluation_records)
        texts.extend(evaluation_texts)
        check_cv_state(state, context, reference_plan, variant)
        print(json.dumps({
            "fold": fold, "metric_line": metric_line(entry["metrics"])}), flush=True)
    summary = summarize(records, texts, control, folds, config["variant"])
    report = build_report(started, folds, summary, control, state, variant)
    if tuple(report) != REPORT_KEYS:
        raise ValueError("Cheap head CV report schema differs")
    exclusive_write(cv_root / "report.json", report)
    check_cv_state(state, context, reference_plan, variant)
    print(json.dumps({
        "passed": report["passed"], "winner": report["winner"],
        "metric_line": report["metric_line"], "gates": report["gates"],
        "elapsed_seconds": report["elapsed_seconds"],
    }), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, choices=("nonlinear", "balanced"))
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    cv(args.variant, args.output)


if __name__ == "__main__":
    main()
