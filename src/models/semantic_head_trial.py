import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from baseline import Encoded, tune_thresholds
from boosting_trial import (
    FOLDS, assert_partition, candidate_indices, candidate_signature, check_scores,
    environment_versions, load_context, read_json, score_estimator, slice_data, take_rows,
    verify_spans,
)
from cb_crossfit import row_folds
from cb_crossfit_trial import MAX_CATEGORY_DROP, MIN_FOLD_IMPROVEMENTS
from chain_crossfit import K as INNER_K
from chain_crossfit import SALT as INNER_SALT
from chain_crossfit import assemble_row_probabilities, check_holdout_exclusion, \
    check_inner_group_split, complement_rows, record_label_counts
from chain_crossfit_trial import cv_state as chain_cv_state
from chain_crossfit_trial import load_a_documents, load_a_fold
from decision_trial import save_head
from llm_rewriting import load_annotations
from llm_rewriting_trial import check_llm_rewrite_state
from llm_stack import LLM_DIM, TAG_KEYS, matrix as extended_matrix
from llm_stack_trial import checked_scores, load_llm_cache, verify_llm_reference
from refusal import N_FEATURES as BASE_FEATURES
from refusal import make_records
from reserve_common import CONTROL_MACRO, load_control, metric_line, summarize
from round2 import as_best, digest, metrics, outer_split, predictions
from semantic_head import (
    LR, N_FEATURES, STEPS, TAG_WIDTH, WEIGHT_DECAY, fit_semantic_rejector,
    make_semantic_records, semantic_scores,
)
from timeline_trial import exclusive_write, validate_encoder_cache


OUTPUT = Path("artifacts/semantic_head")
CHAIN_CV = Path("artifacts/chain_crossfit/cv")
A_CV = Path("artifacts/cb_crossfit/cv")
LLM_CV = Path("artifacts/llm_rewriting_cv")
GENERATION = Path("artifacts/llm_rewriting")
PROTOCOL = "semantic-head-cv-v1"
VARIANT = "catboost_chain_semantic_head"
SEED = 731
OUTER_K = 3
A_MODEL_NAMES = ("inner_0.pkl", "inner_1.pkl", "inner_2.pkl", "full.pkl")
CHAIN_HEAD_FILES = ("head.pt", "inner.json", "holdout.json", "cb_0.pkl", "cb_1.pkl")
SEMANTIC_SOURCES = (
    "semantic_head.py", "semantic_head_trial.py",
    "test_semantic_head.py", "test_semantic_head_trial.py",
    "reserve_common.py", "test_reserve_common.py",
    "chain_final.py", "test_chain_final.py",
)
PLAN_KEYS = (
    "protocol", "phase", "variant", "folds", "outer_k", "inner_k", "inner_salt", "seed",
    "features", "head", "gate", "control", "anchors", "replay", "annotations", "state",
    "environment", "cleaning", "limitations",
)
REPORT_KEYS = (
    "protocol", "phase", "complete", "passed", "winner", "variant", "gates", "metrics",
    "metric_line", "control", "interval", "fold_improvements", "category_deltas",
    "services_errors", "folds", "limitations", "elapsed_seconds", "state_sha256",
)
LIMITATIONS = (
    "One semantic head configuration only; no grid, seed, threshold, or feature search is used.",
    "The head sees only the raw best candidate text and its semantic tags; ranking and the selected text are unchanged from the frozen chain.",
    "Every reused body model is replayed on CPU from its local artifact before its scores are used; no CatBoost body is retrained.",
    "Inner head scores come from the saved two-fold chain body out-of-fold vectors, never from A scores sliced to the head training rows.",
    "Head thresholds are tuned on whole-chain out-of-fold probabilities only; saved reference thresholds are not used.",
    "The 99% interval is a per-comparison paired group interval, not a familywise guarantee.",
    "Only CV is run in this phase; final fit, validation, and submission are separate guarded stages.",
)


def digest_map(payload):
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def semantic_source_hashes(root=Path(".")):
    return {name: digest(Path(root) / name) for name in SEMANTIC_SOURCES}


def reused_paths():
    paths = [
        "artifacts/cb_crossfit/cv/plan.json",
        "artifacts/cb_crossfit/cv/report.json",
        "artifacts/cb_crossfit/cv/audit.json",
        "artifacts/chain_crossfit/cv/plan.json",
        "artifacts/chain_crossfit/cv/report.json",
        "artifacts/chain_crossfit/cv/audit.json",
    ]
    for fold in range(FOLDS):
        for name in ("fold.json", "score_vectors.json", "fold_predictions.json", *A_MODEL_NAMES):
            paths.append(f"artifacts/cb_crossfit/cv/fold_{fold}/{name}")
        for name in ("fold.json", "chain_oof.json", "evaluation.json", "full.pt"):
            paths.append(f"artifacts/chain_crossfit/cv/fold_{fold}/{name}")
        for head in range(OUTER_K):
            for name in CHAIN_HEAD_FILES:
                paths.append(f"artifacts/chain_crossfit/cv/fold_{fold}/head_{head}/{name}")
    return paths


def reused_hashes(root=Path(".")):
    return {path: digest(Path(root) / path) for path in reused_paths()}


def cv_state(context, reference_plan):
    state = chain_cv_state(context, reference_plan)
    state["semantic_source_sha256"] = semantic_source_hashes()
    state["semantic_reused_sha256"] = reused_hashes()
    return state


def check_cv_state(state, context, reference_plan):
    if cv_state(context, reference_plan) != state:
        raise ValueError("Frozen semantic input or source state changed")


def check_cpu_only():
    if torch.cuda.is_available():
        raise RuntimeError(
            "Semantic head CV is CPU-only; set CUDA_VISIBLE_DEVICES=-1 before running")


def prepare_cv(cv_root):
    cv_root = Path(cv_root)
    if (cv_root / "report.json").exists():
        raise ValueError("Semantic CV already completed")
    if (cv_root / "plan.json").exists():
        raise ValueError("Semantic CV already started")
    if (cv_root / "fold_0").exists():
        raise ValueError("Semantic CV folds already exist")
    cv_root.mkdir(parents=True, exist_ok=True)


def checked_matrix(data, base, legacy, llm, annotations, fold):
    matrix = extended_matrix(data, base, legacy, llm, annotations)
    if matrix.shape[1] != LLM_DIM:
        raise ValueError(f"fold {fold} extended feature width differs")
    return matrix


def verified_model(path, expected):
    path = Path(path)
    if digest(path) != expected:
        raise ValueError("Frozen body model file changed")
    with open(path, "rb") as stream:
        return pickle.load(stream)


def verify_a_bodies(calibration, evaluation, calibration_matrix, evaluation_matrix, fold, a_fold):
    if set(a_fold["models"]) != set(A_MODEL_NAMES):
        raise ValueError("A body model names differ")
    for number, rows in enumerate(a_fold["holdout_rows"]):
        indices = candidate_indices(calibration, rows)
        if indices != a_fold["holdout_candidates"][number]:
            raise ValueError("A body holdout candidates differ")
        model = verified_model(
            A_CV / f"fold_{fold}" / f"inner_{number}.pkl", a_fold["models"][f"inner_{number}.pkl"])
        scores = score_estimator(model, calibration_matrix[indices])
        if scores != [a_fold["oof"][index] for index in indices]:
            raise ValueError("A body replay scores differ from OOF subset")
    full = verified_model(A_CV / f"fold_{fold}" / "full.pkl", a_fold["models"]["full.pkl"])
    evaluation_scores = score_estimator(full, evaluation_matrix)
    if evaluation_scores != a_fold["evaluation"]:
        raise ValueError("A full body replay scores differ from evaluation vectors")
    return {
        "a_body_models": len(a_fold["holdout_rows"]) + 1,
        "a_oof": a_fold["oof"],
        "a_evaluation": evaluation_scores,
        "a_candidate_rows": len(calibration.candidates) + len(evaluation.candidates),
    }


def chain_documents(fold, calibration, evaluation, a_fold):
    folder = CHAIN_CV / f"fold_{fold}"
    entry = read_json(folder / "fold.json")
    evaluation_payload = read_json(folder / "evaluation.json")
    oof_payload = read_json(folder / "chain_oof.json")
    if entry.get("fold") != fold:
        raise ValueError("Chain fold number differs")
    rows = entry.get("rows", {})
    if rows.get("calibration") != len(calibration.rows):
        raise ValueError("Chain calibration rows differ")
    if rows.get("evaluation") != len(evaluation.rows):
        raise ValueError("Chain evaluation rows differ")
    if entry.get("candidate_signatures") != {
        "calibration": candidate_signature(calibration),
        "evaluation": candidate_signature(evaluation),
    }:
        raise ValueError("Chain candidate signatures differ")
    source = entry.get("a_source", {})
    if source.get("fold_sha256") != a_fold["fold_sha256"]:
        raise ValueError("Chain A fold hash differs")
    if source.get("scores_sha256") != a_fold["scores_sha256"]:
        raise ValueError("Chain A score hash differs")
    if source.get("models") != a_fold["models"]:
        raise ValueError("Chain A model hashes differ")
    if set(evaluation_payload) != {"records", "a_cb_scores", "scores", "predictions", "metrics"}:
        raise ValueError("Chain evaluation keys differ")
    a_evaluation = check_scores(
        evaluation_payload["a_cb_scores"], len(evaluation.candidates),
        f"chain A evaluation {fold}")
    if a_evaluation != a_fold["evaluation"]:
        raise ValueError("Chain A evaluation scores differ from A vectors")
    if evaluation_payload["records"] != make_records(evaluation, a_evaluation):
        raise ValueError("Chain evaluation records differ from replayed A scores")
    if set(oof_payload) != {"frame", "row_probabilities", "thresholds"}:
        raise ValueError("Chain OOF keys differ")
    if oof_payload["frame"] != make_records(calibration, a_fold["oof"]):
        raise ValueError("Chain OOF frame differs from replayed A scores")
    if oof_payload["thresholds"] != entry.get("thresholds"):
        raise ValueError("Chain OOF thresholds differ")
    return {
        "entry": entry, "evaluation": evaluation_payload, "oof": oof_payload,
        "a_evaluation": a_evaluation,
    }


def verify_inner_head(calibration, calibration_matrix, annotations, fold, index, entry, a_fold):
    folder = CHAIN_CV / f"fold_{fold}" / f"head_{index}"
    inner = read_json(folder / "inner.json")
    holdout = read_json(folder / "holdout.json")
    if set(inner) != {
        "holdout_rows", "training_rows", "holdout_candidates", "training_candidates",
        "folds", "fold_rows", "fold_candidates", "oof_scores", "labels", "models",
    }:
        raise ValueError("Chain head inner keys differ")
    if set(holdout) != {"records", "a_oof_scores", "probabilities"}:
        raise ValueError("Chain head holdout keys differ")
    if entry.get("index") != index:
        raise ValueError("Chain head index differs")
    for key in ("holdout_rows", "training_rows", "holdout_candidates", "training_candidates",
                "folds", "fold_rows", "fold_candidates", "labels", "models"):
        if entry.get(key) != inner.get(key):
            raise ValueError(f"Chain head {index} saved {key} differs")
    if entry.get("holdout_groups_excluded") is not True:
        raise ValueError("Chain head holdout groups are not excluded")
    if entry.get("head_sha256") != digest(folder / "head.pt"):
        raise ValueError("Chain head reference hash differs")
    model_hashes = inner["models"]
    if set(model_hashes) != {f"cb_{number}.pkl" for number in range(INNER_K)}:
        raise ValueError("Chain head body model names differ")
    training_rows = complement_rows(len(calibration.rows), inner["holdout_rows"])
    if training_rows != inner["training_rows"]:
        raise ValueError("Chain head training rows differ")
    if sorted(inner["holdout_rows"] + training_rows) != list(range(len(calibration.rows))):
        raise ValueError("Chain head rows do not partition calibration rows")
    training_data = slice_data(calibration, training_rows)
    check_holdout_exclusion(calibration, inner["holdout_rows"], training_data)
    holdout_data = slice_data(calibration, inner["holdout_rows"])
    if inner["holdout_candidates"] != candidate_indices(calibration, inner["holdout_rows"]):
        raise ValueError("Chain head holdout candidates differ")
    if inner["training_candidates"] != candidate_indices(calibration, training_rows):
        raise ValueError("Chain head training candidates differ")
    training_features = take_rows(
        np.asarray(calibration_matrix), calibration, training_rows)
    folds = row_folds(training_data.rows, k=INNER_K, salt=INNER_SALT)
    if folds != inner["folds"]:
        raise ValueError("Chain head inner folds differ")
    check_inner_group_split(training_data, folds)
    fold_rows = [[training_rows[position] for position in fold] for fold in folds]
    if fold_rows != inner["fold_rows"]:
        raise ValueError("Chain head fold rows differ")
    fold_candidates = [candidate_indices(training_data, fold) for fold in folds]
    saved_candidates = [candidate_indices(calibration, rows) for rows in fold_rows]
    if saved_candidates != inner["fold_candidates"]:
        raise ValueError("Chain head fold candidates differ")
    if len(inner["oof_scores"]) != len(training_data.candidates):
        raise ValueError("Chain head OOF score count differs")
    oof = [None] * len(training_data.candidates)
    for number, holdout_candidates in enumerate(fold_candidates):
        model = verified_model(
            folder / f"cb_{number}.pkl", model_hashes[f"cb_{number}.pkl"])
        values = score_estimator(model, training_features[holdout_candidates])
        for position, value in zip(holdout_candidates, values):
            if oof[position] is not None:
                raise ValueError("Chain head inner candidate assigned twice")
            oof[position] = value
    if any(value is None for value in oof):
        raise ValueError("Chain head inner OOF scores are incomplete")
    if oof != inner["oof_scores"]:
        raise ValueError("Chain head body replay scores differ from saved OOF")
    if record_label_counts(make_records(training_data, oof)) != inner["labels"]:
        raise ValueError("Chain head training label counts differ")
    a_scores = check_scores(
        holdout["a_oof_scores"], len(holdout_data.candidates), f"chain head {index} A OOF")
    expected = [a_fold["oof"][position] for position in inner["holdout_candidates"]]
    if a_scores != expected:
        raise ValueError("Chain head A OOF subset differs")
    if holdout["records"] != make_records(holdout_data, a_scores):
        raise ValueError("Chain head holdout records differ")
    if len(holdout["probabilities"]) != len(holdout_data.rows):
        raise ValueError("Chain head holdout probability count differs")
    return {
        "index": index, "training_rows": training_rows, "holdout_rows": inner["holdout_rows"],
        "training_candidates": inner["training_candidates"],
        "holdout_candidates": inner["holdout_candidates"], "folds": folds,
        "labels": inner["labels"], "models": model_hashes, "oof": oof,
        "a_oof_scores": a_scores,
        "training_records": make_semantic_records(training_data, oof, annotations),
        "holdout_records": make_semantic_records(holdout_data, a_scores, annotations),
    }


def fit_inner_head(training_records, holdout_records, seed=SEED):
    head = fit_semantic_rejector(training_records, seed=seed)
    return head, semantic_scores(head, holdout_records)


def fold_thresholds(frame_records, row_probabilities):
    return tune_thresholds(as_best(frame_records, row_probabilities))


def fold_texts(records, probabilities, thresholds):
    return predictions(records, probabilities, thresholds)


def service_counts(data, records, texts, vertical="Services"):
    counts = {
        "rows": 0, "T": 0, "P": 0, "C": 0, "correct_NONE": 0, "false_price": 0,
        "false_NONE": 0, "wrong_price": 0, "missing_gold": 0, "multi_positive_rows": 0,
    }
    for row, record, text, (start, end) in zip(
            data.rows, records, texts, data.row_ranges):
        if record["chat_id"] != row["chat_id"]:
            raise ValueError("Service bucket records are not row aligned")
        if row["vertical"] != vertical:
            continue
        target = row["target"]
        texts_seen = [candidate.text for candidate in data.candidates[start:end]]
        counts["rows"] += 1
        counts["T"] += target != "NONE"
        counts["P"] += text != "NONE"
        counts["C"] += text != "NONE" and text == target
        counts["correct_NONE"] += target == "NONE" and text == "NONE"
        counts["false_price"] += target == "NONE" and text != "NONE"
        counts["false_NONE"] += target != "NONE" and text == "NONE"
        counts["wrong_price"] += target != "NONE" and text != "NONE" and text != target
        counts["missing_gold"] += target != "NONE" and target not in texts_seen
        counts["multi_positive_rows"] += target != "NONE" and sum(
            candidate == target for candidate in texts_seen) > 1
    return counts


def merge_service_counts(entries):
    result = {}
    for entry in entries:
        for key, value in entry.items():
            result[key] = result.get(key, 0) + value
    return result


def build_plan(context, control, state, annotation_count):
    return {
        "protocol": PROTOCOL, "phase": "cv_plan", "variant": VARIANT,
        "folds": FOLDS, "outer_k": OUTER_K, "inner_k": INNER_K, "inner_salt": INNER_SALT,
        "seed": SEED,
        "features": {
            "width": N_FEATURES, "base": BASE_FEATURES, "tags": TAG_WIDTH,
            "annotation_available": 1, "tag_keys": list(TAG_KEYS),
            "records": "semantic_head.make_semantic_records",
            "matrix": "chain_crossfit_trial extended matrix, 131 columns",
            "target_independent": True,
        },
        "head": {
            "module": "semantic_head.SemanticRejectionModel", "features": N_FEATURES,
            "normalization": "train-only mean and standard deviation",
            "loss": "binary_cross_entropy_with_logits",
            "optimizer": {"name": "AdamW", "lr": LR, "weight_decay": WEIGHT_DECAY,
                          "steps": STEPS},
            "labels": "raw best text equals gold text and gold is not NONE",
            "none_rows": "excluded from head fit and fixed to NONE with score zero",
            "thresholds": "whole-chain out-of-fold probabilities only",
        },
        "gate": {
            "primary": f"99% paired group interval low > 0 and exact macro-F1 > frozen v4 chain {CONTROL_MACRO}",
            "fold_improvements": f"at least {MIN_FOLD_IMPROVEMENTS} of 5 outer fold macro-F1 deltas > 0",
            "category_drop": f"no pooled category F1 drop greater than {MAX_CATEGORY_DROP}",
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
            "metric_line": metric_line(control["metrics"]),
            "fold_metrics": control["fold_metrics"],
        },
        "interval": summary["interval"], "fold_improvements": summary["fold_improvements"],
        "category_deltas": summary["category_deltas"],
        "services_errors": merge_service_counts([fold["services_errors"] for fold in folds]),
        "folds": folds, "limitations": list(LIMITATIONS),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "state_sha256": digest_map(state),
    }


def save_fold(folder, fold, parts, calibration, evaluation, a_fold, replay, details, result,
              control):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    model_hashes = {}
    head_entries = []
    for detail in details:
        head_folder = folder / f"head_{detail['index']}"
        head_folder.mkdir(parents=True, exist_ok=False)
        head_hash = save_head(head_folder / "semantic_head.pt", detail["head"])
        model_hashes[f"head_{detail['index']}/semantic_head.pt"] = head_hash
        exclusive_write(head_folder / "semantic_fit.json", {
            "training_rows": detail["training_rows"],
            "holdout_rows": detail["holdout_rows"],
            "training_candidates": detail["training_candidates"],
            "holdout_candidates": detail["holdout_candidates"],
            "folds": detail["folds"],
            "labels": detail["labels"],
            "models": detail["models"],
            "oof_scores": detail["oof"],
            "probabilities": detail["probabilities"],
            "records": detail["training_records"],
            "mean": detail["head"].mean.tolist(),
            "std": detail["head"].std.tolist(),
        })
        exclusive_write(head_folder / "semantic_holdout.json", {
            "records": detail["holdout_records"],
            "a_oof_scores": detail["a_oof_scores"],
            "probabilities": detail["probabilities"],
        })
        head_entries.append({
            "index": detail["index"], "holdout_rows": detail["holdout_rows"],
            "training_rows": detail["training_rows"],
            "holdout_candidates": detail["holdout_candidates"],
            "training_candidates": detail["training_candidates"],
            "folds": detail["folds"], "labels": detail["labels"],
            "models": detail["models"], "head_sha256": head_hash,
            "source_chain_inner": str(CHAIN_CV / f"fold_{fold}/head_{detail['index']}/inner.json"),
            "source_a_oof": str(A_CV / f"fold_{fold}/score_vectors.json"),
        })
    full_hash = save_head(folder / "full.pt", result["full_head"])
    model_hashes["full.pt"] = full_hash
    exclusive_write(folder / "chain_oof.json", {
        "frame": result["frame_records"],
        "row_probabilities": result["row_probabilities"],
        "thresholds": result["thresholds"],
    })
    exclusive_write(folder / "semantic_full.json", {
        "records": result["evaluation_records"],
        "probabilities": result["evaluation_probabilities"],
        "thresholds": result["thresholds"],
        "predictions": result["texts"],
    })
    result_metrics = result["metrics"]
    entry = {
        "fold": fold,
        "rows": {name: len(parts[name]) for name in ("fit", "calibration", "evaluation")},
        "groups": {name: len({row["group"] for row in parts[name]})
                   for name in ("fit", "calibration", "evaluation")},
        "a_source": {
            "fold_sha256": a_fold["fold_sha256"], "scores_sha256": a_fold["scores_sha256"],
            "models": a_fold["models"],
        },
        "replay": {
            "a_body_models": replay["a_body_models"],
            "a_candidate_rows": replay["a_candidate_rows"],
            "chain_body_models": sum(len(detail["models"]) for detail in details),
            "chain_candidate_rows": sum(len(detail["oof"]) for detail in details),
            "new_head_models": len(details) + 1,
        },
        "candidate_signatures": {
            "calibration": candidate_signature(calibration),
            "evaluation": candidate_signature(evaluation),
        },
        "heads": head_entries,
        "chain_oof": {
            "rows": len(result["row_probabilities"]),
            "assigned": sum(value is not None for value in result["row_probabilities"]),
            "mean": sum(result["row_probabilities"]) / len(result["row_probabilities"]),
        },
        "thresholds": result["thresholds"],
        "metrics": result_metrics,
        "metric_line": metric_line(result_metrics),
        "services_errors": result["services_errors"],
        "evaluation": {"records": len(result["evaluation_records"]),
                       "scores": len(result["evaluation_probabilities"])},
        "control": {
            "fold_metric": control["fold_metrics"][fold],
            "delta": result_metrics["macro_f1"] - control["fold_metrics"][fold]["macro_f1"],
        },
        "models": model_hashes,
    }
    exclusive_write(folder / "fold.json", entry)
    return entry, result["evaluation_records"], result["texts"]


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
    calibration_matrix = checked_matrix(
        calibration, scores["calibration_base"], scores["calibration_legacy"],
        scores["calibration_llm"], annotations, fold)
    evaluation_matrix = checked_matrix(
        evaluation, scores["evaluation_base"], scores["evaluation_legacy"],
        scores["evaluation_llm"], annotations, fold)
    a_fold = load_a_fold(calibration, evaluation, fold, a_documents[2])
    chain_doc = chain_documents(fold, calibration, evaluation, a_fold)
    replay = verify_a_bodies(
        calibration, evaluation, calibration_matrix, evaluation_matrix, fold, a_fold)
    if replay["a_evaluation"] != chain_doc["a_evaluation"]:
        raise ValueError("Chain A evaluation scores differ from body replay")
    entries = chain_doc["entry"]["inner"]
    if len(entries) != len(a_fold["holdout_rows"]):
        raise ValueError("Chain head count differs from A holdouts")
    parts_by_head = []
    details = []
    for number, entry in enumerate(entries):
        inner = verify_inner_head(
            calibration, calibration_matrix, annotations, fold, number, entry, a_fold)
        head, probabilities = fit_inner_head(
            inner["training_records"], inner["holdout_records"], seed=SEED)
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
    thresholds = fold_thresholds(frame_records, row_probabilities)
    full_head = fit_semantic_rejector(frame_records, seed=SEED)
    evaluation_records = make_semantic_records(
        evaluation, replay["a_evaluation"], annotations)
    evaluation_probabilities = semantic_scores(full_head, evaluation_records)
    texts = fold_texts(evaluation_records, evaluation_probabilities, thresholds)
    result = {
        "full_head": full_head, "frame_records": frame_records,
        "row_probabilities": row_probabilities, "thresholds": thresholds,
        "evaluation_records": evaluation_records,
        "evaluation_probabilities": evaluation_probabilities, "texts": texts,
        "metrics": metrics(evaluation_records, texts),
        "services_errors": service_counts(
            evaluation, evaluation_records, texts),
    }
    return save_fold(
        Path(cv_root) / f"fold_{fold}", fold, parts, calibration, evaluation, a_fold, replay,
        details, result, control)


def cv(output=OUTPUT):
    cv_root = Path(output) / "cv"
    check_cpu_only()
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
    state = cv_state(context, reference_plan)
    check_cv_state(state, context, reference_plan)
    plan = build_plan(context, control, state, len(annotations))
    if tuple(plan) != PLAN_KEYS:
        raise ValueError("Semantic CV plan schema differs")
    if set(plan["features"]["tag_keys"]) != set(TAG_KEYS):
        raise ValueError("Semantic CV tag keys differ")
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
        print(json.dumps({
            "fold": fold, "metric_line": metric_line(entry["metrics"])}), flush=True)
    summary = summarize(records, texts, control, folds, VARIANT)
    report = build_report(started, folds, summary, control, state)
    if tuple(report) != REPORT_KEYS:
        raise ValueError("Semantic CV report schema differs")
    exclusive_write(cv_root / "report.json", report)
    check_cv_state(state, context, reference_plan)
    print(json.dumps({
        "passed": report["passed"], "winner": report["winner"],
        "metric_line": report["metric_line"], "gates": report["gates"],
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
