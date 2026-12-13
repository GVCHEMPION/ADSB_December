import argparse
import csv
import hashlib
import json
import pickle
from pathlib import Path

import torch
import numpy as np

import chain_crossfit as chain
import chain_crossfit_trial
import llm_final
import llm_final_annotations
from baseline import Encoded, VERTICALS, load_rows, partition
from boosting_trial import (
    assert_partition, candidate_indices, candidate_labels, candidate_signature,
    check_scores, environment_versions, fit_predict, load_context, read_json,
    score_estimator, slice_data, take_rows,
)
from cb_crossfit import row_folds, save_model
from cb_crossfit_trial import answer_and_platform_hashes
from decision_trial import decision_texts, save_head
from fusion_trial import check_alignment
from llm_rewriting import load_annotations, source_sha256
from llm_stack import LLM_DIM, matrix as llm_matrix
from refusal import RejectionModel, make_records, reject_scores
from round2 import apply_policy, digest, metrics
from timeline_trial import exclusive_write, validation_passed
from validate_submission import validate


OUTPUT = Path("artifacts/chain_final")
LLM_FINAL = Path("artifacts/llm_final")
ANNOTATIONS = Path("artifacts/llm_final_annotations")
GENERATION = Path("artifacts/llm_rewriting")
LLM_CV = Path("artifacts/llm_rewriting_cv")
CHAIN_CV = Path("artifacts/chain_crossfit/cv")
V3_CANDIDATE = Path("artifacts/submission_v3_candidate")
CANDIDATE = Path("artifacts/submission_v4_candidate")
TEST_INPUT = Path("test.csv")
WINNER = "catboost"
PROTOCOL = "chain-final-v1"
VARIANT = "catboost_chain_final"
V3_VAL_MACRO = 0.8408875805844838
V3_VAL_EXACT = "0.8408875806"
MAX_CATEGORY_DROP = 0.02
TUNE_ROWS = 2979
TUNE_CANDIDATES = 4814
VAL_ROWS = 3621
VAL_CANDIDATES = 5146
TEST_ROWS = 3349
TEST_CANDIDATES = 5118
SEED = chain.SEED
INNER_FOLDS = 3
CHAIN_FINAL_SOURCES = (
    "chain_final.py", "test_chain_final.py", "chain_crossfit.py",
    "chain_crossfit_trial.py", "decision_trial.py",
)
BODY_INNER = tuple(f"body_inner_{index}.pkl" for index in range(INNER_FOLDS))
HEAD_INNER = tuple(f"head_inner_{index}.pt" for index in range(INNER_FOLDS))
CROSSFIT = tuple(
    f"crossfit_{index}_{fold}.pkl" for index in range(INNER_FOLDS) for fold in range(chain.K))
MODEL_FILES = BODY_INNER + ("body_full.pkl",) + HEAD_INNER + ("head_full.pt",) + CROSSFIT
FIT_FILES = ("fit_plan.json", "fit_report.json", "fit_data.json", "fit_frame.json", *MODEL_FILES)
VAL_FILES = ("val_started.json", "val_predictions.json", "val_report.json")
SUBMISSION_FILES = (
    "answer.csv", "scores.json", "records.json", "predictions.json", "candidate_report.json",
)
CHAIN_AUDIT_TRUE = (
    "all_holdout_groups_excluded_from_inner_fit",
    "all_head_normalization_fit_only",
    "all_oof_and_eval_predictions_exact",
    "thresholds_oof_only",
    "ranking_preserved",
    "gates_recomputed",
)
CHAIN_AUDIT_FALSE = ("val_evaluated", "test_predictions_generated", "platform_upload_performed")


def digest_map(payload):
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def val_gate(result, prior):
    return validation_passed(
        result, prior, floor=V3_VAL_MACRO, max_drop=MAX_CATEGORY_DROP)


def source_hashes():
    return {name: digest(name) for name in CHAIN_FINAL_SOURCES}


def annotation_hashes():
    return {
        f"artifacts/llm_final_annotations/{split}/{name}": digest(ANNOTATIONS / split / name)
        for split in ("val", "test")
        for name in llm_final_annotations.OUTPUT_FILES
    }


def reference_hashes():
    return {
        "artifacts/llm_final/plan.json": digest(LLM_FINAL / "plan.json"),
        "artifacts/llm_final/fit_report.json": digest(LLM_FINAL / "fit_report.json"),
        "artifacts/llm_final/val_report.json": digest(LLM_FINAL / "val_report.json"),
        "artifacts/llm_final/val_predictions.json": digest(LLM_FINAL / "val_predictions.json"),
        "artifacts/llm_final/score_vectors.json": digest(LLM_FINAL / "score_vectors.json"),
        "artifacts/llm_final/split.json": digest(LLM_FINAL / "split.json"),
        "artifacts/submission_v3_candidate/candidate_report.json": digest(
            V3_CANDIDATE / "candidate_report.json"),
        "artifacts/submission_v3_candidate/scores.json": digest(V3_CANDIDATE / "scores.json"),
        "artifacts/chain_crossfit/cv/plan.json": digest(CHAIN_CV / "plan.json"),
        "artifacts/chain_crossfit/cv/report.json": digest(CHAIN_CV / "report.json"),
        "artifacts/chain_crossfit/cv/audit.json": digest(CHAIN_CV / "audit.json"),
        **annotation_hashes(),
    }


def frozen_state(context, fit_report):
    chain_plan = read_json(CHAIN_CV / "plan.json")
    return {
        "source_sha256": source_hashes(),
        "v3_fit_state": fit_report["state"],
        "reference_sha256": reference_hashes(),
        "chain_cv_state_sha256": digest_map(chain_plan["state"]),
        "answer_platform_sha256": answer_and_platform_hashes(),
        "environment": environment_versions(),
    }


def check_final_state(state, context, fit_report):
    if frozen_state(context, fit_report) != state:
        raise ValueError("Frozen chain final input or source state changed")
    llm_final.check_fit_state(fit_report["state"], context)


def require_chain_cv(context, reference_plan):
    chain_crossfit_trial.load_a_documents(context, reference_plan)
    state = chain_crossfit_trial.cv_state(context, reference_plan)
    chain_crossfit_trial.check_cv_state(state, context, reference_plan)
    plan = read_json(CHAIN_CV / "plan.json")
    report = read_json(CHAIN_CV / "report.json")
    audit = read_json(CHAIN_CV / "audit.json")
    if plan.get("protocol") != "chain-crossfit-cv-v1":
        raise ValueError("chain CV plan protocol differs")
    if plan.get("state") != state:
        raise ValueError("chain CV plan input state differs")
    if digest_map(plan["state"]) != report.get("state_sha256"):
        raise ValueError("chain CV report state hash differs")
    if report.get("passed") is not True or report.get("winner") != "catboost_chain_crossfit":
        raise ValueError("chain CV did not pass or winner differs")
    if audit.get("report_sha256") != digest(CHAIN_CV / "report.json"):
        raise ValueError("chain CV audit report hash differs")
    if audit.get("passed") is not True:
        raise ValueError("chain CV audit did not pass")
    if audit.get("new_cb_models_verified") != 30 or audit.get("head_models_verified") != 20:
        raise ValueError("chain CV audit model counts differ")
    for key in CHAIN_AUDIT_TRUE:
        if audit.get(key) is not True:
            raise ValueError(f"chain CV audit flag {key} differs")
    for key in CHAIN_AUDIT_FALSE:
        if audit.get(key) is not False:
            raise ValueError(f"chain CV audit flag {key} differs")
    return {"plan": plan, "report": report, "audit": audit}


def require_v3(context):
    fit_report, fit_plan = llm_final.require_fit_report(LLM_FINAL)
    val_report = llm_final.require_passed(LLM_FINAL)
    if val_report.get("selected") != "catboost" or val_report.get("passed") is not True:
        raise ValueError("v3 final validation did not pass")
    if f"{val_report['metrics']['macro_f1']:.10f}" != V3_VAL_EXACT:
        raise ValueError("v3 final validation macro-F1 differs")
    return fit_report, fit_plan, val_report


def prepare_fit(output=OUTPUT):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("chain final fit already started")
    if any((output / name).exists() for name in VAL_FILES):
        raise ValueError("chain final validation already started")
    output.mkdir(parents=True, exist_ok=True)


def prepare_val(output=OUTPUT):
    output = Path(output)
    existing = [name for name in VAL_FILES if (output / name).exists()]
    if existing:
        raise ValueError(f"chain final validation already started: {existing}")


def prepare_submission(candidate=CANDIDATE):
    candidate = Path(candidate)
    forbidden = {Path(".").resolve(), Path("answer.csv").resolve(), V3_CANDIDATE.resolve()}
    if candidate.resolve() in forbidden:
        raise ValueError("chain final submission path is forbidden")
    existing = [name for name in SUBMISSION_FILES if (candidate / name).exists()]
    if existing:
        raise ValueError(f"chain final submission already started: {existing}")
    candidate.mkdir(parents=True, exist_ok=True)


def require_fit_report(output=OUTPUT):
    output = Path(output)
    fit_report = read_json(output / "fit_report.json")
    plan = read_json(output / "fit_plan.json")
    if fit_report.get("phase") != "fit_complete" or fit_report.get("selected") != WINNER:
        raise ValueError("chain final fit report differs")
    if fit_report.get("passed") is not True:
        raise ValueError("chain final fit did not pass")
    if fit_report.get("plan_sha256") != digest(output / "fit_plan.json"):
        raise ValueError("chain final fit plan hash differs")
    if plan.get("state") != fit_report.get("state"):
        raise ValueError("chain final fit plan state differs")
    if not isinstance(fit_report.get("thresholds"), dict):
        raise ValueError("chain final fit thresholds are missing")
    models = fit_report.get("model_sha256")
    if not isinstance(models, dict) or set(models) != set(MODEL_FILES):
        raise ValueError("chain final fit model hashes differ")
    for name, sha in models.items():
        if digest(output / name) != sha:
            raise ValueError("chain final fit model artifact changed")
    artifacts = fit_report.get("artifact_sha256")
    if not isinstance(artifacts, dict) or set(artifacts) != {"fit_data.json", "fit_frame.json"}:
        raise ValueError("chain final fit artifact hashes differ")
    for name, sha in artifacts.items():
        if digest(output / name) != sha:
            raise ValueError("chain final fit artifact changed")
    fit_data = read_json(output / "fit_data.json")
    if fit_data.get("thresholds") != fit_report.get("thresholds"):
        raise ValueError("chain final fit thresholds differ from fit data")
    return fit_report, plan


def load_models(output, fit_report):
    output = Path(output)
    models = {}
    for name, sha in fit_report["model_sha256"].items():
        path = output / name
        if digest(path) != sha:
            raise ValueError("chain final model artifact changed")
        if name.endswith(".pkl"):
            with open(path, "rb") as stream:
                models[name] = pickle.load(stream)
        else:
            model = RejectionModel()
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            model.eval()
            models[name] = model
    return models


def tune_payload(tune, tune_rows):
    payload = read_json(LLM_FINAL / "score_vectors.json")
    if set(payload) != {
            "order", "base", "legacy", "llm", "catboost", "thresholds", "candidate_signature"}:
        raise ValueError("tune score vector keys differ")
    if payload["order"] != [row["chat_id"] for row in tune_rows]:
        raise ValueError("tune score vector order differs")
    if payload["candidate_signature"] != candidate_signature(tune):
        raise ValueError("tune candidate signature differs")
    return {
        "base": check_scores(payload["base"], len(tune.candidates), "tune base"),
        "legacy": check_scores(payload["legacy"], len(tune.candidates), "tune legacy"),
        "llm": check_scores(payload["llm"], len(tune.candidates), "tune llm"),
    }


def verify_val_scores(sparse, rows, reference):
    payload = read_json(LLM_FINAL / "val_predictions.json")
    if set(payload) != {
            "phase", "order", "texts", "scores", "base", "legacy", "llm", "thresholds",
            "source_sha256", "annotation_sha256"}:
        raise ValueError("validation score vector keys differ")
    if payload.get("phase") != "val_candidate_frozen":
        raise ValueError("validation score phase differs")
    if payload["order"] != [row["chat_id"] for row in rows]:
        raise ValueError("validation score order differs")
    if payload["source_sha256"] != [
            [row["chat_id"], source_sha256(row)] for row in rows]:
        raise ValueError("validation score source differs")
    if payload["annotation_sha256"] != llm_final.annotation_hashes(ANNOTATIONS / "val"):
        raise ValueError("validation score annotation differs")
    if payload["thresholds"] != reference["thresholds"]:
        raise ValueError("validation score thresholds differ from the v3 reference")
    base = check_scores(payload["base"], len(sparse.candidates), "validation base")
    legacy = check_scores(payload["legacy"], len(sparse.candidates), "validation legacy")
    llm = check_scores(payload["llm"], len(sparse.candidates), "validation llm")
    scores = check_scores(payload["scores"], len(sparse.candidates), "validation catboost")
    records = make_records(sparse, scores)
    texts, _ = apply_policy(records, None, payload["thresholds"])
    if texts != payload["texts"]:
        raise ValueError("v3 validation predictions do not reproduce")
    if metrics(records, texts) != reference["metrics"]:
        raise ValueError("v3 validation metrics do not reproduce")
    return {"base": base, "legacy": legacy, "llm": llm}


def verify_test_scores(sparse, rows):
    payload = read_json(V3_CANDIDATE / "scores.json")
    if set(payload) != {
            "order", "base", "legacy", "llm", "catboost", "thresholds", "candidate_signature"}:
        raise ValueError("test score vector keys differ")
    if payload["order"] != [row["chat_id"] for row in rows]:
        raise ValueError("test score order differs")
    if payload["candidate_signature"] != candidate_signature(sparse):
        raise ValueError("test candidate signature differs")
    report = read_json(V3_CANDIDATE / "candidate_report.json")
    if report.get("scores_sha256") != digest(V3_CANDIDATE / "scores.json"):
        raise ValueError("test score report hash differs")
    if report.get("annotation_sha256") != llm_final.annotation_hashes(ANNOTATIONS / "test"):
        raise ValueError("test annotation hashes differ")
    if report.get("test_input_sha256") != digest(TEST_INPUT):
        raise ValueError("test input hash differs")
    return {
        "base": check_scores(payload["base"], len(sparse.candidates), "test base"),
        "legacy": check_scores(payload["legacy"], len(sparse.candidates), "test legacy"),
        "llm": check_scores(payload["llm"], len(sparse.candidates), "test llm"),
    }


def body_oof(tune, features, holdouts, fitter=fit_predict):
    features = np.asarray(features)
    scores = [None] * len(tune.candidates)
    entries = []
    for number, holdout in enumerate(holdouts):
        training_rows = [
            index for other, part in enumerate(holdouts) if other != number for index in part
        ]
        training_data = slice_data(tune, training_rows)
        chain.check_holdout_exclusion(tune, holdout, training_data)
        training_features = take_rows(features, tune, training_rows)
        holdout_features = take_rows(features, tune, holdout)
        estimator, values = fitter(
            WINNER, training_features, candidate_labels(training_data), holdout_features)
        indices = candidate_indices(tune, holdout)
        if len(indices) != len(values):
            raise ValueError("body inner score count differs")
        for index, value in zip(indices, values):
            if scores[index] is not None:
                raise ValueError("body OOF row assigned more than once")
            scores[index] = float(value)
        entries.append({
            "index": number, "holdout_rows": holdout, "training_rows": training_rows,
            "holdout_candidates": indices,
            "training_candidates": candidate_indices(tune, training_rows),
            "model": estimator, "holdout_scores": values,
        })
    if any(value is None for value in scores):
        raise ValueError("body OOF scores are incomplete")
    return scores, entries


def fit(output=OUTPUT):
    output = Path(output)
    prepare_fit(output)
    torch.set_num_threads(4)
    context = load_context()
    reference_plan = read_json(LLM_CV / "plan.json")
    chain_cv = require_chain_cv(context, reference_plan)
    fit_report_v3, fit_plan_v3, val_report_v3 = require_v3(context)
    splits = partition(context["rows"])
    assert_partition(splits)
    tune_rows = splits["tune"]
    if len(tune_rows) != TUNE_ROWS:
        raise ValueError("chain final tune row count differs")
    annotations = load_annotations(GENERATION, context["rows"])
    tune = Encoded(tune_rows)
    if len(tune.candidates) != TUNE_CANDIDATES:
        raise ValueError("chain final tune candidate count differs")
    raw = tune_payload(tune, tune_rows)
    features = llm_matrix(tune, raw["base"], raw["legacy"], raw["llm"], annotations)
    if features.shape != (len(tune.candidates), LLM_DIM):
        raise ValueError("chain final tune feature matrix width differs")
    state = frozen_state(context, fit_report_v3)
    check_final_state(state, context, fit_report_v3)
    plan = {
        "protocol": PROTOCOL, "phase": "fit", "variant": VARIANT, "selected": WINNER,
        "outer_folds": INNER_FOLDS, "outer_salt": "cb-cal-crossfit-v1:",
        "inner_k": chain.K, "inner_salt": chain.SALT, "seed": SEED,
        "rows": {"tune": len(tune_rows)},
        "tune": {"rows": len(tune_rows), "candidates": len(tune.candidates),
                 "annotated": len(annotations)},
        "models": {
            "body_inner": 3, "body_full": 1, "head_inner": 3, "head_full": 1,
            "crossfit": len(CROSSFIT),
        },
        "features": {"width": LLM_DIM, "matrix": "llm_stack.matrix"},
        "thresholds": "whole-chain out-of-fold on tune only",
        "chain_cv": {
            "passed": chain_cv["report"]["passed"],
            "report_sha256": digest(CHAIN_CV / "report.json"),
        },
        "v3": {
            "fit_report_sha256": digest(LLM_FINAL / "fit_report.json"),
            "val_report_sha256": digest(LLM_FINAL / "val_report.json"),
            "val_macro_f1": val_report_v3["metrics"]["macro_f1"],
        },
        "state": state,
    }
    exclusive_write(output / "fit_plan.json", plan)
    check_final_state(state, context, fit_report_v3)
    holdouts = row_folds(tune.rows)
    body_scores, inner_entries = body_oof(tune, features, holdouts)
    result = chain.chain_fold(tune, features, body_scores, holdouts, seed=SEED)
    full_body, _ = fit_predict(
        WINNER, features, candidate_labels(tune), features)
    model_hashes = {}
    for number, entry in enumerate(inner_entries):
        name = f"body_inner_{number}.pkl"
        model_hashes[name] = save_model(output / name, entry["model"])
    model_hashes["body_full.pkl"] = save_model(output / "body_full.pkl", full_body)
    for number, detail in enumerate(result["details"]):
        for fold, estimator in enumerate(detail["models"]):
            name = f"crossfit_{number}_{fold}.pkl"
            model_hashes[name] = save_model(output / name, estimator)
        name = f"head_inner_{number}.pt"
        model_hashes[name] = save_head(output / name, detail["head"])
    model_hashes["head_full.pt"] = save_head(output / "head_full.pt", result["full_head"])
    if set(model_hashes) != set(MODEL_FILES):
        raise ValueError("chain final saved model set differs")
    fit_data = {
        "order": [row["chat_id"] for row in tune.rows],
        "rows": len(tune.rows), "candidates": len(tune.candidates),
        "candidate_signature": candidate_signature(tune),
        "holdout_rows": holdouts,
        "holdout_candidates": [candidate_indices(tune, rows) for rows in holdouts],
        "inner_body": [
            {
                "index": entry["index"], "holdout_rows": entry["holdout_rows"],
                "training_rows": entry["training_rows"],
                "holdout_candidates": entry["holdout_candidates"],
                "training_candidates": entry["training_candidates"],
                "holdout_scores": entry["holdout_scores"],
                "model_sha256": model_hashes[f"body_inner_{entry['index']}.pkl"],
            }
            for entry in inner_entries
        ],
        "body_oof": body_scores,
        "row_probabilities": result["row_probabilities"],
        "thresholds": result["thresholds"],
        "details": [
            {
                "index": detail["index"], "holdout_rows": detail["holdout_rows"],
                "training_rows": detail["training_rows"],
                "holdout_candidates": detail["holdout_candidates"],
                "training_candidates": detail["training_candidates"],
                "folds": detail["folds"],
                "fold_rows": [
                    [detail["training_rows"][index] for index in fold]
                    for fold in detail["folds"]
                ],
                "fold_candidates": [
                    candidate_indices(
                        tune, [detail["training_rows"][index] for index in fold])
                    for fold in detail["folds"]
                ],
                "oof_scores": detail["oof"],
                "holdout_probabilities": detail["holdout_probabilities"],
                "labels": detail["labels"],
                "model_sha256": {
                    f"crossfit_{detail['index']}_{fold}.pkl":
                        model_hashes[f"crossfit_{detail['index']}_{fold}.pkl"]
                    for fold in range(len(detail["models"]))
                },
                "head_sha256": model_hashes[f"head_inner_{detail['index']}.pt"],
            }
            for detail in result["details"]
        ],
    }
    exclusive_write(output / "fit_data.json", fit_data)
    exclusive_write(output / "fit_frame.json", {"frame": result["frame"]})
    artifacts = {
        "fit_data.json": digest(output / "fit_data.json"),
        "fit_frame.json": digest(output / "fit_frame.json"),
    }
    check_final_state(state, context, fit_report_v3)
    report = {
        "protocol": PROTOCOL, "phase": "fit_complete", "selected": WINNER, "passed": True,
        "variant": VARIANT, "rows": {"tune": len(tune_rows)},
        "tune": {"rows": len(tune_rows), "candidates": len(tune.candidates),
                 "annotated": len(annotations)},
        "thresholds": result["thresholds"],
        "body_oof": {
            "assigned": sum(value is not None for value in body_scores),
            "mean": sum(body_scores) / len(body_scores),
        },
        "chain_cv": {
            "passed": True, "report_sha256": digest(CHAIN_CV / "report.json"),
            "audit_sha256": digest(CHAIN_CV / "audit.json"),
        },
        "v3": {
            "fit_plan_sha256": digest(LLM_FINAL / "plan.json"),
            "fit_report_sha256": digest(LLM_FINAL / "fit_report.json"),
            "val_report_sha256": digest(LLM_FINAL / "val_report.json"),
            "val_macro_f1": val_report_v3["metrics"]["macro_f1"],
        },
        "model_sha256": model_hashes, "artifact_sha256": artifacts,
        "plan_sha256": digest(output / "fit_plan.json"),
        "state": state, "scope": "fit on tune only; no validation or test read",
    }
    exclusive_write(output / "fit_report.json", report)
    check_final_state(state, context, fit_report_v3)
    return report


def require_val_passed(output=OUTPUT):
    output = Path(output)
    report = read_json(output / "val_report.json")
    if report.get("phase") != "val_evaluated" or report.get("selected") != WINNER:
        raise ValueError("chain final validation report differs")
    if report.get("passed") is not True:
        raise ValueError("chain final validation did not pass")
    fit_report, _ = require_fit_report(output)
    if report.get("fit_report_sha256") != digest(output / "fit_report.json"):
        raise ValueError("chain final validation fit hash differs")
    if report.get("fit_plan_sha256") != digest(output / "fit_plan.json"):
        raise ValueError("chain final validation plan hash differs")
    if report.get("model_sha256") != fit_report["model_sha256"]:
        raise ValueError("chain final validation model hashes differ")
    if report.get("thresholds") != fit_report["thresholds"]:
        raise ValueError("chain final validation thresholds differ")
    predictions = read_json(output / "val_predictions.json")
    if predictions.get("thresholds") != fit_report["thresholds"]:
        raise ValueError("chain final validation prediction thresholds differ")
    if predictions.get("model_sha256") != fit_report["model_sha256"]:
        raise ValueError("chain final validation prediction model hashes differ")
    if report.get("val_started_sha256") != digest(output / "val_started.json"):
        raise ValueError("chain final validation start hash differs")
    if report.get("predictions_sha256") != digest(output / "val_predictions.json"):
        raise ValueError("chain final validation predictions differ")
    return report


def val(output=OUTPUT):
    output = Path(output)
    prepare_val(output)
    fit_report, fit_plan = require_fit_report(output)
    context = load_context()
    reference_plan = read_json(LLM_CV / "plan.json")
    require_chain_cv(context, reference_plan)
    fit_report_v3, fit_plan_v3, val_report_v3 = require_v3(context)
    check_final_state(fit_report["state"], context, fit_report_v3)
    rows, annotations = llm_final_annotations.load_external_annotations("val")
    gold = load_rows("val.csv")
    llm_final.check_join(rows, gold)
    sparse = Encoded(rows)
    gold_sparse = Encoded(gold)
    if len(rows) != VAL_ROWS or len(sparse.candidates) != VAL_CANDIDATES:
        raise ValueError("chain final validation counts differ")
    check_alignment(gold_sparse, sparse)
    raw = verify_val_scores(gold_sparse, rows, val_report_v3)
    features = llm_matrix(sparse, raw["base"], raw["legacy"], raw["llm"], annotations)
    if features.shape != (len(sparse.candidates), LLM_DIM):
        raise ValueError("chain final validation feature width differs")
    exclusive_write(output / "val_started.json", {
        "phase": "val_started",
        "fit_report_sha256": digest(output / "fit_report.json"),
        "fit_plan_sha256": digest(output / "fit_plan.json"),
        "model_sha256": fit_report["model_sha256"],
        "thresholds": fit_report["thresholds"],
        "annotation_sha256": llm_final.annotation_hashes(ANNOTATIONS / "val"),
        "source_sha256": fit_report_v3["state"]["source_sha256"],
        "row_source_sha256": [[row["chat_id"], source_sha256(row)] for row in rows],
    })
    models = load_models(output, fit_report)
    body_scores = score_estimator(models["body_full.pkl"], features)
    records = make_records(gold_sparse, body_scores)
    probabilities = reject_scores(models["head_full.pt"], records)
    texts = decision_texts(records, probabilities, fit_report["thresholds"])
    check_final_state(fit_report["state"], context, fit_report_v3)
    exclusive_write(output / "val_predictions.json", {
        "phase": "val_candidate_frozen",
        "order": [row["chat_id"] for row in records],
        "texts": texts, "scores": body_scores, "probabilities": probabilities,
        "thresholds": fit_report["thresholds"],
        "source_sha256": [[row["chat_id"], source_sha256(row)] for row in rows],
        "annotation_sha256": llm_final.annotation_hashes(ANNOTATIONS / "val"),
        "model_sha256": fit_report["model_sha256"],
    })
    result = metrics(records, texts)
    passed = val_gate(result, val_report_v3["metrics"])
    report = {
        "phase": "val_evaluated", "selected": WINNER, "passed": bool(passed),
        "metrics": result, "prior_metrics": val_report_v3["metrics"],
        "thresholds": fit_report["thresholds"],
        "fit_plan_sha256": digest(output / "fit_plan.json"),
        "fit_report_sha256": digest(output / "fit_report.json"),
        "model_sha256": fit_report["model_sha256"],
        "source_sha256": fit_report_v3["state"]["source_sha256"],
        "row_source_sha256": [[row["chat_id"], source_sha256(row)] for row in rows],
        "annotation_sha256": llm_final.annotation_hashes(ANNOTATIONS / "val"),
        "val_started_sha256": digest(output / "val_started.json"),
        "predictions_sha256": digest(output / "val_predictions.json"),
        "reproduced_predictions_sha256": digest(LLM_FINAL / "val_predictions.json"),
        "scope": "exactly one validation evaluation; frozen models; no tuning",
    }
    check_final_state(fit_report["state"], context, fit_report_v3)
    exclusive_write(output / "val_report.json", report)
    return report


def write_answer(path, records, texts):
    with open(path, "x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        for record, text in zip(records, texts):
            writer.writerow([record["chat_id"], text])


def submission(output=OUTPUT, candidate=CANDIDATE):
    output = Path(output)
    candidate = Path(candidate)
    fit_report, fit_plan = require_fit_report(output)
    require_val_passed(output)
    context = load_context()
    reference_plan = read_json(LLM_CV / "plan.json")
    require_chain_cv(context, reference_plan)
    fit_report_v3, fit_plan_v3, val_report_v3 = require_v3(context)
    check_final_state(fit_report["state"], context, fit_report_v3)
    rows, annotations = llm_final_annotations.load_external_annotations("test")
    sparse = Encoded(rows)
    if len(rows) != TEST_ROWS or len(sparse.candidates) != TEST_CANDIDATES:
        raise ValueError("chain final test counts differ")
    raw = verify_test_scores(sparse, rows)
    features = llm_matrix(sparse, raw["base"], raw["legacy"], raw["llm"], annotations)
    if features.shape != (len(sparse.candidates), LLM_DIM):
        raise ValueError("chain final test feature width differs")
    models = load_models(output, fit_report)
    body_scores = score_estimator(models["body_full.pkl"], features)
    records = make_records(sparse, body_scores)
    probabilities = reject_scores(models["head_full.pt"], records)
    texts = decision_texts(records, probabilities, fit_report["thresholds"])
    llm_final.check_identity(rows, sparse, records, texts)
    prepare_submission(candidate)
    answer = candidate / "answer.csv"
    write_answer(answer, records, texts)
    validation = validate(str(TEST_INPUT), answer)
    exclusive_write(candidate / "scores.json", {
        "order": [row["chat_id"] for row in rows],
        "base": raw["base"], "legacy": raw["legacy"], "llm": raw["llm"],
        "catboost": body_scores, "probabilities": probabilities,
        "thresholds": fit_report["thresholds"],
        "candidate_signature": candidate_signature(sparse),
    })
    exclusive_write(candidate / "records.json", records)
    exclusive_write(candidate / "predictions.json", {
        "order": [row["chat_id"] for row in rows], "texts": texts,
        "source_sha256": [[row["chat_id"], source_sha256(row)] for row in rows],
    })
    report = {
        "phase": "submission_candidate", "selected": WINNER,
        "answer_sha256": digest(answer), "validation": validation,
        "val_report_sha256": digest(output / "val_report.json"),
        "fit_plan_sha256": digest(output / "fit_plan.json"),
        "fit_report_sha256": digest(output / "fit_report.json"),
        "model_sha256": fit_report["model_sha256"],
        "source_sha256": fit_report_v3["state"]["source_sha256"],
        "row_source_sha256": [[row["chat_id"], source_sha256(row)] for row in rows],
        "annotation_sha256": llm_final.annotation_hashes(ANNOTATIONS / "test"),
        "test_input_sha256": digest(TEST_INPUT),
        "scores_sha256": digest(candidate / "scores.json"),
        "records_sha256": digest(candidate / "records.json"),
        "predictions_sha256": digest(candidate / "predictions.json"),
        "scope": "local candidate file only; no upload",
        "manual_attempt_notice": "attempt 4 must be uploaded manually; this run never uploads",
        "platform_upload_performed": False,
    }
    check_final_state(fit_report["state"], context, fit_report_v3)
    exclusive_write(candidate / "candidate_report.json", report)
    print(f"candidate={candidate} attempt=4 manual_upload_required=true uploaded=false")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("fit", "val", "submission"))
    parser.add_argument("--output", default=str(OUTPUT))
    parser.add_argument("--candidate", default=str(CANDIDATE))
    args = parser.parse_args(argv)
    if args.command == "fit":
        fit(args.output)
    elif args.command == "val":
        val(args.output)
    else:
        submission(args.output, args.candidate)


if __name__ == "__main__":
    main()
