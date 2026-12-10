import argparse
import pickle
from pathlib import Path

import torch

import llm_final_annotations
from baseline import (
    Encoded, VERTICALS, candidate_scores, fingerprint, load_rows, partition, tune_thresholds,
    write_predictions,
)
from boosting_trial import (
    PARAMS, assert_partition, candidate_labels, candidate_signature, fit_predict, freeze_state,
    load_context, read_json, score_estimator, slice_data, split_calibration, take_rows,
    verify_records,
)
from encoder import Tokenized, load_components, predict_scores
from encoder_trial import MODEL, REVISION, SETTINGS as ENCODER_SETTINGS, cached_predictions, check_model
from fusion import blend_scores
from fusion_trial import check_alignment, load_baseline
from llm_rewriting import LLMRewriteTokenized, load_annotations, source_sha256
from llm_rewriting_trial import (
    LLM_REWRITE_SETTINGS, LLM_REWRITE_SOURCES, check_llm_rewrite_state, llm_rewrite_state,
    train_llm_rewriting,
)
from llm_stack import LLM_DIM, matrix as llm_matrix
from llm_stack_trial import LLM_STACK_SOURCES, check_stack_state, group_hash
from refusal import make_records
from round2 import PLAN, apply_policy, as_best, digest, metrics
from timeline_trial import exclusive_write, validation_passed
from validate_submission import validate


OUTPUT = Path("artifacts/llm_final")
CANDIDATE = Path("artifacts/submission_v3_candidate")
ANNOTATIONS = Path("artifacts/llm_final_annotations")
GENERATION = Path("artifacts/llm_rewriting")
LLM_CV = Path("artifacts/llm_rewriting_cv")
FUSION = Path("artifacts/fusion")
FUSION_FINAL = FUSION / "final"
FINAL = Path("artifacts/final_v1")
STACK = Path("artifacts/llm_stack")
WINNER = "catboost"
V2_FLOOR = 0.8063737379376091
MAX_DROP = PLAN["validation_category_max_drop"]
OUTPUT_THRESHOLDS = dict.fromkeys(VERTICALS, 0.5)
TEST_INPUT = Path("test.csv")
FIT_FILES = ("plan.json", "fit_report.json", "ranker.pt", "catboost.pkl", "training.json",
             "score_vectors.json", "split.json")
VAL_FILES = ("val_started.json", "val_report.json", "val_predictions.json")
FINAL_SOURCES = tuple(dict.fromkeys((
    "llm_final.py", "test_llm_final.py", "llm_final_annotations.py",
    "test_llm_final_annotations.py", *LLM_STACK_SOURCES, "llm_stack.py", "llm_stack_trial.py",
    *LLM_REWRITE_SOURCES, "timeline_trial.py", "boosting_trial.py",
)))


def training_settings():
    settings = {
        "epochs": LLM_REWRITE_SETTINGS["epochs"],
        "batch_size": LLM_REWRITE_SETTINGS["batch_size"],
        "max_length": LLM_REWRITE_SETTINGS["max_length"],
        "suffix_budget": LLM_REWRITE_SETTINGS["suffix_budget"],
        "seed": ENCODER_SETTINGS["seed"],
    }
    if (settings["epochs"], settings["batch_size"], settings["max_length"],
            settings["seed"]) != (3, 32, 256, 2841):
        raise ValueError("final encoder settings differ from the frozen settings")
    return settings


def source_hashes():
    return {name: digest(name) for name in FINAL_SOURCES}


def annotation_hashes(directory):
    directory = Path(directory)
    return {name: digest(directory / name) for name in llm_final_annotations.OUTPUT_FILES}


def critical_hashes():
    return {
        "cv_sha256": {
            "artifacts/llm_stack/plan.json": digest(STACK / "plan.json"),
            "artifacts/llm_stack/report.json": digest(STACK / "report.json"),
            "artifacts/llm_stack/audit.json": digest(STACK / "audit.json"),
            "artifacts/llm_rewriting_cv/plan.json": digest(LLM_CV / "plan.json"),
        },
        "checkpoint_sha256": {
            "artifacts/final_v1/model.pt": digest(FINAL / "model.pt"),
            "artifacts/fusion/final/ranker.pt": digest(FUSION_FINAL / "ranker.pt"),
            "artifacts/models/rubert-tiny2/model.safetensors": digest(MODEL / "model.safetensors"),
            "artifacts/models/rubert-tiny2/download_manifest.json": digest(MODEL / "download_manifest.json"),
        },
        "external_data_sha256": {str(TEST_INPUT): digest(TEST_INPUT)},
        "reference_sha256": {
            "artifacts/fusion/final/report.json": digest(FUSION_FINAL / "report.json"),
            "artifacts/fusion/final/calibration.json": digest(FUSION_FINAL / "calibration.json"),
            "artifacts/fusion/final/val_predictions.csv": digest(FUSION_FINAL / "val_predictions.csv"),
            "artifacts/fusion/final/training.json": digest(FUSION_FINAL / "training.json"),
            "artifacts/final_v1/report.json": digest(FINAL / "report.json"),
            "artifacts/final_v1/val_predictions.csv": digest(FINAL / "val_predictions.csv"),
        },
    }


def frozen_state(context):
    return {
        "source_sha256": source_hashes(),
        "context": freeze_state(context),
        "llm_rewrite": llm_rewrite_state(context),
        "stack_state": read_json(STACK / "plan.json")["state"],
        **critical_hashes(),
    }


def check_fit_state(state, context):
    if frozen_state(context) != state:
        raise ValueError("Frozen final LLM input or source state changed")


def check_cv_winner(report, audit):
    if report.get("winner") != WINNER or WINNER not in report.get("eligible", []):
        raise ValueError("selected CV winner differs")
    entry = report.get("results", {}).get(WINNER, {})
    if entry.get("selected") is not True or entry.get("eligible") is not True:
        raise ValueError("selected CV winner is not eligible")
    if audit.get("winner") != WINNER or WINNER not in audit.get("eligible", []):
        raise ValueError("CV audit winner differs")
    if audit.get("report_sha256") != digest(STACK / "report.json"):
        raise ValueError("CV audit report hash differs")
    for name in ("val_evaluated", "test_evaluated", "new_submission_created"):
        if audit.get(name) is not False:
            raise ValueError("CV audit already contains a later stage")
    return {"winner": WINNER, "report_sha256": digest(STACK / "report.json"),
            "audit_sha256": digest(STACK / "audit.json")}


def prepare_fit(output=OUTPUT):
    output = Path(output)
    existing = [name for name in FIT_FILES if (output / name).exists()]
    if existing:
        raise ValueError(f"final LLM fit already started: {existing}")
    if any((output / name).exists() for name in VAL_FILES):
        raise ValueError("final LLM validation already started")
    output.mkdir(parents=True, exist_ok=True)


def prepare_val(output=OUTPUT):
    output = Path(output)
    existing = [name for name in VAL_FILES if (output / name).exists()]
    if existing:
        raise ValueError(f"final LLM validation already started: {existing}")


def require_fit_report(output=OUTPUT):
    output = Path(output)
    fit_report = read_json(output / "fit_report.json")
    plan = read_json(output / "plan.json")
    if fit_report.get("phase") != "fit_complete" or fit_report.get("selected") != WINNER:
        raise ValueError("final LLM fit report differs")
    if fit_report.get("plan_sha256") != digest(output / "plan.json"):
        raise ValueError("final LLM fit plan hash differs")
    if plan.get("state") != fit_report.get("state"):
        raise ValueError("final LLM fit plan state differs")
    if fit_report.get("settings") != training_settings():
        raise ValueError("final LLM fit settings differ")
    if not isinstance(fit_report.get("state"), dict):
        raise ValueError("final LLM fit state is missing")
    if not isinstance(fit_report.get("thresholds"), dict):
        raise ValueError("final LLM fit thresholds are missing")
    hashes = fit_report.get("model_sha256")
    if not isinstance(hashes, dict) or set(hashes) != {"ranker.pt", "catboost.pkl"}:
        raise ValueError("final LLM fit model hashes are missing")
    for name, sha in hashes.items():
        if not isinstance(name, str) or not isinstance(sha, str):
            raise ValueError("final LLM fit model hashes are invalid")
        if digest(output / name) != sha:
            raise ValueError("final LLM fit model artifact changed")
    artifacts = fit_report.get("artifact_sha256")
    if not isinstance(artifacts, dict) or set(artifacts) != {
            "training.json", "score_vectors.json", "split.json"}:
        raise ValueError("final LLM fit artifact hashes are missing")
    for name, sha in artifacts.items():
        if not isinstance(name, str) or not isinstance(sha, str):
            raise ValueError("final LLM fit artifact hashes are invalid")
        if digest(output / name) != sha:
            raise ValueError("final LLM fit artifact changed")
    scores = read_json(output / "score_vectors.json")
    split = read_json(output / "split.json")
    if (fit_report["thresholds"] != scores.get("thresholds")
            or fit_report["thresholds"] != split.get("thresholds")):
        raise ValueError("final LLM fit thresholds differ from saved calibration")
    return fit_report, plan


def require_passed(output=OUTPUT, report_path=None):
    output = Path(output)
    path = Path(report_path) if report_path is not None else output / "val_report.json"
    report = read_json(path)
    if report.get("phase") != "val_evaluated" or report.get("selected") != WINNER:
        raise ValueError("final LLM validation report differs")
    if report.get("passed") is not True:
        raise ValueError("final LLM validation did not pass")
    fit_report, _ = require_fit_report(output)
    if report.get("fit_plan_sha256") != digest(output / "plan.json"):
        raise ValueError("final LLM validation plan hash differs")
    if report.get("fit_report_sha256") != digest(output / "fit_report.json"):
        raise ValueError("final LLM validation fit hash differs")
    if report.get("model_sha256") != fit_report["model_sha256"]:
        raise ValueError("final LLM validation model hashes differ")
    if report.get("thresholds") != fit_report["thresholds"]:
        raise ValueError("final LLM validation thresholds differ")
    scores = read_json(output / "score_vectors.json")
    split = read_json(output / "split.json")
    if (report["thresholds"] != scores.get("thresholds")
            or report["thresholds"] != split.get("thresholds")):
        raise ValueError("final LLM validation thresholds differ from saved calibration")
    sources = report.get("source_sha256")
    if not isinstance(sources, dict) or not sources:
        raise ValueError("final LLM validation source hashes are missing")
    if sources != fit_report["state"]["source_sha256"]:
        raise ValueError("final LLM validation source hashes differ")
    for name, sha in sources.items():
        if digest(name) != sha:
            raise ValueError("final LLM validation source changed")
    if report.get("val_started_sha256") != digest(output / "val_started.json"):
        raise ValueError("final LLM validation start hash differs")
    if report.get("predictions_sha256") != digest(output / "val_predictions.json"):
        raise ValueError("final LLM validation predictions differ")
    annotations = report.get("annotation_sha256")
    if not isinstance(annotations, dict) or not annotations:
        raise ValueError("final LLM validation annotation hashes are missing")
    for name, sha in annotations.items():
        if digest(ANNOTATIONS / "val" / name) != sha:
            raise ValueError("final LLM validation annotation changed")
    context = load_context()
    check_fit_state(fit_report["state"], context)
    return report


def final_training_rows(splits):
    return list(splits["fit"]) + list(splits["control"])


def check_final_split(splits, tune_rows, fit_indices, tune_indices):
    fit_groups = {tune_rows[index]["group"] for index in fit_indices}
    tune_groups = {tune_rows[index]["group"] for index in tune_indices}
    train_groups = {row["group"] for row in final_training_rows(splits)}
    if not fit_groups or not tune_groups:
        raise ValueError("Empty final booster split")
    if fit_groups & tune_groups:
        raise ValueError("Final booster split groups overlap")
    if fit_groups & train_groups or tune_groups & train_groups:
        raise ValueError("Final booster split overlaps the encoder training rows")
    if fit_groups | tune_groups != {row["group"] for row in tune_rows}:
        raise ValueError("Final booster split does not cover the tune groups")


def fit_final_catboost(features, data, fit_indices, tune_indices):
    fit_data = slice_data(data, fit_indices)
    tune_data = slice_data(data, tune_indices)
    fit_features = take_rows(features, data, fit_indices)
    tune_features = take_rows(features, data, tune_indices)
    labels = candidate_labels(fit_data)
    estimator, tune_scores = fit_predict(WINNER, fit_features, labels, tune_features)
    thresholds = tune_thresholds(as_best(make_records(tune_data, tune_scores)))
    recovered = tune_thresholds(as_best(make_records(
        tune_data, score_estimator(estimator, tune_features))))
    if recovered != thresholds:
        raise ValueError("Recovered final catboost tune scores differ from the fitted threshold")
    return estimator, thresholds, tune_scores, labels, fit_data, tune_data


def load_final_models(device):
    sparse = load_baseline(FINAL / "model.pt", device)
    old_tokenizer, old_model = load_components(str(MODEL), device)
    checkpoint = torch.load(FUSION_FINAL / "ranker.pt", map_location="cpu", weights_only=True)
    if checkpoint.get("revision") != REVISION or checkpoint.get("settings") != ENCODER_SETTINGS:
        raise ValueError("final legacy encoder checkpoint settings differ")
    old_model.load_state_dict(checkpoint["state_dict"])
    old_model.to(device).eval()
    return sparse, old_tokenizer, old_model


def load_llm_ranker(output, device):
    tokenizer, model = load_components(str(MODEL), device)
    checkpoint = torch.load(Path(output) / "ranker.pt", map_location="cpu", weights_only=True)
    if checkpoint.get("revision") != REVISION or checkpoint.get("settings") != LLM_REWRITE_SETTINGS:
        raise ValueError("final LLM encoder checkpoint settings differ")
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return tokenizer, model


def load_catboost(output, fit_report):
    name = "catboost.pkl"
    if fit_report.get("model_sha256", {}).get(name) != digest(Path(output) / name):
        raise ValueError("final catboost artifact hash differs")
    with open(Path(output) / name, "rb") as stream:
        return pickle.load(stream)


def build_views(rows, tokenizer, old_tokenizer, annotations):
    settings = training_settings()
    sparse = Encoded(rows)
    legacy = Tokenized(rows, old_tokenizer, max_length=ENCODER_SETTINGS["max_length"])
    llm = LLMRewriteTokenized(
        rows, tokenizer, annotations, max_length=settings["max_length"],
        suffix_budget=settings["suffix_budget"])
    check_alignment(sparse, legacy)
    check_alignment(sparse, llm)
    return sparse, legacy, llm


def score_views(sparse, legacy, llm, sparse_model, old_model, llm_model, device):
    return (
        candidate_scores(sparse_model, sparse, device),
        predict_scores(old_model, legacy, device),
        predict_scores(llm_model, llm, device),
    )


def fit(output=OUTPUT):
    output = Path(output)
    prepare_fit(output)
    torch.set_num_threads(4)
    check_model()
    context = load_context()
    stack_report = read_json(STACK / "report.json")
    audit = read_json(STACK / "audit.json")
    cv_winner = check_cv_winner(stack_report, audit)
    reference_plan = read_json(LLM_CV / "plan.json")
    check_stack_state(read_json(STACK / "plan.json")["state"], context, reference_plan)
    check_llm_rewrite_state(reference_plan["state"], context)
    annotations = load_annotations(GENERATION, context["rows"])
    splits = partition(context["rows"])
    assert_partition(splits)
    state = frozen_state(context)
    settings = training_settings()
    plan = {
        "protocol": "llm-final-fit-v1", "phase": "fit", "selected": WINNER,
        "settings": settings, "model_revision": REVISION,
        "rows": {name: len(splits[name]) for name in ("fit", "control", "tune")},
        "training_rows": len(final_training_rows(splits)),
        "features": {"llm_dim": LLM_DIM, "matrix": "llm_stack.matrix", "columns": 131},
        "params": {"catboost": PARAMS["catboost"]},
        "thresholds": "heldout tune split only",
        "validation": "no validation features or labels; load_context cleaning only",
        "annotations": {"directory": str(GENERATION), "annotated": len(annotations)},
        "cv": cv_winner,
        "state": state,
    }
    exclusive_write(output / "plan.json", plan)
    check_fit_state(state, context)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sparse, old_tokenizer, old_model = load_final_models(device)
    tokenizer, model, _, history = train_llm_rewriting(
        final_training_rows(splits), annotations, settings["seed"], device)
    tune_rows = splits["tune"]
    tune_sparse, tune_legacy, tune_llm = build_views(
        tune_rows, tokenizer, old_tokenizer, annotations)
    base_scores, legacy_scores, llm_scores = score_views(
        tune_sparse, tune_legacy, tune_llm, sparse, old_model, model, device)
    verify_records(
        make_records(tune_legacy, legacy_scores), FUSION_FINAL / "calibration.json",
        "final legacy calibration")
    features = llm_matrix(tune_sparse, base_scores, legacy_scores, llm_scores, annotations)
    if features.shape != (len(tune_sparse.candidates), LLM_DIM):
        raise ValueError("Final LLM feature matrix width differs")
    fit_indices, tune_indices = split_calibration(tune_rows)
    check_final_split(splits, tune_rows, fit_indices, tune_indices)
    estimator, thresholds, tune_scores, labels, fit_data, tune_data = fit_final_catboost(
        features, tune_sparse, fit_indices, tune_indices)
    cat_scores = score_estimator(estimator, features)
    with open(output / "ranker.pt", "xb") as stream:
        torch.save({
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "revision": REVISION, "settings": LLM_REWRITE_SETTINGS,
        }, stream)
    exclusive_write(output / "training.json", history)
    with open(output / "catboost.pkl", "xb") as stream:
        pickle.dump(estimator, stream)
    exclusive_write(output / "score_vectors.json", {
        "order": [row["chat_id"] for row in tune_rows],
        "base": base_scores, "legacy": legacy_scores, "llm": llm_scores,
        "catboost": cat_scores, "thresholds": thresholds,
        "candidate_signature": candidate_signature(tune_sparse),
    })
    exclusive_write(output / "split.json", {
        "fit_rows": fit_indices, "tune_rows": tune_indices,
        "fit_groups_sha256": group_hash(fit_data.rows),
        "tune_groups_sha256": group_hash(tune_data.rows),
        "fit_group_count": len({row["group"] for row in fit_data.rows}),
        "tune_group_count": len({row["group"] for row in tune_data.rows}),
        "fit_candidates": len(fit_data.candidates),
        "tune_candidates": len(tune_data.candidates),
        "fit_positive_candidates": int(labels.sum()),
        "thresholds": thresholds,
        "calibration_candidate_signature": candidate_signature(tune_sparse),
    })
    check_fit_state(state, context)
    model_hashes = {"ranker.pt": digest(output / "ranker.pt"),
                    "catboost.pkl": digest(output / "catboost.pkl")}
    fit_report = {
        "protocol": "llm-final-fit-v1", "phase": "fit_complete", "selected": WINNER,
        "plan_sha256": digest(output / "plan.json"),
        "settings": settings, "model_revision": REVISION,
        "rows": plan["rows"], "training_rows": plan["training_rows"],
        "tune": {
            "rows": len(tune_rows), "candidates": len(tune_sparse.candidates),
            "annotated": sum(1 for row in tune_rows if row["chat_id"] in annotations),
        },
        "thresholds": thresholds,
        "model_sha256": model_hashes,
        "artifact_sha256": {
            "training.json": digest(output / "training.json"),
            "score_vectors.json": digest(output / "score_vectors.json"),
            "split.json": digest(output / "split.json"),
        },
        "legacy_calibration_sha256": digest(FUSION_FINAL / "calibration.json"),
        "cv": cv_winner,
        "state": state,
        "history": history,
        "scope": "frozen final models; no validation or test rows read during fit",
    }
    check_fit_state(state, context)
    exclusive_write(output / "fit_report.json", fit_report)
    return fit_report


def check_join(rows, gold):
    if len(rows) != len(gold):
        raise ValueError("External and gold validation row counts differ")
    if len({row["chat_id"] for row in gold}) != len(gold):
        raise ValueError("Validation chat ids are not unique")
    for row, gold_row in zip(rows, gold):
        if row["chat_id"] != gold_row["chat_id"] or row["vertical"] != gold_row["vertical"]:
            raise ValueError("External and gold validation order differs")
        if row["group"] != fingerprint(gold_row):
            raise ValueError("External validation group differs")
        if source_sha256(row) != source_sha256(gold_row):
            raise ValueError("External validation source differs")


def val(output=OUTPUT):
    output = Path(output)
    prepare_val(output)
    fit_report, _ = require_fit_report(output)
    context = load_context()
    check_fit_state(fit_report["state"], context)
    rows, annotations = llm_final_annotations.load_external_annotations("val")
    gold = load_rows("val.csv")
    check_join(rows, gold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sparse, old_tokenizer, old_model = load_final_models(device)
    tokenizer, model = load_llm_ranker(output, device)
    estimator = load_catboost(output, fit_report)
    prior_report = read_json(FUSION_FINAL / "report.json")
    prior = prior_report["val"]
    if f"{prior['macro_f1']:.10f}" != f"{V2_FLOOR:.10f}":
        raise ValueError("V2 validation floor differs")
    exclusive_write(output / "val_started.json", {
        "phase": "val_started",
        "fit_report_sha256": digest(output / "fit_report.json"),
        "source_sha256": fit_report["state"]["source_sha256"],
        "annotation_sha256": annotation_hashes(ANNOTATIONS / "val"),
    })
    gold_sparse = Encoded(gold)
    gold_legacy = Tokenized(gold, old_tokenizer, max_length=ENCODER_SETTINGS["max_length"])
    check_alignment(gold_sparse, gold_legacy)
    prior_base = candidate_scores(sparse, gold_sparse, device)
    prior_legacy = predict_scores(old_model, gold_legacy, device)
    prior_records = make_records(
        gold_legacy, blend_scores(prior_base, prior_legacy, "probability"))
    prior_texts, _ = apply_policy(prior_records, None, prior_report["thresholds"])
    if metrics(prior_records, prior_texts) != prior:
        raise ValueError("V2 validation reproduction differs")
    if prior_texts != cached_predictions(FUSION_FINAL / "val_predictions.csv", prior_records):
        raise ValueError("Cached v2 validation predictions differ")
    check_fit_state(fit_report["state"], context)
    val_sparse, val_legacy, val_llm = build_views(
        rows, tokenizer, old_tokenizer, annotations)
    base_scores, legacy_scores, llm_scores = score_views(
        val_sparse, val_legacy, val_llm, sparse, old_model, model, device)
    features = llm_matrix(val_sparse, base_scores, legacy_scores, llm_scores, annotations)
    if features.shape != (len(val_sparse.candidates), LLM_DIM):
        raise ValueError("Validation LLM feature matrix width differs")
    cat_scores = score_estimator(estimator, features)
    check_alignment(gold_sparse, val_sparse)
    records = make_records(gold_sparse, cat_scores)
    texts, _ = apply_policy(records, None, fit_report["thresholds"])
    frozen = {
        "phase": "val_candidate_frozen",
        "order": [row["chat_id"] for row in records],
        "texts": texts, "scores": cat_scores,
        "base": base_scores, "legacy": legacy_scores, "llm": llm_scores,
        "thresholds": fit_report["thresholds"],
        "source_sha256": [[row["chat_id"], source_sha256(row)] for row in rows],
        "annotation_sha256": annotation_hashes(ANNOTATIONS / "val"),
    }
    check_fit_state(fit_report["state"], context)
    exclusive_write(output / "val_predictions.json", frozen)
    result = metrics(records, texts)
    passed = validation_passed(result, prior)
    report = {
        "phase": "val_evaluated", "selected": WINNER, "passed": bool(passed),
        "metrics": result, "prior_metrics": prior,
        "thresholds": fit_report["thresholds"],
        "fit_plan_sha256": digest(output / "plan.json"),
        "fit_report_sha256": digest(output / "fit_report.json"),
        "model_sha256": fit_report["model_sha256"],
        "source_sha256": fit_report["state"]["source_sha256"],
        "annotation_sha256": annotation_hashes(ANNOTATIONS / "val"),
        "val_started_sha256": digest(output / "val_started.json"),
        "predictions_sha256": digest(output / "val_predictions.json"),
        "reproduced_predictions_sha256": digest(FUSION_FINAL / "val_predictions.csv"),
        "scope": "exactly one validation evaluation; frozen models; no tuning",
    }
    check_fit_state(fit_report["state"], context)
    exclusive_write(output / "val_report.json", report)
    return report


def check_identity(rows, data, records, texts):
    if not len(rows) == len(records) == len(texts):
        raise ValueError("Test rows, records and predictions differ")
    if [row["chat_id"] for row in rows] != [record["chat_id"] for record in records]:
        raise ValueError("Test row order differs")
    spans = {}
    for row, (start, end) in zip(data.rows, data.row_ranges):
        spans[row["chat_id"]] = {candidate.text for candidate in data.candidates[start:end]}
    for record, text in zip(records, texts):
        if text != "NONE" and text not in spans[record["chat_id"]]:
            raise ValueError("Prediction is not an original buyer candidate")


def submission(output=OUTPUT, candidate=CANDIDATE):
    output = Path(output)
    candidate = Path(candidate)
    report = require_passed(output)
    fit_report, _ = require_fit_report(output)
    context = load_context()
    check_fit_state(fit_report["state"], context)
    answer = candidate / "answer.csv"
    report_path = candidate / "candidate_report.json"
    if answer.exists() or report_path.exists():
        raise ValueError("submission candidate already exists")
    test_sha = fit_report["state"]["external_data_sha256"][str(TEST_INPUT)]
    if digest(TEST_INPUT) != test_sha:
        raise ValueError("test input changed after fit")
    rows, annotations = llm_final_annotations.load_external_annotations("test")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sparse, old_tokenizer, old_model = load_final_models(device)
    tokenizer, model = load_llm_ranker(output, device)
    estimator = load_catboost(output, fit_report)
    check_fit_state(fit_report["state"], context)
    test_sparse, test_legacy, test_llm = build_views(
        rows, tokenizer, old_tokenizer, annotations)
    base_scores, legacy_scores, llm_scores = score_views(
        test_sparse, test_legacy, test_llm, sparse, old_model, model, device)
    features = llm_matrix(test_sparse, base_scores, legacy_scores, llm_scores, annotations)
    if features.shape != (len(test_sparse.candidates), LLM_DIM):
        raise ValueError("Submission LLM feature matrix width differs")
    cat_scores = score_estimator(estimator, features)
    records = make_records(test_sparse, cat_scores)
    texts, _ = apply_policy(records, None, fit_report["thresholds"])
    check_identity(rows, test_sparse, records, texts)
    check_fit_state(fit_report["state"], context)
    candidate.mkdir(parents=True, exist_ok=True)
    write_predictions(
        answer, [(record, 1.0, text) for record, text in zip(records, texts)],
        OUTPUT_THRESHOLDS)
    validation = validate(str(TEST_INPUT), answer)
    check_fit_state(fit_report["state"], context)
    exclusive_write(candidate / "scores.json", {
        "order": [row["chat_id"] for row in rows],
        "base": base_scores, "legacy": legacy_scores, "llm": llm_scores,
        "catboost": cat_scores, "thresholds": fit_report["thresholds"],
        "candidate_signature": candidate_signature(test_sparse),
    })
    exclusive_write(candidate / "records.json", records)
    exclusive_write(candidate / "predictions.json", {
        "order": [row["chat_id"] for row in rows], "texts": texts,
        "source_sha256": [[row["chat_id"], source_sha256(row)] for row in rows],
    })
    candidate_report = {
        "phase": "submission_candidate", "selected": WINNER,
        "answer_sha256": digest(answer), "validation": validation,
        "val_report_sha256": digest(output / "val_report.json"),
        "fit_plan_sha256": digest(output / "plan.json"),
        "fit_report_sha256": digest(output / "fit_report.json"),
        "model_sha256": fit_report["model_sha256"],
        "source_sha256": report["source_sha256"],
        "annotation_sha256": annotation_hashes(ANNOTATIONS / "test"),
        "test_input_sha256": fit_report["state"]["external_data_sha256"][str(TEST_INPUT)],
        "scores_sha256": digest(candidate / "scores.json"),
        "records_sha256": digest(candidate / "records.json"),
        "predictions_sha256": digest(candidate / "predictions.json"),
        "scope": "local candidate file only; no upload",
    }
    check_fit_state(fit_report["state"], context)
    exclusive_write(report_path, candidate_report)
    return candidate_report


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
