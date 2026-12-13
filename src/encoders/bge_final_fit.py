import gc
from collections import Counter
from pathlib import Path

import torch

import bge_encoder
import bge_trial
import chain_final
from baseline import Encoded, partition
from bge_setup import REVISION, sha256_file
from bge_trial import encode_split, matrix_digest
from boosting_trial import (
    assert_partition, candidate_indices, candidate_labels, candidate_signature,
    fit_predict, load_context, read_json,
)
from cb_crossfit import row_folds, save_model
from chain_crossfit import K as CHAIN_K, SALT as CHAIN_SALT, SEED as CHAIN_SEED, chain_fold
from chain_crossfit_trial import digest_map
from decision_trial import save_head
from fusion_trial import check_alignment
from llm_final import final_training_rows
from llm_rewriting import load_annotations, source_sha256
from llm_stack import LLM_DIM, matrix as llm_matrix
from reserve_common import load_control
from round2 import digest
from timeline_trial import exclusive_write


OUTPUT = Path("artifacts/bge_m3_final")
ENCODER_FILES = ("ranker.pt", "encoder_training.json", "encoder_fit.json", "encoder_tune.json")
MODEL_FILES = chain_final.MODEL_FILES
FIT_FILES = ("fit_plan.json", "fit_report.json", "fit_data.json", "fit_frame.json",
             *ENCODER_FILES, *MODEL_FILES)
TUNE_ROWS = chain_final.TUNE_ROWS
TUNE_CANDIDATES = chain_final.TUNE_CANDIDATES
WINNER = chain_final.WINNER
VARIANT = "bge_m3_final"
PROTOCOL = "bge-m3-final-v1"
PROTOCOL_DOC = Path("bge-final-plan.md")
SOURCES = ("bge_final_fit.py", "test_bge_final_fit.py", "bge_final.py", "test_bge_final.py")
BGE_CV = bge_trial.OUTPUT / "cv"
CV_INVENTORY = {name: value * bge_trial.FOLDS
                for name, value in bge_trial.EXPECTED_INVENTORY.items()}
CV_MODELS = CV_INVENTORY["total"]
INVENTORY = {"encoder": 1, "cb": 10, "heads": 4, "total": 15}
SETTINGS = dict(bge_encoder.SETTINGS)


def require_settings():
    if dict(bge_encoder.SETTINGS) != SETTINGS or dict(bge_trial.SETTINGS) != SETTINGS:
        raise ValueError("BGE final settings differ from the frozen protocol")


def source_hashes():
    return {name: digest(name) for name in SOURCES}


def v4_control_hashes():
    return {
        "artifacts/chain_final/val_report.json": digest(chain_final.OUTPUT / "val_report.json"),
        "artifacts/submission_v4_candidate/answer.csv": digest(
            chain_final.CANDIDATE / "answer.csv"),
        "artifacts/submission_v4_candidate/audit.json": digest(
            chain_final.CANDIDATE / "audit.json"),
    }


def bge_cv_binding():
    plan = read_json(BGE_CV / "plan.json")
    report = read_json(BGE_CV / "report.json")
    audit = read_json(BGE_CV / "audit.json")
    if plan.get("protocol") != bge_trial.PROTOCOL or plan.get("phase") != "cv_plan":
        raise ValueError("BGE-M3 CV plan differs")
    if report.get("state_sha256") != digest_map(plan.get("state")):
        raise ValueError("BGE-M3 CV report state hash differs")
    if report.get("variant") != bge_trial.VARIANT or report.get("passed") is not True:
        raise ValueError("BGE-M3 CV did not pass")
    if report.get("model_inventory") != CV_INVENTORY:
        raise ValueError("BGE-M3 CV model inventory differs")
    if audit.get("protocol") != bge_trial.PROTOCOL or audit.get("phase") != "independent_audit":
        raise ValueError("BGE-M3 CV audit differs")
    if audit.get("verified") is not True or audit.get("passed") is not True:
        raise ValueError("BGE-M3 CV audit did not pass")
    evidence = audit.get("evidence") or {}
    tolerance = audit.get("encoder_tolerance")
    maximum = evidence.get("encoder_max_abs")
    if (not isinstance(tolerance, (int, float)) or not isinstance(maximum, (int, float))
            or not 0.0 <= abs(maximum) <= tolerance <= 1e-6):
        raise ValueError("BGE-M3 CV encoder replay tolerance differs")
    if evidence.get("plan_sha256") != digest(BGE_CV / "plan.json"):
        raise ValueError("BGE-M3 CV audit plan hash differs")
    if evidence.get("report_sha256") != digest(BGE_CV / "report.json"):
        raise ValueError("BGE-M3 CV audit report hash differs")
    if evidence.get("state_sha256") != report["state_sha256"]:
        raise ValueError("BGE-M3 CV audit state hash differs")
    if evidence.get("models_checked") != CV_MODELS:
        raise ValueError("BGE-M3 CV audit model count differs")
    return {
        "plan_sha256": digest(BGE_CV / "plan.json"),
        "report_sha256": digest(BGE_CV / "report.json"),
        "audit_sha256": digest(BGE_CV / "audit.json"),
        "state_sha256": report["state_sha256"],
    }


def require_bge_cv(context):
    binding = bge_cv_binding()
    plan = read_json(BGE_CV / "plan.json")
    reference_plan = read_json(chain_final.LLM_CV / "plan.json")
    control = load_control(context)
    if bge_trial.cv_state(context, reference_plan, control) != plan.get("state"):
        raise ValueError("BGE-M3 CV input or source state changed")
    return binding


def build_state(context, fit_report_v3):
    return {
        "source_sha256": source_hashes(),
        "protocol_doc_sha256": digest(PROTOCOL_DOC),
        "bge_source_sha256": bge_trial.source_hashes(),
        "bge_cv": bge_cv_binding(),
        "base": chain_final.frozen_state(context, fit_report_v3),
        "v4_control": v4_control_hashes(),
        "settings": dict(SETTINGS),
        "revision": REVISION,
    }


def frozen_state(context):
    fit_report_v3, _, _ = chain_final.require_v3(context)
    return build_state(context, fit_report_v3)


def check_state(state, context):
    require_bge_cv(context)
    if frozen_state(context) != state:
        raise ValueError("Frozen BGE final input or source state changed")


def prepare_fit(output=OUTPUT):
    output = Path(output)
    forbidden = {
        Path(".").resolve(), Path("answer.csv").resolve(),
        chain_final.OUTPUT.resolve(), chain_final.CANDIDATE.resolve(),
    }
    if output.resolve() in forbidden:
        raise ValueError("BGE final output path is forbidden")
    existing = [name for name in FIT_FILES if (output / name).exists()]
    if existing:
        raise ValueError(f"BGE final fit already started: {existing}")
    if output.exists() and any(output.iterdir()):
        raise ValueError("BGE final fit already started")
    output.mkdir(parents=True, exist_ok=True)


def require_fit_report(output=OUTPUT):
    output = Path(output)
    require_settings()
    report, plan = chain_final.require_fit_report(output)
    if report.get("protocol") != PROTOCOL or plan.get("protocol") != PROTOCOL:
        raise ValueError("BGE final fit protocol differs")
    if plan.get("phase") != "fit":
        raise ValueError("BGE final fit plan phase differs")
    encoder = report.get("encoder")
    if (not isinstance(encoder, dict) or encoder.get("revision") != REVISION
            or encoder.get("settings") != SETTINGS):
        raise ValueError("BGE final encoder metadata differs")
    hashes = report.get("encoder_sha256")
    if not isinstance(hashes, dict) or set(hashes) != set(ENCODER_FILES):
        raise ValueError("BGE final encoder hashes are missing")
    for name, sha in hashes.items():
        if not isinstance(name, str) or not isinstance(sha, str):
            raise ValueError("BGE final encoder hashes are invalid")
        if sha256_file(output / name) != sha:
            raise ValueError("BGE final encoder artifact changed")
    check_state(report["state"], load_context())
    return report, plan


def load_ranker(output=OUTPUT, device="cpu"):
    output = Path(output)
    require_settings()
    report = read_json(output / "fit_report.json")
    if report.get("phase") != "fit_complete" or report.get("passed") is not True:
        raise ValueError("BGE final fit did not complete")
    encoder = report.get("encoder") or {}
    if encoder.get("revision") != REVISION or encoder.get("settings") != SETTINGS:
        raise ValueError("BGE final encoder metadata differs")
    expected = (report.get("encoder_sha256") or {}).get("ranker.pt")
    if not isinstance(expected, str) or sha256_file(output / "ranker.pt") != expected:
        raise ValueError("BGE final encoder checkpoint changed")
    tokenizer, model = bge_encoder.load_components(None, device)
    checkpoint = torch.load(output / "ranker.pt", map_location="cpu", weights_only=True)
    if set(checkpoint) != {"state_dict", "revision", "settings"}:
        raise ValueError("BGE final encoder checkpoint schema differs")
    if checkpoint["revision"] != REVISION or checkpoint["settings"] != SETTINGS:
        raise ValueError("BGE final encoder checkpoint settings differ")
    if set(checkpoint["state_dict"]) != set(model.state_dict()):
        raise ValueError("BGE final encoder state dict differs")
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return tokenizer, model


def save_ranker(path, model):
    path = Path(path)
    with open(path, "xb") as stream:
        torch.save({
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "revision": REVISION, "settings": dict(SETTINGS),
        }, stream)
    return sha256_file(path)


def encoder_fit(fit_data, annotations):
    sources = Counter(meta.get("annotation_source")
                      for meta in getattr(fit_data, "rewrite_metadata", []))
    return {
        "rows": [row["chat_id"] for row in fit_data.rows],
        "groups": [row["group"] for row in fit_data.rows],
        "row_ranges": [list(pair) for pair in fit_data.row_ranges],
        "candidate_signature": candidate_signature(fit_data),
        "candidates": len(fit_data.candidates),
        "source_sha256": [[row["chat_id"], source_sha256(row)] for row in fit_data.rows],
        "marker_fallbacks": fit_data.marker_fallbacks,
        "annotations": {
            "directory": str(chain_final.GENERATION),
            "annotated": sum(1 for row in fit_data.rows if row["chat_id"] in annotations),
        },
        "annotation_sources": dict(sorted(sources.items())),
        "rewrite_summary": getattr(fit_data, "rewrite_summary", {}),
    }


def encoder_tune(tune, raw, scores, matrix_sha):
    return {
        "order": [row["chat_id"] for row in tune.rows],
        "base": list(raw["base"]),
        "legacy": list(raw["legacy"]),
        "llm": list(scores),
        "candidate_signature": candidate_signature(tune),
        "matrix_sha256": matrix_sha,
    }


def fit(output=OUTPUT):
    output = Path(output)
    prepare_fit(output)
    require_settings()
    torch.set_num_threads(4)
    context = load_context()
    fit_report_v3, _, val_report_v3 = chain_final.require_v3(context)
    cv_binding = require_bge_cv(context)
    annotations = load_annotations(chain_final.GENERATION, context["rows"])
    splits = partition(context["rows"])
    assert_partition(splits)
    tune_rows = splits["tune"]
    if len(tune_rows) != TUNE_ROWS:
        raise ValueError("BGE final tune row count differs")
    train_rows = final_training_rows(splits)
    tune = Encoded(tune_rows)
    if len(tune.candidates) != TUNE_CANDIDATES:
        raise ValueError("BGE final tune candidate count differs")
    raw = chain_final.tune_payload(tune, tune_rows)
    state = build_state(context, fit_report_v3)
    check_state(state, context)
    plan = {
        "protocol": PROTOCOL, "phase": "fit", "variant": VARIANT, "selected": WINNER,
        "outer_folds": chain_final.INNER_FOLDS, "outer_salt": "cb-cal-crossfit-v1:",
        "inner_k": CHAIN_K, "inner_salt": CHAIN_SALT,
        "seed": CHAIN_SEED,
        "rows": {"tune": len(tune_rows)},
        "tune": {"rows": len(tune_rows), "candidates": len(tune.candidates),
                 "annotated": len(annotations)},
        "models": {
            "encoder": 1, "body_inner": 3, "body_full": 1, "head_inner": 3,
            "head_full": 1, "crossfit": len(chain_final.CROSSFIT),
        },
        "features": {"width": LLM_DIM, "matrix": "llm_stack.matrix"},
        "encoder": {
            "model": str(bge_trial.MODEL), "revision": REVISION,
            "settings": dict(SETTINGS), "training_rows": len(train_rows),
            "loss": "candidate_bce", "precision": "fp32", "checkpointing": "nonreentrant",
        },
        "thresholds": "whole-chain out-of-fold on tune only",
        "annotations": {"directory": str(chain_final.GENERATION), "annotated": len(annotations)},
        "cv": cv_binding,
        "v3": {
            "fit_plan_sha256": digest(chain_final.LLM_FINAL / "plan.json"),
            "fit_report_sha256": digest(chain_final.LLM_FINAL / "fit_report.json"),
            "val_report_sha256": digest(chain_final.LLM_FINAL / "val_report.json"),
            "val_macro_f1": val_report_v3["metrics"]["macro_f1"],
        },
        "state": state,
    }
    if sum(plan["models"].values()) != INVENTORY["total"]:
        raise ValueError("BGE final model inventory differs")
    exclusive_write(output / "fit_plan.json", plan)
    check_state(state, context)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model, fit_data, history = bge_encoder.train_bge(
        train_rows, annotations, SETTINGS["seed"], device)
    tune_llm = encode_split(tune_rows, tokenizer, annotations)
    check_alignment(tune, tune_llm)
    scores = bge_encoder.predict_scores(
        model, tune_llm, device, batch_size=SETTINGS["predict_batch"])
    if len(scores) != len(tune.candidates):
        raise ValueError("BGE final tune score count differs")
    features = llm_matrix(tune, raw["base"], raw["legacy"], scores, annotations)
    if features.shape != (len(tune.candidates), LLM_DIM):
        raise ValueError("BGE final tune feature matrix width differs")
    matrix_sha = matrix_digest(features)
    encoder_hashes = {"ranker.pt": save_ranker(output / "ranker.pt", model)}
    exclusive_write(output / "encoder_training.json", history)
    exclusive_write(output / "encoder_fit.json", encoder_fit(fit_data, annotations))
    exclusive_write(output / "encoder_tune.json", encoder_tune(tune, raw, scores, matrix_sha))
    for name in ENCODER_FILES[1:]:
        encoder_hashes[name] = sha256_file(output / name)
    if set(encoder_hashes) != set(ENCODER_FILES):
        raise ValueError("BGE final encoder file set differs")
    del model, tokenizer, tune_llm, fit_data
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    check_state(state, context)
    holdouts = row_folds(tune.rows)
    body_scores, inner_entries = chain_final.body_oof(tune, features, holdouts)
    result = chain_fold(tune, features, body_scores, holdouts, seed=CHAIN_SEED)
    full_body, _ = fit_predict(WINNER, features, candidate_labels(tune), features)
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
        raise ValueError("BGE final saved model set differs")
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
    check_state(state, context)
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
        "model_inventory": dict(INVENTORY),
        "encoder": {
            "model": str(bge_trial.MODEL), "revision": REVISION,
            "settings": dict(SETTINGS), "training_rows": len(train_rows),
        },
        "encoder_sha256": encoder_hashes,
        "cv": cv_binding,
        "v3": {
            "fit_plan_sha256": digest(chain_final.LLM_FINAL / "plan.json"),
            "fit_report_sha256": digest(chain_final.LLM_FINAL / "fit_report.json"),
            "val_report_sha256": digest(chain_final.LLM_FINAL / "val_report.json"),
            "val_macro_f1": val_report_v3["metrics"]["macro_f1"],
        },
        "model_sha256": model_hashes, "artifact_sha256": artifacts,
        "plan_sha256": digest(output / "fit_plan.json"),
        "state": state,
        "scope": "encoder fit+control; chain fit on tune only; no validation or test "
                 "evaluation; independent fit audit not performed",
    }
    exclusive_write(output / "fit_report.json", report)
    check_state(state, context)
    return report
