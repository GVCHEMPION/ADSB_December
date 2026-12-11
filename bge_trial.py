import argparse
import gc
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from baseline import Encoded
from bge_setup import REVISION, sha256_file, verify_manifest
from boosting_trial import (
    FOLDS, assert_partition, candidate_labels, candidate_signature, environment_versions,
    fit_predict, load_context, read_json, score_estimator, verify_spans,
)
from cb_crossfit import row_folds
from chain_crossfit import MODEL as CHAIN_MODEL, SEED as CHAIN_SEED
from chain_crossfit_trial import cv_state as chain_cv_state, digest_map
from decision_trial import decision_texts, save_head
from fusion_trial import check_alignment
from listwise_trial import control_hashes, save_body, save_heads, save_chain
from llm_rewriting import LLMRewriteTokenized, load_annotations
from llm_stack import LLM_DIM, matrix as extended_matrix
from llm_stack_trial import checked_scores, load_llm_cache
from refusal import make_records, reject_scores
from reserve_common import load_control, metric_line, summarize
from rewriting import REWRITE_SUFFIX_BUDGET
from round2 import digest, metrics, outer_split
from timeline_trial import exclusive_write, validate_encoder_cache

import chain_crossfit as chain
import chain_final


OUTPUT = Path("artifacts/bge_m3")
MODEL = Path("artifacts/models/bge-m3")
SMOKE = Path("artifacts/stronger_encoder_setup/smoke_checkpointing.json")
PROTOCOL_DOC = Path("bge-m3-plan.md")
GENERATION = Path("artifacts/llm_rewriting")
LLM_CV = Path("artifacts/llm_rewriting_cv")
PROTOCOL = "bge-m3-bce-cv-v1"
VARIANT = "bge_m3_bce"
SMOKE_PROTOCOL = "stronger-encoder-smoke-v1"
SETTINGS = {
    "epochs": 3, "max_length": 256, "micro_batch": 4, "effective_batch": 32,
    "encoder_lr": 2e-5, "head_lr": 3e-4, "weight_decay": 0.01, "clip_norm": 1.0,
    "seed": 2841, "predict_batch": 4, "checkpointing": True, "precision": "fp32",
}
EXPECTED_INVENTORY = {"encoder": 1, "cb": 10, "heads": 4, "total": 15}
BGE_SOURCES = (
    "bge_encoder.py", "test_bge_encoder.py", "bge_trial.py", "test_bge_trial.py",
    "bge_smoke.py", "test_bge_smoke.py", "bge_setup.py", "test_bge_setup.py",
)
RESERVE_SOURCES = ("reserve_common.py", "test_reserve_common.py")
CHAIN_FINAL_SOURCES = ("chain_final.py", "test_chain_final.py")
PLAN_KEYS = (
    "protocol", "phase", "variant", "outer_split", "folds", "encoder", "loss", "chain",
    "features", "annotations", "control", "smoke", "state", "environment", "cleaning",
    "limitations",
)
REPORT_KEYS = (
    "protocol", "phase", "complete", "passed", "winner", "variant", "gates", "metrics",
    "metric_line", "control", "interval", "fold_improvements", "category_deltas", "folds",
    "model_inventory", "limitations", "elapsed_seconds", "state_sha256",
)
LIMITATIONS = (
    "One fixed BGE-M3 candidate-BCE configuration only; no grid, seed, threshold, or "
    "feature search is used.",
    "Only the LLM-tagged encoder slot changes; annotations, legacy fallback, base sparse "
    "scores, and legacy held-out score caches are reused unchanged.",
    "Missing-gold rows keep the original BCE framing: NONE rows contribute negative "
    "candidate labels only, and no fit row is excluded for a missing gold value.",
    "The inner CatBoost body and head are cross-fitted within each outer calibration split; "
    "head thresholds are tuned on whole-chain out-of-fold probabilities only.",
    "The 99% interval is a per-comparison paired group interval, not a familywise guarantee.",
    "Only CV is run in this phase; final fit, validation, and submission are separate stages.",
)


def source_hashes():
    return {path: digest(path) for path in BGE_SOURCES}


def reserve_hashes():
    return {path: digest(path) for path in RESERVE_SOURCES}


def chain_final_hashes():
    return {path: digest(path) for path in CHAIN_FINAL_SOURCES}


def protocol_sha():
    return sha256_file(PROTOCOL_DOC)


def model_binding():
    manifest = verify_manifest(MODEL)
    weights = next(entry for entry in manifest["files"] if entry["name"] == "model.safetensors")
    return {
        "path": str(MODEL),
        "revision": manifest["revision"],
        "manifest_sha256": sha256_file(MODEL / "download_manifest.json"),
        "weights_sha256": weights["sha256"],
        "weights_bytes": weights["size"],
        "files": sorted(entry["name"] for entry in manifest["files"]),
    }


def smoke_binding(model=None):
    payload = read_json(SMOKE)
    if payload.get("protocol") != SMOKE_PROTOCOL:
        raise ValueError("Smoke report protocol differs")
    if payload.get("passed") is not True:
        raise ValueError("Checkpointing smoke did not pass")
    if payload.get("precision") != "fp32" or payload.get("gradient_checkpointing") is not True:
        raise ValueError("Smoke precision or checkpointing mode differs")
    if payload.get("use_reentrant") is not False:
        raise ValueError("Smoke checkpointing mode is not non-reentrant")
    if (payload.get("source") or {}).get("verified_after") is not True:
        raise ValueError("Smoke did not verify weights after training")
    selected = payload.get("selected") or {}
    if (selected.get("micro_batch"), selected.get("accumulation"),
            selected.get("effective_batch")) != (4, 8, 32):
        raise ValueError("Smoke profile is not the pinned 4x8 effective batch 32")
    if selected.get("steps") != 2:
        raise ValueError("Smoke profile did not run two optimizer steps")
    if selected.get("peak_ok") is not True:
        raise ValueError("Smoke profile exceeded the VRAM cap")
    cap = selected.get("cap_bytes")
    allocated = selected.get("max_memory_allocated")
    reserved = selected.get("max_memory_reserved")
    if not all(isinstance(value, int) for value in (cap, allocated, reserved)):
        raise ValueError("Smoke peak or cap memory is missing")
    if allocated > cap or reserved > cap:
        raise ValueError("Smoke memory peak exceeds the cap")
    if model is None:
        model = model_binding()
    smoke_model = payload.get("model") or {}
    if (smoke_model.get("manifest_sha256") != model["manifest_sha256"]
            or smoke_model.get("weights_sha256") != model["weights_sha256"]):
        raise ValueError("Smoke model binding differs from the current model")
    profiles = [
        {key: attempt.get(key) for key in (
            "micro_batch", "accumulation", "effective_batch", "cap_bytes",
            "max_memory_allocated", "max_memory_reserved", "peak_ok")}
        for attempt in payload.get("profiles", [])
    ]
    return {
        "path": str(SMOKE),
        "sha256": sha256_file(SMOKE),
        "protocol": payload["protocol"],
        "passed": True,
        "gradient_checkpointing": True,
        "use_reentrant": payload.get("use_reentrant"),
        "precision": payload["precision"],
        "selected": {
            key: selected.get(key) for key in (
                "micro_batch", "accumulation", "effective_batch", "steps",
                "max_memory_allocated", "max_memory_reserved", "cap_bytes", "peak_ok")
        },
        "profiles": profiles,
    }


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; BGE-M3 CV refuses to run on CPU")
    return torch.device("cuda")


def cv_state(context, reference_plan, control):
    state = chain_cv_state(context, reference_plan)
    state["bge_source_sha256"] = source_hashes()
    state["reserve_common_sha256"] = reserve_hashes()
    state["chain_final_source_sha256"] = chain_final_hashes()
    state["control_bindings"] = control_hashes(control)
    model = model_binding()
    state["bge_model"] = model
    state["bge_smoke"] = smoke_binding(model)
    state["protocol_doc_sha256"] = protocol_sha()
    state["bge_settings"] = dict(SETTINGS)
    return state


def check_cv_state(state, context, reference_plan, control):
    if cv_state(context, reference_plan, control) != state:
        raise ValueError("Frozen BGE-M3 input or source state changed")


def prepare_output(cv_root):
    cv_root = Path(cv_root)
    if (cv_root / "report.json").exists():
        raise ValueError("BGE-M3 CV already completed")
    if (cv_root / "plan.json").exists():
        raise ValueError("BGE-M3 CV already started")
    if (cv_root / "fold_0").exists():
        raise ValueError("BGE-M3 CV folds already exist")
    cv_root.mkdir(parents=True, exist_ok=True)


def build_plan(context, control, state, annotation_count):
    return {
        "protocol": PROTOCOL, "phase": "cv_plan", "variant": VARIANT,
        "outer_split": "round2.outer_split", "folds": FOLDS,
        "encoder": {
            "model": str(MODEL), "revision": REVISION,
            "manifest_sha256": state["bge_model"]["manifest_sha256"],
            "weights_sha256": state["bge_model"]["weights_sha256"],
            "settings": dict(SETTINGS),
        },
        "loss": {
            "name": "candidate_bce",
            "scope": "LLM-tagged BGE-M3 encoder slot only",
            "positive": "candidate source slice equals the row target",
            "negative": "every non-matching candidate, including all candidates of NONE rows",
            "aggregation": "micro batch 4 of an effective batch 32, last chunk normalized",
            "precision": "fp32", "validation": "none",
        },
        "chain": {
            "model": CHAIN_MODEL, "seed": CHAIN_SEED,
            "body_inner": 3, "body_full": 1, "head_inner": 3, "head_full": 1,
            "models_per_outer": {"encoder": 1, "cb": 10, "head": 4},
            "thresholds": "fit-only whole-chain out-of-fold; no outer evaluation tuning",
        },
        "features": {
            "width": LLM_DIM, "matrix": "llm_stack.matrix",
            "base": "artifacts/fusion/fold_*/score_vectors.json",
            "legacy": "artifacts/fusion/fold_*/score_vectors.json calibration_encoder",
            "llm": "new BGE-M3 sigmoid candidate probabilities",
            "annotations": str(GENERATION),
        },
        "annotations": {"directory": str(GENERATION), "rows": annotation_count},
        "control": {
            "name": control["name"], "macro_f1": control["macro_f1"],
            "fold_metrics": control["fold_metrics"],
            "report_sha256": control["report_sha256"],
            "bindings": dict(control["bindings"]),
        },
        "smoke": state["bge_smoke"],
        "state": state, "environment": environment_versions(),
        "cleaning": context["cleaning"], "limitations": list(LIMITATIONS),
    }


def inventory_total(folds):
    total = {"encoder": 0, "cb": 0, "heads": 0, "total": 0}
    for entry in folds:
        found = entry["inventory"]
        for key in total:
            total[key] += found[key]
    return total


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
        "model_inventory": inventory_total(folds),
        "limitations": list(LIMITATIONS),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "state_sha256": digest_map(state),
    }


def train_bge_encoder(rows, annotations, seed, device):
    from bge_encoder import SETTINGS as encoder_settings
    from bge_encoder import train_bge
    if dict(encoder_settings) != SETTINGS:
        raise ValueError("BGE encoder settings differ from the preregistered protocol")
    return train_bge(rows, annotations, seed, device)


def encode_split(rows, tokenizer, annotations):
    return LLMRewriteTokenized(
        rows, tokenizer, annotations,
        max_length=SETTINGS["max_length"], suffix_budget=REWRITE_SUFFIX_BUDGET)


def encoder_predict(model, data, device):
    from bge_encoder import predict_scores
    scores = predict_scores(model, data, device, batch_size=SETTINGS["predict_batch"])
    if len(scores) != len(data.candidates):
        raise ValueError("BGE score count differs from candidate count")
    return scores


def matrix_digest(matrix):
    array = np.ascontiguousarray(matrix, dtype=np.float32)
    return hashlib.sha256(array.tobytes()).hexdigest()


def fit_counts(data):
    sources = Counter(meta.get("annotation_source")
                      for meta in getattr(data, "rewrite_metadata", []))
    return {
        "rows": len(data.rows), "candidates": len(data.candidates),
        "groups": len({row["group"] for row in data.rows}),
        "marker_fallbacks": data.marker_fallbacks,
        "annotation_sources": dict(sorted(sources.items())),
    }


def fit_bindings(data):
    return {
        "rows": [row["chat_id"] for row in data.rows],
        "groups": [row["group"] for row in data.rows],
        "row_ranges": [list(pair) for pair in data.row_ranges],
        "candidate_signature": candidate_signature(data),
        "candidates": len(data.candidates),
        "marker_fallbacks": data.marker_fallbacks,
        "rewrite_summary": getattr(data, "rewrite_summary", {}),
        "annotation_sources": fit_counts(data)["annotation_sources"],
    }


def encoder_side(data, probabilities, matrix):
    return {
        "rows": [row["chat_id"] for row in data.rows],
        "groups": [row["group"] for row in data.rows],
        "records": make_records(data, probabilities),
        "probabilities": list(probabilities),
        "row_ranges": [list(pair) for pair in data.row_ranges],
        "candidate_signature": candidate_signature(data),
        "matrix": {
            "rows": int(matrix.shape[0]), "width": int(matrix.shape[1]),
            "sha256": matrix_digest(matrix),
        },
    }


def save_encoder(folder, model, history, fit, calibration, evaluation,
                 calibration_probs, evaluation_probs,
                 calibration_matrix, evaluation_matrix):
    checkpoint = folder / "ranker.pt"
    payload = {
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "revision": REVISION, "model": str(MODEL), "settings": dict(SETTINGS),
    }
    with open(checkpoint, "xb") as stream:
        torch.save(payload, stream)
    exclusive_write(folder / "training.json", history)
    exclusive_write(folder / "fit.json", fit_bindings(fit))
    exclusive_write(folder / "calibration.json", encoder_side(
        calibration, calibration_probs, calibration_matrix))
    exclusive_write(folder / "evaluation.json", encoder_side(
        evaluation, evaluation_probs, evaluation_matrix))
    return sha256_file(checkpoint)


def inventory(folder):
    folder = Path(folder)
    body = folder / "body"
    encoder = int((folder / "ranker.pt").is_file())
    cb = len(list(body.glob("inner_*.pkl"))) + int((body / "full.pkl").is_file())
    cb += len(list(folder.glob("head_*/cb_*.pkl")))
    heads = len(list(folder.glob("head_*/head.pt"))) + int((folder / "full.pt").is_file())
    return {"encoder": encoder, "cb": cb, "heads": heads, "total": encoder + cb + heads}


def check_inventory(folder):
    found = inventory(folder)
    if found != EXPECTED_INVENTORY:
        raise ValueError(f"BGE-M3 model inventory differs: {found}")
    return found


def run_fold(context, cache_payload, annotations, fold, cv_root, control):
    device = require_cuda()
    parts = outer_split(context["rows"], fold)
    assert_partition(parts)
    calibration = Encoded(parts["calibration"])
    evaluation = Encoded(parts["evaluation"])
    verify_spans(calibration)
    verify_spans(evaluation)
    if not calibration.candidates or not evaluation.candidates:
        raise ValueError("Outer fold has no candidates")
    cached = context["cache"][fold]
    scores = checked_scores(fold, calibration, evaluation, cached, cache_payload)
    validate_encoder_cache(fold, calibration, evaluation, cached)
    seed = SETTINGS["seed"] + fold
    tokenizer, model, fit, history = train_bge_encoder(
        parts["fit"], annotations, seed, device)
    calibration_nn = encode_split(parts["calibration"], tokenizer, annotations)
    evaluation_nn = encode_split(parts["evaluation"], tokenizer, annotations)
    check_alignment(calibration, calibration_nn)
    check_alignment(evaluation, evaluation_nn)
    calibration_probs = encoder_predict(model, calibration_nn, device)
    evaluation_probs = encoder_predict(model, evaluation_nn, device)
    calibration_matrix = extended_matrix(
        calibration, scores["calibration_base"], scores["calibration_legacy"],
        calibration_probs, annotations)
    evaluation_matrix = extended_matrix(
        evaluation, scores["evaluation_base"], scores["evaluation_legacy"],
        evaluation_probs, annotations)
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
    checkpoint_sha = save_encoder(
        folder, model, history, fit, calibration, evaluation,
        calibration_probs, evaluation_probs, calibration_matrix, evaluation_matrix)
    model_hashes = {
        "ranker.pt": checkpoint_sha,
        **save_body(
            folder, body_entries, body_scores, holdouts, full_model,
            full_calibration_scores, full_evaluation_scores),
        **save_heads(folder, result["details"], result["full_head"]),
    }
    save_chain(
        folder, result, evaluation_records, evaluation_scores, texts, result_metrics)
    found = check_inventory(folder)
    entry = {
        "fold": fold,
        "rows": {name: len(parts[name]) for name in ("fit", "calibration", "evaluation")},
        "groups": {name: len({row["group"] for row in parts[name]})
                   for name in ("fit", "calibration", "evaluation")},
        "candidates": {
            "fit": len(fit.candidates),
            "calibration": len(calibration.candidates),
            "evaluation": len(evaluation.candidates),
        },
        "encoder": {
            "loss": "candidate_bce", "settings": dict(SETTINGS), "history": history,
            "counts": fit_counts(fit),
            "marker_fallbacks": {
                "fit": fit.marker_fallbacks,
                "calibration": calibration_nn.marker_fallbacks,
                "evaluation": evaluation_nn.marker_fallbacks,
            },
        },
        "body_oof": {
            "candidates": len(body_scores),
            "mean": sum(body_scores) / len(body_scores),
            "holdouts": holdouts,
        },
        "chain_oof": {
            "rows": len(result["row_probabilities"]),
            "assigned": sum(value is not None for value in result["row_probabilities"]),
            "mean": sum(result["row_probabilities"]) / len(result["row_probabilities"]),
        },
        "candidate_signatures": {
            "calibration": candidate_signature(calibration),
            "evaluation": candidate_signature(evaluation),
        },
        "matrix": {
            "width": int(calibration_matrix.shape[1]),
            "calibration_sha256": matrix_digest(calibration_matrix),
            "evaluation_sha256": matrix_digest(evaluation_matrix),
        },
        "thresholds": result["thresholds"],
        "metrics": result_metrics,
        "metric_line": metric_line(result_metrics),
        "control": {
            "fold_metric": control["fold_metrics"][fold],
            "delta": result_metrics["macro_f1"] - control["fold_metrics"][fold]["macro_f1"],
        },
        "evaluation": {
            "records": len(evaluation_records), "predictions": len(texts),
            "none_targets": sum(record["target"] == "NONE" for record in evaluation_records),
            "multi_candidate_rows": sum(
                record["n_candidates"] > 1 for record in evaluation_records),
        },
        "inventory": found,
        "models": model_hashes,
    }
    exclusive_write(folder / "fold.json", entry)
    del tokenizer, model, fit, calibration_nn, evaluation_nn
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return entry, evaluation_records, texts


def cv(output=OUTPUT):
    cv_root = Path(output) / "cv"
    prepare_output(cv_root)
    torch.set_num_threads(4)
    started = time.monotonic()
    require_cuda()
    context = load_context()
    reference_plan = read_json(LLM_CV / "plan.json")
    annotations = load_annotations(GENERATION, context["rows"])
    cache = load_llm_cache()
    control = load_control(context)
    state = cv_state(context, reference_plan, control)
    check_cv_state(state, context, reference_plan, control)
    plan = build_plan(context, control, state, len(annotations))
    if tuple(plan) != PLAN_KEYS:
        raise ValueError("BGE-M3 CV plan schema differs")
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
        raise ValueError("BGE-M3 CV report schema differs")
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
