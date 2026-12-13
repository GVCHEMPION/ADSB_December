import argparse
import json
import time
from pathlib import Path

import torch

from baseline import Encoded
from boosting_trial import (
    FOLDS, assert_partition, candidate_labels, candidate_signature, environment_versions,
    fit_predict, load_context, read_json, score_estimator, verify_spans,
)
from cb_crossfit import row_folds, save_model
from chain_crossfit import MODEL as CHAIN_MODEL, SEED as CHAIN_SEED
from chain_crossfit_trial import cv_state as chain_cv_state, digest_map
from decision_trial import decision_texts, save_head
from encoder import load_components, predict_scores
from encoder_trial import MODEL as ENCODER_MODEL
from encoder_trial import REVISION, SETTINGS, check_model
from fusion_trial import check_alignment
from llm_rewriting import LLMRewriteTokenized, load_annotations
from llm_stack import LLM_DIM, matrix as extended_matrix
from llm_stack_trial import checked_scores, load_llm_cache
from listwise_encoder import (
    CANDIDATE_BUDGET, LOSS_NAME, MAX_SINGLE_GROUP, NONE_LOGIT, ListwiseTokenized,
    listwise_counts, predict_logits, row_softmax, train_listwise,
)
from refusal import make_records, reject_scores
from reserve_common import CONTROL, load_control, metric_line, summarize
from rewriting import REWRITE_SUFFIX_BUDGET
from round2 import digest, metrics, outer_split
from timeline_trial import exclusive_write, validate_encoder_cache

import chain_crossfit as chain
import chain_final


OUTPUT = Path("artifacts/listwise")
GENERATION = Path("artifacts/llm_rewriting")
LLM_CV = Path("artifacts/llm_rewriting_cv")
PROTOCOL = "listwise-cv-v1"
VARIANT = "tiny_bert_listwise"
LISTWISE_SOURCES = (
    "listwise_encoder.py", "listwise_trial.py",
    "test_listwise_encoder.py", "test_listwise_trial.py",
)
RESERVE_SOURCES = ("reserve_common.py", "test_reserve_common.py")
CHAIN_FINAL_SOURCES = ("chain_final.py", "test_chain_final.py")
LISTWISE_SETTINGS = {
    "epochs": SETTINGS["epochs"], "max_length": SETTINGS["max_length"],
    "encoder_lr": SETTINGS["encoder_lr"], "head_lr": SETTINGS["head_lr"],
    "weight_decay": SETTINGS["weight_decay"], "clip_norm": SETTINGS["clip_norm"],
    "seed": SETTINGS["seed"], "confidence": SETTINGS["confidence"],
    "bootstrap_samples": SETTINGS["bootstrap_samples"],
    "loss": LOSS_NAME, "candidate_budget": CANDIDATE_BUDGET,
    "max_single_group": MAX_SINGLE_GROUP, "none_logit": NONE_LOGIT,
    "suffix_budget": REWRITE_SUFFIX_BUDGET,
    "inference": "sigmoid candidate logits; row softmax is diagnostic only",
}
PLAN_KEYS = (
    "protocol", "phase", "variant", "outer_split", "folds", "encoder", "loss", "chain",
    "features", "annotations", "control", "state", "environment", "cleaning", "limitations",
)
REPORT_KEYS = (
    "protocol", "phase", "complete", "passed", "winner", "variant", "gates", "metrics",
    "metric_line", "control", "interval", "fold_improvements", "category_deltas", "folds",
    "limitations", "elapsed_seconds", "state_sha256",
)
LIMITATIONS = (
    "One listwise loss configuration only; no grid, seed, threshold, or feature search is used.",
    "Only the LLM-tagged encoder training loss changes; annotations, legacy fallback, "
    "base sparse scores and legacy held-out score caches are reused unchanged.",
    "Rows whose gold text is absent from the fit candidates are excluded from the fit loss "
    "and keep their full evaluation frame.",
    "The inner CatBoost body and head are cross-fitted within each outer calibration split; "
    "head thresholds are tuned on whole-chain out-of-fold probabilities only.",
    "The 99% interval is a per-comparison paired group interval, not a familywise guarantee.",
    "Only CV is run in this phase; final fit, validation, and submission are separate stages.",
)


def source_hashes():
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
    state["listwise_source_sha256"] = source_hashes()
    state["reserve_common_sha256"] = reserve_hashes()
    state["chain_final_source_sha256"] = chain_final_hashes()
    state["control_bindings"] = control_hashes(control)
    state["model_manifest_sha256"] = digest(ENCODER_MODEL / "download_manifest.json")
    state["model_weights_sha256"] = digest(ENCODER_MODEL / "model.safetensors")
    state["model_revision"] = REVISION
    state["listwise_settings"] = LISTWISE_SETTINGS
    return state


def check_cv_state(state, context, reference_plan, control):
    if cv_state(context, reference_plan, control) != state:
        raise ValueError("Frozen listwise input or source state changed")


def prepare_output(cv_root):
    cv_root = Path(cv_root)
    if (cv_root / "report.json").exists():
        raise ValueError("Listwise CV already completed")
    if (cv_root / "plan.json").exists():
        raise ValueError("Listwise CV already started")
    if (cv_root / "fold_0").exists():
        raise ValueError("Listwise CV folds already exist")
    cv_root.mkdir(parents=True, exist_ok=True)


def build_plan(context, control, state, annotation_count):
    return {
        "protocol": PROTOCOL, "phase": "cv_plan", "variant": VARIANT,
        "outer_split": "round2.outer_split", "folds": FOLDS,
        "encoder": {
            "model": str(ENCODER_MODEL), "revision": REVISION,
            "max_length": LISTWISE_SETTINGS["max_length"],
            "epochs": LISTWISE_SETTINGS["epochs"],
            "learning_rate": {
                "encoder": LISTWISE_SETTINGS["encoder_lr"],
                "head": LISTWISE_SETTINGS["head_lr"],
            },
            "weight_decay": LISTWISE_SETTINGS["weight_decay"],
            "clip_norm": LISTWISE_SETTINGS["clip_norm"],
            "seed": "encoder_trial.SETTINGS.seed + outer fold",
        },
        "loss": {
            "name": LOSS_NAME, "none_logit": NONE_LOGIT,
            "numerator": "logsumexp of every gold-matching candidate logit",
            "numerator_when_gold_none": 0.0,
            "candidate_budget": CANDIDATE_BUDGET,
            "max_single_group": MAX_SINGLE_GROUP,
            "dialogue_split": "never",
            "missing_gold_fit": "excluded from the fit loss",
            "empty_candidates": "skipped in fit; fixed NONE",
            "aggregation": "mean dialogue loss inside each batch",
        },
        "chain": {
            "model": CHAIN_MODEL, "seed": CHAIN_SEED,
            "body_inner": 3, "body_full": 1, "head_inner": 3, "head_full": 1,
            "models_per_outer": {"encoder": 1, "cb": 10, "head": 4},
        },
        "features": {
            "width": LLM_DIM, "matrix": "llm_stack.matrix",
            "base": "artifacts/fusion/fold_*/score_vectors.json",
            "legacy": "artifacts/fusion/fold_*/score_vectors.json calibration_encoder",
            "llm": "new listwise encoder probabilities",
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


def train_listwise_encoder(fit_rows, annotations, seed, device):
    torch.manual_seed(seed)
    tokenizer, model = load_components(str(ENCODER_MODEL), device)
    fit = ListwiseTokenized(
        fit_rows, tokenizer, annotations,
        max_length=LISTWISE_SETTINGS["max_length"],
        suffix_budget=LISTWISE_SETTINGS["suffix_budget"])
    history = train_listwise(
        model, fit, device, epochs=LISTWISE_SETTINGS["epochs"], seed=seed,
        budget=LISTWISE_SETTINGS["candidate_budget"],
        max_single=LISTWISE_SETTINGS["max_single_group"])
    return tokenizer, model, fit, history


def tokenize_split(rows, tokenizer, annotations):
    return LLMRewriteTokenized(
        rows, tokenizer, annotations,
        max_length=LISTWISE_SETTINGS["max_length"],
        suffix_budget=LISTWISE_SETTINGS["suffix_budget"])


def save_encoder(folder, model, history, fit, calibration, evaluation,
                 calibration_probs, evaluation_probs,
                 calibration_logits, evaluation_logits):
    checkpoint = folder / "ranker.pt"
    payload = {
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "revision": REVISION, "settings": LISTWISE_SETTINGS,
    }
    with open(checkpoint, "xb") as stream:
        torch.save(payload, stream)
    exclusive_write(folder / "training.json", history)
    exclusive_write(folder / "fit_counts.json", listwise_counts(fit))
    exclusive_write(folder / "encoder_calibration.json", {
        "records": make_records(calibration, calibration_probs),
        "probabilities": calibration_probs,
    })
    exclusive_write(folder / "encoder_evaluation.json", {
        "records": make_records(evaluation, evaluation_probs),
        "probabilities": evaluation_probs,
    })
    exclusive_write(folder / "softmax_diagnostics.json", {
        "calibration": row_softmax(calibration, calibration_logits),
        "evaluation": row_softmax(evaluation, evaluation_logits),
    })
    return digest(checkpoint)


def save_body(folder, entries, oof_scores, holdouts, full_model,
              calibration_scores, evaluation_scores):
    body = folder / "body"
    body.mkdir(parents=True, exist_ok=False)
    hashes = {}
    inner = []
    for entry in entries:
        name = f"inner_{entry['index']}.pkl"
        hashes[name] = save_model(body / name, entry["model"])
        inner.append({
            "index": entry["index"], "holdout_rows": entry["holdout_rows"],
            "training_rows": entry["training_rows"],
            "holdout_candidates": entry["holdout_candidates"],
            "training_candidates": entry["training_candidates"],
            "holdout_scores": entry["holdout_scores"],
            "model_sha256": hashes[name],
        })
    exclusive_write(body / "inner.json", {
        "holdouts": holdouts, "oof_scores": oof_scores, "entries": inner,
    })
    hashes["full.pkl"] = save_model(body / "full.pkl", full_model)
    exclusive_write(body / "full.json", {
        "calibration_scores": calibration_scores,
        "evaluation_scores": evaluation_scores,
    })
    return {f"body/{name}": value for name, value in hashes.items()}


def save_heads(folder, details, full_head):
    hashes = {}
    for detail in details:
        head_folder = folder / f"head_{detail['index']}"
        head_folder.mkdir(parents=True, exist_ok=False)
        models = {}
        for number, estimator in enumerate(detail["models"]):
            name = f"cb_{number}.pkl"
            models[name] = save_model(head_folder / name, estimator)
            hashes[f"head_{detail['index']}/{name}"] = models[name]
        head_sha = save_head(head_folder / "head.pt", detail["head"])
        exclusive_write(head_folder / "inner.json", {
            "holdout_rows": detail["holdout_rows"],
            "training_rows": detail["training_rows"],
            "holdout_candidates": detail["holdout_candidates"],
            "training_candidates": detail["training_candidates"],
            "folds": detail["folds"],
            "oof_scores": detail["oof"],
            "holdout_scores": detail["holdout_scores"],
            "holdout_probabilities": detail["holdout_probabilities"],
            "models": models, "head_sha256": head_sha,
        })
        hashes[f"head_{detail['index']}/head.pt"] = head_sha
    hashes["full.pt"] = save_head(folder / "full.pt", full_head)
    return hashes


def save_chain(folder, result, evaluation_records, evaluation_scores, texts,
               result_metrics):
    exclusive_write(folder / "chain_oof.json", {
        "frame": result["frame"], "row_probabilities": result["row_probabilities"],
        "thresholds": result["thresholds"],
    })
    exclusive_write(folder / "decision.json", {
        "records": evaluation_records, "scores": evaluation_scores,
        "predictions": texts, "metrics": result_metrics,
        "metric_line": metric_line(result_metrics),
    })


def run_fold(context, cache_payload, annotations, fold, cv_root, control):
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model, fit, history = train_listwise_encoder(
        parts["fit"], annotations, LISTWISE_SETTINGS["seed"] + fold, device)
    calibration_nn = tokenize_split(parts["calibration"], tokenizer, annotations)
    evaluation_nn = tokenize_split(parts["evaluation"], tokenizer, annotations)
    check_alignment(calibration, calibration_nn)
    check_alignment(evaluation, evaluation_nn)
    calibration_probs = predict_scores(model, calibration_nn, device)
    evaluation_probs = predict_scores(model, evaluation_nn, device)
    calibration_logits = predict_logits(model, calibration_nn, device)
    evaluation_logits = predict_logits(model, evaluation_nn, device)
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
        calibration_probs, evaluation_probs, calibration_logits, evaluation_logits)
    model_hashes = {
        "ranker.pt": checkpoint_sha,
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
            "fit": listwise_counts(fit)["candidates"],
            "calibration": len(calibration.candidates),
            "evaluation": len(evaluation.candidates),
        },
        "encoder": {
            "loss": LOSS_NAME, "history": history, "counts": listwise_counts(fit),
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
        "models": model_hashes,
    }
    exclusive_write(folder / "fold.json", entry)
    return entry, evaluation_records, texts


def cv(output=OUTPUT):
    cv_root = Path(output) / "cv"
    prepare_output(cv_root)
    torch.set_num_threads(4)
    started = time.monotonic()
    check_model()
    context = load_context()
    reference_plan = read_json(LLM_CV / "plan.json")
    annotations = load_annotations(GENERATION, context["rows"])
    cache = load_llm_cache()
    control = load_control(context)
    state = cv_state(context, reference_plan, control)
    check_cv_state(state, context, reference_plan, control)
    plan = build_plan(context, control, state, len(annotations))
    if tuple(plan) != PLAN_KEYS:
        raise ValueError("Listwise CV plan schema differs")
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
        raise ValueError("Listwise CV report schema differs")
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
