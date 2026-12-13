import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch

from baseline import Encoded, tune_thresholds
from boosting_trial import (
    SOURCE_FILES, freeze_state, historical_reproduction, load_context, read_json, write_json,
)
from encoder import load_components, predict_scores, train_model
from encoder_trial import MODEL, REVISION, SETTINGS, check_model
from fusion import blend_scores
from fusion_trial import check_alignment
from llm_rewriting import LLMRewriteTokenized, load_annotations
from refusal import make_records
from rewriting import REWRITE_SUFFIX_BUDGET
from rewriting_trial import (
    REWRITE_SETTINGS, exclusive_write, prepare_output, summarize,
)
from round2 import PLAN, apply_policy, as_best, digest, metrics, outer_split
from timeline_trial import HISTORICAL_CV, require_historical, validate_encoder_cache


OUTPUT = Path("artifacts/llm_rewriting_cv")
ENCODER = Path("artifacts/encoder")
FINAL = Path("artifacts/final_v1")
GENERATION = Path("artifacts/llm_rewriting")
REWRITING_REPORT = Path("artifacts/rewriting/report.json")
GENERATION_FILES = ("gen_plan.json", "annotations.jsonl", "generation_report.json")
LLM_REWRITE_SOURCES = tuple(dict.fromkeys((
    "llm_rewriting.py", "llm_rewriting_trial.py", "test_llm_rewriting.py",
    "test_llm_rewriting_trial.py", "rewriting.py", "rewriting_trial.py",
    "timeline_trial.py", "fusion_trial.py", "llm_ablation.py", "llm_pilot.py",
    "llm_extraction.py", "fewshot.py", "requirements-encoder.txt", *SOURCE_FILES,
)))
LLM_REWRITE_SETTINGS = dict(
    REWRITE_SETTINGS,
    primary={"input": "sparse+llm_encoder", "weight": 0.5, "mode": "probability"},
    annotation_source="artifacts/llm_rewriting",
    invalid_annotation="legacy Tokenized._encode",
)


def llm_rewrite_state(context):
    state = freeze_state(context)
    state["llm_rewrite_source_sha256"] = {
        path: digest(path) for path in LLM_REWRITE_SOURCES
    }
    state["generation_sha256"] = {
        name: digest(GENERATION / name) for name in GENERATION_FILES
    }
    state["model_manifest_sha256"] = digest(MODEL / "download_manifest.json")
    state["model_weights_sha256"] = digest(MODEL / "model.safetensors")
    checkpoints = [
        FINAL / "model.pt",
        *[ENCODER / f"fold_{fold}/ranker.pt" for fold in range(PLAN["folds"])],
        *[Path("artifacts/round2") / f"fold_{fold}/base/ranker.pt" for fold in range(PLAN["folds"])],
    ]
    state["checkpoint_sha256"] = {str(path): digest(path) for path in checkpoints}
    state["reference_sha256"]["artifacts/encoder/report.json"] = digest(ENCODER / "report.json")
    state["reference_sha256"]["artifacts/rewriting/report.json"] = digest(REWRITING_REPORT)
    return state


def check_llm_rewrite_state(state, context):
    if llm_rewrite_state(context) != state:
        raise ValueError("Frozen llm rewriting input or source state changed")


def annotation_counts(annotations, rows):
    return {
        "rows": len(rows), "annotated": len(annotations),
        "skipped": len(rows) - len(annotations),
    }


def annotation_summary(data):
    sources = Counter(metadata["annotation_source"] for metadata in data.rewrite_metadata)
    reasons = Counter(
        metadata.get("reason") for metadata in data.rewrite_metadata
        if metadata.get("reason") is not None
    )
    return {
        "candidates": len(data.rewrite_metadata),
        "llm": sources.get("llm", 0), "legacy": sources.get("legacy", 0),
        "reasons": dict(sorted(reasons.items())),
    }


def train_llm_rewriting(rows, annotations, seed, device):
    torch.manual_seed(seed)
    tokenizer, model = load_components(str(MODEL), device)
    fit = LLMRewriteTokenized(
        rows, tokenizer, annotations, max_length=LLM_REWRITE_SETTINGS["max_length"],
        suffix_budget=LLM_REWRITE_SETTINGS["suffix_budget"])
    history = train_model(
        model, fit, device, epochs=LLM_REWRITE_SETTINGS["epochs"],
        batch_size=LLM_REWRITE_SETTINGS["batch_size"], seed=seed)
    return tokenizer, model, fit, history


def train_fold(context, fold, annotations, output=OUTPUT):
    parts = outer_split(context["rows"], fold)
    calibration = Encoded(parts["calibration"])
    evaluation = Encoded(parts["evaluation"])
    cached = context["cache"][fold]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model, fit, history = train_llm_rewriting(
        parts["fit"], annotations, SETTINGS["seed"] + fold, device)
    calibration_nn = LLMRewriteTokenized(
        parts["calibration"], tokenizer, annotations,
        max_length=LLM_REWRITE_SETTINGS["max_length"],
        suffix_budget=LLM_REWRITE_SETTINGS["suffix_budget"])
    evaluation_nn = LLMRewriteTokenized(
        parts["evaluation"], tokenizer, annotations,
        max_length=LLM_REWRITE_SETTINGS["max_length"],
        suffix_budget=LLM_REWRITE_SETTINGS["suffix_budget"])
    check_alignment(calibration, calibration_nn)
    check_alignment(evaluation, evaluation_nn)
    validate_encoder_cache(fold, calibration, evaluation, cached)
    calibration_scores = predict_scores(model, calibration_nn, device)
    evaluation_scores = predict_scores(model, evaluation_nn, device)
    calibration_encoder = make_records(calibration_nn, calibration_scores)
    encoder_thresholds = tune_thresholds(as_best(calibration_encoder))
    evaluation_encoder = make_records(evaluation_nn, evaluation_scores)
    encoder_texts, _ = apply_policy(evaluation_encoder, None, encoder_thresholds)
    encoder_result = metrics(evaluation_encoder, encoder_texts)
    calibration_primary = blend_scores(
        cached["calibration_base"], calibration_scores, "probability")
    calibration_primary_records = make_records(calibration_nn, calibration_primary)
    thresholds = tune_thresholds(as_best(calibration_primary_records))
    evaluation_primary = blend_scores(
        cached["evaluation_base"], evaluation_scores, "probability")
    records = make_records(evaluation_nn, evaluation_primary)
    texts, probabilities = apply_policy(records, None, thresholds)
    primary_result = metrics(records, texts)
    local_records = make_records(evaluation_nn, cached["evaluation_encoder"])
    local_thresholds = context["encoder_report"]["folds"][fold]["thresholds"]
    local_texts, _ = apply_policy(local_records, None, local_thresholds)
    local_result = metrics(local_records, local_texts)
    folder = Path(output) / f"fold_{fold}"
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "revision": REVISION, "settings": LLM_REWRITE_SETTINGS,
    }, folder / "ranker.pt")
    write_json(folder / "training.json", history)
    write_json(folder / "calibration_encoder_records.json", calibration_encoder)
    write_json(folder / "calibration_primary_records.json", calibration_primary_records)
    write_json(folder / "evaluation_encoder_records.json", evaluation_encoder)
    write_json(folder / "evaluation_primary_records.json", records)
    write_json(folder / "score_vectors.json", {
        "calibration_base": cached["calibration_base"],
        "calibration_encoder": calibration_scores,
        "calibration_primary": calibration_primary,
        "evaluation_base": cached["evaluation_base"],
        "evaluation_encoder": evaluation_scores,
        "evaluation_primary": evaluation_primary,
    })
    write_json(folder / "predictions.json", {
        "thresholds": thresholds, "encoder_thresholds": encoder_thresholds,
        "local_thresholds": local_thresholds, "primary": texts,
        "encoder_only": encoder_texts, "local_nn": local_texts,
        "probabilities": probabilities,
    })
    entry = {
        "fold": fold,
        "rows": {name: len(parts[name]) for name in ("fit", "calibration", "evaluation")},
        "train_candidates": len(fit.candidates),
        "train_positive_candidates": int(fit.labels.sum()),
        "thresholds": thresholds, "encoder_thresholds": encoder_thresholds,
        "local_thresholds": local_thresholds,
        "metrics": {
            "primary": primary_result, "encoder_only": encoder_result,
            "local_nn": local_result,
        },
        "counts": {
            "fit": fit.rewrite_summary,
            "calibration": calibration_nn.rewrite_summary,
            "evaluation": evaluation_nn.rewrite_summary,
        },
        "annotations": {
            "fit": annotation_summary(fit),
            "calibration": annotation_summary(calibration_nn),
            "evaluation": annotation_summary(evaluation_nn),
        },
        "marker_fallbacks": {
            "fit": fit.marker_fallbacks, "calibration": calibration_nn.marker_fallbacks,
            "evaluation": evaluation_nn.marker_fallbacks,
        },
        "training": history,
    }
    write_json(folder / "fold.json", entry)
    return {
        "entry": entry, "records": records, "texts": texts, "probabilities": probabilities,
        "encoder_records": evaluation_encoder, "encoder_texts": encoder_texts,
        "local_records": local_records, "local_texts": local_texts,
    }


def cv(output=OUTPUT):
    output = Path(output)
    prepare_output(output)
    started = time.monotonic()
    torch.set_num_threads(4)
    check_model()
    context = load_context()
    annotations = load_annotations(GENERATION, context["rows"])
    context["encoder_report"] = read_json(ENCODER / "report.json")
    historical = historical_reproduction(context)
    require_historical(historical)
    state = llm_rewrite_state(context)
    plan = {
        "protocol": "llm-rewriting-cv-v1", "phase": "cv_only", "state": state,
        "settings": LLM_REWRITE_SETTINGS,
        "data_sha256": context["fusion_plan"]["data_sha256"],
        "model_revision": REVISION, "cleaning": context["cleaning"],
        "historical_cv": HISTORICAL_CV, "historical_metrics": historical["metrics"],
        "generation": {
            "directory": str(GENERATION), "sha256": state["generation_sha256"],
            **annotation_counts(annotations, context["rows"]),
        },
        "cache": "artifacts/fusion/fold_*/score_vectors.json",
        "deploy": "excluded",
    }
    exclusive_write(output / "plan.json", plan)
    folds = []
    for fold in range(PLAN["folds"]):
        result = train_fold(context, fold, annotations, output)
        folds.append(result)
        write_json(output / "progress.json", {
            "completed_folds": fold + 1, "fold": result["entry"],
        })
        print(json.dumps(result["entry"]), flush=True)
    check_llm_rewrite_state(state, context)
    summary = summarize(historical, folds)
    report = {
        "plan": plan, "historical": {
            "metrics": historical["metrics"], "predictions": historical["predictions"],
        },
        "folds": [fold["entry"] for fold in folds],
        "results": summary["results"], "winner": summary["winner"],
        "internal_passed": summary["internal_passed"],
        "limitations": [
            "CV retrains only the LLM-rewriting encoder; sparse and localNN scores are cached.",
            "Invalid or skipped LLM annotations use legacy Tokenized encoding without a synthetic suffix.",
            "No deploy, validation or test path is used.",
            "Semantic tags are contextual LLM hypotheses; the predictor never chooses a price from them.",
        ],
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    write_json(output / "outer_predictions.json", {
        "records": summary["records"], "historical": historical["predictions"],
        "primary": summary["texts"], "encoder_only": summary["encoder_texts"],
        "local_nn": summary["local_texts"], "probabilities": summary["probabilities"],
    })
    exclusive_write(output / "report.json", report)
    check_llm_rewrite_state(state, context)
    print(json.dumps({
        "winner": summary["winner"], "results": summary["results"],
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
