import json
import time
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
from refusal import make_records
from rewriting import REWRITE_SUFFIX_BUDGET, RewriteTokenized
from round2 import PLAN, apply_policy, as_best, digest, metrics, outer_split, paired_interval
from timeline_trial import HISTORICAL_CV, require_historical, validate_encoder_cache


OUTPUT = Path("artifacts/rewriting")
ENCODER = Path("artifacts/encoder")
FINAL = Path("artifacts/final_v1")
REWRITE_SETTINGS = {
    "epochs": SETTINGS["epochs"], "batch_size": SETTINGS["batch_size"],
    "max_length": SETTINGS["max_length"], "suffix_budget": REWRITE_SUFFIX_BUDGET,
    "encoder_lr": SETTINGS["encoder_lr"], "head_lr": SETTINGS["head_lr"],
    "weight_decay": SETTINGS["weight_decay"], "clip_norm": SETTINGS["clip_norm"],
    "seed": SETTINGS["seed"], "confidence": SETTINGS["confidence"],
    "bootstrap_samples": SETTINGS["bootstrap_samples"], "primary_weight": 0.5,
}
REWRITE_SOURCES = (
    "rewriting.py", "rewriting_trial.py", "test_rewriting.py", "test_rewriting_trial.py",
    "timeline_trial.py", *SOURCE_FILES,
)


def exclusive_write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)


def prepare_output(output=OUTPUT):
    output = Path(output)
    if (output / "report.json").exists():
        raise ValueError("Rewriting experiment already completed")
    if (output / "plan.json").exists():
        raise ValueError("Rewriting experiment already started")
    output.mkdir(parents=True, exist_ok=True)


def rewrite_state(context):
    state = freeze_state(context)
    state["rewrite_source_sha256"] = {
        path: digest(path) for path in REWRITE_SOURCES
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
    return state


def check_rewrite_state(state, context):
    if rewrite_state(context) != state:
        raise ValueError("Frozen rewriting input or source state changed")


def train_rewriting(rows, seed, device):
    torch.manual_seed(seed)
    tokenizer, model = load_components(str(MODEL), device)
    fit = RewriteTokenized(rows, tokenizer, max_length=REWRITE_SETTINGS["max_length"],
                           suffix_budget=REWRITE_SETTINGS["suffix_budget"])
    history = train_model(model, fit, device, epochs=REWRITE_SETTINGS["epochs"],
                          batch_size=REWRITE_SETTINGS["batch_size"], seed=seed)
    return tokenizer, model, fit, history


def train_fold(context, fold, output=OUTPUT):
    parts = outer_split(context["rows"], fold)
    calibration = Encoded(parts["calibration"])
    evaluation = Encoded(parts["evaluation"])
    cached = context["cache"][fold]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model, fit, history = train_rewriting(parts["fit"], SETTINGS["seed"] + fold, device)
    calibration_nn = RewriteTokenized(
        parts["calibration"], tokenizer, max_length=REWRITE_SETTINGS["max_length"],
        suffix_budget=REWRITE_SETTINGS["suffix_budget"])
    evaluation_nn = RewriteTokenized(
        parts["evaluation"], tokenizer, max_length=REWRITE_SETTINGS["max_length"],
        suffix_budget=REWRITE_SETTINGS["suffix_budget"])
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
    calibration_primary = blend_scores(cached["calibration_base"], calibration_scores, "probability")
    calibration_primary_records = make_records(calibration_nn, calibration_primary)
    thresholds = tune_thresholds(as_best(calibration_primary_records))
    evaluation_primary = blend_scores(cached["evaluation_base"], evaluation_scores, "probability")
    records = make_records(evaluation_nn, evaluation_primary)
    texts, probabilities = apply_policy(records, None, thresholds)
    primary_result = metrics(records, texts)
    local_records = make_records(evaluation_nn, cached["evaluation_encoder"])
    local_thresholds = context["encoder_report"]["folds"][fold]["thresholds"]
    local_texts, _ = apply_policy(local_records, None, local_thresholds)
    local_result = metrics(local_records, local_texts)
    folder = Path(output) / f"fold_{fold}"
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "revision": REVISION, "settings": REWRITE_SETTINGS}, folder / "ranker.pt")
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
        "thresholds": thresholds,
        "encoder_thresholds": encoder_thresholds,
        "local_thresholds": local_thresholds,
        "metrics": {"primary": primary_result, "encoder_only": encoder_result,
                    "local_nn": local_result},
        "counts": {
            "fit": fit.rewrite_summary,
            "calibration": calibration_nn.rewrite_summary,
            "evaluation": evaluation_nn.rewrite_summary,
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


def summarize(historical, folds, confidence=REWRITE_SETTINGS["confidence"],
              repetitions=REWRITE_SETTINGS["bootstrap_samples"]):
    records = [record for fold in folds for record in fold["records"]]
    texts = [text for fold in folds for text in fold["texts"]]
    probabilities = [value for fold in folds for value in fold["probabilities"]]
    encoder_records = [record for fold in folds for record in fold["encoder_records"]]
    encoder_texts = [text for fold in folds for text in fold["encoder_texts"]]
    local_records = [record for fold in folds for record in fold["local_records"]]
    local_texts = [text for fold in folds for text in fold["local_texts"]]
    if [record["chat_id"] for record in records] != [record["chat_id"] for record in historical["records"]]:
        raise ValueError("Rewriting and historical record order differ")
    primary = metrics(records, texts)
    interval = paired_interval(records, historical["predictions"], texts, confidence, repetitions)
    passed = interval["low"] > 0 and primary["macro_f1"] > historical["metrics"]["macro_f1"]
    return {
        "results": {
            "primary": {"metrics": primary, "interval": interval, "eligible": bool(passed)},
            "encoder_only": {"metrics": metrics(encoder_records, encoder_texts), "eligible": False},
            "local_nn": {"metrics": metrics(local_records, local_texts), "eligible": False},
        },
        "records": records, "texts": texts, "probabilities": probabilities,
        "encoder_texts": encoder_texts, "local_texts": local_texts,
        "winner": "primary" if passed else None, "internal_passed": bool(passed),
    }


def cv(output=OUTPUT):
    prepare_output(output)
    started = time.monotonic()
    torch.set_num_threads(4)
    check_model()
    context = load_context()
    context["encoder_report"] = read_json(ENCODER / "report.json")
    historical = historical_reproduction(context)
    require_historical(historical)
    state = rewrite_state(context)
    plan = {
        "protocol": "rewriting-cv-v1", "phase": "cv_only", "state": state,
        "settings": REWRITE_SETTINGS, "data_sha256": context["fusion_plan"]["data_sha256"],
        "model_revision": REVISION, "cleaning": context["cleaning"],
        "historical_cv": HISTORICAL_CV, "historical_metrics": historical["metrics"],
        "cache": "artifacts/fusion/fold_*/score_vectors.json",
        "deploy": "excluded",
    }
    exclusive_write(Path(output) / "plan.json", plan)
    folds = []
    for fold in range(PLAN["folds"]):
        result = train_fold(context, fold, output)
        folds.append(result)
        write_json(Path(output) / "progress.json", {
            "completed_folds": fold + 1, "fold": result["entry"],
        })
        print(json.dumps(result["entry"]), flush=True)
    check_rewrite_state(state, context)
    summary = summarize(historical, folds)
    report = {
        "plan": plan, "historical": {"metrics": historical["metrics"],
                                     "predictions": historical["predictions"]},
        "folds": [fold["entry"] for fold in folds],
        "results": summary["results"], "winner": summary["winner"],
        "internal_passed": summary["internal_passed"],
        "limitations": [
            "CV retrains only the rewriting encoder; sparse and localNN scores are cached.",
            "No deploy, validation or test path is used.",
            "Canonical facts are deterministic cue labels from the original buyer candidate clause.",
        ],
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    write_json(Path(output) / "outer_predictions.json", {
        "records": summary["records"], "historical": historical["predictions"],
        "primary": summary["texts"], "encoder_only": summary["encoder_texts"],
        "local_nn": summary["local_texts"], "probabilities": summary["probabilities"],
    })
    exclusive_write(Path(output) / "report.json", report)
    check_rewrite_state(state, context)
    print(json.dumps({"winner": summary["winner"], "results": summary["results"],
                      "elapsed_seconds": report["elapsed_seconds"]}), flush=True)
    return report


if __name__ == "__main__":
    cv()
