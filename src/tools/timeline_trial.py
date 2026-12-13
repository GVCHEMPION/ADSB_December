import argparse
import json
import time
from pathlib import Path

import torch

from baseline import (
    Encoded, VERTICALS, candidate_scores, load_rows, partition, tune_thresholds, write_predictions,
)
from boosting_trial import (
    SOURCE_FILES, freeze_state, historical_reproduction, load_context, read_json,
    verify_records, write_json,
)
from encoder import load_components, predict_scores, train_model
from encoder_trial import MODEL, REVISION, SETTINGS, check_model
from fusion import blend_scores
from fusion_trial import check_alignment, load_baseline
from refusal import make_records
from round2 import PLAN, apply_policy, as_best, digest, metrics, outer_split, paired_interval
from timeline import TIMELINE_MAX_TOKENS, TimelineTokenized
from validate_submission import validate


OUTPUT = Path("artifacts/timeline")
ENCODER = Path("artifacts/encoder")
FINAL = Path("artifacts/final_v1")
V2_REPORT = Path("artifacts/fusion/final/report.json")
HISTORICAL_CV = "0.8179066987"
V2_FLOOR = 0.8063737379376091
TIMELINE_SETTINGS = {
    "epochs": SETTINGS["epochs"], "batch_size": SETTINGS["batch_size"],
    "max_length": SETTINGS["max_length"], "timeline_max_tokens": TIMELINE_MAX_TOKENS,
    "local_radius": 200, "fallback_radius": 60, "remote_distance": 2, "max_turns": 4,
    "encoder_lr": SETTINGS["encoder_lr"], "head_lr": SETTINGS["head_lr"],
    "weight_decay": SETTINGS["weight_decay"], "clip_norm": SETTINGS["clip_norm"],
    "seed": SETTINGS["seed"], "confidence": SETTINGS["confidence"],
    "bootstrap_samples": SETTINGS["bootstrap_samples"], "primary_weight": 0.5,
    "variants": ["probability_all"], "diagnostics": ["timeline_nn", "local_nn"],
}
OUTPUT_THRESHOLDS = dict.fromkeys(VERTICALS, 0.5)


def exclusive_write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)


def prepare_output(output=OUTPUT):
    output = Path(output)
    if (output / "report.json").exists():
        raise ValueError("Timeline experiment already completed")
    if (output / "plan.json").exists():
        raise ValueError("Timeline experiment already started")
    output.mkdir(parents=True, exist_ok=True)


def timeline_state(context):
    state = freeze_state(context)
    state["timeline_source_sha256"] = {
        path: digest(path) for path in (
            "timeline.py", "timeline_trial.py", "test_timeline.py", "test_timeline_trial.py",
            *SOURCE_FILES,
        )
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
    state["reference_sha256"]["artifacts/fusion/final/report.json"] = digest(V2_REPORT)
    return state


def check_timeline_state(state, context):
    if timeline_state(context) != state:
        raise ValueError("Frozen timeline input or source state changed")


def require_historical(historical):
    value = f"{historical['metrics']['macro_f1']:.10f}"
    if value != HISTORICAL_CV:
        raise ValueError("Historical v2 macro-F1 differs")


def v2_prior(path=None):
    path = V2_REPORT if path is None else Path(path)
    prior = read_json(path)["val"]
    if f"{prior['macro_f1']:.10f}" != f"{V2_FLOOR:.10f}":
        raise ValueError("V2 validation floor differs")
    return prior


def validate_encoder_cache(fold, calibration, evaluation, cached):
    verify_records(make_records(calibration, cached["calibration_encoder"]),
                   ENCODER / f"fold_{fold}/calibration.json", "encoder calibration")
    verify_records(make_records(evaluation, cached["evaluation_encoder"]),
                   ENCODER / f"fold_{fold}/evaluation.json", "encoder evaluation")


def apply_scores(data, scores, thresholds):
    return apply_policy(make_records(data, scores), None, thresholds)


def validation_passed(result, prior, floor=V2_FLOOR, max_drop=PLAN["validation_category_max_drop"]):
    return result["macro_f1"] > floor and all(
        result[vertical]["f1"] >= prior[vertical]["f1"] - max_drop for vertical in VERTICALS)


def guarded_test(passed, loader):
    if not passed:
        return None
    return loader()


def train_timeline(rows, seed, device):
    torch.manual_seed(seed)
    tokenizer, model = load_components(str(MODEL), device)
    fit = TimelineTokenized(rows, tokenizer, max_length=TIMELINE_SETTINGS["max_length"])
    history = train_model(model, fit, device, epochs=TIMELINE_SETTINGS["epochs"],
                          batch_size=TIMELINE_SETTINGS["batch_size"], seed=seed)
    return tokenizer, model, fit, history


def train_fold(context, fold, output=OUTPUT):
    parts = outer_split(context["rows"], fold)
    calibration = Encoded(parts["calibration"])
    evaluation = Encoded(parts["evaluation"])
    cached = context["cache"][fold]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model, fit, history = train_timeline(parts["fit"], SETTINGS["seed"] + fold, device)
    calibration_nn = TimelineTokenized(parts["calibration"], tokenizer,
                                       max_length=TIMELINE_SETTINGS["max_length"])
    evaluation_nn = TimelineTokenized(parts["evaluation"], tokenizer,
                                      max_length=TIMELINE_SETTINGS["max_length"])
    check_alignment(calibration, calibration_nn)
    check_alignment(evaluation, evaluation_nn)
    validate_encoder_cache(fold, calibration, evaluation, cached)
    calibration_scores = predict_scores(model, calibration_nn, device)
    evaluation_scores = predict_scores(model, evaluation_nn, device)
    calibration_timeline = make_records(calibration_nn, calibration_scores)
    timeline_thresholds = tune_thresholds(as_best(calibration_timeline))
    timeline_records = make_records(evaluation_nn, evaluation_scores)
    timeline_texts, _ = apply_policy(timeline_records, None, timeline_thresholds)
    timeline_result = metrics(timeline_records, timeline_texts)
    calibration_primary = blend_scores(cached["calibration_base"], calibration_scores, "probability")
    thresholds = tune_thresholds(as_best(make_records(calibration_nn, calibration_primary)))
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
                "revision": REVISION, "settings": TIMELINE_SETTINGS}, folder / "ranker.pt")
    write_json(folder / "training.json", history)
    write_json(folder / "calibration.json", calibration_timeline)
    write_json(folder / "evaluation.json", records)
    write_json(folder / "timeline_scores.json", {
        "calibration": calibration_scores, "evaluation": evaluation_scores,
        "evaluation_primary": evaluation_primary,
    })
    entry = {
        "fold": fold,
        "rows": {name: len(parts[name]) for name in ("fit", "calibration", "evaluation")},
        "train_candidates": len(fit.candidates),
        "train_positive_candidates": int(fit.labels.sum()),
        "thresholds": thresholds, "timeline_thresholds": timeline_thresholds,
        "primary": primary_result, "timeline_nn": timeline_result, "local_nn": local_result,
        "counts": {
            "fit": fit.timeline_summary,
            "calibration": calibration_nn.timeline_summary,
            "evaluation": evaluation_nn.timeline_summary,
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
        "local_records": local_records, "local_texts": local_texts,
        "timeline_records": timeline_records, "timeline_texts": timeline_texts,
    }


def summarize(historical, folds):
    records = [record for fold in folds for record in fold["records"]]
    texts = [text for fold in folds for text in fold["texts"]]
    local_records = [record for fold in folds for record in fold["local_records"]]
    local_texts = [text for fold in folds for text in fold["local_texts"]]
    timeline_records = [record for fold in folds for record in fold["timeline_records"]]
    timeline_texts = [text for fold in folds for text in fold["timeline_texts"]]
    if [record["chat_id"] for record in records] != [record["chat_id"] for record in historical["records"]]:
        raise ValueError("Timeline and historical record order differ")
    primary = metrics(records, texts)
    interval = paired_interval(records, historical["predictions"], texts,
                               TIMELINE_SETTINGS["confidence"], TIMELINE_SETTINGS["bootstrap_samples"])
    passed = interval["low"] > 0 and primary["macro_f1"] > historical["metrics"]["macro_f1"]
    return {
        "results": {
            "probability_all": {"metrics": primary, "interval": interval, "eligible": bool(passed)},
            "timeline_nn": {"metrics": metrics(timeline_records, timeline_texts), "eligible": False},
            "local_nn": {"metrics": metrics(local_records, local_texts), "eligible": False},
        },
        "records": records, "texts": texts, "local_texts": local_texts,
        "timeline_texts": timeline_texts, "winner": "probability_all" if passed else None,
        "internal_passed": bool(passed),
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
    prior = v2_prior()
    state = timeline_state(context)
    plan = {
        "protocol": "timeline-cv-v1", "phase": "cv_only", "state": state,
        "settings": TIMELINE_SETTINGS, "data_sha256": context["fusion_plan"]["data_sha256"],
        "model_revision": REVISION, "cleaning": context["cleaning"],
        "historical_cv": HISTORICAL_CV, "historical_metrics": historical["metrics"],
        "validation_floor_source": str(V2_REPORT), "validation_prior": prior,
        "cache": "artifacts/fusion/fold_*/score_vectors.json",
        "deploy": "explicit, after review",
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
    check_timeline_state(state, context)
    summary = summarize(historical, folds)
    report = {
        "plan": plan, "historical": {"metrics": historical["metrics"],
                                     "predictions": historical["predictions"]},
        "folds": [fold["entry"] for fold in folds],
        "results": summary["results"], "winner": summary["winner"],
        "internal_passed": summary["internal_passed"], "deploy_ready": summary["internal_passed"],
        "limitations": [
            "CV retrains only the timeline encoder; sparse and localNN scores are cached.",
            "Only fully visible chronology entries are reported; history prefix clipping is not full coverage.",
            "Deploy is not run by default and requires an explicit call after review.",
        ],
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    write_json(Path(output) / "outer_predictions.json", {
        "records": summary["records"], "historical": historical["predictions"],
        "probability_all": summary["texts"], "timeline_nn": summary["timeline_texts"],
        "local_nn": summary["local_texts"],
    })
    exclusive_write(Path(output) / "report.json", report)
    check_timeline_state(state, context)
    print(json.dumps({"winner": summary["winner"], "results": summary["results"],
                      "elapsed_seconds": report["elapsed_seconds"]}), flush=True)
    return report


def deploy(output=OUTPUT):
    output = Path(output)
    report = read_json(output / "report.json")
    if not report.get("deploy_ready") or report.get("winner") != "probability_all":
        raise ValueError("Timeline CV did not pass")
    context = load_context()
    check_timeline_state(report["plan"]["state"], context)
    check_model()
    rows = context["rows"]
    splits = partition(rows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folder = output / "final"
    if folder.exists():
        raise ValueError("Final timeline evaluation already started")
    folder.mkdir(parents=True)
    tokenizer, model, fit, history = train_timeline(
        splits["fit"] + splits["control"], SETTINGS["seed"], device)
    tune_rows = splits["tune"]
    tune_sparse = Encoded(tune_rows)
    tune_nn = TimelineTokenized(tune_rows, tokenizer, max_length=TIMELINE_SETTINGS["max_length"])
    check_alignment(tune_sparse, tune_nn)
    baseline = load_baseline(FINAL / "model.pt", device)
    tune_base = candidate_scores(baseline, tune_sparse, device)
    tune_timeline = predict_scores(model, tune_nn, device)
    thresholds = tune_thresholds(as_best(make_records(
        tune_nn, blend_scores(tune_base, tune_timeline, "probability"))))
    validation = load_rows("val.csv")
    validation_sparse = Encoded(validation)
    validation_nn = TimelineTokenized(validation, tokenizer, max_length=TIMELINE_SETTINGS["max_length"])
    check_alignment(validation_sparse, validation_nn)
    validation_base = candidate_scores(baseline, validation_sparse, device)
    validation_timeline = predict_scores(model, validation_nn, device)
    records = make_records(validation_nn, blend_scores(
        validation_base, validation_timeline, "probability"))
    texts, probabilities = apply_policy(records, None, thresholds)
    result = metrics(records, texts)
    prior = v2_prior()
    passed = validation_passed(result, prior)
    torch.save({"state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "revision": REVISION, "settings": TIMELINE_SETTINGS}, folder / "ranker.pt")
    write_json(folder / "training.json", history)
    write_predictions(folder / "val_predictions.csv",
                      [(record, 1.0, text) for record, text in zip(records, texts)],
                      OUTPUT_THRESHOLDS)
    deploy_report = {
        "winner": "probability_all", "val": result, "baseline_val": prior,
        "passed": passed, "thresholds": thresholds, "training": history,
        "counts": {"fit": fit.timeline_summary, "validation": validation_nn.timeline_summary},
        "marker_fallbacks": {"fit": fit.marker_fallbacks,
                             "validation": validation_nn.marker_fallbacks},
    }
    test_rows = guarded_test(passed, lambda: load_rows("test.csv"))
    if test_rows is not None:
        test_sparse = Encoded(test_rows)
        test_nn = TimelineTokenized(test_rows, tokenizer, max_length=TIMELINE_SETTINGS["max_length"])
        check_alignment(test_sparse, test_nn)
        test_base = candidate_scores(baseline, test_sparse, device)
        test_timeline = predict_scores(model, test_nn, device)
        test_records = make_records(test_nn, blend_scores(test_base, test_timeline, "probability"))
        test_texts, _ = apply_policy(test_records, None, thresholds)
        submission = output / "submission"
        if submission.exists():
            raise ValueError("Timeline submission already exists")
        submission.mkdir()
        answer = submission / "answer.csv"
        write_predictions(answer, [(record, 1.0, text)
                                   for record, text in zip(test_records, test_texts)],
                          OUTPUT_THRESHOLDS)
        deploy_report["submission"] = validate("test.csv", answer)
        deploy_report["test_counts"] = test_nn.timeline_summary
    check_timeline_state(report["plan"]["state"], context)
    exclusive_write(folder / "report.json", deploy_report)
    print(json.dumps(deploy_report), flush=True)
    return deploy_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", nargs="?", choices=("cv", "deploy"), default="cv")
    arguments = parser.parse_args()
    cv() if arguments.stage == "cv" else deploy()
