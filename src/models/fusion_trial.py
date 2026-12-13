import json
import time
from pathlib import Path

import torch

from baseline import (
    Encoded, Model, candidate_scores, clean_train, load_rows, partition,
    tune_thresholds, VERTICALS, write_errors, write_predictions,
)
from encoder import Tokenized, load_components, predict_scores
from encoder_trial import (
    MODEL, REVISION, SETTINGS, cached_predictions, check_model, choose_services, train_ranker,
)
from fusion import blend_scores
from refusal import make_records
from round2 import PLAN, ROOT as BASELINE, apply_policy, as_best, assert_legacy_features, digest, metrics, outer_split, paired_interval
from validate_submission import validate


OUTPUT = Path("artifacts/fusion")
NEURAL = Path("artifacts/encoder")
VARIANTS = ("probability_all", "logit_all", "probability_services", "logit_services")


def hashes():
    return {p: digest(p) for p in ("fusion.py", "fusion_trial.py", "encoder.py", "encoder_trial.py",
                                  "baseline.py", "candidates.py", "refusal.py", "round2.py")}


def check_sources(manifest):
    if hashes() != manifest["source_sha256"]:
        raise ValueError("Source changed during fusion experiment")
    for path, sha in manifest["data_sha256"].items():
        if digest(path) != sha:
            raise ValueError("Data changed during fusion experiment")
    for path, sha in manifest["checkpoint_sha256"].items():
        if digest(path) != sha:
            raise ValueError("Reused model checkpoint changed")
    for path, sha in manifest["reference_sha256"].items():
        if digest(path) != sha:
            raise ValueError("Cached reference predictions changed")
    for path in ("answer.csv", "artifacts/submission_v1/answer.csv"):
        if digest(path) != manifest["first_submission_sha256"]:
            raise ValueError("First submission changed")


def check_alignment(sparse, neural):
    if [r["chat_id"] for r in sparse.rows] != [r["chat_id"] for r in neural.rows]:
        raise ValueError("Model row order differs")
    if sparse.row_ranges != neural.row_ranges or sparse.candidates != neural.candidates:
        raise ValueError("Candidate positions or strings differ between models")
    for row, (a, b) in zip(neural.rows, neural.row_ranges):
        for candidate in neural.candidates[a:b]:
            text = row["messages"][candidate.message]["text"]
            if text[candidate.start:candidate.end] != candidate.text:
                raise ValueError("Candidate is not the original source slice")


def score_pair(rows, baseline, tokenizer, encoder, device):
    sparse = Encoded(rows)
    neural = Tokenized(rows, tokenizer, max_length=SETTINGS["max_length"])
    check_alignment(sparse, neural)
    return neural, candidate_scores(baseline, sparse, device), predict_scores(encoder, neural, device)


def load_baseline(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = Model().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model


def load_fold(fold, device):
    baseline = load_baseline(BASELINE / f"fold_{fold}/base/ranker.pt", device)
    tokenizer, encoder = load_components(str(MODEL), device)
    checkpoint = torch.load(NEURAL / f"fold_{fold}/ranker.pt", map_location="cpu", weights_only=True)
    if checkpoint["revision"] != REVISION or checkpoint["settings"]["epochs"] != SETTINGS["epochs"]:
        raise ValueError("Encoder checkpoint settings differ")
    encoder.load_state_dict(checkpoint["state_dict"])
    return baseline, tokenizer, encoder


def deploy(rows, manifest, winner):
    check_sources(manifest)
    check_model()
    folder = OUTPUT / "final"
    if folder.exists():
        raise ValueError("Final fusion evaluation already started")
    folder.mkdir()
    splits = partition(rows)
    tokenizer, encoder, _, device, training = train_ranker(
        splits["fit"] + splits["control"], splits["tune"], folder, SETTINGS["seed"])
    baseline = load_baseline("artifacts/final_v1/model.pt", device)
    mode, scope = winner.split("_")
    calibration, base_scores, nn_scores = score_pair(splits["tune"], baseline, tokenizer, encoder, device)
    cal_records = make_records(calibration, blend_scores(base_scores, nn_scores, mode))
    thresholds = tune_thresholds(as_best(cal_records))
    validation, base_scores, nn_scores = score_pair(load_rows("val.csv"), baseline, tokenizer, encoder, device)
    records = make_records(validation, blend_scores(base_scores, nn_scores, mode))
    texts, probabilities = apply_policy(records, None, thresholds)
    if scope == "services":
        texts = choose_services(records, texts, cached_predictions("artifacts/final_v1/val_predictions.csv", records))
    result = metrics(records, texts)
    prior = json.loads(Path("artifacts/final_v1/report.json").read_text(encoding="utf-8"))["val"]
    passed = result["macro_f1"] > PLAN["validation_macro_floor"] and all(
        result[v]["f1"] >= prior[v]["f1"] - PLAN["validation_category_max_drop"] for v in VERTICALS)
    output_thresholds = dict.fromkeys(VERTICALS, 0.5)
    write_predictions(folder / "val_predictions.csv", [(r, 1.0, text) for r, text in zip(records, texts)], output_thresholds)
    raw_best = [(r, p, c["text"]) for r, p, c in zip(validation.rows, probabilities, records)]
    report = {"winner": winner, "val": result, "baseline_val": prior, "passed": passed,
              "thresholds": thresholds, "training": training,
              "fusion_only_errors": write_errors(folder / "fusion_only_val_errors.csv", validation, raw_best, thresholds)}
    if passed:
        test, base_scores, nn_scores = score_pair(load_rows("test.csv"), baseline, tokenizer, encoder, device)
        test_records = make_records(test, blend_scores(base_scores, nn_scores, mode))
        test_texts, _ = apply_policy(test_records, None, thresholds)
        if scope == "services":
            test_texts = choose_services(test_records, test_texts, cached_predictions("answer.csv", test_records))
        submission = OUTPUT / "submission"
        submission.mkdir()
        answer = submission / "answer.csv"
        write_predictions(answer, [(r, 1.0, text) for r, text in zip(test_records, test_texts)], output_thresholds)
        report["submission"] = validate("test.csv", answer)
    check_sources(manifest)
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    if (OUTPUT / "report.json").exists():
        raise ValueError("Fusion experiment already completed")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    torch.set_num_threads(4)
    check_model()
    previous = json.loads((NEURAL / "report.json").read_text(encoding="utf-8"))
    for name in ("encoder.py", "candidates.py"):
        if digest(name) != previous["plan"]["source_sha256"][name]:
            raise ValueError("Neural input code changed")
    rows, cleaning = clean_train(load_rows("train.csv"), load_rows("val.csv"))
    assert_legacy_features(rows)
    checkpoints = [Path("artifacts/final_v1/model.pt"),
                   *[NEURAL / f"fold_{i}/ranker.pt" for i in range(PLAN["folds"])],
                   *[BASELINE / f"fold_{i}/base/ranker.pt" for i in range(PLAN["folds"])]]
    manifest = {
        "source_sha256": hashes(), "data_sha256": previous["plan"]["data_sha256"],
        "checkpoint_sha256": {str(p): digest(p) for p in checkpoints},
        "reference_sha256": {p: digest(p) for p in (
            "artifacts/final_v1/report.json", "artifacts/final_v1/val_predictions.csv",
            "artifacts/encoder/report.json", "artifacts/round2/screen_report.json")},
        "first_submission_sha256": previous["plan"]["first_submission_sha256"],
        "variants": list(VARIANTS), "equal_weights": True, "logit_clip": 0.000001,
        "confidence": 99, "bootstrap_samples": 5000, "cleaning": cleaning,
        "adaptive_followup": True,
    }
    check_sources(manifest)
    (OUTPUT / "plan.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pooled, baseline_texts = [], []
    predictions = {name: [] for name in VARIANTS}
    fold_reports = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    old_screen = json.loads((BASELINE / "screen_report.json").read_text(encoding="utf-8"))
    for fold in range(PLAN["folds"]):
        parts = outer_split(rows, fold)
        folder = OUTPUT / f"fold_{fold}"
        folder.mkdir(exist_ok=True)
        baseline, tokenizer, encoder = load_fold(fold, device)
        calibration, cb, cn = score_pair(parts["calibration"], baseline, tokenizer, encoder, device)
        evaluation, eb, en = score_pair(parts["evaluation"], baseline, tokenizer, encoder, device)
        cached = json.loads((BASELINE / f"fold_{fold}/base/evaluation.json").read_text(encoding="utf-8"))
        raw_base = make_records(evaluation, eb)
        base_thresholds = old_screen["folds"][fold]["variants"]["baseline"]["thresholds"]
        base, _ = apply_policy(raw_base, None, base_thresholds)
        cached_base, _ = apply_policy(cached, None, base_thresholds)
        if base != cached_base:
            raise ValueError("Reloaded baseline predictions differ from cached baseline")
        baseline_texts.extend(base)
        entry = {"fold": fold, "variants": {}}
        for mode in ("probability", "logit"):
            thresholds = tune_thresholds(as_best(make_records(calibration, blend_scores(cb, cn, mode))))
            records = make_records(evaluation, blend_scores(eb, en, mode))
            texts, _ = apply_policy(records, None, thresholds)
            for scope in ("all", "services"):
                name = f"{mode}_{scope}"
                chosen = texts if scope == "all" else choose_services(records, texts, base)
                predictions[name].extend(chosen)
                entry["variants"][name] = {"metrics": metrics(records, chosen), "thresholds": thresholds}
        pooled.extend({k: r[k] for k in ("chat_id", "group", "vertical", "target")} for r in raw_base)
        fold_reports.append(entry)
        (folder / "score_vectors.json").write_text(json.dumps({
            "calibration_base": cb, "calibration_encoder": cn,
            "evaluation_base": eb, "evaluation_encoder": en}), encoding="utf-8")
        print(json.dumps(entry), flush=True)
    baseline_result = metrics(pooled, baseline_texts)
    if baseline_result != old_screen["results"]["baseline"]["metrics"]:
        raise ValueError("Cached baseline aggregate differs")
    results, eligible = {}, []
    for name, texts in predictions.items():
        interval = paired_interval(pooled, baseline_texts, texts, confidence=99, repetitions=5000)
        result = metrics(pooled, texts)
        passed = interval["low"] > 0 and result["macro_f1"] > baseline_result["macro_f1"]
        results[name] = {"metrics": result, "interval": interval, "eligible": bool(passed)}
        if passed:
            eligible.append(name)
    winner = max(eligible, key=lambda n: results[n]["metrics"]["macro_f1"]) if eligible else None
    report = {"plan": manifest, "folds": fold_reports, "baseline": baseline_result,
              "results": results, "winner": winner}
    (OUTPUT / "outer_predictions.json").write_text(json.dumps({
        "records": pooled, "baseline": baseline_texts, "predictions": predictions}, ensure_ascii=False), encoding="utf-8")
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if winner:
        report["final"] = deploy(rows, manifest, winner)
    check_sources(manifest)
    report["elapsed_seconds"] = round(time.monotonic() - started, 2)
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
