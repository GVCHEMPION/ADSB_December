import csv
import importlib.metadata
import json
import time
from pathlib import Path

import torch

from baseline import VERTICALS, clean_train, load_rows, partition, tune_thresholds, write_errors, write_predictions
from encoder import Tokenized, load_components, predict_scores, train_model
from refusal import make_records
from round2 import PLAN, ROOT as BASELINE, apply_policy, as_best, digest, metrics, outer_split, paired_interval
from validate_submission import validate


OUTPUT = Path("artifacts/encoder")
MODEL = Path("artifacts/models/rubert-tiny2")
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
WEIGHTS_SHA256 = "26ebb6db2a68593c54c74902d7a74f332da66297693f965cc9f1b0af4abf3894"
SETTINGS = {"epochs": 3, "batch_size": 32, "max_length": 256, "encoder_lr": 0.00002,
            "head_lr": 0.0003, "weight_decay": 0.01, "clip_norm": 1.0,
            "bootstrap_samples": 5000, "confidence": 99, "seed": 2841,
            "variants": ["encoder_all", "encoder_services"]}


def hashes():
    return {p: digest(p) for p in ("encoder.py", "encoder_trial.py", "candidates.py",
                                  "baseline.py", "refusal.py", "round2.py", "requirements-encoder.txt")}


def check_model():
    manifest = json.loads((MODEL / "download_manifest.json").read_text(encoding="utf-8"))
    if manifest["revision"] != REVISION or digest(MODEL / "model.safetensors") != WEIGHTS_SHA256:
        raise ValueError("Pretrained model differs from pinned revision")
    for file in manifest["files"]:
        if digest(MODEL / file["name"]) != file["sha256"]:
            raise ValueError("Pretrained tokenizer or configuration changed")
    if (MODEL / "pytorch_model.bin").exists():
        raise ValueError("Unexpected pickle model file")
    return manifest


def check_sources(manifest):
    if hashes() != manifest["source_sha256"]:
        raise ValueError("Source changed during encoder experiment")
    if digest("answer.csv") != manifest["first_submission_sha256"]:
        raise ValueError("First submission changed")
    if digest("artifacts/submission_v1/answer.csv") != manifest["first_submission_sha256"]:
        raise ValueError("First submission backup changed")
    for path, expected in manifest["data_sha256"].items():
        if digest(path) != expected:
            raise ValueError("Data changed during encoder experiment")
    for path, expected in manifest["baseline_artifacts_sha256"].items():
        if digest(path) != expected:
            raise ValueError("Cached baseline artifacts changed")


def train_ranker(fit_rows, calibration_rows, folder, seed):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = load_components(str(MODEL), device)
    fit = Tokenized(fit_rows, tokenizer, max_length=SETTINGS["max_length"])
    calibration = Tokenized(calibration_rows, tokenizer, max_length=SETTINGS["max_length"])
    history = train_model(model, fit, device, epochs=SETTINGS["epochs"],
                          batch_size=SETTINGS["batch_size"], seed=seed)
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "revision": REVISION, "settings": SETTINGS}, folder / "ranker.pt")
    (folder / "training.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    records = make_records(calibration, predict_scores(model, calibration, device))
    thresholds = tune_thresholds(as_best(records))
    (folder / "calibration.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    counts = {"fit_rows": len(fit.rows), "fit_candidates": len(fit.candidates),
              "calibration_rows": len(calibration.rows),
              "fit_marker_fallbacks": fit.marker_fallbacks,
              "calibration_marker_fallbacks": calibration.marker_fallbacks}
    print(json.dumps({"training_complete": str(folder), **counts}), flush=True)
    return tokenizer, model, thresholds, device, counts


def choose_services(records, neural, baseline):
    if not (len(records) == len(neural) == len(baseline)):
        raise ValueError("Hybrid prediction counts differ")
    return [n if r["vertical"] == "Services" else b for r, n, b in zip(records, neural, baseline)]


def cached_predictions(path, records):
    with open(path, encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    cached = {r["chat_id"]: r["target_price"] for r in rows}
    if len(cached) != len(rows) or set(cached) != {r["chat_id"] for r in records}:
        raise ValueError("Cached prediction identifiers differ")
    return [cached[r["chat_id"]] for r in records]


def deploy(rows, manifest, winner):
    check_sources(manifest)
    check_model()
    splits = partition(rows)
    folder = OUTPUT / "final"
    if folder.exists():
        raise ValueError("Final encoder evaluation already started")
    folder.mkdir()
    tokenizer, model, thresholds, device, counts = train_ranker(
        splits["fit"] + splits["control"], splits["tune"], folder, SETTINGS["seed"])
    validation = Tokenized(load_rows("val.csv"), tokenizer, max_length=SETTINGS["max_length"])
    records = make_records(validation, predict_scores(model, validation, device))
    texts, probabilities = apply_policy(records, None, thresholds)
    if winner == "encoder_services":
        baseline = cached_predictions("artifacts/final_v1/val_predictions.csv", records)
        texts = choose_services(records, texts, baseline)
    result = metrics(records, texts)
    prior = json.loads(Path("artifacts/final_v1/report.json").read_text(encoding="utf-8"))["val"]
    passed = result["macro_f1"] > PLAN["validation_macro_floor"] and all(
        result[v]["f1"] >= prior[v]["f1"] - PLAN["validation_category_max_drop"] for v in VERTICALS)
    best = [(row, p, record["text"]) for row, p, record in zip(validation.rows, probabilities, records)]
    output_thresholds = dict.fromkeys(VERTICALS, 0.5)
    write_predictions(folder / "val_predictions.csv",
                      [(row, 1.0, text) for row, text in zip(validation.rows, texts)], output_thresholds)
    report = {"winner": winner, "val": result, "baseline_val": prior, "passed": passed, "thresholds": thresholds,
              "training": counts, "marker_fallbacks": validation.marker_fallbacks,
              "encoder_only_errors": write_errors(folder / "encoder_only_val_errors.csv", validation, best, thresholds)}
    if passed:
        test = Tokenized(load_rows("test.csv"), tokenizer, max_length=SETTINGS["max_length"])
        test_records = make_records(test, predict_scores(model, test, device))
        submission = OUTPUT / "submission"
        submission.mkdir()
        answer = submission / "answer.csv"
        test_texts, _ = apply_policy(test_records, None, thresholds)
        if winner == "encoder_services":
            baseline = cached_predictions("answer.csv", test_records)
            test_texts = choose_services(test_records, test_texts, baseline)
        write_predictions(answer, [(r, 1.0, text) for r, text in zip(test_records, test_texts)], output_thresholds)
        report["submission"] = validate("test.csv", answer)
        report["test_marker_fallbacks"] = test.marker_fallbacks
    check_sources(manifest)
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    if (OUTPUT / "report.json").exists():
        raise ValueError("Encoder experiment already completed")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    torch.set_num_threads(4)
    check_model()
    previous = json.loads((BASELINE / "screen_report.json").read_text(encoding="utf-8"))
    for path, expected in previous["plan"]["data_sha256"].items():
        if digest(path) != expected:
            raise ValueError("Cached baseline data changed")
    versions = {}
    for line in Path("requirements-encoder.txt").read_text(encoding="utf-8").splitlines():
        name, pinned = line.split("==")
        installed = importlib.metadata.version(name)
        if installed != pinned:
            raise ValueError(f"Unpinned package version: {name}")
        versions[name] = installed
    versions["torch"] = str(torch.__version__)
    versions["numpy"] = importlib.metadata.version("numpy")
    rows, cleaning = clean_train(load_rows("train.csv"), load_rows("val.csv"))
    manifest = {
        "source_sha256": hashes(), "data_sha256": previous["plan"]["data_sha256"],
        "first_submission_sha256": previous["plan"]["first_submission_sha256"],
        "previous_screen_sha256": digest(BASELINE / "screen_report.json"),
        "baseline_artifacts_sha256": {str(p): digest(p) for p in [
            Path("artifacts/final_v1/val_predictions.csv"), Path("artifacts/final_v1/report.json"),
            *[BASELINE / f"fold_{fold}" / "base/evaluation.json" for fold in range(PLAN["folds"])]]},
        "model_revision": REVISION, "weights_sha256": WEIGHTS_SHA256,
        "settings": SETTINGS, "versions": versions, "cleaning": cleaning,
        "adaptive_followup": True,
    }
    check_sources(manifest)
    (OUTPUT / "plan.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    records, baseline_texts, encoder_texts, services_texts, folds = [], [], [], [], []
    for fold in range(PLAN["folds"]):
        parts = outer_split(rows, fold)
        folder = OUTPUT / f"fold_{fold}"
        folder.mkdir(exist_ok=True)
        tokenizer, model, thresholds, device, counts = train_ranker(
            parts["fit"], parts["calibration"], folder, SETTINGS["seed"] + fold)
        evaluation = Tokenized(parts["evaluation"], tokenizer, max_length=SETTINGS["max_length"])
        current = make_records(evaluation, predict_scores(model, evaluation, device))
        cached = json.loads((BASELINE / f"fold_{fold}" / "base/evaluation.json").read_text(encoding="utf-8"))
        keys = ("chat_id", "target", "group", "n_candidates")
        if [tuple(r[k] for k in keys) for r in current] != [tuple(r[k] for k in keys) for r in cached]:
            raise ValueError("Cached baseline pairing or candidate counts differ")
        base_thresholds = previous["folds"][fold]["variants"]["baseline"]["thresholds"]
        base, _ = apply_policy(cached, None, base_thresholds)
        neural, _ = apply_policy(current, None, thresholds)
        records.extend(current)
        baseline_texts.extend(base)
        encoder_texts.extend(neural)
        services = choose_services(current, neural, base)
        services_texts.extend(services)
        entry = {"fold": fold, "baseline": metrics(cached, base), "encoder": metrics(current, neural),
                 "encoder_services": metrics(current, services),
                 "thresholds": thresholds, "training": counts,
                 "evaluation_marker_fallbacks": evaluation.marker_fallbacks}
        folds.append(entry)
        (folder / "evaluation.json").write_text(json.dumps(current, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(entry), flush=True)
    baseline_result = metrics(records, baseline_texts)
    if baseline_result != previous["results"]["baseline"]["metrics"]:
        raise ValueError("Cached baseline aggregate differs")
    results = {}
    eligible = []
    for name, texts in (("encoder_all", encoder_texts), ("encoder_services", services_texts)):
        interval = paired_interval(records, baseline_texts, texts, confidence=SETTINGS["confidence"],
                                   repetitions=SETTINGS["bootstrap_samples"])
        result = metrics(records, texts)
        passed = interval["low"] > 0 and result["macro_f1"] > baseline_result["macro_f1"]
        results[name] = {"metrics": result, "interval": interval, "eligible": bool(passed)}
        if passed:
            eligible.append(name)
    winner = max(eligible, key=lambda n: results[n]["metrics"]["macro_f1"]) if eligible else None
    report = {"plan": manifest, "folds": folds, "baseline": baseline_result,
              "results": results, "winner": winner, "internal_passed": winner is not None}
    (OUTPUT / "outer_predictions.json").write_text(json.dumps({
        "records": records, "baseline": baseline_texts, "encoder_all": encoder_texts,
        "encoder_services": services_texts}, ensure_ascii=False), encoding="utf-8")
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if winner:
        report["final"] = deploy(rows, manifest, winner)
    check_sources(manifest)
    report["elapsed_seconds"] = round(time.monotonic() - started, 2)
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
