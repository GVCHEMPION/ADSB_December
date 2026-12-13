import json
import time
from pathlib import Path

import torch

from baseline import (
    Encoded, Model, VERTICALS, candidate_scores, clean_train, fit_model,
    load_rows, partition, tune_thresholds, write_errors, write_predictions,
)
from refusal import make_records
from round2 import (
    PLAN, ROOT, apply_policy, as_best, assert_legacy_features, digest, metrics,
    outer_split, paired_interval,
)
from validate_submission import validate


OUTPUT = Path("artifacts/weighting")


def hashes():
    return {name: digest(name) for name in (
        "baseline.py", "candidates.py", "refusal.py", "round2.py", "weighting_trial.py")}


def weighted_ranker(fit_rows, calibration, folder, seed):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Encoded(fit_rows)
    checkpoint, history = fit_model(data, calibration, PLAN["epochs"], device, False,
                                    PLAN["learning_rate"], dialog_weighting=True)
    torch.save(checkpoint, folder / "ranker.pt")
    (folder / "training.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    model = Model().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    records = make_records(calibration, candidate_scores(model, calibration, device))
    thresholds = tune_thresholds(as_best(records))
    return model, thresholds, device


def deploy(rows, manifest):
    if hashes() != manifest["source_sha256"]:
        raise ValueError("Source changed during weighting experiment")
    if digest("answer.csv") != manifest["first_submission_sha256"]:
        raise ValueError("First submission changed")
    for path, expected in manifest["data_sha256"].items():
        if digest(path) != expected:
            raise ValueError("Data changed during weighting experiment")
    splits = partition(rows)
    folder = OUTPUT / "final"
    folder.mkdir()
    calibration = Encoded(splits["tune"])
    model, thresholds, device = weighted_ranker(
        splits["fit"] + splits["control"], calibration, folder, PLAN["seed"])
    validation = Encoded(load_rows("val.csv"))
    records = make_records(validation, candidate_scores(model, validation, device))
    texts, probabilities = apply_policy(records, None, thresholds)
    result = metrics(records, texts)
    prior = json.loads(Path("artifacts/final_v1/report.json").read_text(encoding="utf-8"))["val"]
    passed = result["macro_f1"] > PLAN["validation_macro_floor"] and all(
        result[v]["f1"] >= prior[v]["f1"] - PLAN["validation_category_max_drop"] for v in VERTICALS)
    best = [(row, p, record["text"]) for row, p, record in zip(validation.rows, probabilities, records)]
    write_predictions(folder / "val_predictions.csv", best, thresholds)
    report = {"val": result, "baseline_val": prior, "passed": passed, "thresholds": thresholds,
              "errors": write_errors(folder / "val_errors.csv", validation, best, thresholds)}
    if passed:
        test = Encoded(load_rows("test.csv"))
        test_records = make_records(test, candidate_scores(model, test, device))
        submission = OUTPUT / "submission"
        submission.mkdir()
        answer = submission / "answer.csv"
        write_predictions(answer, as_best(test_records), thresholds)
        report["submission"] = validate("test.csv", answer)
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    if (OUTPUT / "report.json").exists():
        raise ValueError("Weighting experiment already completed")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    torch.set_num_threads(4)
    prior = json.loads((ROOT / "screen_report.json").read_text(encoding="utf-8"))
    if prior["winner"] is not None:
        raise ValueError("Resolve the previous winning experiment first")
    for name, expected in prior["plan"]["data_sha256"].items():
        if digest(name) != expected:
            raise ValueError("Original screening data changed")
    rows, cleaning = clean_train(load_rows("train.csv"), load_rows("val.csv"))
    legacy = assert_legacy_features(rows)
    manifest = {
        "source_sha256": hashes(), "data_sha256": prior["plan"]["data_sha256"],
        "first_submission_sha256": prior["plan"]["first_submission_sha256"],
        "previous_screen_sha256": digest(ROOT / "screen_report.json"),
        "legacy_features": legacy, "cleaning": cleaning,
        "epochs": PLAN["epochs"], "learning_rate": PLAN["learning_rate"],
        "bootstrap_confidence": 99, "bootstrap_samples": PLAN["bootstrap_samples"],
        "adaptive_followup": True,
    }
    if digest("answer.csv") != manifest["first_submission_sha256"]:
        raise ValueError("First submission changed")
    (OUTPUT / "plan.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    records, baseline_texts, weighted_texts, folds = [], [], [], []
    for fold in range(PLAN["folds"]):
        parts = outer_split(rows, fold)
        folder = OUTPUT / f"fold_{fold}"
        folder.mkdir(exist_ok=True)
        calibration = Encoded(parts["calibration"])
        model, thresholds, device = weighted_ranker(parts["fit"], calibration, folder, PLAN["seed"] + fold)
        evaluation = Encoded(parts["evaluation"])
        current = make_records(evaluation, candidate_scores(model, evaluation, device))
        cached = json.loads((ROOT / f"fold_{fold}" / "base/evaluation.json").read_text(encoding="utf-8"))
        if [(r["chat_id"], r["target"], r["group"]) for r in current] != [
                (r["chat_id"], r["target"], r["group"]) for r in cached]:
            raise ValueError("Cached baseline pairing differs")
        base_thresholds = prior["folds"][fold]["variants"]["baseline"]["thresholds"]
        base, _ = apply_policy(cached, None, base_thresholds)
        weighted, _ = apply_policy(current, None, thresholds)
        records.extend(current)
        baseline_texts.extend(base)
        weighted_texts.extend(weighted)
        entry = {"fold": fold, "baseline": metrics(cached, base), "weighted": metrics(current, weighted),
                 "thresholds": thresholds}
        folds.append(entry)
        print(json.dumps(entry), flush=True)
    interval = paired_interval(records, baseline_texts, weighted_texts, confidence=99,
                               repetitions=PLAN["bootstrap_samples"])
    baseline_result, weighted_result = metrics(records, baseline_texts), metrics(records, weighted_texts)
    cached_result = prior["results"]["baseline"]["metrics"]
    if baseline_result != cached_result:
        raise ValueError("Cached baseline aggregate differs")
    passed = interval["low"] > 0 and weighted_result["macro_f1"] > baseline_result["macro_f1"]
    report = {"plan": manifest, "folds": folds, "baseline": baseline_result,
              "weighted": weighted_result, "interval": interval, "internal_passed": bool(passed)}
    (OUTPUT / "outer_predictions.json").write_text(json.dumps({
        "records": records, "baseline": baseline_texts, "weighted": weighted_texts}, ensure_ascii=False), encoding="utf-8")
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if passed:
        report["final"] = deploy(rows, manifest)
    if digest("answer.csv") != manifest["first_submission_sha256"]:
        raise ValueError("First submission changed")
    report["elapsed_seconds"] = round(time.monotonic() - started, 2)
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
