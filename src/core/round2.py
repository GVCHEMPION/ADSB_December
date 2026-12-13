import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from baseline import (
    Encoded, Model, VERTICALS, candidate_scores, clean_train, evaluate, fit_model,
    load_rows, partition, tune_thresholds, write_errors, write_predictions,
)
from refusal import fit_rejector, make_records, reject_scores, stable_thresholds
from validate_submission import validate


ROOT = Path("artifacts/round2")
VARIANTS = ("baseline", "stable", "chat_exact", "chat_stable", "semantic_exact", "semantic_chat")
PLAN = {
    "folds": 5, "epochs": 10, "learning_rate": 0.003, "plateau_tolerance": 0.01,
    "bootstrap_samples": 5000, "primary_interval_percent": 99,
    "semantic_incremental_interval_percent": 95, "seed": 2841,
    "variants": list(VARIANTS), "validation_macro_floor": 0.7971392049552187,
    "validation_category_max_drop": 0.02,
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    return {p: digest(p) for p in ("baseline.py", "candidates.py", "refusal.py", "semantic_features.py", "round2.py")}


def bucket(group, prefix, count):
    return int(hashlib.sha256((prefix + group).encode()).hexdigest()[:12], 16) % count


def outer_split(rows, fold):
    parts = {"fit": [], "calibration": [], "evaluation": []}
    for row in rows:
        b = bucket(row["group"], "round2-v1:", PLAN["folds"])
        part = "evaluation" if b == fold else "calibration" if b == (fold + 1) % PLAN["folds"] else "fit"
        parts[part].append(row)
    if any(not values for values in parts.values()):
        raise ValueError("An outer partition is empty")
    group_sets = [{r["group"] for r in values} for values in parts.values()]
    if any(group_sets[i] & group_sets[j] for i in range(3) for j in range(i)):
        raise ValueError("Outer groups overlap")
    return parts


def as_best(records, probabilities=None):
    if probabilities is None:
        probabilities = [r["score"] for r in records]
    if len(records) != len(probabilities):
        raise ValueError("Score and record counts differ")
    return [(r, float(p), r["text"]) for r, p in zip(records, probabilities)]


def predictions(records, probabilities, thresholds):
    if len(records) != len(probabilities):
        raise ValueError("Score and record counts differ")
    return [r["text"] if r["text"] != "NONE" and p >= thresholds[r["vertical"]] else "NONE"
            for r, p in zip(records, probabilities)]


def metrics(records, texts):
    if len(records) != len(texts):
        raise ValueError("Prediction and record counts differ")
    return evaluate([(r, 1.0, text) for r, text in zip(records, texts)], dict.fromkeys(VERTICALS, 0.5))


def fit_policy(calibration, name):
    chat = name in ("chat_exact", "chat_stable", "semantic_chat")
    stable = name in ("stable", "chat_stable")
    head = None
    thresholds_data = calibration
    probabilities = None
    if chat:
        training = [r for r in calibration if bucket(r["group"], "reject-v1:", 2) == 0]
        thresholds_data = [r for r in calibration if bucket(r["group"], "reject-v1:", 2) == 1]
        if not training or not thresholds_data:
            raise ValueError("Empty rejection calibration partition")
        if {r["group"] for r in training} & {r["group"] for r in thresholds_data}:
            raise ValueError("Rejection calibration groups overlap")
        head = fit_rejector(training, seed=PLAN["seed"])
        probabilities = reject_scores(head, thresholds_data)
    best = as_best(thresholds_data, probabilities)
    thresholds = stable_thresholds(best, tolerance=PLAN["plateau_tolerance"]) if stable else tune_thresholds(best)
    return head, thresholds


def apply_policy(records, head, thresholds):
    probabilities = reject_scores(head, records) if head is not None else [r["score"] for r in records]
    return predictions(records, probabilities, thresholds), probabilities


def paired_interval(records, baseline_texts, candidate_texts, confidence=99, repetitions=5000):
    if not (len(records) == len(baseline_texts) == len(candidate_texts)):
        raise ValueError("Paired prediction counts differ")
    grouped = defaultdict(lambda: [0] * (len(VERTICALS) * 5))
    for row, base, candidate in zip(records, baseline_texts, candidate_texts):
        offset = VERTICALS.index(row["vertical"]) * 5
        values = grouped[row["group"]]
        values[offset] += row["target"] != "NONE"
        values[offset + 1] += base != "NONE"
        values[offset + 2] += base != "NONE" and base == row["target"]
        values[offset + 3] += candidate != "NONE"
        values[offset + 4] += candidate != "NONE" and candidate == row["target"]
    if not grouped:
        raise ValueError("No bootstrap groups")
    outcomes = Counter(tuple(vector) for vector in grouped.values())
    vectors = np.asarray(list(outcomes), dtype=np.float64)
    weights = np.asarray(list(outcomes.values()), dtype=np.float64)
    weights /= weights.sum()
    rng = np.random.default_rng(PLAN["seed"])
    draws = rng.multinomial(len(grouped), weights, size=repetitions)
    totals = (draws @ vectors).reshape(repetitions, len(VERTICALS), 5)
    base_f1 = 2 * totals[:, :, 2] / np.maximum(totals[:, :, 0] + totals[:, :, 1], 1)
    new_f1 = 2 * totals[:, :, 4] / np.maximum(totals[:, :, 0] + totals[:, :, 3], 1)
    deltas = (new_f1 - base_f1).mean(axis=1)
    tail = (100 - confidence) / 2
    low, high = np.percentile(deltas, [tail, 100 - tail])
    return {"confidence": confidence, "low": float(low), "high": float(high),
            "groups": len(grouped), "repetitions": repetitions}


def assert_legacy_features(rows):
    expected = json.loads((ROOT / "legacy_features.json").read_text(encoding="utf-8"))
    data = Encoded(rows)
    actual = {
        "rows": len(rows), "candidates": len(data.candidates),
        "feature_sha256": hashlib.sha256(data.flat.tobytes()).hexdigest(),
        "offsets_sha256": hashlib.sha256(json.dumps(data.offsets).encode()).hexdigest(),
    }
    if any(actual[k] != expected[k] for k in actual):
        raise ValueError("Legacy features changed")
    return actual


def train_ranker(parts, semantic, folder, seed):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fit = Encoded(parts["fit"], semantic=semantic)
    calibration = Encoded(parts["calibration"], semantic=semantic)
    checkpoint, history = fit_model(fit, calibration, PLAN["epochs"], device, False, PLAN["learning_rate"])
    torch.save(checkpoint, folder / "ranker.pt")
    model = Model().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    calibration_records = make_records(calibration, candidate_scores(model, calibration, device))
    evaluation = Encoded(parts["evaluation"], semantic=semantic)
    evaluation_records = make_records(evaluation, candidate_scores(model, evaluation, device))
    (folder / "calibration.json").write_text(json.dumps(calibration_records, ensure_ascii=False), encoding="utf-8")
    (folder / "evaluation.json").write_text(json.dumps(evaluation_records, ensure_ascii=False), encoding="utf-8")
    (folder / "training.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return calibration_records, evaluation_records


def screen():
    ROOT.mkdir(exist_ok=True, parents=True)
    if (ROOT / "screen_report.json").exists():
        raise ValueError("Screen report already exists; refusing an adaptive rerun")
    started = time.monotonic()
    torch.set_num_threads(4)
    rows, cleaning = clean_train(load_rows("train.csv"), load_rows("val.csv"))
    legacy = assert_legacy_features(rows)
    manifest = {"plan": PLAN, "source_sha256": source_hashes(),
                "data_sha256": {p: digest(p) for p in ("train.csv", "val.csv")},
                "baseline_artifacts_sha256": {p: digest(p) for p in (
                    "artifacts/final_v1/model.pt", "artifacts/final_v1/report.json")},
                "environment": {"torch": str(torch.__version__), "numpy": str(np.__version__)},
                "cleaning": cleaning, "legacy_features": legacy,
                "first_submission_sha256": digest("answer.csv")}
    (ROOT / "plan.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pooled_records = []
    pooled_predictions = {name: [] for name in VARIANTS}
    fold_reports = []
    for fold in range(PLAN["folds"]):
        parts = outer_split(rows, fold)
        fold_report = {"fold": fold, "rows": {k: len(v) for k, v in parts.items()}, "variants": {}}
        fold_records = None
        for semantic in (False, True):
            folder = ROOT / f"fold_{fold}" / ("semantic" if semantic else "base")
            folder.mkdir(parents=True, exist_ok=True)
            calibration, evaluation = train_ranker(parts, semantic, folder, PLAN["seed"] + fold)
            if fold_records is None:
                fold_records = evaluation
            elif [r["chat_id"] for r in fold_records] != [r["chat_id"] for r in evaluation]:
                raise ValueError("Ranker evaluation rows differ")
            names = ("semantic_exact", "semantic_chat") if semantic else VARIANTS[:4]
            for name in names:
                head, thresholds = fit_policy(calibration, name)
                texts, _ = apply_policy(evaluation, head, thresholds)
                pooled_predictions[name].extend(texts)
                fold_report["variants"][name] = {
                    "metrics": metrics(evaluation, texts), "thresholds": thresholds,
                }
                if head is not None:
                    torch.save(head.state_dict(), folder / f"{name}_head.pt")
        pooled_records.extend(fold_records)
        fold_reports.append(fold_report)
        print(json.dumps({"completed_fold": fold, "metrics": {
            k: v["metrics"]["macro_f1"] for k, v in fold_report["variants"].items()}}), flush=True)
    ids = [r["chat_id"] for r in pooled_records]
    if len(ids) != len(rows) or len(set(ids)) != len(ids):
        raise ValueError("Outer predictions do not cover unique train rows")
    baseline = pooled_predictions["baseline"]
    results = {name: {"metrics": metrics(pooled_records, texts)} for name, texts in pooled_predictions.items()}
    eligible = []
    for name in VARIANTS[1:]:
        interval = paired_interval(pooled_records, baseline, pooled_predictions[name],
                                   PLAN["primary_interval_percent"], PLAN["bootstrap_samples"])
        results[name]["vs_baseline"] = interval
        results[name]["macro_delta"] = results[name]["metrics"]["macro_f1"] - results["baseline"]["metrics"]["macro_f1"]
        passed = interval["low"] > 0
        if name.startswith("semantic"):
            counterpart = "chat_exact" if name == "semantic_chat" else "baseline"
            incremental = paired_interval(pooled_records, pooled_predictions[counterpart], pooled_predictions[name],
                                          PLAN["semantic_incremental_interval_percent"], PLAN["bootstrap_samples"])
            results[name]["incremental"] = incremental
            passed = passed and incremental["low"] > 0
        results[name]["eligible"] = bool(passed)
        if passed:
            eligible.append(name)
    winner = max(eligible, key=lambda n: results[n]["metrics"]["macro_f1"]) if eligible else None
    report = {"plan": manifest, "folds": fold_reports, "results": results, "winner": winner,
              "elapsed_seconds": round(time.monotonic() - started, 2)}
    (ROOT / "outer_predictions.json").write_text(json.dumps({
        "records": pooled_records, "predictions": pooled_predictions}, ensure_ascii=False), encoding="utf-8")
    (ROOT / "screen_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if digest("answer.csv") != manifest["first_submission_sha256"]:
        raise ValueError("First submission changed")
    print(json.dumps({"winner": winner, "results": results, "elapsed_seconds": report["elapsed_seconds"]}), flush=True)


def finalize():
    report = json.loads((ROOT / "screen_report.json").read_text(encoding="utf-8"))
    winner = report["winner"]
    if not winner:
        raise ValueError("No candidate passed the internal gate")
    if report["plan"]["source_sha256"] != source_hashes():
        raise ValueError("Source changed after screening")
    if digest("answer.csv") != report["plan"]["first_submission_sha256"]:
        raise ValueError("First submission changed")
    for name, expected in report["plan"]["data_sha256"].items():
        if digest(name) != expected:
            raise ValueError("Data changed after screening")
    for name, expected in report["plan"]["baseline_artifacts_sha256"].items():
        if digest(name) != expected:
            raise ValueError("Baseline artifacts changed after screening")
    output = ROOT / "final"
    if output.exists():
        raise ValueError("Final evaluation already started")
    output.mkdir()
    torch.set_num_threads(4)
    torch.manual_seed(PLAN["seed"])
    validation = load_rows("val.csv")
    rows, cleaning = clean_train(load_rows("train.csv"), validation)
    splits = partition(rows)
    semantic = winner.startswith("semantic")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    calibration = Encoded(splits["tune"], semantic=semantic)
    if semantic:
        fit = Encoded(splits["fit"] + splits["control"], semantic=True)
        checkpoint, history = fit_model(fit, calibration, PLAN["epochs"], device, False, PLAN["learning_rate"])
        (output / "training.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    else:
        assert_legacy_features(rows)
        checkpoint = torch.load("artifacts/final_v1/model.pt", map_location="cpu", weights_only=True)
    torch.save(checkpoint, output / "ranker.pt")
    model = Model().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    calibration_records = make_records(calibration, candidate_scores(model, calibration, device))
    head, thresholds = fit_policy(calibration_records, winner)
    if head is not None:
        torch.save(head.state_dict(), output / "head.pt")
    data = Encoded(validation, semantic=semantic)
    records = make_records(data, candidate_scores(model, data, device))
    texts, probabilities = apply_policy(records, head, thresholds)
    result = metrics(records, texts)
    prior = json.loads(Path("artifacts/final_v1/report.json").read_text(encoding="utf-8"))["val"]
    passed = result["macro_f1"] > PLAN["validation_macro_floor"] and all(
        result[v]["f1"] >= prior[v]["f1"] - PLAN["validation_category_max_drop"] for v in VERTICALS)
    final_report = {"winner": winner, "thresholds": thresholds, "val": result,
                    "baseline_val": prior, "passed": passed, "cleaning": cleaning,
                    "source_sha256": source_hashes()}
    best = [(row, p, record["text"]) for row, p, record in zip(data.rows, probabilities, records)]
    write_predictions(output / "val_predictions.csv", best, thresholds)
    final_report["val_errors"] = write_errors(output / "val_errors.csv", data, best, thresholds)
    if passed:
        test = Encoded(load_rows("test.csv"), semantic=semantic)
        test_records = make_records(test, candidate_scores(model, test, device))
        _, test_probabilities = apply_policy(test_records, head, thresholds)
        submission = ROOT / "submission"
        submission.mkdir(exist_ok=True)
        answer = submission / "answer.csv"
        write_predictions(answer, as_best(test_records, test_probabilities), thresholds)
        final_report["submission"] = validate("test.csv", answer)
    if digest("answer.csv") != report["plan"]["first_submission_sha256"]:
        raise ValueError("First submission changed")
    (output / "report.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print(json.dumps(final_report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("screen", "final"))
    args = parser.parse_args()
    screen() if args.stage == "screen" else finalize()
