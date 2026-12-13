import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch

import semantic_head_trial as ht
from baseline import VERTICALS, tune_thresholds
from boosting_trial import FOLDS, load_context, read_json
from chain_crossfit import assemble_row_probabilities
from refusal import RejectionModel, _features, make_records, reject_scores
from reserve_common import load_control, metric_line, summarize
from round2 import as_best, digest, metrics, outer_split, predictions
from timeline_trial import exclusive_write


OUTPUT = Path("artifacts/robust_thresholds")
PROTOCOL = "robust-threshold-cv-v1"
VARIANT = "catboost_chain_robust_thresholds"
B = 200
SEED = 731
FALLBACK = 1.1
SOURCES = ("robust_threshold_trial.py", "test_robust_threshold_trial.py")
PLAN_KEYS = (
    "protocol", "phase", "variant", "folds", "bootstrap", "seed", "algorithm", "gate",
    "control", "replay", "annotations", "state", "environment", "cleaning", "limitations",
)
REPORT_KEYS = (
    "protocol", "phase", "complete", "passed", "winner", "variant", "gates", "metrics",
    "metric_line", "control", "interval", "fold_improvements", "category_deltas",
    "services_errors", "folds", "limitations", "elapsed_seconds", "state_sha256",
)
LIMITATIONS = (
    "One fixed threshold hypothesis only; body weights, head weights, scores, and selected texts are unchanged.",
    "Bootstrap resampling uses outer calibration rows only; evaluation rows never enter threshold selection.",
    "Every replicate uses baseline.tune_thresholds, so F1 and tied-score behavior match the frozen baseline.",
    "Missing or empty categories keep the baseline fallback 1.1; no replicate is discarded.",
    "Final thresholds are the per-category median of all 200 replicates; no best replicate is selected.",
    "The 99% interval is a per-comparison paired group interval, not a familywise guarantee.",
    "Only CV is run in this phase; final fit, validation, and submission are separate guarded stages.",
)


def source_hashes(root=Path(".")):
    return {name: digest(Path(root) / name) for name in SOURCES}


def cv_state(context, reference_plan):
    state = ht.cv_state(context, reference_plan)
    state["robust_source_sha256"] = source_hashes()
    return state


def check_cv_state(state, context, reference_plan):
    if cv_state(context, reference_plan) != state:
        raise ValueError("Frozen robust threshold input or source state changed")


def check_cpu_only():
    if torch.cuda.is_available():
        raise RuntimeError(
            "Robust threshold CV is CPU-only; set CUDA_VISIBLE_DEVICES=-1 before running")


def prepare_cv(cv_root):
    cv_root = Path(cv_root)
    if (cv_root / "report.json").exists():
        raise ValueError("Robust threshold CV already completed")
    if (cv_root / "plan.json").exists():
        raise ValueError("Robust threshold CV already started")
    if (cv_root / "fold_0").exists():
        raise ValueError("Robust threshold CV folds already exist")
    cv_root.mkdir(parents=True, exist_ok=True)


def hash_payload(payload):
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def group_index(frame_records):
    index = {}
    for position, record in enumerate(frame_records):
        group = record.get("group")
        if not isinstance(group, str) or not group:
            raise ValueError("frame groups must be non-empty strings")
        index.setdefault(group, []).append(position)
    return index


def group_draws(groups, repetitions=B, seed=SEED):
    if not groups:
        raise ValueError("no bootstrap groups")
    rng = random.Random(seed)
    return [rng.choices(groups, k=len(groups)) for _ in range(repetitions)]


def bootstrap_thresholds(frame_records, row_probabilities, repetitions=B, seed=SEED):
    if len(frame_records) != len(row_probabilities):
        raise ValueError("frame and probability counts differ")
    index = group_index(frame_records)
    groups = sorted(index)
    result = []
    for draw in group_draws(groups, repetitions, seed):
        positions = [position for group in draw for position in index[group]]
        thresholds = tune_thresholds(as_best(
            [frame_records[position] for position in positions],
            [row_probabilities[position] for position in positions]))
        if set(thresholds) != set(VERTICALS):
            raise ValueError("bootstrap thresholds lost a category")
        if any(not math.isfinite(value) or not 0.0 <= value <= FALLBACK
               for value in thresholds.values()):
            raise ValueError("bootstrap threshold outside the allowed range")
        result.append(thresholds)
    return result


def median(values):
    ordered = sorted(values)
    if not ordered:
        raise ValueError("median needs at least one value")
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def final_thresholds(thresholds):
    if not thresholds:
        raise ValueError("no replicate thresholds")
    return {vertical: median([item[vertical] for item in thresholds])
            for vertical in VERTICALS}


def load_reference_head(path, expected_sha, training_records):
    path = Path(path)
    if digest(path) != expected_sha:
        raise ValueError("Frozen rejection head changed")
    state = torch.load(path, map_location="cpu", weights_only=True)
    head = RejectionModel()
    head.load_state_dict(state)
    head.eval()
    training = [record for record in training_records if record["text"] != "NONE"]
    features = torch.tensor([_features(record) for record in training], dtype=torch.float32)
    mean = features.mean(dim=0)
    std = features.std(dim=0, unbiased=False)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    if not torch.equal(mean, head.mean) or not torch.equal(std, head.std):
        raise ValueError("Frozen rejection head buffers differ")
    return head


def replayed_oof(parts, total_rows, expected):
    probabilities = assemble_row_probabilities(total_rows, parts)
    if probabilities != expected:
        raise ValueError("Replayed chain OOF probabilities differ")
    return probabilities


def load_fold(context, reference_plan, cache, annotations, fold, a_documents, control):
    parts = outer_split(context["rows"], fold)
    calibration = ht.Encoded(parts["calibration"])
    evaluation = ht.Encoded(parts["evaluation"])
    ht.verify_spans(calibration)
    ht.verify_spans(evaluation)
    scores = ht.checked_scores(
        fold, calibration, evaluation, context["cache"][fold], cache[fold])
    ht.validate_encoder_cache(fold, calibration, evaluation, context["cache"][fold])
    calibration_matrix = ht.checked_matrix(
        calibration, scores["calibration_base"], scores["calibration_legacy"],
        scores["calibration_llm"], annotations, fold)
    evaluation_matrix = ht.checked_matrix(
        evaluation, scores["evaluation_base"], scores["evaluation_legacy"],
        scores["evaluation_llm"], annotations, fold)
    a_fold = ht.load_a_fold(calibration, evaluation, fold, a_documents[2])
    chain_doc = ht.chain_documents(fold, calibration, evaluation, a_fold)
    replay = ht.verify_a_bodies(
        calibration, evaluation, calibration_matrix, evaluation_matrix, fold, a_fold)
    if replay["a_evaluation"] != chain_doc["a_evaluation"]:
        raise ValueError("Chain A evaluation scores differ from body replay")
    entries = chain_doc["entry"]["inner"]
    if len(entries) != len(a_fold["holdout_rows"]):
        raise ValueError("Chain head count differs from A holdouts")
    folder = ht.CHAIN_CV / f"fold_{fold}"
    parts_by_head = []
    for number, entry in enumerate(entries):
        inner = ht.verify_inner_head(
            calibration, calibration_matrix, annotations, fold, number, entry, a_fold)
        head_folder = folder / f"head_{number}"
        old_holdout = read_json(head_folder / "holdout.json")
        head = load_reference_head(
            head_folder / "head.pt", entry["head_sha256"], inner["training_records"])
        probabilities = reject_scores(head, inner["holdout_records"])
        if probabilities != old_holdout["probabilities"]:
            raise ValueError("Replayed chain head probabilities differ")
        parts_by_head.append({"rows": inner["holdout_rows"], "probabilities": probabilities})
    row_probabilities = replayed_oof(
        parts_by_head, len(calibration.rows), chain_doc["oof"]["row_probabilities"])
    frame_records = chain_doc["oof"]["frame"]
    if frame_records != make_records(calibration, replay["a_oof"]):
        raise ValueError("Chain OOF frame differs from replayed A scores")
    full_head = load_reference_head(
        folder / "full.pt", chain_doc["entry"]["models"]["full.pt"], frame_records)
    evaluation_records = chain_doc["evaluation"]["records"]
    evaluation_probabilities = reject_scores(full_head, evaluation_records)
    if evaluation_probabilities != chain_doc["evaluation"]["scores"]:
        raise ValueError("Replayed full head scores differ")
    if predictions(
            evaluation_records, evaluation_probabilities,
            chain_doc["oof"]["thresholds"]) != chain_doc["evaluation"]["predictions"]:
        raise ValueError("Replayed full head predictions differ")
    if metrics(
            evaluation_records,
            chain_doc["evaluation"]["predictions"]) != chain_doc["evaluation"]["metrics"]:
        raise ValueError("Replayed full head metrics differ")
    if chain_doc["evaluation"]["metrics"] != control["fold_metrics"][fold]:
        raise ValueError("Replayed metrics differ from frozen control fold")
    return {
        "rows": {name: len(parts[name]) for name in ("fit", "calibration", "evaluation")},
        "groups": {name: len({row["group"] for row in parts[name]})
                   for name in ("fit", "calibration", "evaluation")},
        "evaluation": evaluation,
        "frame": frame_records, "row_probabilities": row_probabilities,
        "old_thresholds": chain_doc["oof"]["thresholds"],
        "evaluation_records": evaluation_records,
        "evaluation_probabilities": evaluation_probabilities,
        "source": {
            "chain_folder": str(folder),
            "a_fold_sha256": a_fold["fold_sha256"],
            "a_scores_sha256": a_fold["scores_sha256"],
            "a_models": a_fold["models"],
            "chain_models": chain_doc["entry"]["models"],
            "body_models": replay["a_body_models"] + sum(
                len(entry["models"]) for entry in entries),
            "head_models": len(entries) + 1,
        },
    }


def run_fold(cv_root, fold, fold_data, control):
    folder = Path(cv_root) / f"fold_{fold}"
    folder.mkdir(parents=True, exist_ok=False)
    fold_seed = SEED + fold
    thresholds = bootstrap_thresholds(
        fold_data["frame"], fold_data["row_probabilities"], seed=fold_seed)
    final = final_thresholds(thresholds)
    texts = predictions(
        fold_data["evaluation_records"], fold_data["evaluation_probabilities"], final)
    result_metrics = metrics(fold_data["evaluation_records"], texts)
    frame = fold_data["frame"]
    probabilities = fold_data["row_probabilities"]
    index = group_index(frame)
    groups = sorted(index)
    frame_sha = hash_payload(frame)
    probabilities_sha = hash_payload(probabilities)
    exclusive_write(folder / "calibration.json", {
        "frame": frame, "row_probabilities": probabilities,
        "thresholds": fold_data["old_thresholds"],
        "frame_sha256": frame_sha, "probabilities_sha256": probabilities_sha,
    })
    exclusive_write(folder / "thresholds.json", {
        "protocol": PROTOCOL, "seed": fold_seed, "repetitions": B, "fallback": FALLBACK,
        "group_count": len(groups), "groups_sha256": hash_payload(groups),
        "frame_sha256": frame_sha, "probabilities_sha256": probabilities_sha,
        "thresholds": thresholds, "final": final,
    })
    exclusive_write(folder / "evaluation.json", {
        "records": fold_data["evaluation_records"],
        "probabilities": fold_data["evaluation_probabilities"],
        "thresholds": final, "predictions": texts, "metrics": result_metrics,
        "records_sha256": hash_payload(fold_data["evaluation_records"]),
        "probabilities_sha256": hash_payload(fold_data["evaluation_probabilities"]),
    })
    entry = {
        "fold": fold, "rows": fold_data["rows"], "groups": fold_data["groups"],
        "thresholds": final, "metrics": result_metrics,
        "metric_line": metric_line(result_metrics),
        "control": {
            "fold_metric": control["fold_metrics"][fold],
            "delta": result_metrics["macro_f1"] - control["fold_metrics"][fold]["macro_f1"],
        },
        "services_errors": ht.service_counts(
            fold_data["evaluation"], fold_data["evaluation_records"], texts),
        "source": fold_data["source"],
        "hashes": {
            "frame_sha256": frame_sha, "probabilities_sha256": probabilities_sha,
            "thresholds_sha256": digest(folder / "thresholds.json"),
            "calibration_sha256": digest(folder / "calibration.json"),
            "evaluation_sha256": digest(folder / "evaluation.json"),
        },
        "replay": {
            "body_models": fold_data["source"]["body_models"],
            "head_models": fold_data["source"]["head_models"], "new_models": 0},
    }
    exclusive_write(folder / "fold.json", entry)
    return entry, texts


def build_plan(context, control, state, annotation_count):
    return {
        "protocol": PROTOCOL, "phase": "cv_plan", "variant": VARIANT,
        "folds": FOLDS, "bootstrap": B, "seed": SEED,
        "algorithm": {
            "resampling": "random.Random(seed).choices(sorted_unique_groups, k=len(groups))",
            "fold_seed": "seed + outer fold index",
            "replicate_thresholds": "baseline.tune_thresholds(round2.as_best(resampled_frame, resampled_probabilities))",
            "final": "per-category median of all 200 replicate thresholds",
            "fallback": FALLBACK, "missing_or_empty_category": "baseline fallback 1.1",
            "fixed": "original V4 body, original 17-feature heads, original scores and texts",
            "calibration_rows_only": True, "evaluation_rows_used_for_thresholds": False,
        },
        "gate": {
            "primary": f"99% paired group interval low > 0 and exact macro-F1 > frozen v4 chain {ht.CONTROL_MACRO}",
            "fold_improvements": "at least 3 of 5 outer fold macro-F1 deltas > 0",
            "category_drop": "no pooled category F1 drop greater than 0.02",
            "one_variant": True, "familywise_99_guarantee": False,
            "adaptive_series": False, "validation": "not read for new metrics",
        },
        "control": {
            "name": control["name"], "macro_f1": control["macro_f1"],
            "fold_metrics": control["fold_metrics"],
            "report_sha256": control["report_sha256"],
        },
        "replay": {
            "a_body_models": 20, "chain_body_models": 30, "head_models": 20,
            "new_models": 0, "device": "cpu",
        },
        "annotations": {"directory": str(ht.GENERATION), "rows": annotation_count},
        "state": state, "environment": ht.environment_versions(),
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
            "metric_line": metric_line(control["metrics"]),
            "fold_metrics": control["fold_metrics"],
            "report_sha256": control["report_sha256"],
        },
        "interval": summary["interval"],
        "fold_improvements": summary["fold_improvements"],
        "category_deltas": summary["category_deltas"],
        "services_errors": ht.merge_service_counts(
            [fold["services_errors"] for fold in folds]),
        "folds": folds, "limitations": list(LIMITATIONS),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "state_sha256": ht.digest_map(state),
    }


def cv(output=OUTPUT):
    cv_root = Path(output) / "cv"
    check_cpu_only()
    prepare_cv(cv_root)
    torch.set_num_threads(4)
    started = time.monotonic()
    context = load_context()
    reference_plan = read_json(ht.LLM_CV / "plan.json")
    annotations = ht.load_annotations(ht.GENERATION, context["rows"])
    cache = ht.load_llm_cache()
    a_documents = ht.load_a_documents(context, reference_plan)
    control = load_control(context)
    state = cv_state(context, reference_plan)
    check_cv_state(state, context, reference_plan)
    plan = build_plan(context, control, state, len(annotations))
    if tuple(plan) != PLAN_KEYS:
        raise ValueError("Robust threshold CV plan schema differs")
    exclusive_write(cv_root / "plan.json", plan)
    folds = []
    records = []
    texts = []
    for fold in range(FOLDS):
        fold_data = load_fold(
            context, reference_plan, cache, annotations, fold, a_documents, control)
        entry, fold_texts = run_fold(cv_root, fold, fold_data, control)
        folds.append(entry)
        records.extend(fold_data["evaluation_records"])
        texts.extend(fold_texts)
        check_cv_state(state, context, reference_plan)
        print(json.dumps({
            "fold": fold, "metric_line": metric_line(entry["metrics"])}), flush=True)
    summary = summarize(records, texts, control, folds, VARIANT)
    report = build_report(started, folds, summary, control, state)
    if tuple(report) != REPORT_KEYS:
        raise ValueError("Robust threshold CV report schema differs")
    exclusive_write(cv_root / "report.json", report)
    check_cv_state(state, context, reference_plan)
    print(json.dumps({
        "passed": report["passed"], "winner": report["winner"],
        "metric_line": report["metric_line"], "gates": report["gates"],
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
