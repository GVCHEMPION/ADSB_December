import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path

from baseline import Encoded, tune_thresholds
from boosting_trial import (
    CONFIDENCE, FOLDS, HISTORICAL_CV, MODELS, PARAMS, REPETITIONS, SEED, SPLIT_SALT,
    SOURCE_FILES, assert_partition, candidate_indices, candidate_labels, candidate_signature,
    check_scores, environment_versions, fit_config, freeze_state, historical_reproduction,
    load_context, read_json, score_estimator, slice_data, split_calibration, take_rows,
    verify_records, verify_spans, write_json,
)
from fusion import blend_scores
from llm_rewriting import load_annotations
from llm_rewriting_trial import check_llm_rewrite_state
from llm_stack import EXTRA_KEYS, LLM_DIM, TAG_KEYS, matrix as extended_matrix, mix
from refusal import make_records
from round2 import apply_policy, as_best, digest, metrics, outer_split, paired_interval
from timeline_trial import exclusive_write, validate_encoder_cache


OUTPUT = Path("artifacts/llm_stack")
LLM_CV = Path("artifacts/llm_rewriting_cv")
GENERATION = Path("artifacts/llm_rewriting")
BOOSTING = Path("artifacts/boosting")
GENERATION_FILES = ("gen_plan.json", "annotations.jsonl", "generation_report.json")
ALPHAS = (0.25, 0.5, 0.75)
ALPHA_CONFIGS = {0.25: "alpha025", 0.5: "alpha050", 0.75: "alpha075"}
BOOSTER_CONFIGS = tuple(MODELS)
CONFIGS = tuple(ALPHA_CONFIGS.values()) + BOOSTER_CONFIGS
LLM_REFERENCE_CV = "0.8243167070"
LLM_REFERENCE_MACRO_F1 = 0.8243167070086839
LLM_STACK_SOURCES = tuple(dict.fromkeys((
    "llm_stack.py", "llm_stack_trial.py", "test_llm_stack.py", "test_llm_stack_trial.py",
    *SOURCE_FILES,
)))
LIMITATIONS = (
    "Scores are cached and not cryptographically signed at candidate level; the candidate signature binds current order, not cache creation time.",
    "Evidence relies on source-pinned creation code, original candidate input audit, count/base equality and historical best-record reconstruction; no full ranker re-evaluation or fresh GPU pass is claimed.",
    "Mix variants tune vertical thresholds on the full outer calibration split; boosters tune thresholds on the internal tune split only.",
    "Booster fits use packed extended features from cached held-out scores; the stack fit sees about two thousand dialogs rather than the full outer fit.",
    "Global OOF vectors are pooled only for scoring and are never used to fit a stacker.",
    "Six variants with an adaptive alpha series create a multiple-comparison setting; per-comparison intervals are reported without a 99% familywise guarantee.",
    "Old stacked boosting metrics are a descriptive control from the existing run; no old configs were retrained.",
    "The local LLM reference at 0.8243167070086839 is a diagnostic; it is not a selected winner.",
    "No deploy, validation or test path is used; promotion remains a separate manual decision.",
)


def prepare_output(output=OUTPUT):
    output = Path(output)
    if (output / "report.json").exists():
        raise ValueError("LLM stack experiment already completed")
    if (output / "plan.json").exists():
        raise ValueError("LLM stack experiment already started")
    if (output / "outer_predictions.json").exists():
        raise ValueError("LLM stack predictions already exist")
    output.mkdir(parents=True, exist_ok=True)


def load_llm_cache():
    cache = {}
    expected = {
        "calibration_base", "calibration_encoder", "calibration_primary",
        "evaluation_base", "evaluation_encoder", "evaluation_primary",
    }
    for fold in range(FOLDS):
        path = LLM_CV / f"fold_{fold}/score_vectors.json"
        payload = read_json(path)
        if set(payload) != expected:
            raise ValueError(f"Unexpected LLM score vector keys in {path}")
        cache[fold] = payload
    return cache


def group_hash(rows):
    payload = json.dumps(sorted({row["group"] for row in rows}), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def checked_scores(fold, calibration, evaluation, cached, payload):
    calibration_count = len(calibration.candidates)
    evaluation_count = len(evaluation.candidates)
    result = {
        "calibration_base": check_scores(
            payload["calibration_base"], calibration_count, f"fold {fold} calibration base"),
        "calibration_legacy": check_scores(
            cached["calibration_encoder"], calibration_count, f"fold {fold} calibration legacy"),
        "calibration_llm": check_scores(
            payload["calibration_encoder"], calibration_count, f"fold {fold} calibration llm"),
        "calibration_primary": check_scores(
            payload["calibration_primary"], calibration_count, f"fold {fold} calibration primary"),
        "evaluation_base": check_scores(
            payload["evaluation_base"], evaluation_count, f"fold {fold} evaluation base"),
        "evaluation_legacy": check_scores(
            cached["evaluation_encoder"], evaluation_count, f"fold {fold} evaluation legacy"),
        "evaluation_llm": check_scores(
            payload["evaluation_encoder"], evaluation_count, f"fold {fold} evaluation llm"),
        "evaluation_primary": check_scores(
            payload["evaluation_primary"], evaluation_count, f"fold {fold} evaluation primary"),
    }
    cached_calibration_base = check_scores(
        cached["calibration_base"], calibration_count, f"fold {fold} cached calibration base")
    cached_evaluation_base = check_scores(
        cached["evaluation_base"], evaluation_count, f"fold {fold} cached evaluation base")
    if result["calibration_base"] != cached_calibration_base:
        raise ValueError("LLM calibration base scores differ from fusion cache")
    if result["evaluation_base"] != cached_evaluation_base:
        raise ValueError("LLM evaluation base scores differ from fusion cache")
    return result


def require_llm_reference(result):
    if f"{result['macro_f1']:.10f}" != LLM_REFERENCE_CV:
        raise ValueError("LLM reference macro-F1 differs")


def mix_results(calibration, evaluation, scores, alpha):
    calibration_mix = mix(
        scores["calibration_base"], scores["calibration_legacy"],
        scores["calibration_llm"], alpha)
    evaluation_mix = mix(
        scores["evaluation_base"], scores["evaluation_legacy"],
        scores["evaluation_llm"], alpha)
    calibration_records = make_records(calibration, calibration_mix)
    thresholds = tune_thresholds(as_best(calibration_records))
    records = make_records(evaluation, evaluation_mix)
    texts, _ = apply_policy(records, None, thresholds)
    return calibration_mix, evaluation_mix, thresholds, records, texts


def verify_llm_reference(context, cache, plan, report):
    records = []
    texts = []
    thresholds = {}
    signatures = {}
    for fold in range(FOLDS):
        parts = outer_split(context["rows"], fold)
        assert_partition(parts)
        calibration = Encoded(parts["calibration"])
        evaluation = Encoded(parts["evaluation"])
        verify_spans(calibration)
        verify_spans(evaluation)
        cached = context["cache"][fold]
        scores = checked_scores(fold, calibration, evaluation, cached, cache[fold])
        validate_encoder_cache(fold, calibration, evaluation, cached)
        verify_records(
            make_records(calibration, scores["calibration_llm"]),
            LLM_CV / f"fold_{fold}/calibration_encoder_records.json", "llm calibration encoder")
        verify_records(
            make_records(evaluation, scores["evaluation_llm"]),
            LLM_CV / f"fold_{fold}/evaluation_encoder_records.json", "llm evaluation encoder")
        calibration_primary = blend_scores(
            scores["calibration_base"], scores["calibration_llm"], "probability")
        evaluation_primary = blend_scores(
            scores["evaluation_base"], scores["evaluation_llm"], "probability")
        if calibration_primary != scores["calibration_primary"]:
            raise ValueError("Cached LLM calibration primary scores differ")
        if evaluation_primary != scores["evaluation_primary"]:
            raise ValueError("Cached LLM evaluation primary scores differ")
        calibration_records = make_records(calibration, calibration_primary)
        evaluation_records = make_records(evaluation, evaluation_primary)
        verify_records(
            calibration_records, LLM_CV / f"fold_{fold}/calibration_primary_records.json",
            "llm calibration primary")
        verify_records(
            evaluation_records, LLM_CV / f"fold_{fold}/evaluation_primary_records.json",
            "llm evaluation primary")
        fold_thresholds = tune_thresholds(as_best(calibration_records))
        if fold_thresholds != report["folds"][fold]["thresholds"]:
            raise ValueError("LLM reference thresholds differ")
        fold_texts, _ = apply_policy(evaluation_records, None, fold_thresholds)
        records.extend(evaluation_records)
        texts.extend(fold_texts)
        thresholds[fold] = fold_thresholds
        signatures[fold] = {
            "calibration": candidate_signature(calibration),
            "evaluation": candidate_signature(evaluation),
        }
    result = metrics(records, texts)
    if result != report["results"]["primary"]["metrics"]:
        raise ValueError("LLM reference aggregate metrics differ")
    require_llm_reference(result)
    expected_order = [row["chat_id"] for row in context["historical"]["records"]]
    if [row["chat_id"] for row in records] != expected_order:
        raise ValueError("LLM reference row order differs from v2")
    predictions = read_json(LLM_CV / "outer_predictions.json")
    if texts != predictions["primary"]:
        raise ValueError("LLM reference predictions differ")
    if [row["chat_id"] for row in records] != [row["chat_id"] for row in predictions["records"]]:
        raise ValueError("LLM reference prediction order differs")
    return {
        "records": records, "predictions": texts, "metrics": result,
        "thresholds": thresholds, "candidate_signatures": signatures,
    }


def stack_state(context, plan):
    state = freeze_state(context)
    state["llm_stack_source_sha256"] = {
        path: digest(path) for path in LLM_STACK_SOURCES
    }
    state["llm_rewrite_state"] = plan["state"]
    references = {
        "artifacts/llm_rewriting_cv/plan.json": digest(LLM_CV / "plan.json"),
        "artifacts/llm_rewriting_cv/report.json": digest(LLM_CV / "report.json"),
        "artifacts/llm_rewriting_cv/outer_predictions.json": digest(
            LLM_CV / "outer_predictions.json"),
        "artifacts/boosting/report.json": digest(BOOSTING / "report.json"),
    }
    for name in GENERATION_FILES:
        references[f"artifacts/llm_rewriting/{name}"] = digest(GENERATION / name)
    for fold in range(FOLDS):
        folder = LLM_CV / f"fold_{fold}"
        for name in (
            "score_vectors.json", "calibration_encoder_records.json",
            "evaluation_encoder_records.json", "calibration_primary_records.json",
            "evaluation_primary_records.json",
        ):
            references[f"artifacts/llm_rewriting_cv/fold_{fold}/{name}"] = digest(folder / name)
    state["llm_reference_sha256"] = references
    state["dependency_versions"] = environment_versions()
    return state


def check_stack_state(state, context, plan):
    if stack_state(context, plan) != state:
        raise ValueError("Frozen LLM stack input or source state changed")


def boosting_control():
    report = read_json(BOOSTING / "report.json")
    results = {
        config: {"metrics": value["metrics"], "eligible": value.get("eligible")}
        for config, value in report["results"].items() if config.endswith("_stacked")
    }
    return {
        "source": str(BOOSTING / "report.json"),
        "stacked_results": results,
        "note": "Descriptive control from the existing boosting run; old configs are not retrained.",
    }


def check_split_groups(parts, fit_data, tune_data):
    assert_partition(parts)
    fit_groups = {row["group"] for row in fit_data.rows}
    tune_groups = {row["group"] for row in tune_data.rows}
    calibration_groups = {row["group"] for row in parts["calibration"]}
    evaluation_groups = {row["group"] for row in parts["evaluation"]}
    if not fit_groups or not tune_groups:
        raise ValueError("Empty calibration booster split")
    if fit_groups & tune_groups:
        raise ValueError("Calibration booster split groups overlap")
    if fit_groups & evaluation_groups or tune_groups & evaluation_groups:
        raise ValueError("Booster and evaluation groups overlap")
    if fit_groups | tune_groups != calibration_groups:
        raise ValueError("Calibration booster split does not cover calibration groups")


def config_scope(config):
    if config in BOOSTER_CONFIGS:
        return {
            "kind": "booster",
            "fit": "outer calibration fit split only",
            "threshold": "outer calibration tune split only",
            "evaluation": "outer evaluation",
        }
    return {
        "kind": "mix",
        "alpha": next(alpha for alpha, name in ALPHA_CONFIGS.items() if name == config),
        "fit": "none; cached score mix",
        "threshold": "full outer calibration",
        "evaluation": "outer evaluation",
    }


def train_fold(context, cache, annotations, fold, output=OUTPUT):
    parts = outer_split(context["rows"], fold)
    assert_partition(parts)
    calibration = Encoded(parts["calibration"])
    evaluation = Encoded(parts["evaluation"])
    verify_spans(calibration)
    verify_spans(evaluation)
    if not calibration.candidates or not evaluation.candidates:
        raise ValueError("Outer fold has no candidates")
    scores = checked_scores(fold, calibration, evaluation, context["cache"][fold], cache[fold])
    fit_rows, tune_rows = split_calibration(parts["calibration"])
    fit_data = slice_data(calibration, fit_rows)
    tune_data = slice_data(calibration, tune_rows)
    if not fit_data.candidates or not tune_data.candidates:
        raise ValueError("Calibration split has no candidates")
    check_split_groups(parts, fit_data, tune_data)
    labels = candidate_labels(fit_data)
    if len(labels) != len(fit_data.candidates):
        raise ValueError("Training labels are not aligned with candidates")
    calibration_matrix = extended_matrix(
        calibration, scores["calibration_base"], scores["calibration_legacy"],
        scores["calibration_llm"], annotations)
    evaluation_matrix = extended_matrix(
        evaluation, scores["evaluation_base"], scores["evaluation_legacy"],
        scores["evaluation_llm"], annotations)
    if calibration_matrix.shape[1] != LLM_DIM or evaluation_matrix.shape[1] != LLM_DIM:
        raise ValueError("Extended feature width differs")
    fit_matrix = take_rows(calibration_matrix, calibration, fit_rows)
    tune_matrix = take_rows(calibration_matrix, calibration, tune_rows)
    evaluation_features = take_rows(
        evaluation_matrix, evaluation, range(len(evaluation.rows)))
    folder = Path(output) / f"fold_{fold}"
    folder.mkdir(parents=True, exist_ok=True)
    configs = {}
    score_vectors = {"mixes": {}, "boosters": {}}
    for alpha in ALPHAS:
        config = ALPHA_CONFIGS[alpha]
        calibration_mix, evaluation_mix, thresholds, records, texts = mix_results(
            calibration, evaluation, scores, alpha)
        configs[config] = {
            "records": records, "texts": texts, "scores": evaluation_mix,
            "thresholds": thresholds, "metrics": metrics(records, texts),
        }
        score_vectors["mixes"][config] = {
            "alpha": alpha, "calibration": calibration_mix,
            "evaluation": evaluation_mix, "thresholds": thresholds,
        }
    for model in BOOSTER_CONFIGS:
        estimator, threshold, evaluation_scores, records, texts = fit_config(
            model, fit_matrix, labels, tune_matrix, tune_data, evaluation_features, evaluation)
        tune_scores = score_estimator(estimator, tune_matrix)
        recovered = tune_thresholds(as_best(make_records(tune_data, tune_scores)))
        if recovered != threshold:
            raise ValueError("Recovered booster tune scores differ from fitted threshold")
        with open(folder / f"{model}.pkl", "wb") as stream:
            pickle.dump(estimator, stream)
        configs[model] = {
            "records": records, "texts": texts, "scores": evaluation_scores,
            "thresholds": threshold, "metrics": metrics(records, texts),
        }
        score_vectors["boosters"][model] = {
            "tune": tune_scores, "evaluation": evaluation_scores, "thresholds": threshold,
        }
    write_json(folder / "score_vectors.json", score_vectors)
    for config in CONFIGS:
        write_json(folder / f"{config}.json", {
            "thresholds": configs[config]["thresholds"],
            "metrics": configs[config]["metrics"],
            "records": configs[config]["records"],
            "texts": configs[config]["texts"],
            "scores": configs[config]["scores"],
            "scope": config_scope(config),
        })
    write_json(folder / "split.json", {
        "fit_rows": fit_rows, "tune_rows": tune_rows,
        "fit_candidate_indices": candidate_indices(calibration, fit_rows),
        "tune_candidate_indices": candidate_indices(calibration, tune_rows),
        "fit_groups_sha256": group_hash(fit_data.rows),
        "tune_groups_sha256": group_hash(tune_data.rows),
        "fit_group_count": len({row["group"] for row in fit_data.rows}),
        "tune_group_count": len({row["group"] for row in tune_data.rows}),
        "fit_candidates": len(fit_data.candidates),
        "fit_positive_candidates": int(labels.sum()),
        "tune_candidates": len(tune_data.candidates),
        "fit_labels": {
            "positive": int(labels.sum()), "negative": int(len(labels) - labels.sum()),
        },
        "calibration_candidate_signature": candidate_signature(calibration),
        "evaluation_candidate_signature": candidate_signature(evaluation),
    })
    entry = {
        "fold": fold,
        "rows": {name: len(parts[name]) for name in ("fit", "calibration", "evaluation")},
        "split_rows": {"fit": len(fit_data.rows), "tune": len(tune_data.rows)},
        "split_candidates": {
            "fit": len(fit_data.candidates), "tune": len(tune_data.candidates),
            "evaluation": len(evaluation.candidates),
        },
        "split_groups": {
            "fit": len({row["group"] for row in fit_data.rows}),
            "tune": len({row["group"] for row in tune_data.rows}),
        },
        "candidate_signatures": {
            "calibration": candidate_signature(calibration),
            "evaluation": candidate_signature(evaluation),
        },
        "thresholds": {config: configs[config]["thresholds"] for config in CONFIGS},
        "metrics": {config: configs[config]["metrics"] for config in CONFIGS},
        "scope": {config: config_scope(config) for config in CONFIGS},
    }
    write_json(folder / "fold.json", entry)
    write_json(folder / "fold_predictions.json", {
        "records": {config: configs[config]["records"] for config in CONFIGS},
        "texts": {config: configs[config]["texts"] for config in CONFIGS},
        "scores": {config: configs[config]["scores"] for config in CONFIGS},
    })
    return {"entry": entry, "configs": configs}


def summarize(historical, records_by_config, texts_by_config, llm_reference):
    expected_order = [row["chat_id"] for row in historical["records"]]
    results = {}
    passing = []
    for config in CONFIGS:
        records = records_by_config[config]
        texts = texts_by_config[config]
        if len(records) != len(texts):
            raise ValueError("Prediction and record counts differ")
        if [row["chat_id"] for row in records] != expected_order:
            raise ValueError("Pooled record order differs from v2")
        result = metrics(records, texts)
        interval = paired_interval(
            records, historical["predictions"], texts, CONFIDENCE, REPETITIONS)
        secondary = paired_interval(
            records, llm_reference["predictions"], texts, CONFIDENCE, REPETITIONS)
        macro_delta = result["macro_f1"] - historical["metrics"]["macro_f1"]
        eligible = interval["low"] > 0 and result["macro_f1"] > historical["metrics"]["macro_f1"]
        results[config] = {
            "metrics": result, "interval": interval, "secondary_interval": secondary,
            "macro_delta": macro_delta,
            "secondary_macro_delta": result["macro_f1"] - llm_reference["metrics"]["macro_f1"],
            "eligible": bool(eligible), "scope": config_scope(config),
        }
        if eligible:
            passing.append(config)
    winner = max(passing, key=lambda name: results[name]["metrics"]["macro_f1"]) if passing else None
    for config in CONFIGS:
        results[config]["selected"] = config == winner
    return {"results": results, "winner": winner, "eligible": passing}


def build_plan(context, historical, llm_reference, state, control):
    return {
        "protocol": "llm-stack-cv-v1",
        "phase": "cv_only",
        "folds": FOLDS,
        "seed": SEED,
        "split_salt": SPLIT_SALT,
        "alphas": list(ALPHAS),
        "alpha_configs": {name: alpha for alpha, name in ALPHA_CONFIGS.items()},
        "boosters": list(BOOSTER_CONFIGS),
        "configs": list(CONFIGS),
        "mix": "0.5*base + 0.5*((1-alpha)*legacy + alpha*llm)",
        "features": {
            "base": "artifacts/fusion/fold_*/score_vectors.json calibration_base/evaluation_base",
            "legacy": "artifacts/fusion/fold_*/score_vectors.json calibration_encoder/evaluation_encoder",
            "llm": "artifacts/llm_rewriting_cv/fold_*/score_vectors.json calibration_encoder/evaluation_encoder",
            "extra_keys": list(EXTRA_KEYS), "extra_dim": len(EXTRA_KEYS), "llm_dim": LLM_DIM,
            "tag_keys": list(TAG_KEYS),
        },
        "params": PARAMS,
        "confidence": CONFIDENCE,
        "repetitions": REPETITIONS,
        "gate": {
            "primary": "paired interval low > 0 and macro_f1 > v2",
            "v2_macro_f1": historical["metrics"]["macro_f1"],
        },
        "secondary_reference": {
            "macro_f1": LLM_REFERENCE_MACRO_F1,
            "role": "diagnostic only; declared before the run",
        },
        "historical_metrics": historical["metrics"],
        "llm_reference_metrics": llm_reference["metrics"],
        "candidate_signatures": llm_reference["candidate_signatures"],
        "control": control,
        "environment": environment_versions(),
        "state": state,
        "cleaning": context["cleaning"],
        "limitations": list(LIMITATIONS),
    }


def cv(output=OUTPUT):
    output = Path(output)
    prepare_output(output)
    started = time.monotonic()
    context = load_context()
    historical = historical_reproduction(context)
    if f"{historical['metrics']['macro_f1']:.10f}" != HISTORICAL_CV:
        raise ValueError("Historical v2 macro-F1 differs")
    reference_plan = read_json(LLM_CV / "plan.json")
    reference_report = read_json(LLM_CV / "report.json")
    check_llm_rewrite_state(reference_plan["state"], context)
    annotations = load_annotations(GENERATION, context["rows"])
    cache = load_llm_cache()
    llm_reference = verify_llm_reference(context, cache, reference_plan, reference_report)
    control = boosting_control()
    state = stack_state(context, reference_plan)
    plan = build_plan(context, historical, llm_reference, state, control)
    exclusive_write(output / "plan.json", plan)
    records_by_config = {config: [] for config in CONFIGS}
    texts_by_config = {config: [] for config in CONFIGS}
    scores_by_config = {config: [] for config in CONFIGS}
    folds = []
    for fold in range(FOLDS):
        result = train_fold(context, cache, annotations, fold, output)
        folds.append(result["entry"])
        for config in CONFIGS:
            records_by_config[config].extend(result["configs"][config]["records"])
            texts_by_config[config].extend(result["configs"][config]["texts"])
            scores_by_config[config].extend(result["configs"][config]["scores"])
        write_json(output / "progress.json", {"completed_folds": fold + 1, "fold": fold})
        print(json.dumps({"fold": fold, "metrics": result["entry"]["metrics"]}), flush=True)
    check_stack_state(state, context, reference_plan)
    check_llm_rewrite_state(reference_plan["state"], context)
    summary = summarize(historical, records_by_config, texts_by_config, llm_reference)
    exclusive_write(output / "outer_predictions.json", {
        "order": [row["chat_id"] for row in historical["records"]],
        "records": records_by_config,
        "texts": texts_by_config,
        "scores": scores_by_config,
        "historical": historical["predictions"],
        "llm_reference": llm_reference["predictions"],
    })
    report = {
        "plan": plan,
        "historical": {
            "metrics": historical["metrics"], "predictions": historical["predictions"],
        },
        "llm_reference": {
            "metrics": llm_reference["metrics"], "predictions": llm_reference["predictions"],
            "thresholds": llm_reference["thresholds"],
        },
        "folds": folds,
        "results": summary["results"],
        "winner": summary["winner"],
        "eligible": summary["eligible"],
        "control": control,
        "limitations": list(LIMITATIONS),
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    exclusive_write(output / "report.json", report)
    check_stack_state(state, context, reference_plan)
    print(json.dumps({
        "winner": summary["winner"], "eligible": summary["eligible"],
        "results": summary["results"], "elapsed_seconds": report["elapsed_seconds"],
    }), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args(argv)
    cv(args.output)


if __name__ == "__main__":
    main()
