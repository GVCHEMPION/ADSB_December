import argparse
import csv
import gc
import math
from pathlib import Path

import torch

import chain_final
import llm_final
import llm_final_annotations
import bge_trial
from bge_setup import sha256_file
from baseline import Encoded, load_rows
from boosting_trial import (
    candidate_signature, check_scores, load_context, read_json, score_estimator,
)
from decision_trial import decision_texts
from fusion_trial import check_alignment
from llm_rewriting import source_sha256
from llm_stack import LLM_DIM, matrix as llm_matrix
from refusal import make_records, reject_scores
from round2 import digest, metrics
from timeline_trial import exclusive_write, validation_passed
from validate_submission import validate


OUTPUT = Path("artifacts/bge_m3_final")
CANDIDATE = Path("artifacts/submission_v4_bge_candidate")
V4 = Path("artifacts/chain_final")
V4_CANDIDATE = Path("artifacts/submission_v4_candidate")
ANNOTATIONS = Path("artifacts/llm_final_annotations")
OLD_ANSWER_DIRS = (
    Path("artifacts/submission_v1"), Path("artifacts/submission_v2"),
    Path("artifacts/submission_v3_candidate"), Path("artifacts/submission_v4_candidate"),
)
BGE_CV = Path("artifacts/bge_m3/cv")
ROOT_ANSWER = Path("answer.csv")
PROTOCOL = "bge-m3-final-release-v1"
VARIANT = "bge_m3_chain_final"
WINNER = "catboost"
V4_FLOOR = 0.8452558064824605
MAX_CATEGORY_DROP = 0.02
VAL_ROWS = 3621
VAL_CANDIDATES = 5146
TEST_ROWS = 3349
TEST_CANDIDATES = 5118
ENCODER_FILES = (
    "ranker.pt", "encoder_training.json", "encoder_fit.json", "encoder_tune.json",
)
MODEL_FILES = chain_final.MODEL_FILES
SUBMISSION_FILES = chain_final.SUBMISSION_FILES


def fitter():
    import bge_final_fit
    return bge_final_fit


def fit(output=OUTPUT):
    return fitter().fit(Path(output))


def require_fit_report(output=OUTPUT):
    return fitter().require_fit_report(Path(output))


def check_fit_state(state, context):
    return fitter().check_state(state, context)


def load_ranker(output, device):
    return fitter().load_ranker(Path(output), device)


def val_gate(result, prior):
    return validation_passed(
        result, prior, floor=V4_FLOOR, max_drop=MAX_CATEGORY_DROP)


def require_cv_passed():
    report = read_json(BGE_CV / "report.json")
    if report.get("complete") is not True or report.get("passed") is not True:
        raise ValueError("BGE CV report did not pass")
    if report.get("winner") != bge_trial.VARIANT:
        raise ValueError("BGE CV report winner differs")
    audit = read_json(BGE_CV / "audit.json")
    if not isinstance(audit, dict):
        raise ValueError("BGE CV audit is missing")
    return {
        "report_sha256": digest(BGE_CV / "report.json"),
        "audit_sha256": digest(BGE_CV / "audit.json"),
    }


def check_fit_bindings(output, report):
    output = Path(output)
    models = report.get("model_sha256")
    if not isinstance(models, dict) or set(models) != set(MODEL_FILES):
        raise ValueError("BGE final downstream model hash set differs")
    encoder = report.get("encoder_sha256")
    if not isinstance(encoder, dict) or set(encoder) != set(ENCODER_FILES):
        raise ValueError("BGE final encoder hash set differs")
    for name, sha in models.items():
        if digest(output / name) != sha:
            raise ValueError("BGE final downstream model changed")
    for name, sha in encoder.items():
        if sha256_file(output / name) != sha:
            raise ValueError("BGE final encoder artifact changed")


def require_fit_audit(output, report):
    output = Path(output)
    audit = read_json(output / "fit_audit.json")
    if not isinstance(audit, dict) or audit.get("verified") is not True:
        raise ValueError("BGE final fit audit did not pass")
    if audit.get("fit_report_sha256") != digest(output / "fit_report.json"):
        raise ValueError("BGE final fit audit report hash differs")
    if audit.get("models_checked") != 15:
        raise ValueError("BGE final fit audit model count differs")
    try:
        deviation = float(audit.get("encoder_max_abs"))
    except (TypeError, ValueError):
        raise ValueError("BGE final fit audit encoder deviation is missing") from None
    if not math.isfinite(deviation) or not 0.0 <= deviation <= 1e-6:
        raise ValueError("BGE final fit audit encoder deviation exceeds the limit")
    if audit.get("val_evaluated") is not False:
        raise ValueError("BGE final fit audit already evaluated validation")
    if audit.get("test_predictions_generated") is not False:
        raise ValueError("BGE final fit audit already generated test predictions")
    return audit


def protected_answer_hashes():
    result = {}
    if not ROOT_ANSWER.is_file():
        raise ValueError("root answer file is missing")
    result[ROOT_ANSWER.as_posix()] = digest(ROOT_ANSWER)
    for folder in OLD_ANSWER_DIRS:
        folder = Path(folder)
        if not folder.is_dir():
            raise ValueError(f"old answer folder is missing: {folder}")
        files = sorted(path for path in folder.rglob("*") if path.is_file())
        if not files:
            raise ValueError(f"old answer folder is empty: {folder}")
        for path in files:
            result[path.as_posix()] = digest(path)
    return result


def prepare_val(output=OUTPUT):
    output = Path(output)
    if (output / "val_started.json").exists():
        raise ValueError("BGE final validation already started")


def prepare_submission(candidate=CANDIDATE):
    resolved = Path(candidate).resolve()
    old = [Path(folder).resolve() for folder in OLD_ANSWER_DIRS]
    exact = {Path(".").resolve(), Path("answer.csv").resolve(), *old}
    if resolved in exact or any(folder in resolved.parents for folder in old):
        raise ValueError("BGE final candidate path is forbidden")
    if resolved != Path(CANDIDATE).resolve():
        raise ValueError("BGE final candidate path must be the fixed new v4 path")
    if resolved.exists() and any(resolved.iterdir()):
        raise ValueError("BGE final candidate already started")
    resolved.mkdir(parents=True, exist_ok=True)


def require_val_passed(output, fit_report):
    output = Path(output)
    report = read_json(output / "val_report.json")
    if (report.get("protocol") != PROTOCOL or report.get("phase") != "val_evaluated"
            or report.get("selected") != WINNER):
        raise ValueError("BGE final validation report differs")
    if report.get("passed") is not True:
        raise ValueError("BGE final validation did not pass")
    if report.get("thresholds") != fit_report.get("thresholds"):
        raise ValueError("BGE final validation thresholds differ from fit")
    if report.get("model_sha256") != fit_report.get("model_sha256"):
        raise ValueError("BGE final validation models differ from fit")
    if report.get("encoder_sha256") != fit_report.get("encoder_sha256"):
        raise ValueError("BGE final validation encoder differs from fit")
    if report.get("state_sha256") != chain_final.digest_map(fit_report.get("state")):
        raise ValueError("BGE final validation fit state differs")
    if report.get("fit_report_sha256") != digest(output / "fit_report.json"):
        raise ValueError("BGE final validation fit report hash differs")
    if report.get("fit_audit_sha256") != digest(output / "fit_audit.json"):
        raise ValueError("BGE final validation fit audit hash differs")
    if report.get("val_started_sha256") != digest(output / "val_started.json"):
        raise ValueError("BGE final validation start hash differs")
    if report.get("predictions_sha256") != digest(output / "val_predictions.json"):
        raise ValueError("BGE final validation predictions differ")
    if report.get("val_input_sha256") != digest("val.csv"):
        raise ValueError("BGE final validation input differs")
    if report.get("annotation_sha256") != llm_final.annotation_hashes(ANNOTATIONS / "val"):
        raise ValueError("BGE final validation annotations differ")
    if report.get("protected_answer_sha256") != protected_answer_hashes():
        raise ValueError("BGE final protected old answers changed")
    return report


def build_val_marker(output, fit_report):
    output = Path(output)
    return {
        "protocol": PROTOCOL, "phase": "val_started",
        "fit_plan_sha256": digest(output / "fit_plan.json"),
        "fit_report_sha256": digest(output / "fit_report.json"),
        "fit_audit_sha256": digest(output / "fit_audit.json"),
        "state_sha256": chain_final.digest_map(fit_report["state"]),
        "model_sha256": fit_report["model_sha256"],
        "encoder_sha256": fit_report["encoder_sha256"],
        "thresholds": fit_report["thresholds"],
        "val_input_sha256": digest("val.csv"),
        "annotation_sha256": llm_final.annotation_hashes(ANNOTATIONS / "val"),
        "protected_answer_sha256": protected_answer_hashes(),
    }


def frozen_val_vectors(rows, sparse, reference):
    payload = read_json(chain_final.LLM_FINAL / "val_predictions.json")
    if set(payload) != {
            "phase", "order", "texts", "scores", "base", "legacy", "llm", "thresholds",
            "source_sha256", "annotation_sha256"}:
        raise ValueError("BGE final frozen validation vector keys differ")
    if payload.get("phase") != "val_candidate_frozen":
        raise ValueError("BGE final frozen validation phase differs")
    if payload["order"] != [row["chat_id"] for row in rows]:
        raise ValueError("BGE final frozen validation order differs")
    if payload["source_sha256"] != [
            [row["chat_id"], source_sha256(row)] for row in rows]:
        raise ValueError("BGE final frozen validation source differs")
    if payload["annotation_sha256"] != llm_final.annotation_hashes(
            chain_final.ANNOTATIONS / "val"):
        raise ValueError("BGE final frozen validation annotation differs")
    if payload["thresholds"] != reference["thresholds"]:
        raise ValueError("BGE final frozen validation thresholds differ")
    return {
        "base": check_scores(payload["base"], len(sparse.candidates), "validation base"),
        "legacy": check_scores(
            payload["legacy"], len(sparse.candidates), "validation legacy"),
    }


def answer_diff(old_path, new_path):
    def load(path):
        with open(path, encoding="utf-8-sig", newline="") as stream:
            return {row["chat_id"]: row["target_price"] for row in csv.DictReader(stream)}

    old = load(old_path)
    new = load(new_path)
    if set(old) != set(new):
        raise ValueError("BGE final candidate identifiers differ from old v4")
    return {
        "rows": len(old),
        "changed": sum(old[key] != new[key] for key in old),
        "to_none": sum(old[key] != "NONE" and new[key] == "NONE" for key in old),
        "from_none": sum(old[key] == "NONE" and new[key] != "NONE" for key in old),
    }


def val(output=OUTPUT):
    output = Path(output)
    prepare_val(output)
    fit_report, _ = require_fit_report(output)
    require_cv_passed()
    check_fit_bindings(output, fit_report)
    require_fit_audit(output, fit_report)
    marker = build_val_marker(output, fit_report)
    exclusive_write(output / "val_started.json", marker)
    context = load_context()
    check_fit_state(fit_report["state"], context)
    rows, annotations = llm_final_annotations.load_external_annotations("val")
    sparse = Encoded(rows)
    if len(rows) != VAL_ROWS or len(sparse.candidates) != VAL_CANDIDATES:
        raise ValueError("BGE final validation counts differ")
    _, _, v3_val = chain_final.require_v3(context)
    raw = frozen_val_vectors(rows, sparse, v3_val)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = load_ranker(output, device)
    tokenized = bge_trial.encode_split(rows, tokenizer, annotations)
    check_alignment(sparse, tokenized)
    llm = bge_trial.encoder_predict(model, tokenized, device)
    features = chain_final.llm_matrix(sparse, raw["base"], raw["legacy"], llm, annotations)
    if features.shape != (len(sparse.candidates), LLM_DIM):
        raise ValueError("BGE final validation feature width differs")
    models = chain_final.load_models(output, fit_report)
    body_scores = score_estimator(models["body_full.pkl"], features)
    records = make_records(sparse, body_scores)
    probabilities = reject_scores(models["head_full.pt"], records)
    texts = decision_texts(records, probabilities, fit_report["thresholds"])
    del model, tokenizer, tokenized, models
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    check_fit_state(fit_report["state"], context)
    exclusive_write(output / "val_predictions.json", {
        "phase": "val_candidate_frozen",
        "order": [record["chat_id"] for record in records],
        "texts": texts, "base": raw["base"], "legacy": raw["legacy"], "llm": llm,
        "catboost": body_scores, "probabilities": probabilities,
        "thresholds": fit_report["thresholds"],
        "source_sha256": [[row["chat_id"], source_sha256(row)] for row in rows],
        "annotation_sha256": llm_final.annotation_hashes(ANNOTATIONS / "val"),
        "candidate_signature": candidate_signature(sparse),
        "fit_report_sha256": digest(output / "fit_report.json"),
        "fit_audit_sha256": digest(output / "fit_audit.json"),
        "val_started_sha256": digest(output / "val_started.json"),
        "model_sha256": fit_report["model_sha256"],
        "encoder_sha256": fit_report["encoder_sha256"],
    })
    gold = load_rows("val.csv")
    llm_final.check_join(rows, gold)
    gold_sparse = Encoded(gold)
    check_alignment(gold_sparse, sparse)
    chain_final.verify_val_scores(gold_sparse, rows, v3_val)
    gold_records = make_records(gold_sparse, body_scores)
    if [record["chat_id"] for record in gold_records] != [
            record["chat_id"] for record in records]:
        raise ValueError("BGE final validation gold order differs")
    result = metrics(gold_records, texts)
    prior_report = read_json(V4 / "val_report.json")
    passed = val_gate(result, prior_report["metrics"])
    if protected_answer_hashes() != marker["protected_answer_sha256"]:
        raise ValueError("BGE final protected old answers changed during validation")
    report = {
        "protocol": PROTOCOL, "phase": "val_evaluated", "complete": True,
        "selected": WINNER, "variant": VARIANT, "passed": bool(passed),
        "metrics": result, "prior_metrics": prior_report["metrics"],
        "prior_thresholds": prior_report.get("thresholds"),
        "floor": V4_FLOOR, "max_category_drop": MAX_CATEGORY_DROP,
        "thresholds": fit_report["thresholds"],
        "fit_plan_sha256": digest(output / "fit_plan.json"),
        "fit_report_sha256": digest(output / "fit_report.json"),
        "fit_audit_sha256": digest(output / "fit_audit.json"),
        "state_sha256": chain_final.digest_map(fit_report["state"]),
        "val_started_sha256": digest(output / "val_started.json"),
        "predictions_sha256": digest(output / "val_predictions.json"),
        "model_sha256": fit_report["model_sha256"],
        "encoder_sha256": fit_report["encoder_sha256"],
        "val_input_sha256": digest("val.csv"),
        "annotation_sha256": llm_final.annotation_hashes(ANNOTATIONS / "val"),
        "row_source_sha256": [[row["chat_id"], source_sha256(row)] for row in rows],
        "protected_answer_sha256": marker["protected_answer_sha256"],
        "counts": {"rows": len(rows), "candidates": len(sparse.candidates)},
        "scope": "exactly one validation evaluation; frozen fit; no tuning; no test",
    }
    check_fit_state(fit_report["state"], context)
    exclusive_write(output / "val_report.json", report)
    print(f"val_passed={report['passed']} macro_f1={result['macro_f1']:.6f}")
    return report


def submission(output=OUTPUT):
    output = Path(output)
    fit_report, _ = require_fit_report(output)
    require_cv_passed()
    check_fit_bindings(output, fit_report)
    require_fit_audit(output, fit_report)
    val_report = require_val_passed(output, fit_report)
    protected_before = protected_answer_hashes()
    if val_report["protected_answer_sha256"] != protected_before:
        raise ValueError("BGE final protected old answers changed after validation")
    prepare_submission(CANDIDATE)
    context = load_context()
    check_fit_state(fit_report["state"], context)
    rows, annotations = llm_final_annotations.load_external_annotations("test")
    sparse = Encoded(rows)
    if len(rows) != TEST_ROWS or len(sparse.candidates) != TEST_CANDIDATES:
        raise ValueError("BGE final test counts differ")
    raw = chain_final.verify_test_scores(sparse, rows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = load_ranker(output, device)
    tokenized = bge_trial.encode_split(rows, tokenizer, annotations)
    check_alignment(sparse, tokenized)
    llm = bge_trial.encoder_predict(model, tokenized, device)
    features = chain_final.llm_matrix(sparse, raw["base"], raw["legacy"], llm, annotations)
    if features.shape != (len(sparse.candidates), LLM_DIM):
        raise ValueError("BGE final test feature width differs")
    models = chain_final.load_models(output, fit_report)
    body_scores = score_estimator(models["body_full.pkl"], features)
    records = make_records(sparse, body_scores)
    probabilities = reject_scores(models["head_full.pt"], records)
    texts = decision_texts(records, probabilities, fit_report["thresholds"])
    llm_final.check_identity(rows, sparse, records, texts)
    del model, tokenizer, tokenized, models
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    answer = CANDIDATE / "answer.csv"
    chain_final.write_answer(answer, records, texts)
    validation = validate("test.csv", answer)
    exclusive_write(CANDIDATE / "scores.json", {
        "order": [row["chat_id"] for row in rows],
        "base": raw["base"], "legacy": raw["legacy"], "llm": llm,
        "catboost": body_scores, "probabilities": probabilities,
        "thresholds": fit_report["thresholds"],
        "candidate_signature": candidate_signature(sparse),
    })
    exclusive_write(CANDIDATE / "records.json", records)
    exclusive_write(CANDIDATE / "predictions.json", {
        "order": [row["chat_id"] for row in rows], "texts": texts,
        "source_sha256": [[row["chat_id"], source_sha256(row)] for row in rows],
    })
    protected_after = protected_answer_hashes()
    if protected_after != protected_before:
        raise ValueError("BGE final protected old answers changed during submission")
    check_fit_state(fit_report["state"], context)
    old_answer = V4_CANDIDATE / "answer.csv"
    report = {
        "protocol": PROTOCOL, "phase": "submission_candidate", "complete": True,
        "selected": WINNER, "variant": VARIANT,
        "new_candidate_variant": VARIANT,
        "candidate": str(CANDIDATE), "supersedes": str(V4_CANDIDATE),
        "answer_sha256": digest(answer), "validation": validation,
        "counts": {"rows": len(rows), "candidates": len(sparse.candidates)},
        "val_report_sha256": digest(output / "val_report.json"),
        "val_started_sha256": digest(output / "val_started.json"),
        "val_predictions_sha256": digest(output / "val_predictions.json"),
        "fit_plan_sha256": digest(output / "fit_plan.json"),
        "fit_report_sha256": digest(output / "fit_report.json"),
        "fit_audit_sha256": digest(output / "fit_audit.json"),
        "fit_state_sha256": chain_final.digest_map(fit_report["state"]),
        "model_sha256": fit_report["model_sha256"],
        "encoder_sha256": fit_report["encoder_sha256"],
        "thresholds": fit_report["thresholds"],
        "source_sha256": fit_report["state"].get("source_sha256"),
        "row_source_sha256": [[row["chat_id"], source_sha256(row)] for row in rows],
        "annotation_sha256": llm_final.annotation_hashes(ANNOTATIONS / "test"),
        "test_input_sha256": digest("test.csv"),
        "scores_sha256": digest(CANDIDATE / "scores.json"),
        "records_sha256": digest(CANDIDATE / "records.json"),
        "predictions_sha256": digest(CANDIDATE / "predictions.json"),
        "protected_answer_sha256": protected_before,
        "old_v4_answer_sha256": protected_before.get(old_answer.as_posix()),
        "old_v4_candidate_report_sha256": protected_before.get(
            (V4_CANDIDATE / "candidate_report.json").as_posix()),
        "answer_diff": answer_diff(old_answer, answer),
        "uploaded": False, "platform_upload_performed": False,
        "manual_attempt": 4, "manual_upload_required": True,
        "scope": "local candidate only; no upload; old v4 candidate immutable",
    }
    exclusive_write(CANDIDATE / "candidate_report.json", report)
    check_fit_state(fit_report["state"], context)
    print(f"candidate={CANDIDATE} attempt=4 manual_upload_required=true uploaded=false")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("fit", "val", "submission"))
    parser.add_argument("--output", default=str(OUTPUT))
    args = parser.parse_args(argv)
    if args.command == "fit":
        fit(args.output)
    elif args.command == "val":
        val(args.output)
    else:
        submission(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
