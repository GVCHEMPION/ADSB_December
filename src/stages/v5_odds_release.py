import torch

import bge_final as frozen
import bge_trial
import chain_final
import llm_final_annotations
from baseline import Encoded
from boosting_trial import candidate_signature, read_json, score_estimator
from decision_trial import decision_texts
from fusion_trial import check_alignment
from refusal import make_records, reject_scores
from round2 import digest
from timeline_trial import exclusive_write
from v5_final import BGE, OLD, checked, prior, require, require_pass
from v5_odds import CSV, OUT, combine, verified
from validate_submission import validate


def release_gate():
    fit = verified()
    audit = read_json(OUT / "val_audit.json")
    report = checked(OUT / "val_report.json", audit["val_report_sha256"])
    require_pass(report, audit, prior()["metrics"])
    marker = checked(OUT / "val_started.json", report["marker_sha256"])
    require(report["winner"] == audit["winner"] == fit["winner"] == "odds"
            and marker["fit_report_sha256"] == digest(OUT / "fit_report.json")
            and marker["fit_audit_sha256"] == digest(OUT / "fit_audit.json")
            and report["predictions_sha256"] == digest(OUT / "val_predictions.json"),
            "Missing validated odds predictions")
    require(not CSV.exists(), "Release already started")
    return fit


def predict(data, annotations, fit):
    base = chain_final.verify_test_scores(data, data.rows)
    device = torch.device("cuda")
    tokenizer, encoder = frozen.load_ranker(BGE, device)
    tokens = bge_trial.encode_split(data.rows, tokenizer, annotations)
    check_alignment(data, tokens)
    scores = bge_trial.encoder_predict(encoder, tokens, device)
    features = chain_final.llm_matrix(data, base["base"], base["legacy"], scores, annotations)
    models = chain_final.load_models(BGE, fit)
    body = score_estimator(models["body_full.pkl"], features)
    probs = reject_scores(models["head_full.pt"], make_records(data, body))
    return {"order": [r["chat_id"] for r in data.rows], "bge": scores,
            "catboost": body, "probabilities": probs}


def main():
    torch.set_num_threads(4)
    binding = release_gate()
    old = checked(OLD / "candidate_report.json",
                  "5946f3469f75948cfbfe84f91e326cd839399ca878f5b840e430bff91a67f6ca")
    require(old["test_input_sha256"] == digest("test.csv"), "Test data changed")
    raw = checked(OLD / "scores.json", old["scores_sha256"])
    pred = checked(OLD / "predictions.json", old["predictions_sha256"])
    rows, annotations = llm_final_annotations.load_external_annotations("test")
    data = Encoded(rows)
    require(len(rows) == frozen.TEST_ROWS and len(data.candidates) == frozen.TEST_CANDIDATES,
            "Test dimensions differ")
    require(raw["order"] == pred["order"] == [r["chat_id"] for r in rows]
            and raw["candidate_signature"] == candidate_signature(data), "Test order differs")
    records = make_records(data, raw["catboost"])
    require(decision_texts(records, raw["probabilities"], binding["v4"]) == pred["texts"],
            "v4 prediction replay failed")
    fit, _ = frozen.require_fit_report(BGE)
    require(fit["thresholds"] == binding["bge"], "BGE thresholds changed")
    CSV.mkdir(exist_ok=False)
    scores = predict(data, annotations, fit)
    exclusive_write(CSV / "scores.json", scores)
    records, texts = combine(data, raw["catboost"], scores["catboost"],
                             raw["probabilities"], scores["probabilities"], binding)
    require(texts != pred["texts"], "Duplicate v4")
    answer = CSV / "answer.csv"
    chain_final.write_answer(answer, records, texts)
    validation = validate("test.csv", answer)
    diff = frozen.answer_diff(OLD / "answer.csv", answer)
    require(diff["changed"] > 0 and verified() == binding, "Release inputs changed")
    report = {"winner": "odds", "validation": validation, "diff": diff,
              "answer_sha256": digest(answer), "scores_sha256": digest(CSV / "scores.json"),
              "val_audit_sha256": digest(OUT / "val_audit.json"),
              "manual_attempt": 5, "platform_upload_performed": False}
    exclusive_write(CSV / "candidate_report.json", report)
    print(report)


if __name__ == "__main__":
    main()
