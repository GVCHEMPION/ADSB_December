import argparse
import csv
from pathlib import Path

import torch

from baseline import Encoded, load_rows
from bge_final import answer_diff
from boosting_trial import candidate_signature, read_json
from chain_final import verify_test_scores, write_answer
from decision_trial import decision_texts
from llm_final import check_identity, check_join
from llm_final_annotations import load_external_annotations
from refusal import make_records
from round2 import digest
from sixth_check import ROOT, V5, gate, infer, inputs_checked, train
from sweep_audit import replay
from sweep_trial import protected
from timeline_trial import exclusive_write
from v5_final import checked, require
from validate_submission import validate


OLD = Path("artifacts/submission_v5_ensemble")
OUT = Path("artifacts/submission_v6_verify_all")


def validation():
    protected()
    marker = dict(fit=digest(ROOT / "fit.json"), state=inputs_checked())
    require(marker == read_json(ROOT / "fit_audit.json") == read_json(ROOT / "val_started.json"),
            "Training audit drift")
    val = checked(ROOT / "val.json", "9578cca2dcd15fcb6dd52668e5eb6f8bc54c0b3aaad3e22b606cfb5b1ec40ac5")
    frozen = checked(ROOT / "val_predictions.json", val["predictions_sha256"])
    prior = checked(V5 / "val_report.json", "3684213421c9dbc88c31ea85c9e1da1f030b8a8ad1d8f8810f9a44e5ea29ed1c")
    require(digest("val.csv") == "19d424038a373db9539ddcbbd61371c309a034bc66d46dbd2610403ff60823e6",
            "Validation data changed")
    rows, _ = load_external_annotations("val")
    gold = load_rows("val.csv")
    check_join(rows, gold)
    require(all(val[k] == v for k, v in frozen.items()) and val["fit"] == marker["fit"] and
            val["order"] == [r["chat_id"] for r in rows], "Validation drift")
    replay(gold, val)
    require(val["passed"] and gate(val["metrics"], prior["metrics"]), "Rejected on validation")


def predict():
    validation()
    require(digest("test.csv") == "65e360217585efa520e1ac7959b6d2a3fab107ea40c38950f76c11f5089b3d4c",
            "Test input changed")
    rows, tags = load_external_annotations("test")
    data = Encoded(rows)
    require(len(rows) == 3349 and len(data.candidates) == 5118, "Unexpected test dimensions")
    raw = verify_test_scores(data, rows)
    v4 = checked("artifacts/submission_v4_candidate/scores.json",
                 "e0ad6320caa6d4698e4f0478fac811d3286fe0bb4df01f672fe41f48cfc3eff2")
    v5 = checked(OLD / "scores.json", "0d1ad6f3e2631548663ef188455d62d6abca5cb3e92b96c0f8bebfac2a96714c")
    require(v4["order"] == v5["order"] == [r["chat_id"] for r in rows] and
            all(v4[k] == raw[k] for k in ("base", "legacy")), "Historical scores changed")
    raw.update(order=v5["order"], llm=v5["bge"], candidate_signature=candidate_signature(data))
    report, trained = train()
    require(report == read_json(ROOT / "fit.json"), "Training replay differs")
    result = infer(trained, report["thresholds"], data, tags, raw)
    records = make_records(data, result["body"])
    require(decision_texts(records, result["probabilities"], report["thresholds"]) == result["texts"],
            "Decision replay differs")
    check_identity(rows, data, records, result["texts"])
    protected()
    return result, records


def main(audit):
    torch.set_num_threads(4)
    require(OUT.exists() == audit, "Unexpected submission directory state")
    result, records = predict()
    path = OUT / "answer.csv"
    scores = OUT / "scores.json"
    if not audit:
        OUT.mkdir(exist_ok=False)
        exclusive_write(scores, result)
        write_answer(path, records, result["texts"])
    require(read_json(scores) == result, "GPU replay differs")
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        require(next(reader) == ["chat_id", "target_price"] and
                list(reader) == [[i, t] for i, t in zip(result["order"], result["texts"], strict=True)],
                "CSV differs from predictions")
    report = dict(validation=validate("test.csv", path), diff=answer_diff(OLD / "answer.csv", path),
                  answer_sha256=digest(path), scores_sha256=digest(scores), val_sha256=digest(ROOT / "val.json"),
                  manual_attempt=6, platform_upload_performed=False)
    require(report["diff"]["changed"] > 0, "Duplicate of v5")
    if audit:
        require(report == read_json(OUT / "candidate_report.json"), "Candidate report differs")
        exclusive_write(OUT / "audit.json", dict(report, verified=True, candidates=len(result["body"])))
    else:
        exclusive_write(OUT / "candidate_report.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    main(parser.parse_args().audit)
