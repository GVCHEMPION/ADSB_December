import argparse
from pathlib import Path

import torch

import bge_final as frozen
import chain_final
import llm_final
import llm_final_annotations
from baseline import Encoded
from boosting_trial import candidate_signature, read_json, verify_spans
from llm_rewriting import source_sha256
from round2 import digest, metrics
from timeline_trial import exclusive_write
from v5_final import BGE, V4, checked, prior, require, state
from v5_pool import OUT, odds, pooled, select


CSV = Path("artifacts/submission_v5_ensemble")


def binding():
    report = checked(OUT / "report.json", "eecf824781d414dc83bf8904ae3f4534783b154494361084451937d7b0b3694f")
    require(select(report) == report["winner"] == "odds", "Missing odds pass")
    require(digest(OUT / "folds.json") == "f6e0d3e3cc328de6fa1c89096779f150f33e7beca95111274ba0ce7f0ddce574",
            "CV predictions changed")
    v4 = checked(V4 / "fit_report.json", "761167162d9ef8b2efc396c28d1b4c521f93541cda031b53d32780ad27c8a60a")
    bge = checked(BGE / "fit_report.json", "4d5848411764fac15c5fe0ad6cb4dff0059cc75c465b43ab4d4107e37e1d883b")
    return {"winner": "odds", "thresholds": None, "v4": v4["thresholds"], "bge": bge["thresholds"],
            "cv_sha256": digest(OUT / "report.json"), "state": state(),
            "sources": {p: digest(p) for p in ("v5_odds.py", "v5_pool.py", "bge_final.py")}}


def fit():
    require(not CSV.exists(), "Output exists")
    report = binding()
    chain_final.require_fit_report(V4)
    bge, _ = frozen.require_fit_report(BGE)
    frozen.require_fit_audit(BGE, bge)
    exclusive_write(OUT / "fit_report.json", report)


def verified():
    fit_report = read_json(OUT / "fit_report.json")
    audit = read_json(OUT / "fit_audit.json")
    require(fit_report == binding() and audit["phase"] == "fit" and audit["verified"] is True
            and audit["winner"] == "odds" and audit["fit_report_sha256"] == digest(OUT / "fit_report.json"),
            "Missing verified frozen ensemble")
    return fit_report


def combine(data, body, other, left, right, binding):
    verify_spans(data)
    records = pooled(data, body, other)
    texts = odds(records, left, right, binding["v4"], binding["bge"])
    llm_final.check_identity(data.rows, data, records, texts)
    return records, texts


def val():
    fit_report = verified()
    ref = prior()
    bge = checked(BGE / "val_report.json",
                  "1bdb80389717fc9798b4787e82e66f10026539760b5f751d1a86d8b6a25aeca7")
    require(not CSV.exists() and digest("val.csv") == bge["val_input_sha256"], "Val input changed")
    exclusive_write(OUT / "val_started.json", {"fit_report_sha256": digest(OUT / "fit_report.json"),
                                              "fit_audit_sha256": digest(OUT / "fit_audit.json")})
    a = checked(V4 / "val_predictions.json", ref["predictions_sha256"])
    b = checked(BGE / "val_predictions.json", bge["predictions_sha256"])
    rows = llm_final_annotations.load_external_rows("val")
    data = Encoded(rows)
    require(a["order"] == b["order"] == [r["chat_id"] for r in rows], "Val order differs")
    require(a["source_sha256"] == b["source_sha256"] ==
            [[r["chat_id"], source_sha256(r)] for r in rows], "Val sources differ")
    require(b["candidate_signature"] == candidate_signature(data), "Val candidates differ")
    require(a["thresholds"] == fit_report["v4"] and b["thresholds"] == fit_report["bge"],
            "Thresholds differ")
    _, texts = combine(data, a["scores"], b["catboost"], a["probabilities"], b["probabilities"], fit_report)
    exclusive_write(OUT / "val_predictions.json", {"order": a["order"], "texts": texts})
    from baseline import load_rows
    gold = load_rows("val.csv")
    llm_final.check_join(rows, gold)
    require(metrics(gold, a["texts"]) == ref["metrics"], "Val control differs")
    result = metrics(gold, texts)
    report = {"winner": "odds", "metrics": result, "passed": frozen.val_gate(result, ref["metrics"]),
              "marker_sha256": digest(OUT / "val_started.json"),
              "predictions_sha256": digest(OUT / "val_predictions.json"),
              "changes": sum(x != y for x, y in zip(a["texts"], texts, strict=True))}
    exclusive_write(OUT / "val_report.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("fit", "val"))
    torch.set_num_threads(4)
    {"fit": fit, "val": val}[parser.parse_args().phase]()
