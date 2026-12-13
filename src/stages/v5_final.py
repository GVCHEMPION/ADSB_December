import argparse
from pathlib import Path

import torch

import bge_final as frozen
import bge_trial
import chain_final
import llm_final
import llm_final_annotations
from baseline import Encoded, clean_train, load_rows, partition
from bge_signal_trial import Head, ROOT
from boosting_trial import candidate_indices, candidate_signature, read_json, verify_spans
from cb_crossfit import row_folds
from chain_crossfit import check_holdout_partition
from decision_trial import decision_texts
from fusion_trial import check_alignment
from llm_rewriting import source_sha256
from price_pair import N_PAIR, fit_pair, pair_probabilities, pair_records, pair_training
from refusal import make_records
from round2 import digest, metrics
from timeline_trial import exclusive_write
from validate_submission import validate


OUT = Path("artifacts/v5_final")
CSV = Path("artifacts/submission_v5_candidate")
OLD = frozen.V4_CANDIDATE
V4 = frozen.V4
BGE = frozen.OUTPUT
SCREEN = Path("artifacts/v5_screen")
SOURCES = ("v5-final-plan.md", "v5_final.py", "v5_screen.py", "price_pair.py",
           "bge_signal_trial.py", "cheap_heads.py", "refusal.py", "baseline.py",
           "candidates.py", "bge_final_fit.py", "bge_trial.py", "chain_final.py")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def checked(path, expected):
    require(digest(path) == expected, f"Changed input: {path}")
    return read_json(path)


def state():
    screen = checked(SCREEN / "report.json",
                     "6d583dc393535c214fbe7c058924797498ea20bf50454eae9949da1a3d642158")
    stability = checked(SCREEN / "stability.json",
                        "95fd6980f25e5f156ee73a088355419d3bf14f30ea4b16501334f64b22b264fc")
    require(screen["top2"]["passed"] and stability["passed"], "Missing CV pass")
    old = read_json("artifacts/bge_final_setup/answer_hashes_before_final.json")
    require(len(old) == 7 and all(digest(p) == h for p, h in old.items()), "Prior answers changed")
    require(digest(OLD / "answer.csv") == "983a1e6c123c5212251b49e6710aefb912a0507802e914c28281aa09ff279562",
            "Submitted v4 changed")
    return {"sources": {p: digest(p) for p in SOURCES}, "answers": old}


def fit():
    binding = state()
    require(not OUT.exists() and not CSV.exists(), "Already started")
    v4 = checked(V4 / "fit_report.json",
                 "761167162d9ef8b2efc396c28d1b4c521f93541cda031b53d32780ad27c8a60a")
    bge = checked(BGE / "fit_report.json",
                  "4d5848411764fac15c5fe0ad6cb4dff0059cc75c465b43ab4d4107e37e1d883b")
    audit = read_json(V4 / "fit_audit.json")
    require(audit["fit_report_sha256"] == digest(V4 / "fit_report.json")
            and audit["all_oof_scores_exact_after_reload"] and audit["all_group_boundaries_verified"],
            "Missing v4 OOF audit")
    frozen.require_fit_audit(BGE, bge)
    raw = checked(V4 / "fit_data.json", v4["artifact_sha256"]["fit_data.json"])
    enc = checked(BGE / "encoder_tune.json", bge["encoder_sha256"]["encoder_tune.json"])
    trained = checked(BGE / "encoder_fit.json", bge["encoder_sha256"]["encoder_fit.json"])
    require(digest("train.csv") == "5a6312e4e1d2df940e194647ea6775b120170caf9e820641b8490e01b34e3d70",
            "Train changed")
    groups = {g for i in range(5) for g in read_json(ROOT / f"fold_{i}/evaluation.json")["groups"]}
    cleaned, _ = clean_train(load_rows("train.csv"))
    rows = partition([r for r in cleaned if r["group"] in groups])["tune"]
    data = Encoded(rows)
    verify_spans(data)
    require((len(rows), len(data.candidates)) == (2979, 4814), "Tune dimensions differ")
    require(not set(trained["groups"]).intersection(r["group"] for r in rows), "Tune leakage")
    require(raw["order"] == enc["order"] == [r["chat_id"] for r in rows], "Tune order differs")
    require(raw["candidate_signature"] == enc["candidate_signature"] == candidate_signature(data),
            "Tune candidates differ")
    check_holdout_partition(data, raw["holdout_rows"])
    require(raw["holdout_rows"] == row_folds(rows), "OOF groups differ")
    require(raw["holdout_candidates"] == [candidate_indices(data, h) for h in raw["holdout_rows"]],
            "OOF candidate order differs")
    require(not set(trained["rows"]).intersection(raw["order"]), "Train and tune ids overlap")
    records = pair_records(data, raw["body_oof"], enc["llm"])
    _, labels = pair_training(records)
    head = fit_pair(records, seed=731)
    OUT.mkdir(exist_ok=False)
    with (OUT / "pair.pt").open("xb") as stream:
        torch.save(head.state_dict(), stream)
    exclusive_write(OUT / "fit_report.json", {
        "state": binding, "pair_sha256": digest(OUT / "pair.pt"), "pairs": len(labels),
        "first_correct": int(sum(labels)), "seed": 731, "tune_signature": candidate_signature(data)})


def load_head():
    fit_report = read_json(OUT / "fit_report.json")
    audit = read_json(OUT / "fit_audit.json")
    require(fit_report["state"] == state() and audit["verified"] is True and audit["phase"] == "fit"
            and audit["pair_sha256"] == fit_report["pair_sha256"] == digest(OUT / "pair.pt"),
            "Unverified pair head")
    head = Head(N_PAIR)
    head.load_state_dict(torch.load(OUT / "pair.pt", map_location="cpu", weights_only=True))
    return head.eval()


def apply(head, data, body, bge, original):
    verify_spans(data)
    pairs = pair_records(data, body, bge)
    active = []
    for i, (row, old) in enumerate(zip(pairs, original, strict=True)):
        require(old in ("NONE", row["text"]), "v4 price differs from BODY")
        if old != "NONE" and row["second"] != "NONE":
            active.append(i)
    texts = list(original)
    if active:
        probs = pair_probabilities(head, [pairs[i] for i in active])
        for i, p in zip(active, probs, strict=True):
            if p < 0.5:
                texts[i] = pairs[i]["second"]
    llm_final.check_identity(data.rows, data, pairs, texts)
    return texts


def prior():
    return checked(V4 / "val_report.json",
                   "170ba9092ecda49e108e919292225a851ce5001f4b87d7ff71b2819571f85c46")


def val():
    head = load_head()
    require(not CSV.exists(), "Candidate already exists")
    require(digest("val.csv") == "19d424038a373db9539ddcbbd61371c309a034bc66d46dbd2610403ff60823e6",
            "Validation data changed")
    ref = prior()
    bge = checked(BGE / "val_report.json",
                  "1bdb80389717fc9798b4787e82e66f10026539760b5f751d1a86d8b6a25aeca7")
    exclusive_write(OUT / "val_started.json", {"pair_sha256": digest(OUT / "pair.pt"),
                                              "fit_audit_sha256": digest(OUT / "fit_audit.json")})
    raw = checked(V4 / "val_predictions.json", ref["predictions_sha256"])
    enc = checked(BGE / "val_predictions.json", bge["predictions_sha256"])
    rows = llm_final_annotations.load_external_rows("val")
    data = Encoded(rows)
    require(len(rows) == frozen.VAL_ROWS and len(data.candidates) == frozen.VAL_CANDIDATES,
            "Val dimensions differ")
    require(raw["order"] == enc["order"] == [r["chat_id"] for r in rows], "Val order differs")
    require(raw["source_sha256"] == enc["source_sha256"] ==
            [[r["chat_id"], source_sha256(r)] for r in rows], "Val source differs")
    require(enc["candidate_signature"] == candidate_signature(data), "Val candidates differ")
    texts = apply(head, data, raw["scores"], enc["llm"], raw["texts"])
    exclusive_write(OUT / "val_predictions.json", {"order": raw["order"], "texts": texts})
    gold = load_rows("val.csv")
    llm_final.check_join(rows, gold)
    require(metrics(gold, raw["texts"]) == ref["metrics"], "Val reference differs")
    result = metrics(gold, texts)
    report = {"metrics": result, "passed": frozen.val_gate(result, ref["metrics"]),
              "pair_sha256": digest(OUT / "pair.pt"), "marker_sha256": digest(OUT / "val_started.json"),
              "predictions_sha256": digest(OUT / "val_predictions.json"),
              "changes": sum(a != b for a, b in zip(raw["texts"], texts, strict=True))}
    exclusive_write(OUT / "val_report.json", report)
    print(report)


def require_pass(report, audit, reference):
    require(report["passed"] is True and frozen.val_gate(report["metrics"], reference)
            and audit["phase"] == "val" and audit["verified"] is True and audit["passed"] is True,
            "No audited v5 val pass")


def test():
    head = load_head()
    audit = read_json(OUT / "val_audit.json")
    report = checked(OUT / "val_report.json", audit["val_report_sha256"])
    require_pass(report, audit, prior()["metrics"])
    marker = checked(OUT / "val_started.json", report["marker_sha256"])
    require(marker["fit_audit_sha256"] == digest(OUT / "fit_audit.json")
            and audit["pair_sha256"] == report["pair_sha256"] == marker["pair_sha256"] ==
            digest(OUT / "pair.pt") and report["predictions_sha256"] == digest(OUT / "val_predictions.json"),
            "Broken val binding")
    require(not CSV.exists(), "Submission already started")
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
    require(decision_texts(records, raw["probabilities"], raw["thresholds"]) == pred["texts"],
            "v4 predictions differ")
    checked(BGE / "fit_report.json", "4d5848411764fac15c5fe0ad6cb4dff0059cc75c465b43ab4d4107e37e1d883b")
    frozen.require_fit_report(BGE)
    device = torch.device("cuda")
    tokenizer, model = frozen.load_ranker(BGE, device)
    encoded = bge_trial.encode_split(rows, tokenizer, annotations)
    check_alignment(data, encoded)
    CSV.mkdir(exist_ok=False)
    bge = bge_trial.encoder_predict(model, encoded, device)
    exclusive_write(CSV / "scores.json", {"order": raw["order"], "bge": bge})
    texts = apply(head, data, raw["catboost"], bge, pred["texts"])
    require(texts != pred["texts"], "Duplicate of v4")
    chain_final.write_answer(CSV / "answer.csv", records, texts)
    validation = validate("test.csv", CSV / "answer.csv")
    diff = frozen.answer_diff(OLD / "answer.csv", CSV / "answer.csv")
    require(diff["changed"] > 0 and not diff["to_none"] and not diff["from_none"], "Invalid changes")
    require(state() == read_json(OUT / "fit_report.json")["state"], "Protected files changed")
    exclusive_write(CSV / "candidate_report.json", {
        "validation": validation, "diff": diff, "answer_sha256": digest(CSV / "answer.csv"),
        "scores_sha256": digest(CSV / "scores.json"), "val_audit_sha256": digest(OUT / "val_audit.json"),
        "pair_sha256": digest(OUT / "pair.pt"), "manual_attempt": 5, "platform_upload_performed": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("fit", "val", "test"))
    torch.set_num_threads(4)
    {"fit": fit, "val": val, "test": test}[parser.parse_args().phase]()
