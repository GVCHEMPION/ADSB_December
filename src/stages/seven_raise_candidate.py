import csv
from pathlib import Path

from baseline import Encoded, load_rows
from bge_final import answer_diff
from boosting_trial import read_json
from chain_final import write_answer
from llm_final import check_identity, check_join
from llm_final_annotations import load_external_annotations
from round2 import digest, metrics, paired_interval
from seven_candidate import OUT as UNION, PRIOR, bounds
from seven_final import ROOT, SIX, passed
from seven_overlay import overlay
from sixth_candidate import validation
from sweep_trial import OUT, protected
from timeline_trial import exclusive_write
from v5_final import checked, require
from validate_submission import validate


DEST = Path("artifacts/submission_v7_raise")


def apply(split, a, b):
    rows, _ = load_external_annotations(split)
    require(a["order"] == b["order"] == [r["chat_id"] for r in rows], "Order drift")
    texts = overlay(rows, a, b)
    check_identity(rows, Encoded(rows), rows, texts)
    return rows, texts


def gate():
    validation()
    cv = read_json(OUT / "seven_overlay.json")
    require(cv["passed"] and cv["code"] == digest("seven_overlay.py")
            and cv["rule"] == digest("seven_raise.py"), "CV drift")
    val = checked(ROOT / "val_gpu.json", "2d1db110097b814d43a07c8fca9d638475552cf70d755a4f9a58aab1645499c8")
    a = read_json(SIX / "val.json")
    b = checked(ROOT / "val_gpu_predictions.json", val["predictions"])
    rows, texts = apply("val", a, b)
    gold = load_rows("val.csv")
    check_join(rows, gold)
    m = metrics(gold, texts)
    require(passed(m, a["metrics"]) and passed(m, val["metrics"]), "Rejected on val")
    grouped = [dict(r, target=g["target"]) for r, g in zip(rows, gold, strict=True)]
    return dict(metrics=m, vs_v6=paired_interval(grouped, a["texts"], texts),
                vs_union=paired_interval(grouped, b["texts"], texts), cv=digest(OUT / "seven_overlay.json"))


def source(folder, sha):
    audit = checked(folder / "audit.json", sha)
    require(audit["verified"] and digest(folder / "answer.csv") == audit["answer_sha256"], "Audit drift")
    return checked(folder / "scores.json", audit["scores_sha256"])


def main():
    val = gate()
    require(digest("test.csv") == "65e360217585efa520e1ac7959b6d2a3fab107ea40c38950f76c11f5089b3d4c",
            "Test input changed")
    a = source(PRIOR, "4d2c6f5a994644334b9e28eaa382907f073ffcd1d46143608937574a41aef238")
    b = source(UNION, "84733e9fa0da6b13623e49bdb29c1b236e05ff4969c64dbe2ae37b8c3846f69c")
    rows, texts = apply("test", a, b)
    path = DEST / "answer.csv"
    audit = DEST.exists()
    if not audit:
        DEST.mkdir()
        write_answer(path, rows, texts)
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        require(next(reader) == ["chat_id", "target_price"] and
                list(reader) == [[r["chat_id"], x] for r, x in zip(rows, texts, strict=True)], "CSV drift")
    report = dict(val=val, validation=validate("test.csv", path), answer_sha256=digest(path),
                  vs_v6=answer_diff(PRIOR / "answer.csv", path), vs_union=answer_diff(UNION / "answer.csv", path),
                  bounds=bounds(rows, a["texts"], texts), manual_attempt=7, platform_upload_performed=False)
    protected()
    if audit:
        require(read_json(DEST / "candidate_report.json") == report, "Replay mismatch")
        exclusive_write(DEST / "audit.json", dict(report, verified=True))
    else:
        exclusive_write(DEST / "candidate_report.json", report)
    print(report)


if __name__ == "__main__":
    main()
