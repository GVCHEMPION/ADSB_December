import csv
from pathlib import Path

from baseline import Encoded, load_rows
from bge_final import answer_diff
from boosting_trial import read_json
from chain_final import write_answer
from llm_final import check_identity
from round2 import digest, metrics, outer_split, paired_interval
from seven_candidate import COUNTS
from seven_eval import BASE, eligible, verified
from seven_final import passed
from seven_fit import WINNER
from seven_overlay import overlay
from seven_raise_candidate import DEST, PRIOR, ROOT, SIX, UNION, apply, gate, source
from seven_risk import decisions
from sweep_trial import train_rows
from timeline_trial import exclusive_write
from v5_final import require
from validate_submission import validate


OUT = Path("artifacts/submission_v7_risk")


def combine(rows, base, ref):
    d = decisions(rows, base, ref)
    return [e if x != "NONE" else c for x, e, c in zip(ref, d["echo4"], d["counter"], strict=True)]


def checks():
    rows = train_rows()
    truth, old, pred, prior = [], [], [], []
    wins = 0
    for i in range(5):
        ev = outer_split(rows, i)["evaluation"]
        a = verified(BASE, i)
        ref = overlay(ev, a, verified(WINNER, i))
        new = combine(ev, a, ref)
        truth.extend(ev)
        old.extend(a["texts"])
        prior.extend(ref)
        pred.extend(new)
        wins += metrics(ev, new)["macro_f1"] > a["metrics"]["macro_f1"]
    m = metrics(truth, pred)
    ci = paired_interval(truth, old, pred, repetitions=100000)
    require(eligible(m, metrics(truth, old), ci["low"], wins), "Rejected on train")
    val = gate()
    a = read_json(SIX / "val.json")
    rows, ref = apply("val", a, read_json(ROOT / "val_gpu_predictions.json"))
    new = combine(rows, a, ref)
    require(new == ref and passed(metrics(load_rows("val.csv"), new), a["metrics"]), "Rejected on val")
    return dict(metrics=m, wins=wins, interval=ci, vs_raise=paired_interval(truth, prior, pred), val=val)


def main():
    report = checks()
    a = source(PRIOR, "4d2c6f5a994644334b9e28eaa382907f073ffcd1d46143608937574a41aef238")
    b = source(UNION, "84733e9fa0da6b13623e49bdb29c1b236e05ff4969c64dbe2ae37b8c3846f69c")
    rows, ref = apply("test", a, b)
    texts = combine(rows, a, ref)
    check_identity(rows, Encoded(rows), rows, texts)
    require(digest(DEST / "answer.csv") == read_json(DEST / "audit.json")["answer_sha256"], "Raise drift")
    upper = 0
    for v, (t, p, c) in COUNTS.items():
        pairs = [(x, y) for r, x, y in zip(rows, a["texts"], texts, strict=True) if r["vertical"] == v]
        n = sum(y != "NONE" for x, y in pairs)
        upper += min(t, n, c + sum(y != "NONE" and x != y for x, y in pairs)) / (2 * (n + t))
    audit = OUT.exists()
    path = OUT / "answer.csv"
    if not audit:
        OUT.mkdir()
        write_answer(path, rows, texts)
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        require(next(reader) == ["chat_id", "target_price"] and
                list(reader) == [[r["chat_id"], x] for r, x in zip(rows, texts, strict=True)], "CSV drift")
    report.update(validation=validate("test.csv", path), answer_sha256=digest(path),
                  diff=answer_diff(PRIOR / "answer.csv", path), upper=upper, manual_attempt=7,
                  platform_upload_performed=False, code=digest(__file__), rule=digest("seven_risk.py"))
    if audit:
        require(read_json(OUT / "candidate_report.json") == report, "Replay mismatch")
        exclusive_write(OUT / "audit.json", dict(report, verified=True))
    else:
        exclusive_write(OUT / "candidate_report.json", report)
    print(report["validation"], report["diff"], upper, report["interval"])


if __name__ == "__main__":
    main()
