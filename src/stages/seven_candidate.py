import csv
from pathlib import Path

import torch

from baseline import Encoded, load_rows
from bge_final import answer_diff
from boosting_trial import candidate_signature, read_json
from chain_final import verify_test_scores, write_answer
from decision_trial import decision_texts
from llm_final import check_identity
from llm_final_annotations import load_external_annotations
from refusal import make_records
from round2 import digest, metrics
from seven_final import ROOT, SIX, final, passed
from sixth_candidate import OLD, OUT as PRIOR, validation
from sweep_audit import replay
from timeline_trial import exclusive_write
from v5_final import checked, require
from validate_submission import validate


OUT = Path("artifacts/submission_v7_union")
COUNTS = dict(Goods=(318, 331, 300), Realty=(161, 164, 148),
              Services=(52, 64, 45), Transport=(685, 681, 639))


def bounds(rows, before, after):
    low = high = 0
    changes = {}
    for v, (t, p, c) in COUNTS.items():
        pairs = [(x, y) for r, x, y in zip(rows, before, after, strict=True) if r["vertical"] == v]
        require(sum(x != "NONE" for x, _ in pairs) == p and
                all(x == "NONE" or y != "NONE" for x, y in pairs), "Reference mismatch")
        added = sum(x == "NONE" and y != x for x, y in pairs)
        switched = sum(x != "NONE" and y != x for x, y in pairs)
        changes[v] = dict(added=added, switched=switched)
        low += max(0, c - switched) / (2 * (t + p + added))
        high += min(t, p + added, c + added + switched) / (2 * (t + p + added))
    return dict(changes=changes, lower=low, upper=high)


def main():
    torch.set_num_threads(4)
    validation()
    report = read_json(ROOT / "val_gpu.json")
    val = checked(ROOT / "val_gpu_predictions.json", report["predictions"])
    gold = load_rows("val.csv")
    m = metrics(gold, val["texts"])
    replay(gold, dict(val, metrics=m))
    require(report["passed"] and m == report["metrics"] and report["code"] == digest("seven_final.py")
            and passed(m, read_json(SIX / "val.json")["metrics"]), "Rejected on validation")
    audit = checked(PRIOR / "audit.json", "4d2c6f5a994644334b9e28eaa382907f073ffcd1d46143608937574a41aef238")
    prior = checked(PRIOR / "scores.json", audit["scores_sha256"])
    require(digest(PRIOR / "answer.csv") == audit["answer_sha256"] and
            digest("test.csv") == "65e360217585efa520e1ac7959b6d2a3fab107ea40c38950f76c11f5089b3d4c",
            "Original data drift")
    rows, tags = load_external_annotations("test")
    data = Encoded(rows)
    raw = verify_test_scores(data, rows)
    v5 = checked(OLD / "scores.json", "0d1ad6f3e2631548663ef188455d62d6abca5cb3e92b96c0f8bebfac2a96714c")
    raw.update(order=v5["order"], llm=v5["bge"], candidate_signature=candidate_signature(data))
    result = final(rows, tags, raw, prior)
    require(all(result[k] == val[k] for k in ("cuts", "tune_body", "tune_probabilities")),
            "Calibration drift")
    avg = result["average"]
    alt = decision_texts(make_records(data, avg["body"]), avg["probabilities"], result["cuts"])
    texts = [x if y == "NONE" else y for x, y in zip(prior["texts"], alt, strict=True)]
    frame = make_records(data, result["body"])
    check_identity(rows, data, frame, texts)
    require(texts == result["texts"] and texts != prior["texts"], "Duplicate or decision drift")
    path = OUT / "answer.csv"
    scores = OUT / "scores.json"
    if not OUT.exists():
        OUT.mkdir()
        exclusive_write(scores, result)
        write_answer(path, frame, texts)
    require(read_json(scores) == result, "Inference drift")
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        require(next(reader) == ["chat_id", "target_price"] and
                list(reader) == [[r["chat_id"], t] for r, t in zip(rows, texts, strict=True)], "CSV drift")
    evidence = dict(validation=validate("test.csv", path), diff=answer_diff(PRIOR / "answer.csv", path),
                    bounds=bounds(rows, prior["texts"], texts), answer_sha256=digest(path),
                    scores_sha256=digest(scores), manual_attempt=7, platform_upload_performed=False)
    if (OUT / "candidate_report.json").exists():
        require(read_json(OUT / "candidate_report.json") == evidence, "Audit drift")
        exclusive_write(OUT / "audit.json", dict(evidence, verified=True))
    else:
        exclusive_write(OUT / "candidate_report.json", evidence)
    print(evidence)


if __name__ == "__main__":
    main()
