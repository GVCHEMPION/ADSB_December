from itertools import groupby

from bge_signal_trial import ROOT, side
from boosting_trial import check_scores, read_json
from decision_trial import decision_texts
from refusal import make_records
from reserve_common import VERTICALS
from round2 import digest, metrics, outer_split, paired_interval
from sweep_audit import audit
from sweep_trial import OUT, V5, finish, save_fold, train_rows
from v5_final import require


def expected_cutoff(records, scores):
    check_scores(scores, len(records), "OOF confidence")
    thresholds = {}
    for v in VERTICALS:
        positives = sum(r["target"] != "NONE" for r in records if r["vertical"] == v)
        values = sorted((p for r, p in zip(records, scores, strict=True)
                         if r["vertical"] == v and r["text"] != "NONE"), reverse=True)
        best, threshold, total, n = 0, 1.1, 0, 0
        for p, tied in groupby(values):
            count = len(list(tied))
            n += count
            total += count * p
            expected = 2 * total / (positives + n)
            if expected > best:
                best, threshold = expected, p
        thresholds[v] = threshold
    return thresholds


def main():
    rows = train_rows()
    source = OUT / "multi_4_stack"
    proof = read_json(source / "decision_audit.json")
    folder = OUT / "expected_f1"
    folder.mkdir(exist_ok=False)
    truth, old, new = [], [], []
    for i in range(5):
        src = source / f"fold_{i}.json"
        require(proof["verified"] and proof["full"] and proof["hashes"][i] == digest(src), "Source drift")
        result = read_json(src)
        parts = outer_split(rows, i)
        path = ROOT / f"fold_{i}"
        cal, _, _ = side(path, "calibration", parts["calibration"])
        ev, _, _ = side(path, "evaluation", parts["evaluation"])
        truth.extend(ev.rows)
        old.extend(result["texts"])
        cut = expected_cutoff(make_records(cal, result["oof"]), result["row_probabilities"])
        texts = decision_texts(result["records"], result["probabilities"], cut)
        result.update(texts=texts, thresholds=cut, metrics=metrics(ev.rows, texts))
        new.extend(texts)
        save_fold(folder, i, cal, ev, result, {"source": digest(src)})
    finish(folder, rows)
    audit(folder, rows, read_json(V5 / "folds.json"))
    print("vs stack", paired_interval(truth, old, new))


if __name__ == "__main__":
    main()
