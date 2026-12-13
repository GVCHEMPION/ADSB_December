import numpy as np
import torch

from boosting_trial import candidate_indices, read_json, slice_data
from multi_encoder import NAMES, fold, pool
from refusal import make_records
from reserve_common import VERTICALS
from round2 import digest, metrics
from service_roles import evaluate
from sweep_body import matrices, run_body
from sweep_trial import OUT, inputs, origin, save_fold
from v5_final import require


def partition(data, vertical):
    rows = [i for i, r in enumerate(data.rows) if r["vertical"] == vertical]
    return slice_data(data, rows), rows, candidate_indices(data, rows)


def experts(cal, ev, x, y):
    result = dict(oof=[None] * len(cal.candidates), body=[None] * len(ev.candidates),
                  row_probabilities=[None] * len(cal.rows), probabilities=[None] * len(ev.rows),
                  texts=[None] * len(ev.rows), thresholds={})
    for v in VERTICALS:
        train, a, left = partition(cal, v)
        test, b, right = partition(ev, v)
        fit = run_body(train, test, x[left], y[right])
        for field, indices in (("oof", left), ("body", right), ("row_probabilities", a),
                               ("probabilities", b), ("texts", b)):
            for idx, value in zip(indices, fit[field], strict=True):
                result[field][idx] = value
        result["thresholds"][v] = fit["thresholds"][v]
    require(all(None not in values for values in result.values()), "Missing expert output")
    result["records"] = make_records(ev, result["body"])
    result["metrics"] = metrics(ev.rows, result["texts"])
    return result


def main():
    torch.set_num_threads(2)
    rows, tags = inputs()
    folder = OUT / "vertical_stack"
    source = OUT / "multi_5_stack"
    proof = read_json(source / "decision_audit.json")
    folder.mkdir(exist_ok=False)
    truth, old = [], []
    for i in range(5):
        cal, ev, left, right, hashes = fold(rows, i, NAMES[:4])
        src = source / f"fold_{i}.json"
        ref = read_json(src)
        require(proof["verified"] and proof["hashes"][i] == digest(src) and
                ref["metadata"]["sources"] == hashes, "Stack source drift")
        x, y = matrices(i, cal, ev, pool(left), pool(right), tags)
        result = experts(cal, ev, np.column_stack((x, *left, origin(cal))).astype(np.float32),
                         np.column_stack((y, *right, origin(ev))).astype(np.float32))
        save_fold(folder, i, cal, ev, result, {"source": digest(src)})
        truth.extend(ev.rows)
        old.extend(ref["texts"])
    evaluate(folder, rows, truth, old, source)


if __name__ == "__main__":
    main()
