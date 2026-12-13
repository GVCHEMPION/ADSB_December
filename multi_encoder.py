import argparse
import math

import numpy as np
import torch

from bge_signal_trial import ROOT, side
from boosting_trial import check_scores, read_json
from chain_crossfit import chain_thresholds
from decision_trial import decision_texts
from refusal import _logit, make_records
from round2 import digest, metrics, outer_split
from sweep_audit import audit
from sweep_body import matrices, run_body
from sweep_trial import OUT, V5, finish, inputs, origin, save_fold
from v5_final import require


NAMES = ("kasya", "kasya_aux", "ru_base", "rosberta", "frida")


def pool(columns, logit=False):
    size = len(columns[0])
    for column in columns:
        check_scores(column, size, "encoder")
    if logit:
        return [1 / (1 + math.exp(-sum(map(_logit, group)) / len(group)))
                for group in zip(*columns, strict=True)]
    return [sum(group) / len(group) for group in zip(*columns, strict=True)]


def direct(cal, ev, a, b):
    train = make_records(cal, a)
    test = make_records(ev, b)
    probs = [r["score"] for r in train]
    thresholds = chain_thresholds(train, probs)
    scores = [r["score"] for r in test]
    texts = decision_texts(test, scores, thresholds)
    return dict(records=test, body=b, oof=a, probabilities=scores, row_probabilities=probs,
                thresholds=thresholds, texts=texts, metrics=metrics(ev.rows, texts))


def fold(rows, i, names):
    parts = outer_split(rows, i)
    path = ROOT / f"fold_{i}"
    cal, a, _ = side(path, "calibration", parts["calibration"])
    ev, b, _ = side(path, "evaluation", parts["evaluation"])
    left, right = [a], [b]
    hashes = {}
    for name in names:
        folder = OUT / name
        proof = read_json(folder / "decision_audit.json")
        src = folder / f"fold_{i}.json"
        hashes[name] = digest(src)
        require(proof["verified"] and proof["full"] and proof["hashes"][i] == hashes[name],
                "Incomplete or stale source")
        data = read_json(src)
        require(data["metadata"]["seed"] == 2841 + i and
                [r["chat_id"] for r in data["records"]] == [r["chat_id"] for r in ev.rows],
                "Fold alignment changed")
        u, v = data["encoder_scores"]
        left.append(u)
        right.append(v)
    return cal, ev, left, right, hashes


def run(count):
    torch.set_num_threads(3)
    rows, tags = inputs()
    control = read_json(V5 / "folds.json")
    splits = [fold(rows, i, NAMES[:count - 1]) for i in range(5)]
    for kind in ("mean", "logit", "stack"):
        folder = OUT / f"multi_{count}_{kind}"
        folder.mkdir(exist_ok=False)
        for i, (cal, ev, left, right, hashes) in enumerate(splits):
            a, b = [pool(x, kind == "logit") for x in (left, right)]
            if kind == "stack":
                x, y = matrices(i, cal, ev, a, b, tags)
                x = np.column_stack((x, *left, origin(cal))).astype(np.float32)
                y = np.column_stack((y, *right, origin(ev))).astype(np.float32)
                result = run_body(cal, ev, x, y)
            else:
                result = direct(cal, ev, a, b)
            save_fold(folder, i, cal, ev, result, {"sources": hashes, "rule": kind})
        goal = finish(folder, rows)
        audit(folder, rows, control)
        if goal:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("count", type=int, choices=(4, 5, 6))
    run(parser.parse_args().count)
