import numpy as np
import torch

from boosting_trial import candidate_labels, fit_predict, make_estimator
from cb_crossfit import crossfit_oof, row_folds
from chain_crossfit import SEED as CHAIN_SEED, chain_fold
from decision_trial import decision_texts
from multi_encoder import NAMES, fold, pool
from refusal import N_FEATURES, _features, make_records
from round2 import digest, metrics
from seven_eval import BASE, summarize, verified
from seven_gpu import ROOT
from seven_stack import hidden, verify
from sweep_body import matrices
from sweep_trial import OUT, inputs, origin, save_fold
from v5_final import require


HEADS = ("catboost", "lightgbm")


class TreeHead:
    def __init__(self, model):
        self.model = model


def fit_tree(records, seed=731, name="catboost"):
    train = [record for record in records if record["text"] != "NONE"]
    if not train:
        raise ValueError("no training records")
    labels = np.asarray([float(r.get("target") == r["text"] and r.get("target") != "NONE")
                         for r in train])
    if labels.sum() in (0.0, float(len(train))):
        raise ValueError("training records need both classes")
    x = np.asarray([_features(r) for r in train])
    require(x.shape[1] == N_FEATURES, "Unexpected rejection features")
    model = make_estimator(name)
    model.fit(x, labels)
    return TreeHead(model)


def scorer(head, records):
    result = []
    for record in records:
        if record["text"] == "NONE":
            result.append(0.0)
            continue
        value = float(head.model.predict_proba(np.asarray([_features(record)]))[:, 1][0])
        require(0.0 <= value <= 1.0, "Invalid tree head probability")
        result.append(value)
    return result


def body(cal, ev, x, y, name):
    holdouts = row_folds(cal.rows)
    oof, _ = crossfit_oof(x, candidate_labels(cal), cal, holdouts, model="catboost")
    chain = chain_fold(cal, x, oof, holdouts, seed=CHAIN_SEED, model="catboost",
                       head_fitter=lambda records, seed: fit_tree(records, seed, name),
                       scorer=scorer)
    _, ev_body = fit_predict("catboost", x, candidate_labels(cal), y)
    records = make_records(ev, ev_body)
    probabilities = scorer(chain["full_head"], records)
    return dict(records=records, body=ev_body, probabilities=probabilities, oof=oof,
                row_probabilities=chain["row_probabilities"], thresholds=chain["thresholds"],
                texts=decision_texts(records, probabilities, chain["thresholds"]))


def main():
    torch.set_num_threads(2)
    rows, tags = inputs()
    folders = [OUT / f"seven_head_{name}" for name in HEADS]
    for folder in folders:
        folder.mkdir(exist_ok=False)
    for i in range(5):
        cal, ev, scores, right_scores, hashes = fold(rows, i, NAMES[:4])
        left, right = scores[:4], right_scores[:4]
        x, y = matrices(i, cal, ev, pool(left), pool(right), tags)
        x = np.column_stack((x, *left, origin(cal))).astype(np.float32)
        y = np.column_stack((y, *right, origin(ev))).astype(np.float32)
        blocks = hidden(i, cal, ev, tags, left, right, hashes)
        for name, folder in zip(HEADS, folders, strict=True):
            result = body(cal, ev, x, y, name)
            oof, probs = verify(cal, ev, blocks, left, right, result)
            texts = decision_texts(result["records"], probs, result["thresholds"])
            saved = dict(result, row_probabilities=oof, probabilities=probs, texts=texts,
                         metrics=metrics(ev.rows, texts))
            require(decision_texts(saved["records"], probs, saved["thresholds"]) == saved["texts"],
                    "Decision drift")
            save_fold(folder, i, cal, ev, saved,
                      dict(v6=digest(BASE / f"fold_{i}.json"), head=name, sources=hashes,
                           vectors=digest(ROOT / f"vectors_{i}.json")))
    for folder in folders:
        summarize(folder, rows)


if __name__ == "__main__":
    main()
