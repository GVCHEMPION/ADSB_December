import argparse

import numpy as np
import torch

from baseline import Encoded
from bge_trial import encode_split, encoder_predict, matrix_digest
from boosting_trial import candidate_labels, candidate_signature, fit_predict, read_json, score_estimator
from cb_crossfit import crossfit_oof, row_folds
from chain_crossfit import chain_fold, chain_thresholds
from decision_trial import decision_texts
from fusion_trial import check_alignment
from llm_final_annotations import load_external_annotations
from llm_stack import matrix
from multi_encoder import pool
from refusal import make_records, reject_scores
from reserve_common import VERTICALS, metric_line
from round2 import digest, metrics
from service_verify import blend, predict, vectors
from sixth_fit import BGE, MODELS, ROOT, binding, context, reload
from sweep_gpu import clear
from sweep_trial import V5, origin, protected
from timeline_trial import exclusive_write
from v5_final import checked, require


def gate(m, ref):
    return (m["macro_f1"] > ref["macro_f1"] and
            all(m[v]["f1"] >= ref[v]["f1"] - 0.02 for v in VERTICALS))


def inputs_checked():
    proof = read_json(ROOT / "encoder_audit.json")
    require(proof["verified"] and checked(ROOT / "plan.json", proof["plan"]) == binding(),
            "Encoder audit drift")
    for key in MODELS:
        checked(ROOT / f"{key}.json", proof["reports"][key])
    return {str(p): digest(p) for p in (ROOT / "encoder_audit.json", "sixth_check.py",
            "sweep_trial.py", "chain_crossfit.py", "llm_stack.py", "cb_crossfit.py", "refusal.py")}


def features(data, tags, raw, cols):
    require(raw["order"] == [r["chat_id"] for r in data.rows] and
            raw["candidate_signature"] == candidate_signature(data), "Score order differs")
    x = matrix(data, raw["base"], raw["legacy"], pool(cols), tags)
    x = np.column_stack((x, *cols, origin(data))).astype(np.float32)
    require(x.shape == (len(data.candidates), 138) and np.isfinite(x).all(), "Bad stack features")
    return x


def checks(cal, ev, x, y, labels):
    a = np.full(len(x), np.nan)
    b = np.full(len(y), np.nan)
    for v in VERTICALS:
        u, w = predict(cal, ev, x, y, labels, v)
        for dst, src in ((a, u), (b, w)):
            mask = np.isfinite(src)
            require(np.isnan(dst[mask]).all(), "Overlapping verifiers")
            dst[mask] = src[mask]
    require(np.isfinite(a).all() and np.isfinite(b).all(), "Missing verifier scores")
    return a, b


def train():
    state = inputs_checked()
    _, tune, tags = context()
    raw = checked(BGE / "encoder_tune.json", "2a2365e6a4a03f5e73d19a99ee5415b963fb22c2d8bc65a5a1a294289805e671")
    cols = [raw["llm"]] + [read_json(ROOT / f"{k}.json")["scores"] for k in MODELS]
    x = features(tune, tags, raw, cols)
    labels = candidate_labels(tune)
    held = row_folds(tune.rows)
    body, _ = crossfit_oof(x, labels, tune, held)
    chain = chain_fold(tune, x, body, held, seed=731)
    full, full_scores = fit_predict("catboost", x, labels, x)
    hidden, checks_oof, diffs = [], [], []
    for slot, key in enumerate(MODELS, 1):
        clear()
        tok, model, _ = reload(key)
        h, gold, delta = vectors(tune, tags, tok, model, cols, slot, "cuda", True)
        del model
        require(np.array_equal(labels, gold), "Verifier targets differ")
        hidden.append(h)
        diffs.append(delta)
        checks_oof.append(checks(tune, tune, h, h, gold)[0])
    probs = blend(tune, body, chain["row_probabilities"], np.mean(checks_oof, axis=0), True)
    frame = make_records(tune, body)
    cut = chain_thresholds(frame, probs)
    report = dict(state=state, matrix=matrix_digest(x), body=body, probabilities=probs,
                  thresholds=cut, full_scores=full_scores, head=reject_scores(chain["full_head"], frame),
                  verifier_oof=[a.tolist() for a in checks_oof], deltas=diffs)
    require(inputs_checked() == state, "Training inputs changed")
    protected()
    return report, (tune, hidden, full, chain["full_head"])


def infer(trained, cut, data, tags, raw):
    tune, hidden, full, head = trained
    cols = [raw["llm"]]
    for key in MODELS:
        clear()
        tok, model, _ = reload(key)
        encoded = encode_split(data.rows, tok, tags)
        check_alignment(data, encoded)
        cols.append(encoder_predict(model, encoded, "cuda"))
        del model
    x = features(data, tags, raw, cols)
    scores = score_estimator(full, x)
    records = make_records(data, scores)
    probs = reject_scores(head, records)
    estimates = []
    for slot, key in enumerate(MODELS, 1):
        clear()
        tok, model, _ = reload(key)
        y, _, delta = vectors(data, tags, tok, model, cols, slot, "cuda", True)
        del model
        require(delta == 0, "Encoder replay mismatch")
        _, b = checks(tune, data, hidden[slot - 1], y, np.asarray(candidate_labels(tune)))
        estimates.append(b)
    final = blend(data, scores, probs, np.mean(estimates, axis=0), True)
    texts = decision_texts(records, final, cut)
    return dict(order=raw["order"], body=scores, probabilities=final, thresholds=cut, texts=texts)


def main(phase):
    torch.set_num_threads(4)
    path = ROOT / "fit.json"
    if phase == "fit":
        exclusive_write(path, train()[0])
        return
    reference = read_json(path)
    report, trained = train()
    require(reference == report, "Fit replay differs")
    marker = dict(fit=digest(path), state=inputs_checked())
    if phase == "audit":
        exclusive_write(ROOT / "fit_audit.json", marker)
        return
    require(read_json(ROOT / "fit_audit.json") == marker, "Missing fit audit")
    prior = checked(V5 / "val_report.json", "3684213421c9dbc88c31ea85c9e1da1f030b8a8ad1d8f8810f9a44e5ea29ed1c")
    raw = checked(BGE / "val_predictions.json", "916cd2dedb11ef36433819a043894f21aa59eca3daf136636c7d762188b9b0bc")
    exclusive_write(ROOT / "val_started.json", marker)
    rows, tags = load_external_annotations("val")
    require(len(rows) == 3621, "Validation size changed")
    result = infer(trained, report["thresholds"], Encoded(rows), tags, raw)
    m = metrics(rows, result["texts"])
    result.update(metrics=m, passed=gate(m, prior["metrics"]), fit=digest(path))
    protected()
    exclusive_write(ROOT / "val.json", result)
    print(metric_line(m), result["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("fit", "audit", "val"))
    main(parser.parse_args().phase)
