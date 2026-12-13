import numpy as np
import torch

from baseline import Encoded, VERTICALS, load_rows
from boosting_trial import candidate_labels, candidate_signature, fit_predict, read_json
from cb_crossfit import crossfit_oof, row_folds
from chain_crossfit import chain_fold
from decision_trial import decision_texts
from llm_final import check_identity, check_join
from llm_final_annotations import load_external_annotations
from llm_stack import matrix
from multi_encoder import pool
from refusal import make_records, reject_scores
from round2 import digest, metrics, paired_interval
from service_verify import blend, predict, vectors
from seven_fit import ROOT, WINNER, accepted, reload, score
from seven_joint import combine
from seven_math import thresholds
from seven_union import union
from sixth_candidate import validation
from sixth_fit import BGE, MODELS, ROOT as SIX, context, reload as old_model
from sweep_audit import replay
from sweep_gpu import clear
from sweep_trial import origin, protected
from timeline_trial import exclusive_write
from v5_final import checked, require
from vertical_experts import corpus, mix, predict as experts


def features(data, tags, raw, cols):
    require(raw["order"] == [r["chat_id"] for r in data.rows] and
            raw["candidate_signature"] == candidate_signature(data), "Frame mismatch")
    x = matrix(data, raw["base"], raw["legacy"], pool(cols), tags)
    return np.column_stack((x, *cols, origin(data))).astype(np.float32)


def alternative(ev, tags, raw):
    fit, cal, train_tags = context()
    tune = checked(BGE / "encoder_tune.json", "2a2365e6a4a03f5e73d19a99ee5415b963fb22c2d8bc65a5a1a294289805e671")
    left, right = [tune["llm"]], [raw["llm"]]
    for name in (*MODELS, "rosberta"):
        clear()
        tok, model, state = reload() if name == "rosberta" else old_model(name)
        require(state["signature"] == candidate_signature(cal), "Tune drift")
        left.append(state["scores"])
        right.append(score(tok, model, ev, tags))
        del model
    clear()
    x = features(cal, train_tags, tune, left)
    y = features(ev, tags, raw, right)
    labels = candidate_labels(cal)
    held = row_folds(cal.rows)
    oof, _ = crossfit_oof(x, labels, cal, held)
    chain = chain_fold(cal, x, oof, held, seed=731)
    _, body = fit_predict("catboost", x, labels, y)
    head = reject_scores(chain["full_head"], make_records(ev, body))
    tok, model, _ = old_model("kasya")
    model.to("cpu")
    u, gold, _ = vectors(cal, train_tags, tok, model, left, 1, "cpu")
    model.to("cuda")
    v, _, delta = vectors(ev, tags, tok, model, right, 1, "cuda")
    require(delta == 0, "GPU replay differs")
    del model
    require(np.array_equal(gold, labels), "Label mismatch")
    a, b = predict(cal, ev, u, v, labels)
    train = Encoded(fit)
    l, r = experts([corpus(d) for d in (train, cal, ev)], candidate_labels(train), True, False)
    return cal, dict(oof=oof, body=body,
                     row_probabilities=mix(cal, oof, blend(cal, oof, chain["row_probabilities"], a), l),
                     probabilities=mix(ev, body, blend(ev, body, head, b), r))


def final(rows, tags, raw, prior):
    accepted()
    require(read_json(ROOT / "audit.json") == dict(encoder=digest(ROOT / "rosberta.json"),
                                                   cv=digest(WINNER / "vs_v6.json")), "Fit drift")
    require(all("target" not in r for r in rows) and prior["order"] == raw["order"], "Invalid input")
    ev = Encoded(rows)
    ref = read_json(SIX / "fit.json")
    a = dict(prior, oof=ref["body"], row_probabilities=ref["probabilities"])
    require(a["thresholds"] == ref["thresholds"], "Reference thresholds changed")
    cal, b = alternative(ev, tags, raw)
    oof, left = combine(cal, a, b, "oof", "row_probabilities", False)
    cuts = thresholds(make_records(cal, oof), left, "smooth")
    body, right = combine(ev, a, b, "body", "probabilities", False)
    avg = dict(body=body, probabilities=right)
    scores, probs = union(ev, a, avg, "body", "probabilities", cuts, False)
    frame = make_records(ev, scores)
    threshold = dict.fromkeys(cuts, 0.5)
    texts = decision_texts(frame, probs, threshold)
    alt = decision_texts(make_records(ev, body), right, cuts)
    require(texts == [x if y == "NONE" else y for x, y in zip(prior["texts"], alt, strict=True)],
            "Union drift")
    check_identity(rows, ev, frame, texts)
    protected()
    return dict(order=prior["order"], body=scores, probabilities=probs, thresholds=threshold,
                texts=texts, cuts=cuts, tune_body=oof, tune_probabilities=left, average=avg)


def passed(m, ref):
    return (m["macro_f1"] > ref["macro_f1"] and m["Services"]["f1"] >= ref["Services"]["f1"]
            and all(m[v]["f1"] >= ref[v]["f1"] - 0.01 for v in VERTICALS))


def main():
    torch.set_num_threads(4)
    validation()
    rows, tags = load_external_annotations("val")
    raw = checked(BGE / "val_predictions.json", "916cd2dedb11ef36433819a043894f21aa59eca3daf136636c7d762188b9b0bc")
    prior = read_json(SIX / "val.json")
    result = final(rows, tags, raw, prior)
    original = read_json(ROOT / "val.json")
    frozen = checked(ROOT / "val_predictions.json", original["predictions"])
    require(original["passed"] and all(result[k] == frozen[k] for k in
            ("texts", "order", "cuts", "tune_body", "tune_probabilities", "body")), "Validation decisions changed")
    path = ROOT / "val_gpu_predictions.json"
    if path.exists():
        require(result == read_json(path), "Prediction replay differs")
    else:
        exclusive_write(path, result)
    gold = load_rows("val.csv")
    check_join(rows, gold)
    grouped = [dict(r, target=g["target"]) for r, g in zip(rows, gold, strict=True)]
    m = metrics(gold, result["texts"])
    replay(gold, dict(result, metrics=m))
    report = dict(metrics=m, passed=passed(m, prior["metrics"]), reference=digest(SIX / "val.json"),
                  predictions=digest(path), code=digest(__file__), cuts=result["cuts"],
                  changes=sum(x != y for x, y in zip(prior["texts"], result["texts"], strict=True)),
                  interval=paired_interval(grouped, prior["texts"], result["texts"]))
    dest = ROOT / "val_gpu.json"
    if dest.exists():
        require(read_json(dest) == report, "Validation replay differs")
    else:
        exclusive_write(dest, report)
    print(report)


if __name__ == "__main__":
    main()
