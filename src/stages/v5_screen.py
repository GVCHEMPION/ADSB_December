from pathlib import Path

import torch

import chain_crossfit as chain
from baseline import clean_train, load_rows
from bge_signal_trial import Head, ROOT, side
from boosting_trial import candidate_indices, read_json, slice_data
from chain_crossfit_trial import A_CV, load_a_fold
from cheap_heads import _fit, _scores
from decision_trial import decision_texts
from price_pair import pair_records, rerank
from refusal import _features, _logit, fit_rejector, make_records, reject_scores
from reserve_common import CONTROL, summarize
from round2 import digest, metrics, outer_split
from timeline_trial import exclusive_write


OUTPUT = Path("artifacts/v5_screen")


def offer_records(body, encoder):
    result = []
    for row, enc in zip(body, encoder, strict=True):
        if (row["chat_id"], row["group"]) != (enc["chat_id"], enc["group"]):
            raise ValueError("Encoder and BODY identities differ")
        p, q = enc["score"], enc["second_score"]
        result.append(dict(row, offer=[_logit(p), _logit(q), p - q]))
    return result


def offer_scores(training, evaluation):
    def matrix(rows):
        return torch.tensor([_features(r) + r["offer"] for r in rows], dtype=torch.float32)

    rows = [r for r in training if r["text"] != "NONE"]
    labels = [float(r["target"] != "NONE") for r in rows]
    if len(set(labels)) != 2:
        raise ValueError("Offer training needs both classes")
    features = matrix(rows)
    torch.manual_seed(chain.SEED)
    model = _fit(Head(features.shape[1]), features, torch.tensor(labels),
                 torch.nn.functional.binary_cross_entropy_with_logits, chain.SEED)
    return _scores(model, evaluation, matrix)


def tune(folder, cal, frame, encoder, held_sets):
    chain.check_holdout_partition(cal, held_sets)
    chunks = []
    for i, held in enumerate(held_sets):
        inner = read_json(folder / f"head_{i}/inner.json")
        train = chain.complement_rows(len(frame), held)
        subset = slice_data(cal, train)
        chain.check_holdout_exclusion(cal, held, subset)
        assert inner["training_rows"] == train and inner["holdout_rows"] == held
        assert inner["training_candidates"] == candidate_indices(cal, train)
        assert inner["folds"] == chain.holdout_folds(subset.rows)
        body = make_records(subset, inner["oof_scores"])
        held_rows = [frame[j] for j in held]
        saved = read_json(folder / f"head_{i}/holdout.json")
        assert reject_scores(fit_rejector(body), held_rows) == saved["probabilities"]
        training = offer_records(body, [encoder[j] for j in train])
        probs = offer_scores(training, held_rows)
        chunks.append({"rows": held, "probabilities": probs})
    scores = chain.assemble_row_probabilities(len(frame), chunks)
    return chain.chain_thresholds(frame, scores)


def run_fold(rows, fold, reference):
    name = f"fold_{fold}"
    folder = CONTROL / name
    parts = outer_split(rows, fold)
    assert [r["group"] for r in parts["fit"]] == read_json(ROOT / name / "fit.json")["groups"]
    cal, bge, enc = side(ROOT / name, "calibration", parts["calibration"])
    data, bge_eval, enc_eval = side(ROOT / name, "evaluation", parts["evaluation"])
    a = load_a_fold(cal, data, fold, read_json(A_CV / "audit.json"))
    assert a["scores_sha256"] == reference["a_source"]["scores_sha256"]
    chain_oof = read_json(folder / "chain_oof.json")
    body = make_records(cal, a["oof"])
    assert body == chain_oof["frame"]
    baseline = read_json(folder / "evaluation.json")
    evaluation = make_records(data, a["evaluation"])
    assert evaluation == baseline["records"]
    assert reject_scores(fit_rejector(body), evaluation) == baseline["scores"]
    assert chain_oof["thresholds"] == reference["thresholds"]
    original = decision_texts(evaluation, baseline["scores"], chain_oof["thresholds"])
    assert original == baseline["predictions"] and metrics(evaluation, original) == reference["metrics"]
    frame = offer_records(body, enc)
    thresholds = tune(folder, cal, frame, enc, a["holdout_rows"])
    probs = offer_scores(frame, offer_records(evaluation, enc_eval))
    offers = decision_texts(evaluation, probs, thresholds)
    pairs = pair_records(data, a["evaluation"], bge_eval)
    ranked = rerank(pair_records(cal, a["oof"], bge), pairs, original)
    for prev, new, pair in zip(original, ranked, pairs, strict=True):
        assert (prev == "NONE") == (new == "NONE")
        assert prev == new or new == pair["second"]
    texts = {"v4": original, "offer": offers, "top2": ranked}
    return evaluation, {"texts": texts, "offer_thresholds": thresholds,
                        "metrics": {k: metrics(evaluation, v) for k, v in texts.items()}}


def main():
    if not __debug__ or OUTPUT.exists():
        raise RuntimeError("Run with assertions enabled and a fresh output directory")
    torch.set_num_threads(4)
    assert digest(CONTROL / "audit.json") == "04c0fea4246eddf6afd51f4141b186b1aa800e93f0698b22ffc3b4ca51fa0220"
    assert digest(ROOT / "audit.json") == "a98b4b3420a7475b371cdbab4655946c0be85518ddd98093b215391db7afc95a"
    assert digest("train.csv") == "5a6312e4e1d2df940e194647ea6775b120170caf9e820641b8490e01b34e3d70"
    audit = read_json(CONTROL / "audit.json")
    assert digest(CONTROL / "report.json") == audit["report_sha256"]
    refs = read_json(CONTROL / "report.json")["folds"]
    groups = {g for i in range(5) for g in read_json(ROOT / f"fold_{i}/evaluation.json")["groups"]}
    cleaned, _ = clean_train(load_rows("train.csv"))
    rows = [r for r in cleaned if r["group"] in groups]
    records, folds = [], []
    for i in range(5):
        frame, result = run_fold(rows, i, refs[i])
        records.extend(frame)
        folds.append(result)
        print(f"fold {i}: v4 predictions matched", flush=True)
    pooled = {k: [t for f in folds for t in f["texts"][k]] for k in ("v4", "offer", "top2")}
    base = metrics(records, pooled["v4"])
    assert base == audit["metrics"]
    control = dict(records=records, texts=pooled["v4"], metrics=base, macro_f1=base["macro_f1"])
    report = {"v4": base}
    for key in ("offer", "top2"):
        entries = [{"metrics": f["metrics"][key], "control": {"fold_metric": f["metrics"]["v4"]}}
                   for f in folds]
        report[key] = summarize(records, pooled[key], control, entries, key)
    OUTPUT.mkdir(exist_ok=False)
    exclusive_write(OUTPUT / "folds.json", folds)
    exclusive_write(OUTPUT / "report.json", report)


if __name__ == "__main__":
    main()
