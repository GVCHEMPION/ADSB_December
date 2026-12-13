import json
from collections import Counter
from pathlib import Path

import torch
from torch import nn

import chain_crossfit as chain
from baseline import Encoded, clean_train, load_rows
from bge_signals import signals
from boosting_trial import candidate_indices, candidate_signature, read_json, slice_data, verify_spans
from cb_crossfit import row_folds
from cb_crossfit_trial import summarize
from cheap_heads import _fit, _scores, training_records
from decision_trial import decision_texts
from refusal import _features, make_records
from reserve_common import metric_line
from round2 import digest, metrics, outer_split


ROOT = Path("artifacts/bge_m3/cv")
OUTPUT = Path("artifacts/bge_signal_screen")
VARIANTS = ("baseline", "confidence", "origin")


class Head(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.linear = nn.Linear(width, 1)
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("std", torch.ones(width))

    def forward(self, matrix):
        return self.linear((matrix - self.mean) / self.std).flatten()


def predict(training, evaluation, variant):
    def matrix(records):
        return torch.tensor([_features(r) + r[variant] for r in records], dtype=torch.float32)

    rows, labels = training_records(training)
    features = matrix(rows)
    torch.manual_seed(chain.SEED)
    model = _fit(Head(features.shape[1]), features, torch.tensor(labels),
                 nn.functional.binary_cross_entropy_with_logits, chain.SEED)
    return _scores(model, evaluation, matrix)


def enrich(data, body, bge):
    records = make_records(data, body)
    if len(bge) != len(data.candidates):
        raise ValueError("BGE scores are not aligned with buyer candidates")
    for record, row, (s, e) in zip(records, data.rows, data.row_ranges, strict=True):
        record.update(signals(row, data.candidates[s:e], body[s:e], bge[s:e]), baseline=[])
    return records


def side(folder, name, rows):
    stored = read_json(folder / f"{name}.json")
    data = Encoded(rows)
    verify_spans(data)
    scores = stored["probabilities"]
    assert candidate_signature(data) == stored["candidate_signature"]
    assert make_records(data, scores) == stored["records"]
    return data, scores, stored["records"]


def run_fold(rows, fold, counts):
    folder = ROOT / f"fold_{fold}"
    parts = outer_split(rows, fold)
    assert [r["group"] for r in parts["fit"]] == read_json(folder / "fit.json")["groups"]
    cal, bge, _ = side(folder, "calibration", parts["calibration"])
    data, scores, encoder = side(folder, "evaluation", parts["evaluation"])
    body = read_json(folder / "body/inner.json")
    chain_oof = read_json(folder / "chain_oof.json")
    assert make_records(cal, body["oof_scores"]) == chain_oof["frame"]
    frame = enrich(cal, body["oof_scores"], bge)
    holdouts = row_folds(cal.rows)
    assert holdouts == body["holdouts"]
    chain.check_holdout_partition(cal, holdouts)
    chunks = {key: [] for key in VARIANTS}
    for i, held in enumerate(holdouts):
        inner = read_json(folder / f"head_{i}/inner.json")
        train = chain.complement_rows(len(frame), held)
        subset = slice_data(cal, train)
        indices = candidate_indices(cal, train)
        assert inner["training_rows"] == train and inner["holdout_rows"] == held
        assert inner["training_candidates"] == indices
        assert inner["folds"] == chain.holdout_folds(subset.rows)
        chain.check_holdout_exclusion(cal, held, subset)
        chain.check_inner_group_split(subset, inner["folds"])
        held_indices = candidate_indices(cal, held)
        assert inner["holdout_candidates"] == held_indices
        assert inner["holdout_scores"] == [body["oof_scores"][j] for j in held_indices]
        training = enrich(subset, inner["oof_scores"], [bge[j] for j in indices])
        for key in VARIANTS:
            probs = predict(training, [frame[j] for j in held], key)
            if key == "baseline":
                assert probs == inner["holdout_probabilities"]
            chunks[key].append({"rows": held, "probabilities": probs})
    expected = read_json(folder / "decision.json")
    full = read_json(folder / "body/full.json")["evaluation_scores"]
    assert make_records(data, full) == expected["records"]
    evaluation = enrich(data, full, scores)
    results = {}
    for key in VARIANTS:
        oof = chain.assemble_row_probabilities(len(frame), chunks[key])
        thresholds = chain.chain_thresholds(frame, oof)
        probs = predict(frame, evaluation, key)
        texts = decision_texts(evaluation, probs, thresholds)
        if key == "baseline":
            assert oof == chain_oof["row_probabilities"] and thresholds == chain_oof["thresholds"]
            assert probs == expected["scores"] and texts == expected["predictions"]
        results[key] = {"texts": texts, "thresholds": thresholds, "metrics": metrics(evaluation, texts)}
    for enc, rec, pred in zip(encoder, evaluation, results["baseline"]["texts"], strict=True):
        c = counts[rec["vertical"]]
        gold = rec["target"]
        if gold == "NONE":
            c["false_price"] += pred != "NONE"
            continue
        c["positive"] += 1
        c["encoder_hit"] += enc["text"] == gold
        c["body_gain"] += enc["text"] != gold and rec["text"] == gold
        c["body_loss"] += enc["text"] == gold and rec["text"] != gold
        c["rejected_hit"] += rec["text"] == gold and pred == "NONE"
        c["wrong_price"] += pred not in ("NONE", gold)
        c["second_rescue"] += pred != "NONE" and rec["second"] == gold
    return expected["records"], results


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    torch.set_num_threads(4)
    assert digest(ROOT / "audit.json") == "a98b4b3420a7475b371cdbab4655946c0be85518ddd98093b215391db7afc95a"
    audit = read_json(ROOT / "audit.json")
    assert digest(ROOT / "report.json") == audit["evidence"]["report_sha256"]
    assert digest("train.csv") == "5a6312e4e1d2df940e194647ea6775b120170caf9e820641b8490e01b34e3d70"
    groups = {g for i in range(5) for g in read_json(ROOT / f"fold_{i}/evaluation.json")["groups"]}
    cleaned, _ = clean_train(load_rows("train.csv"))
    rows = [r for r in cleaned if r["group"] in groups]
    counts = {v: Counter() for v in audit["metrics"] if v != "macro_f1"}
    records, folds = [], []
    for i in range(5):
        frame, result = run_fold(rows, i, counts)
        records.extend(frame)
        folds.append(result)
        print(f"fold {i}: baseline replay exact", flush=True)
    texts = {k: [t for fold in folds for t in fold[k]["texts"]] for k in VARIANTS}
    base = metrics(records, texts["baseline"])
    assert metric_line(base) == audit["metrics"]
    control = dict(records=records, texts=texts["baseline"], metrics=base, macro_f1=base["macro_f1"])
    ceiling = {}
    for vertical, c in counts.items():
        m = base[vertical]
        assert c["positive"] == m["T"]
        assert c["encoder_hit"] + c["body_gain"] - c["body_loss"] - c["rejected_hit"] == m["C"]
        assert c["second_rescue"] <= c["wrong_price"] == m["P"] - m["C"] - c["false_price"]
        ceiling[vertical] = 2 * (m["C"] + c["second_rescue"]) / (m["P"] + m["T"])
    ceiling["macro_f1"] = sum(ceiling.values()) / len(ceiling)
    report = {"baseline": base, "transitions": counts, "ideal_second_fixed_acceptance": ceiling}
    for key in VARIANTS[1:]:
        entries = [{"metrics": f[key]["metrics"], "control": {"fold_metric": f["baseline"]["metrics"]}}
                   for f in folds]
        result = summarize(records, texts[key], control, entries)
        result["winner"] = key if result["passed"] else None
        result["gates"]["primary_macro_interval"]["criterion"] = "99% paired group low > 0 and macro > BGE"
        report[key] = result
    OUTPUT.mkdir(exist_ok=False)
    for name, payload in (("folds", folds), ("report", report)):
        with (OUTPUT / f"{name}.json").open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
