from collections import Counter

import torch

from baseline import clean_train, load_rows
from bge_signal_trial import ROOT, side
from boosting_trial import read_json
from chain_crossfit_trial import A_CV
from price_pair import fit_pair, pair_probabilities, pair_records
from reserve_common import CONTROL, VERTICALS, metric_line
from round2 import metrics, outer_split
from timeline_trial import exclusive_write
from v5_screen import OUTPUT


def delta(records, baseline, texts):
    a = metric_line(metrics(records, baseline))
    b = metric_line(metrics(records, texts))
    return {key: b[key] - a[key] for key in a}


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    torch.set_num_threads(4)
    folds = read_json(OUTPUT / "folds.json")
    report = read_json(OUTPUT / "report.json")
    assert len(folds) == 5 and report["top2"]["passed"]
    groups = {r["group"] for i in range(5)
              for r in read_json(CONTROL / f"fold_{i}/evaluation.json")["records"]}
    cleaned, _ = clean_train(load_rows("train.csv"))
    rows = [r for r in cleaned if r["group"] in groups]
    records, baseline, ids = [], [], []
    predictions = {s: [] for s in range(731, 737)}
    switches = {v: Counter() for v in VERTICALS}
    for i, fold in enumerate(folds):
        name = f"fold_{i}"
        ref = read_json(CONTROL / name / "evaluation.json")
        raw = read_json(A_CV / name / "score_vectors.json")
        parts = outer_split(rows, i)
        cal, bge, _ = side(ROOT / name, "calibration", parts["calibration"])
        ev, scores, _ = side(ROOT / name, "evaluation", parts["evaluation"])
        training = pair_records(cal, raw["oof"], bge)
        candidates = pair_records(ev, raw["evaluation"], scores)
        assert ref["predictions"] == fold["texts"]["v4"]
        records.extend(ref["records"])
        baseline.extend(ref["predictions"])
        ids.extend([i] * len(candidates))
        for seed in predictions:
            model = fit_pair(training, seed)
            probabilities = pair_probabilities(model, candidates)
            for old, p, rec in zip(ref["predictions"], probabilities, candidates, strict=True):
                change = p < 0.5 and old != "NONE" and rec["second"] != "NONE"
                predictions[seed].append(rec["second"] if change else old)
        for j, (old, new) in enumerate(zip(ref["predictions"], fold["texts"]["top2"], strict=True)):
            if old == new:
                continue
            start, end = ev.row_ranges[j]
            ranked = sorted(range(start, end), key=lambda k: -raw["evaluation"][k])
            texts = list(dict.fromkeys(ev.candidates[k].text for k in ranked))
            assert texts[:2] == [old, new]
            row = ref["records"][j]
            kind = "gain" if new == row["target"] else "loss" if old == row["target"] else "neutral"
            switches[row["vertical"]][kind] += 1
    assert len(records) == len(rows) == 19859
    for key in ("v4", "offer", "top2"):
        texts = [t for fold in folds for t in fold["texts"][key]]
        expected = report[key] if key == "v4" else report[key]["metrics"]
        assert metrics(records, texts) == expected
        if key == "top2":
            assert predictions[731] == texts
    seeds = {s: delta(records, baseline, texts) for s, texts in predictions.items()}
    exclusions = []
    for i in range(5):
        keep = [j for j, idx in enumerate(ids) if idx != i]
        exclusions.append(delta([records[j] for j in keep], [baseline[j] for j in keep],
                                [predictions[731][j] for j in keep]))
    passed = all(d["macro_f1"] > 0 and min(d[v] for v in VERTICALS) >= -0.02
                 for d in [*seeds.values(), *exclusions])
    exclusive_write(OUTPUT / "stability.json", dict(switches=switches, seeds=seeds,
                                                     exclusions=exclusions, passed=passed))


if __name__ == "__main__":
    main()
