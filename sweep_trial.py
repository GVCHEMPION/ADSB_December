import json
from pathlib import Path

import numpy as np
import torch

from bge_signal_trial import ROOT, side
from bge_signals import _seller_amounts
from bge_trial import GENERATION, matrix_digest
from boosting_trial import MODELS, read_json
from cb_crossfit_trial import summarize
from decision_trial import decision_texts
from llm_rewriting import load_annotations
from llm_stack_trial import LLM_CV
from refusal import make_records
from reserve_common import metric_line
from round2 import digest, metrics, outer_split
from sweep_body import matrices, run_body
from timeline_trial import exclusive_write
from v5_final import checked, require
from v5_pool import train_rows


OUT = Path("artifacts/encoder_sweep")
V5 = Path("artifacts/v5_ensemble")
GOAL = 0.9


def protected():
    require(digest("artifacts/submission_v5_ensemble/answer.csv") ==
            "ba194554e4b4de35c5c861d9433637355525c95e7890c3179bb6ae4f872560f6", "v5 changed")
    old = read_json("artifacts/bge_final_setup/answer_hashes_before_final.json")
    require(len(old) == 7 and all(digest(p) == h for p, h in old.items()), "Prior answers changed")


def inputs():
    protected()
    rows = train_rows()
    tags = load_annotations(GENERATION, rows)
    require(len(tags) == 11631, "Annotation coverage differs")
    return rows, tags


def origin(data):
    features = []
    for row, (s, e) in zip(data.rows, data.row_ranges, strict=True):
        if s == e:
            continue
        seller = _seller_amounts(row["messages"])
        buyer = data.candidates[s:e]
        for item in buyer:
            value, pos = item.amount, item.message
            features.append([0, 0, 0] if value is None else [
                any(i < pos and a == value for i, a in seller),
                any(i > pos and a == value for i, a in seller),
                any(c.message != pos and c.amount == value for c in buyer)])
    return features


def augment(matrix, data, name, bge, tiny):
    if name in MODELS:
        return matrix
    if name == "origin_body":
        extra = origin(data)
    elif name == "dual":
        extra = [[t, b - t] for b, t in zip(bge, tiny, strict=True)]
    else:
        raise ValueError("Unknown BODY variant")
    return np.concatenate((matrix, np.asarray(extra, dtype=np.float32)), axis=1)


def save_fold(folder, i, cal, ev, result, metadata):
    require(make_records(ev, result["body"]) == result["records"], "BODY replay mismatch")
    require(decision_texts(result["records"], result["probabilities"], result["thresholds"])
            == result["texts"], "Decision replay mismatch")
    require(len(result["oof"]) == len(cal.candidates), "Missing OOF")
    result["metadata"] = metadata
    exclusive_write(folder / f"fold_{i}.json", result)
    print(folder.name, i, metric_line(result["metrics"]), flush=True)


def finish(folder, rows):
    control = checked(V5 / "folds.json", "f6e0d3e3cc328de6fa1c89096779f150f33e7beca95111274ba0ce7f0ddce574")
    records, truth, texts, original, entries = [], [], [], [], []
    for i, ref in enumerate(control):
        result = read_json(folder / f"fold_{i}.json")
        expected = outer_split(rows, i)["evaluation"]
        require(metrics(expected, result["texts"]) == result["metrics"], "Fold metrics differ")
        require(metrics(expected, ref["texts"]["odds"]) == ref["metrics"]["odds"], "Control drift")
        records.extend(result["records"])
        truth.extend(expected)
        texts.extend(result["texts"])
        original.extend(ref["texts"]["odds"])
        entries.append({"metrics": result["metrics"], "control": {"fold_metric": ref["metrics"]["odds"]}})
    base = metrics(truth, original)
    require(len(entries) == 5 and len(records) == 19859 and base["macro_f1"] == 0.8569573388499019,
            "Incomplete CV")
    report = summarize(records, texts, dict(records=truth, texts=original, metrics=base,
                                           macro_f1=base["macro_f1"]), entries)
    report["winner"] = folder.name if report["passed"] else None
    report["gates"]["primary_macro_interval"]["criterion"] = "99% paired group low > 0 and macro > v5 odds"
    report["delta_bge"] = report["metrics"]["macro_f1"] - 0.8611747971250543
    report["control"] = "v5_odds"
    report["goal"] = report["metrics"]["macro_f1"] >= GOAL
    report["fold_hashes"] = [digest(folder / f"fold_{i}.json") for i in range(5)]
    protected()
    exclusive_write(folder / "report.json", report)
    print("POOLED", folder.name, json.dumps(metric_line(report["metrics"])), report["interval"],
          report["fold_improvements"], report["passed"], flush=True)
    return report["goal"]


def cpu():
    torch.set_num_threads(4)
    rows, tags = inputs()
    splits = []
    for i in range(5):
        parts = outer_split(rows, i)
        path = ROOT / f"fold_{i}"
        cal, a, _ = side(path, "calibration", parts["calibration"])
        ev, b, _ = side(path, "evaluation", parts["evaluation"])
        x, y = matrices(i, cal, ev, a, b, tags)
        expected = read_json(path / "fold.json")["matrix"]
        require(matrix_digest(x) == expected["calibration_sha256"]
                and matrix_digest(y) == expected["evaluation_sha256"], "BGE matrix drift")
        splits.append((cal, ev, x, y, a, b))
    for name in (*MODELS, "dual", "origin_body"):
        folder = OUT / name
        folder.mkdir(exist_ok=False)
        for i, (cal, ev, x, y, a, b) in enumerate(splits):
            tiny = read_json(LLM_CV / f"fold_{i}/score_vectors.json")
            left = augment(x, cal, name, a, tiny["calibration_encoder"])
            right = augment(y, ev, name, b, tiny["evaluation_encoder"])
            result = run_body(cal, ev, left, right, name if name in MODELS else "catboost")
            if name == "catboost":
                ref = read_json(ROOT / f"fold_{i}/decision.json")
                require(result["texts"] == ref["predictions"] and result["probabilities"] == ref["scores"],
                        "CatBoost control replay mismatch")
            save_fold(folder, i, cal, ev, result, {"variant": name, "width": left.shape[1]})
        if finish(folder, rows):
            break


if __name__ == "__main__":
    cpu()
