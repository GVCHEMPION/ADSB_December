import math
from pathlib import Path

import torch

import chain_crossfit as chain
from baseline import clean_train, load_rows
from bge_signal_trial import ROOT, side
from boosting_trial import candidate_indices, check_scores, read_json, slice_data
from cb_crossfit import row_folds
from chain_crossfit_trial import A_CV, load_a_fold
from decision_trial import decision_texts
from refusal import _logit, fit_rejector, make_records, reject_scores
from reserve_common import CONTROL, summarize
from round2 import digest, metrics, outer_split
from timeline_trial import exclusive_write
from v5_final import checked, require


OUT = Path("artifacts/v5_ensemble")


def train_rows():
    require(digest("train.csv") == "5a6312e4e1d2df940e194647ea6775b120170caf9e820641b8490e01b34e3d70",
            "Train changed")
    groups = {g for i in range(5) for g in read_json(ROOT / f"fold_{i}/evaluation.json")["groups"]}
    cleaned, _ = clean_train(load_rows("train.csv"))
    rows = [r for r in cleaned if r["group"] in groups]
    require(len(rows) == 19859, "Unexpected train population")
    return rows


def pooled(data, a, b):
    for scores in (a, b):
        check_scores(scores, len(data.candidates), "BODY")
    return make_records(data, [(x + y) / 2 for x, y in zip(a, b, strict=True)])


def odds(records, a, b, ta, tb):
    for scores in (a, b):
        check_scores(scores, len(records), "head")
    texts = []
    for row, x, y in zip(records, a, b, strict=True):
        u, v = ta[row["vertical"]], tb[row["vertical"]]
        require(all(math.isfinite(t) and t >= 0 for t in (u, v)), "Invalid threshold")
        margin = (_logit(x) - _logit(u)) + (_logit(y) - _logit(v))
        texts.append(row["text"] if max(u, v) <= 1 and margin >= 0 else "NONE")
    return texts


def joint(data, a, b, left, right):
    frame = pooled(data, a, b)
    held_sets = row_folds(data.rows)
    chain.check_holdout_partition(data, held_sets)
    chunks = []
    for held, x, y in zip(held_sets, left, right, strict=True):
        train = chain.complement_rows(len(frame), held)
        subset = slice_data(data, train)
        chain.check_holdout_exclusion(data, held, subset)
        for item in (x, y):
            require(item["training_rows"] == train and item["holdout_rows"] == held
                    and item["training_candidates"] == candidate_indices(data, train)
                    and item["folds"] == chain.holdout_folds(subset.rows), "Inner OOF mismatch")
        head = fit_rejector(pooled(subset, x["oof_scores"], y["oof_scores"]))
        probs = reject_scores(head, [frame[j] for j in held])
        chunks.append({"rows": held, "probabilities": probs})
    oof = chain.assemble_row_probabilities(len(frame), chunks)
    return fit_rejector(frame), chain.chain_thresholds(frame, oof)


def fold_run(rows, i):
    v4, bge = CONTROL / f"fold_{i}", ROOT / f"fold_{i}"
    parts = outer_split(rows, i)
    cal, _, _ = side(bge, "calibration", parts["calibration"])
    data, _, _ = side(bge, "evaluation", parts["evaluation"])
    a = load_a_fold(cal, data, i, read_json(A_CV / "audit.json"))
    b = read_json(bge / "body/inner.json")
    require(b["holdouts"] == a["holdout_rows"], "Holdouts differ")
    old = read_json(v4 / "evaluation.json")
    new = read_json(bge / "decision.json")
    other = read_json(bge / "body/full.json")["evaluation_scores"]
    chains = [read_json(folder / "chain_oof.json") for folder in (v4, bge)]
    for doc, scores, ref, raw in zip(chains, (a["oof"], b["oof_scores"]), (old, new),
                                     (a["evaluation"], other), strict=True):
        require(make_records(cal, scores) == doc["frame"], "OOF frame mismatch")
        require(make_records(data, raw) == ref["records"], "Evaluation frame mismatch")
        require(decision_texts(ref["records"], ref["scores"], doc["thresholds"]) ==
                ref["predictions"], "Frozen decision mismatch")
    details = [[read_json(folder / f"head_{j}/inner.json") for j in range(3)]
               for folder in (v4, bge)]
    head, thresholds = joint(cal, a["oof"], b["oof_scores"], *details)
    records = pooled(data, a["evaluation"], other)
    texts = {"v4": old["predictions"],
             "odds": odds(records, old["scores"], new["scores"], *(d["thresholds"] for d in chains)),
             "joint": decision_texts(records, reject_scores(head, records), thresholds)}
    return records, {"texts": texts, "metrics": {k: metrics(records, v) for k, v in texts.items()},
                     "thresholds": thresholds}


def select(report):
    eligible = [k for k in ("odds", "joint") if report[k]["passed"] and min(report[k]["leave_out"]) > 0]
    return max(eligible, key=lambda k: report[k]["interval"]["low"], default=None)


def main():
    torch.set_num_threads(4)
    require(not OUT.exists(), "Pooling screen already started")
    audit = checked(CONTROL / "audit.json",
                    "04c0fea4246eddf6afd51f4141b186b1aa800e93f0698b22ffc3b4ca51fa0220")
    rows = train_rows()
    frames, folds = zip(*(fold_run(rows, i) for i in range(5)))
    records = [r for frame in frames for r in frame]
    texts = {k: [t for f in folds for t in f["texts"][k]] for k in ("v4", "odds", "joint")}
    base = metrics(records, texts["v4"])
    require(base == audit["metrics"], "v4 replay drift")
    control = dict(records=records, texts=texts["v4"], metrics=base, macro_f1=base["macro_f1"])
    report = {"v4": base}
    for k in ("odds", "joint"):
        entries = [{"metrics": f["metrics"][k], "control": {"fold_metric": f["metrics"]["v4"]}}
                   for f in folds]
        result = summarize(records, texts[k], control, entries, k)
        result["leave_out"] = []
        for skip in range(5):
            subset = [r for i, frame in enumerate(frames) if i != skip for r in frame]
            alt, ref = [metrics(subset, [t for i, f in enumerate(folds) if i != skip
                                        for t in f["texts"][key]])["macro_f1"] for key in (k, "v4")]
            result["leave_out"].append(alt - ref)
        report[k] = result
        print(k, result["metrics"], result["interval"], result["fold_improvements"], result["leave_out"])
    report["winner"] = select(report)
    print("Selected:", report["winner"])
    OUT.mkdir(exist_ok=False)
    exclusive_write(OUT / "folds.json", folds)
    exclusive_write(OUT / "report.json", report)


if __name__ == "__main__":
    main()
