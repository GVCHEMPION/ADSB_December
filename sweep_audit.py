import argparse
from collections import Counter

from boosting_trial import read_json
from candidates import extract_candidates
from reserve_common import VERTICALS, metric_line
from round2 import digest, outer_split, paired_interval
from sweep_trial import GOAL, OUT, V5, protected, train_rows
from timeline_trial import exclusive_write
from v5_final import require


def score(rows, texts):
    counts = {v: Counter() for v in VERTICALS}
    for row, text in zip(rows, texts, strict=True):
        counts[row["vertical"]].update(T=int(row["target"] != "NONE"), P=int(text != "NONE"),
                                       C=int(text != "NONE" and text == row["target"]))
    result = {v: dict(c, f1=2 * c["C"] / (c["P"] + c["T"])) for v, c in counts.items()}
    result["macro_f1"] = sum(result[v]["f1"] for v in ("Goods", "Transport", "Realty", "Services")) / 4
    return result


def replay(rows, result):
    index = 0
    scores = result["body"]
    texts = []
    for row, probability in zip(rows, result["probabilities"], strict=True):
        candidates = extract_candidates(row["messages"])
        start = index
        index += len(candidates)
        if candidates and probability >= result["thresholds"][row["vertical"]]:
            best = max(range(start, index), key=scores.__getitem__)
            texts.append(candidates[best - start].text)
        else:
            texts.append("NONE")
    require(index == len(scores) and texts == result["texts"], "Decision drift")
    require(score(rows, texts) == result["metrics"], "Metric drift")
    return texts


def audit(folder, rows, control):
    full = (folder / "report.json").is_file()
    files = sorted(folder.glob("fold_*.json"))
    require(len(files) == (5 if full else 1), "Incomplete experiment")
    frames, texts, old, improvements = [], [], [], 0
    for i, file in enumerate(files):
        require(file.name == f"fold_{i}.json", "Wrong fold order")
        frame = outer_split(rows, i)["evaluation"]
        result = read_json(file)
        predictions = replay(frame, result)
        baseline = control[i]["texts"]["odds"]
        improvements += result["metrics"]["macro_f1"] > score(frame, baseline)["macro_f1"]
        frames.extend(frame)
        texts.extend(predictions)
        old.extend(baseline)
    m = score(frames, texts)
    base = score(frames, old)
    evidence = {"rows": len(frames), "metrics": m, "full": full, "verified": True,
                "hashes": [digest(file) for file in files]}
    if full:
        report = read_json(folder / "report.json")
        interval = paired_interval(frames, old, texts)
        passed = (improvements >= 3 and interval["low"] > 0 and m["macro_f1"] > base["macro_f1"]
                  and all(m[v]["f1"] >= base[v]["f1"] - 0.02 for v in VERTICALS))
        require(len(frames) == 19859 and report["fold_hashes"] == evidence["hashes"]
                and interval == report["interval"] and report["metrics"] == m
                and improvements == report["fold_improvements"] and passed == report["passed"]
                and report["goal"] == (m["macro_f1"] >= GOAL), "CV evidence changed")
        evidence.update(interval=interval, improved=improvements, passed=passed)
    else:
        require(m["macro_f1"] < base["macro_f1"], "Eligible model still needs full CV")
    output = folder / "decision_audit.json"
    if output.exists():
        require(read_json(output) == evidence, "Previous audit differs")
    else:
        exclusive_write(output, evidence)
    print(folder.name, len(frames), metric_line(m), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    rows = train_rows()
    control = read_json(V5 / "folds.json")
    for name in args.names:
        require(name.isidentifier(), "Invalid experiment name")
        audit(OUT / name, rows, control)
    protected()
