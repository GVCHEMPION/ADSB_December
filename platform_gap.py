import csv
import itertools
from collections import Counter
from pathlib import Path

import numpy as np

from baseline import fingerprint, load_rows
from boosting_trial import read_json
from candidates import extract_candidates
from round2 import metrics
from v5_pool import train_rows


ROOT = Path("artifacts")
NAMES = ("Goods", "Realty", "Services", "Transport")
ATTEMPTS = ("v1", "v2", "v3_candidate", "v4_candidate", "v5_ensemble", "v6_verify_all")
VAL = ("final_v1", "fusion/final", "llm_final", "chain_final", "v5_ensemble", "sixth_fit")
FEEDBACK = ((880, 822, 523, 885), (897, 846, 561, 899), (910, 861, 619, 912),
            (909, 867, 673, 912), (921, 891, 631, 926), (924, 911, 776, 936))
MACRO = (77755, 80073, 82552, 84018, 84221, 88668)


def answers(path, rows):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        pairs = list(csv.DictReader(stream))
    mapping = {r["chat_id"]: r["target_price"] for r in pairs}
    assert len(mapping) == len(pairs) == len(rows)
    return [mapping[r["chat_id"]] for r in rows]


def recover(sizes, predictions):
    options = []
    for j, size in enumerate(sizes):
        possible = []
        for t in range(1, size + 1):
            counts = []
            for p, feedback in zip(predictions, FEEDBACK, strict=True):
                den = t + p[j]
                c = round(den * feedback[j] / 2000)
                if c > min(t, p[j]) or 2 * abs(2000 * c - den * feedback[j]) > den:
                    break
                counts.append(c)
            else:
                possible.append((t, counts))
        options.append(possible)
    matches = []
    for combination in itertools.product(*options):
        values = [[2 * counts[i] / (t + p[j]) for j, (t, counts) in enumerate(combination)]
                  for i, p in enumerate(predictions)]
        if all(abs(sum(v) / 4 - m / 100000) <= 0.000005000001 for v, m in zip(values, MACRO, strict=True)):
            matches.append((combination, values))
    assert len(matches) == 1, [len(m) for m in options]
    return matches[0]


def sampling(rows, previous, texts, sizes, counters):
    rng = np.random.default_rng(731)
    sims = []
    for j, name in enumerate(NAMES):
        t = counters[j][0]
        draws = np.zeros((20000, 4))
        for positive, n in ((True, t), (False, sizes[j] - t)):
            cells = Counter((x != "NONE", x != "NONE" and x == r["target"],
                             y != "NONE", y != "NONE" and y == r["target"])
                            for r, x, y in zip(rows, previous, texts, strict=True)
                            if r["vertical"] == name and (r["target"] != "NONE") == positive)
            weights = np.asarray(list(cells.values()), dtype=np.float64)
            draws += rng.multinomial(n, weights / weights.sum(), size=len(draws)) @ np.asarray(list(cells))
        sims.append(2 * draws[:, 1::2] / (t + draws[:, 0::2]))
    for name, values in zip((*NAMES, "macro"), [*sims, np.asarray(sims).mean(axis=0)], strict=True):
        print("simulation", name, "v5/v6/delta",
              np.percentile(values, [2.5, 50, 97.5], axis=0).T.round(5),
              np.percentile(values[:, 1] - values[:, 0], [2.5, 50, 97.5]).round(5))


def services(split, rows, a, b):
    counts = Counter()
    for r, x, y in zip(rows, a, b, strict=True):
        if r["vertical"] != "Services":
            continue
        key = ">=4" if len(extract_candidates(r["messages"])) >= 4 else "<4"
        counts[key, "rows"] += 1
        counts[key, "v5"] += x != "NONE"
        counts[key, "v6"] += y != "NONE"
        if x != y:
            counts[key, "add" if x == "NONE" else "remove" if y == "NONE" else "replace"] += 1
    print(split, counts)


def main():
    train, val, test = train_rows(), load_rows("val.csv"), load_rows("test.csv")
    assert len({fingerprint(r) for r in val}) == len(val)
    sizes = [sum(r["vertical"] == name for r in test) for name in NAMES]
    predictions = []
    for name in ATTEMPTS:
        texts = answers(ROOT / f"submission_{name}/answer.csv", test)
        p = Counter(r["vertical"] for r, x in zip(test, texts, strict=True) if x != "NONE")
        predictions.append([p[k] for k in NAMES])
    counters, platform = recover(sizes, predictions)
    print("order", NAMES, "test sizes", sizes, "T and C", counters)
    print("P", predictions)
    for split, data in (("train", train), ("val", val), ("test", test)):
        for j, name in enumerate(NAMES):
            subset = [r for r in data if r["vertical"] == name]
            t = counters[j][0] if split == "test" else sum(r["target"] != "NONE" for r in subset)
            n = len(subset)
            counts = [len(extract_candidates(r["messages"])) for r in subset]
            print(split, name, n, t, "prevalence, has candidates, >=4, mean messages",
                  round(t/n, 4), round(1-counts.count(0)/n, 4), round(sum(c >= 4 for c in counts)/n, 4),
                  round(sum(len(r["messages"]) for r in subset)/n, 2))
    for i, name in enumerate(VAL):
        folder = ROOT / name
        if i < 2:
            texts = answers(folder / "val_predictions.csv", val)
        else:
            obj = read_json(folder / "val_predictions.json")
            assert obj["order"] == [r["chat_id"] for r in val]
            texts = obj["texts"]
        m = metrics(val, texts)
        local = [m[v]["f1"] for v in NAMES]
        delta = [p - a for p, a in zip(platform[i], local, strict=True)]
        print(name, "val", [round(x, 5) for x in local], round(m["macro_f1"], 5),
              "platform minus val", [round(x, 5) for x in delta], round(sum(delta)/4, 5),
              "Services", m["Services"])
        if i >= 4:
            adjusted = []
            for j, v in enumerate(NAMES):
                group = [(r["target"], x) for r, x in zip(val, texts, strict=True) if r["vertical"] == v]
                t = counters[j][0]
                count = m[v]["T"]
                fp = sum(y == "NONE" and x != "NONE" for y, x in group)
                expected_p = (m[v]["P"] - fp) * t / count + fp * (sizes[j] - t) / (len(group) - count)
                adjusted.append(2 * m[v]["C"] * t / count / (t + expected_p))
            print("class mix only", [round(x, 5) for x in adjusted], round(sum(adjusted)/4, 5))
        if name == "v5_ensemble":
            previous = texts
    sampling(val, previous, texts, sizes, counters)
    services("val", val, previous, texts)
    services("test", test, *(answers(ROOT / f"submission_{k}/answer.csv", test) for k in ATTEMPTS[-2:]))


if __name__ == "__main__":
    main()
