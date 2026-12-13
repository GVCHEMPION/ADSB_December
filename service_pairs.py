from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression

from boosting_trial import read_json
from multi_encoder import NAMES, fold, pool
from refusal import UNIT, _logit
from reserve_common import metric_line
from round2 import digest, metrics, paired_interval
from sweep_audit import replay, score
from sweep_trial import OUT, origin, protected, train_rows
from timeline_trial import exclusive_write
from v5_final import require


def groups(data, columns):
    mean = pool(columns)
    flags = origin(data)
    for row, (s, e) in zip(data.rows, data.row_ranges, strict=True):
        indices = {}
        for i in range(s, e):
            indices.setdefault(data.candidates[i].text, []).append(i)
        if len(indices) < 2:
            yield {}
            continue
        seller = [j for j, msg in enumerate(row["messages"]) if msg["side"]]
        n = len(row["messages"])
        features = {}
        for text, ids in indices.items():
            j = max(ids, key=mean.__getitem__)
            c = data.candidates[j]
            pos = c.message
            distances = [min([abs(i - pos) for i in seller if (i - pos) * d > 0], default=n) / n
                         for d in (-1, 1)]
            features[text] = (c.amount, [*(_logit(col[j]) for col in columns), *flags[j],
                                         pos / n, len(ids) / (e - s), bool(UNIT.search(text)), *distances])
        yield features


def difference(a, b, service):
    x, y = a[0], b[0]
    relative = (x - y) / max(abs(x), abs(y), 1) if x is not None and y is not None else 0
    z = [u - v for u, v in zip(a[1], b[1], strict=True)] + [relative]
    return z + (z if service else [0] * len(z))


def fit(cal, columns):
    x = []
    for row, items in zip(cal.rows, groups(cal, columns), strict=True):
        gold = row["target"]
        if gold in items:
            for name in items:
                if name != gold:
                    x.append(difference(items[gold], items[name], row["vertical"] == "Services"))
    x = np.asarray(x)
    model = LogisticRegression(C=1, solver="liblinear", random_state=731, max_iter=500, fit_intercept=False)
    return model.fit(np.concatenate((x, -x)), [1] * len(x) + [0] * len(x))


def main():
    rows = train_rows()
    source = OUT / "vertical_four"
    proof = read_json(source / "decision_audit.json")
    folder = OUT / "service_pairs"
    folder.mkdir(exist_ok=False)
    truth, old, new = [], [], []
    changes = Counter()
    for i in range(5):
        cal, ev, left, right, hashes = fold(rows, i, NAMES[:4])
        src = source / f"fold_{i}.json"
        require(proof["verified"] and proof["hashes"][i] == digest(src), "Expert drift")
        base = read_json(src)
        control = replay(ev.rows, base)
        model = fit(cal, left)
        texts = list(control)
        pairs = []
        for j, (row, items, (s, e), first) in enumerate(zip(
                ev.rows, groups(ev, right), ev.row_ranges, control, strict=True)):
            if row["vertical"] != "Services" or first == "NONE" or not items:
                continue
            k = max((k for k in range(s, e) if ev.candidates[k].text != first), key=base["body"].__getitem__)
            second = ev.candidates[k].text
            p = float(model.predict_proba([difference(items[second], items[first], True)])[0, 1])
            pairs.append((j, k, p))
            if p > 0.5:
                c = ev.candidates[k]
                msg = row["messages"][c.message]
                require(msg["side"] is False and msg["text"][c.start:c.end] == second, "Invalid span")
                texts[j] = second
                changes["fixed" if second == row["target"] else "lost" if first == row["target"] else "other"] += 1
        exclusive_write(folder / src.name, dict(source=digest(src), hashes=hashes, pairs=pairs, texts=texts))
        truth.extend(ev.rows)
        old.extend(control)
        new.extend(texts)
        print(i, metric_line(metrics(ev.rows, texts)))
    m = metrics(truth, new)
    require(m == score(truth, new) and m["Services"]["P"] == 621, "Invalid pooled metrics")
    report = dict(metrics=m, changes=dict(changes), interval=paired_interval(truth, old, new))
    protected()
    exclusive_write(folder / "report.json", report)
    print(report)


if __name__ == "__main__":
    main()
