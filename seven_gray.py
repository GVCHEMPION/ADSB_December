import math
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression

from boosting_trial import candidate_indices, candidate_labels
from cb_crossfit import row_folds
from decision_trial import decision_texts
from multi_encoder import NAMES, fold
from refusal import UNIT, _logit
from round2 import digest, metrics
from seven_eval import BASE, summarize, verified
from sweep_trial import OUT, origin, save_fold, train_rows
from v5_final import require


def features(data, columns):
    flags = origin(data)
    x = []
    for r, (s, e) in zip(data.rows, data.row_ranges, strict=True):
        counts = Counter(c.text for c in data.candidates[s:e])
        best = []
        for col in columns:
            unique = {}
            for i in range(s, e):
                text = data.candidates[i].text
                unique[text] = max(unique.get(text, 0), col[i])
            best.append(sorted(unique.items(), key=lambda pair: -pair[1])[:2])
        for i in range(s, e):
            c = data.candidates[i]
            logits = [_logit(col[i]) for col in columns]
            rivals = [next((p for t, p in top if t != c.text), 0) for top in best]
            msg = r["messages"][c.message]["text"]
            values = logits + [col[i] - p for col, p in zip(columns, rivals, strict=True)]
            values.extend([sum(top[0][0] == c.text for top in best), *flags[i], math.log1p(len(msg)),
                           math.log1p(e - s), math.log1p(len(counts)), counts[c.text] / (e - s),
                           "?" in msg, bool(UNIT.search(c.text))])
            x.append(values + (values if r["vertical"] == "Services" else [0] * len(values)))
    return np.asarray(x)


def probabilities(cal, ev, x, y, pooled):
    labels = candidate_labels(cal)
    splits = row_folds(cal.rows)

    def selected(ids):
        return candidate_indices(cal, [j for j in ids if pooled or cal.rows[j]["vertical"] == "Services"])

    def fit(ids):
        return LogisticRegression(C=1, solver="liblinear", random_state=731, max_iter=500).fit(
            x[ids], labels[ids])

    a = np.full(len(x), np.nan)
    for i, held in enumerate(splits):
        train = selected([j for k, block in enumerate(splits) if k != i for j in block])
        ids = candidate_indices(cal, held)
        a[ids] = fit(train).predict_proba(x[ids])[:, 1]
    b = fit(selected(range(len(cal.rows)))).predict_proba(y)[:, 1]
    require(np.isfinite(a).all() and np.isfinite(b).all(), "Incomplete calibration")
    return a, b


def gray(data, body, head, scores):
    result = list(head)
    for j, (r, (s, e)) in enumerate(zip(data.rows, data.row_ranges, strict=True)):
        if r["vertical"] == "Services" and s < e and 0.10 <= head[j] < 0.73:
            idx = max(range(s, e), key=body.__getitem__)
            result[j] = (head[j] + float(scores[idx])) / 2
    return result


def main():
    rows = train_rows()
    folders = [OUT / "seven_gray", OUT / "seven_gray_pool"]
    for folder in folders:
        folder.mkdir(exist_ok=False)
    for i in range(5):
        cal, ev, left, right, hashes = fold(rows, i, NAMES[:4])
        base = verified(BASE, i)
        x, y = features(cal, left), features(ev, right)
        for pooled, folder in zip((False, True), folders, strict=True):
            a, b = probabilities(cal, ev, x, y, pooled)
            oof = gray(cal, base["oof"], base["row_probabilities"], a)
            probs = gray(ev, base["body"], base["probabilities"], b)
            texts = decision_texts(base["records"], probs, base["thresholds"])
            result = dict(base, row_probabilities=oof, probabilities=probs, texts=texts, metrics=metrics(ev.rows, texts))
            save_fold(folder, i, cal, ev, result, dict(v6=digest(BASE / f"fold_{i}.json"), sources=hashes,
                                                       code=digest("seven_gray.py"), pooled=pooled))
    for folder in folders:
        summarize(folder, rows)


if __name__ == "__main__":
    main()
