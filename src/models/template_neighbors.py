import re

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from baseline import Encoded
from bge_signal_trial import ROOT, side
from boosting_trial import candidate_labels, read_json
from reserve_common import VERTICALS
from round2 import outer_split
from sweep_audit import audit
from sweep_body import matrices, run_body
from sweep_trial import OUT, V5, finish, inputs, origin, save_fold
from v5_final import require


def template(row, candidate):
    messages = row["messages"]
    pos = candidate.message
    text = messages[pos]["text"]
    require(messages[pos]["side"] is False and text[candidate.start:candidate.end] == candidate.text,
            "Source span differs")
    focus = text[max(0, candidate.start - 90):candidate.start] + " [цена] " + text[candidate.end:candidate.end + 90]
    parts = [focus, focus]
    for i, label in ((pos - 1, "до"), (pos + 1, "после")):
        if 0 <= i < len(messages):
            message = messages[i]
            role = "продавец" if message["side"] else "покупатель"
            parts.append(f"{label} {role}: {message['text'][:90]}")
    return " ".join(re.sub(r"\d+", "#", " ".join(parts)).lower().split())


def index(data):
    grouped = {v: [] for v in VERTICALS}
    for row, (s, e) in zip(data.rows, data.row_ranges, strict=True):
        for i in range(s, e):
            grouped[row["vertical"]].append((i, template(row, data.candidates[i])))
    return grouped


def neighbors(fit, cal, ev):
    train_groups = {r["group"] for r in fit.rows}
    require(all(r["group"] not in train_groups for d in (cal, ev) for r in d.rows), "Index leakage")
    labels = candidate_labels(fit)
    train = index(fit)
    queries = [index(d) for d in (cal, ev)]
    results = [np.zeros((len(d.candidates), 3), dtype=np.float32) for d in (cal, ev)]
    for v in VERTICALS:
        ids, texts = zip(*train[v])
        tfidf = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
        bank = tfidf.fit_transform(texts)
        for query, output in zip(queries, results, strict=True):
            for start in range(0, len(query[v]), 128):
                indices, targets = zip(*query[v][start:start + 128])
                similarities = linear_kernel(tfidf.transform(targets), bank)
                for i, scores in zip(indices, similarities, strict=True):
                    nearest = scores.argsort(kind="stable")[-15:]
                    mass = total = 0.0
                    for j in nearest:
                        label = labels[ids[j]]
                        output[i, label] = scores[j]
                        mass += label * scores[j] ** 2
                        total += scores[j] ** 2
                    output[i, 2] = mass / total if total else 0
    return results


def main():
    torch.set_num_threads(3)
    rows, tags = inputs()
    folder = OUT / "template_neighbors"
    folder.mkdir(exist_ok=False)
    for i in range(5):
        parts = outer_split(rows, i)
        path = ROOT / f"fold_{i}"
        cal, a, _ = side(path, "calibration", parts["calibration"])
        ev, b, _ = side(path, "evaluation", parts["evaluation"])
        x, y = matrices(i, cal, ev, a, b, tags)
        left, right = neighbors(Encoded(parts["fit"]), cal, ev)
        result = run_body(cal, ev, np.column_stack((x, origin(cal), left)).astype(np.float32),
                          np.column_stack((y, origin(ev), right)).astype(np.float32))
        save_fold(folder, i, cal, ev, result, {"k": 15, "ngram": [3, 5]})
    finish(folder, rows)
    audit(folder, rows, read_json(V5 / "folds.json"))


if __name__ == "__main__":
    main()
