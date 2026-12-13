import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from baseline import Encoded
from boosting_trial import candidate_labels, read_json
from chain_crossfit import chain_thresholds
from decision_trial import decision_texts
from multi_encoder import NAMES, fold
from refusal import make_records
from round2 import digest, metrics, outer_split, paired_interval
from service_verify import predict
from sweep_audit import audit
from sweep_trial import OUT, V5, finish, origin, save_fold, train_rows
from timeline_trial import exclusive_write
from v5_final import require


SOURCE = OUT / "service_verify_5"


def describe(row, item, flags, context, prior_only=False):
    messages = row["messages"]
    pos = item.message
    text = messages[pos]["text"]
    require(messages[pos]["side"] is False and text[item.start:item.end] == item.text, "Buyer span changed")
    center = text[max(0, item.start - 150):item.start] + " [сумма] " + text[item.end:item.end + 150]
    parts = [center]
    if context:
        parts += [center] + [label for label, active in zip(
            ("цена продавца ранее", "продавец повторил", "покупатель повторил"), flags, strict=True) if active]
        for step, when in ((-1, "до"), (1, "после")):
            if prior_only and step == 1:
                break
            seen = set()
            j = pos + step
            while 0 <= j < len(messages) and len(seen) < 2:
                msg = messages[j]
                if msg["side"] not in seen:
                    role = "продавец" if msg["side"] else "покупатель"
                    parts.append(f"{when} {role}: {msg['text'][:140]}")
                    seen.add(msg["side"])
                j += step
    return " ".join(re.sub(r"\d+", "#", " ".join(parts)).lower().split())


def documents(data, flags, context):
    return [(i, describe(row, data.candidates[i], flags[i], context))
            for row, (s, e) in zip(data.rows, data.row_ranges, strict=True)
            if row["vertical"] == "Services" for i in range(s, e)]


def fit_text(docs, labels):
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    model = LogisticRegression(C=4, solver="liblinear", random_state=731, max_iter=500)
    model.fit(vectorizer.fit_transform(docs), labels)
    return vectorizer, model


def lexical(fit, cal, ev, flags, context):
    ids, docs = zip(*documents(fit, flags[0], context))
    vectorizer, model = fit_text(docs, np.asarray(candidate_labels(fit))[list(ids)])
    result = []
    for data, values in zip((cal, ev), flags[1:], strict=True):
        indices, docs = zip(*documents(data, values, context))
        scores = np.zeros(len(data.candidates))
        scores[list(indices)] = model.predict_proba(vectorizer.transform(docs))[:, 1]
        result.append(scores)
    return result


def adjust(data, body, head, scores, weight):
    updated = list(head)
    for i, (row, (s, e)) in enumerate(zip(data.rows, data.row_ranges, strict=True)):
        if row["vertical"] == "Services" and s < e:
            j = max(range(s, e), key=body.__getitem__)
            require(0 <= scores[j] <= 1, "Invalid role score")
            updated[i] = (1 - weight) * head[i] + weight * float(scores[j])
    return updated


def errors(rows, texts):
    result = Counter()
    for r, text in zip(rows, texts, strict=True):
        if r["vertical"] == "Services" and text != r["target"]:
            result["miss" if text == "NONE" else "false_price" if r["target"] == "NONE" else "wrong"] += 1
    return dict(result)


def evaluate(folder, rows, truth, old, source=SOURCE):
    goal = finish(folder, rows)
    audit(folder, rows, read_json(V5 / "folds.json"))
    folds = [read_json(folder / f"fold_{i}.json") for i in range(5)]
    texts = [t for f in folds for t in f["texts"]]
    improved = sum(f["metrics"]["Services"]["f1"] >
                   read_json(source / f"fold_{i}.json")["metrics"]["Services"]["f1"]
                   for i, f in enumerate(folds))
    evidence = dict(source=source.name, interval=paired_interval(truth, old, texts), improved=improved,
                    services=metrics(truth, texts)["Services"], errors=errors(truth, texts))
    exclusive_write(folder / "vs_leader.json", evidence)
    print("LEADER", folder.name, evidence, flush=True)
    return goal


def save_adjusted(folder, i, cal, ev, base, a, b, metadata):
    weight = metadata["weight"]
    oof = adjust(cal, base["oof"], base["row_probabilities"], a, weight)
    probs = adjust(ev, base["body"], base["probabilities"], b, weight)
    cut = chain_thresholds(make_records(cal, base["oof"]), oof)
    texts = decision_texts(base["records"], probs, cut)
    require(all(r["vertical"] == "Services" or u == v for r, u, v in
                zip(ev.rows, base["texts"], texts, strict=True)), "Other category changed")
    result = dict(base, row_probabilities=oof, probabilities=probs, thresholds=cut,
                  texts=texts, metrics=metrics(ev.rows, texts))
    save_fold(folder, i, cal, ev, result, metadata)


def main():
    rows = train_rows()
    proof = read_json(SOURCE / "decision_audit.json")
    folders = [OUT / f"roles_{k}" for k in ("local", "dialogue", "combined")]
    for folder in folders:
        folder.mkdir(exist_ok=False)
    truth, old = [], []
    for i in range(5):
        source = SOURCE / f"fold_{i}.json"
        require(proof["verified"] and proof["hashes"][i] == digest(source), "Source changed")
        base = read_json(source)
        cal, ev, left, right, hashes = fold(rows, i, NAMES[:4])
        stack = OUT / "multi_5_stack" / source.name
        require(base["metadata"]["source"] == digest(stack) and
                read_json(stack)["metadata"]["sources"] == hashes, "Encoder mismatch")
        fit = Encoded([r for r in outer_split(rows, i)["fit"] if r["vertical"] == "Services"])
        groups = [{r["group"] for r in data.rows} for data in (fit, cal, ev)]
        require(sum(map(len, groups)) == len(set.union(*groups)), "Outer group leakage")
        flags = [origin(data) for data in (fit, cal, ev)]
        local, dialogue = [lexical(fit, cal, ev, flags, mode) for mode in (False, True)]
        x, y = [np.column_stack((*cols, local[j], dialogue[j], flags[j + 1]))
                for j, cols in enumerate((left, right))]
        both = predict(cal, ev, x, y, np.asarray(candidate_labels(cal)))
        truth.extend(ev.rows)
        old.extend(base["texts"])
        for folder, (a, b), weight in zip(folders, (local, dialogue, both), (0.25, 0.25, 0.5), strict=True):
            save_adjusted(folder, i, cal, ev, base, a, b, {"source": digest(source), "weight": weight})
    for folder in folders:
        if evaluate(folder, rows, truth, old):
            break


if __name__ == "__main__":
    main()
