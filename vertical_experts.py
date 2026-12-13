import re

import numpy as np

from baseline import Encoded
from boosting_trial import candidate_labels, read_json
from chain_crossfit import chain_thresholds
from decision_trial import decision_texts
from refusal import make_records
from reserve_common import VERTICALS
from round2 import digest, metrics, outer_split, paired_interval
from service_roles import SOURCE, describe, evaluate, fit_text
from service_verify import blend
from sweep_trial import OUT, origin, save_fold, train_rows
from v5_final import require


def augment(text):
    return " ".join(re.sub(r"[^\w\s?#\[\]]+", " ", text.replace("ё", "е")).split())


def corpus(data):
    flags = origin(data)
    result = []
    for row, (s, e) in zip(data.rows, data.row_ranges, strict=True):
        require(row["vertical"] in VERTICALS, "Unknown vertical")
        for i in range(s, e):
            result.append((row["vertical"], describe(row, data.candidates[i], flags[i], True)))
    require(len(result) == len(data.candidates), "Missing text")
    return result


def select(docs, vertical):
    return zip(*[(i, text if vertical else f"{v} {text}") for i, (v, text) in enumerate(docs)
                 if vertical is None or v == vertical])


def predict(corpora, labels, separate, augmented):
    train, *queries = corpora
    result = [np.full(len(q), np.nan) for q in queries]
    for vertical in VERTICALS if separate else (None,):
        ids, docs = select(train, vertical)
        gold = labels[list(ids)]
        if augmented:
            docs += tuple(map(augment, docs))
            gold = np.concatenate((gold, gold))
        vectorizer, model = fit_text(docs, gold)
        for query, scores in zip(queries, result, strict=True):
            indices, texts = select(query, vertical)
            scores[list(indices)] = model.predict_proba(vectorizer.transform(texts))[:, 1]
    require(all(np.isfinite(s).all() for s in result), "Incomplete routing")
    return result


def mix(data, body, head, scores):
    scaled = blend(data, body, head, scores, True)
    return [(x + y) / 2 for x, y in zip(head, scaled, strict=True)]


def main():
    rows = train_rows()
    proof = read_json(SOURCE / "decision_audit.json")
    folders = {(sep, aug): OUT / ("vertical_" + ("four" if sep else "one") + ("_aug" if aug else ""))
               for sep in (True, False) for aug in (False, True)}
    for folder in folders.values():
        folder.mkdir(exist_ok=False)
    truth, old, dialogue = [], [], []
    outputs = {k: [] for k in folders}
    for i in range(5):
        parts = outer_split(rows, i)
        groups = [{r["group"] for r in parts[k]} for k in ("fit", "calibration", "evaluation")]
        require(sum(map(len, groups)) == len(set.union(*groups)), "Outer group leakage")
        fit, cal, ev = [Encoded(parts[k]) for k in ("fit", "calibration", "evaluation")]
        src = SOURCE / f"fold_{i}.json"
        require(proof["verified"] and proof["hashes"][i] == digest(src), "Source drift")
        base = read_json(src)
        ref = read_json(OUT / "roles_dialogue" / src.name)
        require(ref["metadata"]["source"] == digest(src), "Dialogue source drift")
        truth.extend(ev.rows)
        old.extend(base["texts"])
        dialogue.extend(ref["texts"])
        corpora = [corpus(data) for data in (fit, cal, ev)]
        labels = candidate_labels(fit)
        for key, folder in folders.items():
            a, b = predict(corpora, labels, *key)
            oof = mix(cal, base["oof"], base["row_probabilities"], a)
            probs = mix(ev, base["body"], base["probabilities"], b)
            cut = chain_thresholds(make_records(cal, base["oof"]), oof)
            texts = decision_texts(base["records"], probs, cut)
            if key == (True, False):
                require(all(r["vertical"] != "Services" or x == y for r, x, y in
                            zip(ev.rows, texts, ref["texts"], strict=True)), "Services replay differs")
            result = dict(base, row_probabilities=oof, probabilities=probs, thresholds=cut,
                          texts=texts, metrics=metrics(ev.rows, texts))
            save_fold(folder, i, cal, ev, result, dict(source=digest(src), separate=key[0], augmented=key[1]))
            outputs[key].extend(texts)
    for key, folder in folders.items():
        evaluate(folder, rows, truth, old)
        print(folder.name, "vs dialogue", paired_interval(truth, dialogue, outputs[key]))
        for j, name in enumerate(("routing", "augmentation")):
            if key[j]:
                other = list(key)
                other[j] = False
                print(folder.name, name, paired_interval(truth, outputs[tuple(other)], outputs[key]))


if __name__ == "__main__":
    main()
