import numpy as np

from baseline import Encoded
from boosting_trial import candidate_labels, read_json
from round2 import digest, outer_split, paired_interval
from service_roles import SOURCE, describe, documents, evaluate, fit_text, save_adjusted
from sweep_trial import OUT, origin, train_rows
from vertical_experts import augment
from v5_final import require


def past(data, flags):
    result = []
    for row, (s, e) in zip(data.rows, data.row_ranges, strict=True):
        require(row["vertical"] == "Services", "Unexpected category")
        for i in range(s, e):
            c = data.candidates[i]
            repeated = c.amount is not None and any(
                j.message < c.message and j.amount == c.amount for j in data.candidates[s:e])
            result.append(describe(row, c, (flags[i][0], False, repeated), True, prior_only=True))
    return result


def main():
    rows = train_rows()
    proof = read_json(SOURCE / "decision_audit.json")
    folders = [OUT / f"services_aug_{name}" for name in ("duplicate", "punctuation", "past")]
    for folder in folders:
        folder.mkdir(exist_ok=False)
    truth, reference, control = [], [], []
    for i in range(5):
        parts = outer_split(rows, i)
        groups = [{r["group"] for r in parts[k]} for k in ("fit", "calibration", "evaluation")]
        require(sum(map(len, groups)) == len(set.union(*groups)), "Outer group leakage")
        fit = Encoded([r for r in parts["fit"] if r["vertical"] == "Services"])
        cal, ev = Encoded(parts["calibration"]), Encoded(parts["evaluation"])
        src = SOURCE / f"fold_{i}.json"
        require(proof["verified"] and proof["hashes"][i] == digest(src), "Source drift")
        base = read_json(src)
        ref = read_json(OUT / "roles_dialogue" / src.name)
        require(ref["metadata"]["source"] == digest(src), "Reference drift")
        truth.extend(ev.rows)
        reference.extend(ref["texts"])
        flags = origin(fit)
        docs = [text for _, text in documents(fit, flags, True)]
        labels = candidate_labels(fit)
        queries = [list(zip(*documents(data, origin(data), True))) for data in (cal, ev)]
        for folder, copy in zip(folders, (docs, list(map(augment, docs)), past(fit, flags)), strict=True):
            require(len(copy) == len(docs) == len(labels), "Augmentation alignment")
            vectorizer, model = fit_text(docs + copy, np.concatenate((labels, labels)))
            outputs = []
            for data, (idx, texts) in zip((cal, ev), queries, strict=True):
                scores = np.full(len(data.candidates), np.nan)
                scores[list(idx)] = model.predict_proba(vectorizer.transform(texts))[:, 1]
                outputs.append(scores)
            save_adjusted(folder, i, cal, ev, base, *outputs, dict(source=digest(src), weight=0.25))
    for folder in folders:
        evaluate(folder, rows, truth, reference, OUT / "roles_dialogue")
        texts = [t for i in range(5) for t in read_json(folder / f"fold_{i}.json")["texts"]]
        if not control:
            control = texts
        else:
            print(folder.name, "vs duplicate", paired_interval(truth, control, texts))


if __name__ == "__main__":
    main()
