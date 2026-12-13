from baseline import Encoded
from decision_trial import decision_texts
from refusal import make_records
from round2 import digest, metrics, outer_split
from seven_eval import BASE, summarize, verified
from seven_math import thresholds
from sweep_trial import OUT, save_fold, train_rows
from v5_final import require


OTHER = OUT / "vertical_four"


def distribute(texts, scores, p):
    unique = {}
    for text, value in zip(texts, scores, strict=True):
        unique[text] = max(unique.get(text, 0), value)
    top = max(unique, key=unique.get)
    del unique[top]
    scale = (1 - p) / max(sum(unique.values()), 1e-12)
    return {top: p, **{t: min(p, s, scale * s) for t, s in unique.items()}}


def combine(data, a, b, body, head, joint):
    scores, probs = [], []
    for (s, e), p, q in zip(data.row_ranges, a[head], b[head], strict=True):
        if s == e:
            probs.append(0.0)
            continue
        x, y = a[body][s:e], b[body][s:e]
        if joint:
            texts = [c.text for c in data.candidates[s:e]]
            first, second = distribute(texts, x, p), distribute(texts, y, q)
            values = [(first[t] + second[t]) / 2 for t in texts]
            probs.append(max(values))
        else:
            values = [(u + v) / 2 for u, v in zip(x, y, strict=True)]
            probs.append((p + q) / 2)
        scores.extend(values)
    require(len(scores) == len(data.candidates), "Score drift")
    return scores, probs


def main():
    rows = train_rows()
    folders = {(m, k): OUT / f"seven_{m}_{k}" for m in ("joint", "average") for k in ("pool", "smooth")}
    for folder in folders.values():
        folder.mkdir(exist_ok=False)
    for i in range(5):
        parts = outer_split(rows, i)
        cal, ev = Encoded(parts["calibration"]), Encoded(parts["evaluation"])
        a, b = verified(BASE, i), verified(OTHER, i)
        for (m, k), folder in folders.items():
            oof, left = combine(cal, a, b, "oof", "row_probabilities", m == "joint")
            body, right = combine(ev, a, b, "body", "probabilities", m == "joint")
            cuts = thresholds(make_records(cal, oof), left, k)
            records = make_records(ev, body)
            texts = decision_texts(records, right, cuts)
            result = dict(oof=oof, row_probabilities=left, body=body, probabilities=right,
                          records=records, thresholds=cuts, texts=texts, metrics=metrics(ev.rows, texts))
            meta = dict(code=digest(__file__), math=digest("seven_math.py"),
                        sources=[digest(src / f"fold_{i}.json") for src in (BASE, OTHER)])
            save_fold(folder, i, cal, ev, result, meta)
    for folder in folders.values():
        summarize(folder, rows)


if __name__ == "__main__":
    main()
