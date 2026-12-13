from baseline import Encoded
from decision_trial import decision_texts
from refusal import make_records
from round2 import digest, metrics, outer_split
from seven_eval import BASE, summarize, verified
from sweep_trial import OUT, save_fold, train_rows
from v5_final import require


AVERAGE = OUT / "seven_average_smooth"


def union(data, a, b, body, head, cuts, preserve):
    scores, probs = [], []
    for r, (s, e), p, q in zip(data.rows, data.row_ranges, a[head], b[head], strict=True):
        v = r["vertical"]
        first = p >= a["thresholds"][v]
        second = q >= cuts[v]
        chosen = a if first and (preserve or not second) else b
        scores.extend(chosen[body][s:e])
        probs.append(float(first or second) if e > s else 0.0)
    return scores, probs


def main():
    rows = train_rows()
    folders = {k: OUT / f"seven_union_{k}" for k in ("both", "keep", "strict")}
    for folder in folders.values():
        folder.mkdir(exist_ok=False)
    for i in range(5):
        parts = outer_split(rows, i)
        cal, ev = Encoded(parts["calibration"]), Encoded(parts["evaluation"])
        a, b = verified(BASE, i), verified(AVERAGE, i)
        records = make_records(cal, b["oof"])
        pred = decision_texts(records, b["row_probabilities"], b["thresholds"])
        m = metrics(cal.rows, pred)
        for mode, folder in folders.items():
            cuts = b["thresholds"].copy()
            if mode == "strict":
                cuts = {v: max(p, (p + m[v]["f1"] / 2) / 2) for v, p in cuts.items()}
            keep = mode == "keep"
            oof, left = union(cal, a, b, "oof", "row_probabilities", cuts, keep)
            body, right = union(ev, a, b, "body", "probabilities", cuts, keep)
            frame = make_records(ev, body)
            threshold = dict.fromkeys(cuts, 0.5)
            texts = decision_texts(frame, right, threshold)
            alt = decision_texts(b["records"], b["probabilities"], cuts)
            require(texts == [(x if keep or y == "NONE" else y) if x != "NONE" else y
                              for x, y in zip(a["texts"], alt, strict=True)], "Union mismatch")
            result = dict(oof=oof, row_probabilities=left, body=body, probabilities=right,
                          records=frame, thresholds=threshold, texts=texts, metrics=metrics(ev.rows, texts))
            meta = dict(code=digest(__file__), cuts=cuts, mode=mode,
                        sources=[digest(src / f"fold_{i}.json") for src in (BASE, AVERAGE)])
            save_fold(folder, i, cal, ev, result, meta)
    for folder in folders.values():
        summarize(folder, rows)


if __name__ == "__main__":
    main()
