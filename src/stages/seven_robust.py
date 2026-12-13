from itertools import groupby

from baseline import Encoded
from decision_trial import decision_texts
from refusal import make_records
from round2 import digest, metrics, outer_split
from seven_eval import BASE, summarize, verified
from sweep_trial import OUT, save_fold, train_rows
from v5_final import require


def cutoff(records, scores, rates):
    rows = [(p, r["text"], r["target"]) for r, p in zip(records, scores, strict=True)
            if r["vertical"] == "Services"]
    t = sum(y != "NONE" for _, _, y in rows)
    n = len(rows) - t
    require(t > 0 and n > 0, "Both classes required")
    points = {1.1: [0] * len(rates)}
    positive = correct = false = 0
    for p, tied in groupby(sorted(rows, reverse=True), key=lambda x: x[0]):
        for _, x, y in tied:
            if x != "NONE":
                positive += y != "NONE"
                false += y == "NONE"
                correct += x == y
        points[p] = [2 * correct / (t + positive + false * t * (1 - q) / (n * q)) for q in rates]
    best = [max(col) for col in zip(*points.values(), strict=True)]
    return min(points, key=lambda p: (max(a - b for a, b in zip(best, points[p], strict=True)), -p))


def main():
    rows = train_rows()
    for mode, rates in (("robust", (0.08, 0.10, 0.13)), ("prior", (0.10,))):
        folder = OUT / f"seven_{mode}"
        folder.mkdir(exist_ok=False)
        for i in range(5):
            parts = outer_split(rows, i)
            cal, ev = Encoded(parts["calibration"]), Encoded(parts["evaluation"])
            base = verified(BASE, i)
            frame = make_records(cal, base["oof"])
            p = cutoff(frame, base["row_probabilities"], rates)
            cut = dict(base["thresholds"], Services=p)
            texts = decision_texts(base["records"], base["probabilities"], cut)
            result = dict(base, texts=texts, metrics=metrics(ev.rows, texts), thresholds=cut)
            save_fold(folder, i, cal, ev, result, dict(v6=digest(BASE / f"fold_{i}.json"), rates=rates,
                                                       code=digest("seven_robust.py")))
        summarize(folder, rows)


if __name__ == "__main__":
    main()
