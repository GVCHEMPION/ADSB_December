import re
from collections import Counter

from candidates import extract_candidates
from round2 import digest, metrics, outer_split, paired_interval
from seven_eval import BASE, eligible, verified
from seven_fit import WINNER
from sweep_audit import replay
from sweep_trial import OUT, train_rows
from timeline_trial import exclusive_write
from v5_final import require


def raise_ratio(first, other):
    if not first.amount or not other.amount:
        return 0
    ratio = other.amount / first.amount
    for scale in (1000, 1000000):
        if 0.5 <= ratio * scale <= 2 and re.fullmatch(r"\d+(?:[.,]\d+)?", other.text):
            return ratio * scale
        if 0.5 <= ratio / scale <= 2 and re.fullmatch(r"\d+(?:[.,]\d+)?", first.text):
            return ratio / scale
    return ratio


def choose(items, scores, text, mode):
    if text == "NONE":
        return text
    best = max(range(len(items)), key=scores.__getitem__)
    first = items[best]
    require(first.text == text, "Winner mismatch")
    rivals = [j for j, c in enumerate(items) if c.text != text]
    if not rivals:
        return text
    j = max(rivals, key=scores.__getitem__)
    other = items[j]
    if other.message == first.message or scores[j] < 0.6 * scores[best]:
        return text
    if mode == "later":
        return other.text if other.message > first.message else text
    if mode == "raw":
        higher = first.amount and other.amount and other.amount > first.amount
    else:
        higher = 1 < raise_ratio(first, other) <= 2
    return other.text if higher and (mode == "either" or other.message > first.message) else text


def main():
    rows = train_rows()
    report = {}
    for src in (BASE, WINNER):
        truth, old = [], []
        results = {m: [] for m in ("later", "raw", "scaled", "either")}
        for i in range(5):
            ev = outer_split(rows, i)["evaluation"]
            ref = verified(src, i)
            truth.extend(ev)
            old.extend(replay(ev, ref))
            offset = 0
            predictions = {m: [] for m in results}
            for r, text in zip(ev, ref["texts"], strict=True):
                items = extract_candidates(r["messages"])
                scores = ref["body"][offset:offset+len(items)]
                offset += len(items)
                for mode in predictions:
                    predictions[mode].append(choose(items, scores, text, mode))
            require(offset == len(ref["body"]), "Frame drift")
            for mode, texts in predictions.items():
                delta = metrics(ev, texts)["macro_f1"] - ref["metrics"]["macro_f1"]
                results[mode].append(dict(texts=texts, delta=delta))
        base = metrics(truth, old)
        for mode, folds in results.items():
            texts = [x for f in folds for x in f["texts"]]
            changes = Counter()
            for r, x, y in zip(truth, old, texts, strict=True):
                if x != y:
                    require("NONE" not in (x, y), "Decision changed")
                    changes["gain" if y == r["target"] else "loss" if x == r["target"] else "tie"] += 1
            m = metrics(truth, texts)
            ci = paired_interval(truth, old, texts)
            wins = sum(f["delta"] > 0 for f in folds)
            name = src.name + "_" + mode
            report[name] = dict(metrics=m, interval=ci, wins=wins, changes=dict(changes), folds=folds,
                                passed_vs_source=eligible(m, base, ci["low"], wins))
            print(name, changes, wins, m["macro_f1"], m["Services"]["C"], ci["low"], ci["high"])
    exclusive_write(OUT / "seven_raise.json", dict(code=digest(__file__), results=report))


if __name__ == "__main__":
    main()
