import math
import random

from baseline import Encoded, VERTICALS
from decision_trial import decision_texts
from refusal import make_records
from round2 import digest, metrics, outer_split, paired_interval
from seven_eval import BASE, eligible, verified
from seven_fit import WINNER
from seven_joint import OTHER
from seven_math import smooth
from seven_union import AVERAGE
from sweep_audit import replay
from sweep_trial import OUT, train_rows
from timeline_trial import exclusive_write
from v5_final import require


MODES = ("prior", "density", "weight", "agreement", "precision", "bootstrap")
RATES = dict(Services=52/560, Goods=318/911, Realty=161/580, Transport=685/1298)


def resampled(rows, rng):
    groups = {}
    for r, p in rows:
        groups.setdefault(r["group"], []).append((p, r))
    blocks = list(groups.values())
    cuts = []
    for _ in range(101):
        sample = [item for block in rng.choices(blocks, k=len(blocks)) for item in block]
        total = sum(r["target"] != "NONE" for _, r in sample)
        items = sorted(((p, r["text"] == r["target"]) for p, r in sample if r["text"] != "NONE"),
                       reverse=True)
        hits = peak = 0
        cut = 1.0
        for j, (p, hit) in enumerate(items, 1):
            hits += hit
            if j < len(items) and items[j][0] == p:
                continue
            if hits / (total + j) > peak:
                peak, cut = hits / (total + j), p
        cuts.append(cut)
    return sum(cuts) / len(cuts)


def tune(mode, records, scores, cuts):
    rng = random.Random(731)
    out = {}
    for v in VERTICALS:
        rows = [(r, p) for r, p in zip(records, scores, strict=True) if r["vertical"] == v]
        t = sum(r["target"] != "NONE" for r, _ in rows)
        c = cuts[v]
        if mode == "prior":
            ratio = t / (len(rows) - t) * (1 - RATES[v]) / RATES[v]
            c = c * ratio / (1 - c + c * ratio)
        if mode == "bootstrap":
            c = resampled(rows, rng)
        if mode == "precision" and v == "Services":
            c = 1.5 * c / (1 + 0.5 * c)
        if mode in ("weight", "agreement", "density"):
            items = [(p, r["text"] == r["target"]) for r, p in rows if r["text"] != "NONE"]
            c = smooth(items, t)
        out[v] = c
    return out


def weights(records, a, b):
    result = {}
    for v in VERTICALS:
        items = [(x, y, int(r["text"] == r["target"])) for r, x, y in zip(records, a, b, strict=True)
                 if r["vertical"] == v and r["text"] != "NONE"]
        result[v] = min((0.25, 0.5, 0.75), key=lambda w: sum(
            (x * w + y * (1 - w) - z) ** 2 for x, y, z in items))
    return result


def adjust(mode, records, a, b, w):
    result = []
    for r, x, y in zip(records, a, b, strict=True):
        p = (x + y) / 2
        if mode == "weight":
            p = y + (x - y) * w[r["vertical"]]
        if mode == "agreement":
            p = math.sqrt(x * y)
        if mode == "density" and r["n_unique"] >= 4:
            p /= p + 1.25 * (1 - p)
        result.append(p)
    return result


def main():
    rows = train_rows()
    truth, old, winner = [], [], []
    results = {m: [] for m in MODES}
    for i in range(5):
        parts = outer_split(rows, i)
        cal, ev = Encoded(parts["calibration"]), parts["evaluation"]
        a, b, avg, win = [verified(folder, i) for folder in (BASE, OTHER, AVERAGE, WINNER)]
        truth.extend(ev)
        old.extend(replay(ev, a))
        winner.extend(replay(ev, win))
        records = make_records(cal, avg["oof"])
        w = weights(records, a["row_probabilities"], b["row_probabilities"])
        for mode in MODES:
            left = adjust(mode, records, a["row_probabilities"], b["row_probabilities"], w)
            cuts = tune(mode, records, left, avg["thresholds"])
            right = adjust(mode, avg["records"], a["probabilities"], b["probabilities"], w)
            alt = decision_texts(avg["records"], right, cuts)
            texts = [x if y == "NONE" else y for x, y in zip(a["texts"], alt, strict=True)]
            require(all(x == "NONE" or y != "NONE" for x, y in zip(a["texts"], texts, strict=True)),
                    "Lost original price")
            delta = metrics(ev, texts)["macro_f1"] - a["metrics"]["macro_f1"]
            results[mode].append(dict(cuts=cuts, weights=w if mode == "weight" else {}, texts=texts, delta=delta))
    ref = metrics(truth, old)
    report = {}
    for mode, folds in results.items():
        texts = [x for f in folds for x in f["texts"]]
        m = metrics(truth, texts)
        ci = paired_interval(truth, old, texts)
        wins = sum(f["delta"] > 0 for f in folds)
        item = dict(metrics=m, wins=wins, vs_v6=ci, vs_union=paired_interval(truth, winner, texts),
                    passed=eligible(m, ref, ci["low"], wins))
        print(mode, *(round(x, 6) for x in [m["macro_f1"], *[m[v]["f1"] for v in
              ("Goods", "Realty", "Services", "Transport")], ci["low"], ci["high"],
              item["vs_union"]["low"], item["vs_union"]["high"]]), wins, item["passed"])
        report[mode] = dict(item, folds=folds)
    exclusive_write(OUT / "seven_short.json", dict(code=digest(__file__), results=report))


if __name__ == "__main__":
    main()
