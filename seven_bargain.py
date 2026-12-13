import math
from collections import defaultdict

from baseline import Encoded
from bge_signals import _seller_amounts
from round2 import digest, metrics, outer_split, paired_interval
from seven_eval import BASE, verified
from seven_fit import WINNER
from seven_math import logit, logistic
from seven_overlay import overlay
from sweep_trial import OUT, train_rows
from timeline_trial import exclusive_write
from v5_final import require


def relation(row, item):
    a = item.amount
    if not a:
        return "missing"
    prior = [(item.message - j, abs(math.log(v / a)), v) for j, v in _seller_amounts(row["messages"])
             if v and v >= 100 and j < item.message and 0.25 <= v / a <= 4]
    if not prior:
        return "missing"
    v = min(prior)[2]
    return "echo" if v == a else "discount" if v > a else "higher"


def observations(data, body, head):
    for j, (row, (s, e)) in enumerate(zip(data.rows, data.row_ranges, strict=True)):
        if s == e:
            continue
        item = data.candidates[max(range(s, e), key=body.__getitem__)]
        yield j, relation(row, item), item.text, head[j]


def calibrate(data, body, head, pooled):
    groups = defaultdict(list)
    for j, key, text, p in observations(data, body, head):
        row = data.rows[j]
        if pooled or row["vertical"] == "Services":
            groups[key].append((logit(p), int(row["target"] == text)))
    offsets = {}
    for key, items in groups.items():
        bias = 0
        for _ in range(8):
            scores = [logistic(x + bias) for x, _ in items]
            grad = sum(scores) - sum(y for _, y in items) + 4 * bias
            bias -= grad / (4 + sum(p * (1 - p) for p in scores))
        offsets[key] = bias
    return {k: v - offsets["missing"] for k, v in offsets.items()}


def main():
    rows = train_rows()
    truth, old = [], []
    runs = {k: [] for k in ("local", "pooled", "local_veto", "pooled_veto")}
    for i in range(5):
        parts = outer_split(rows, i)
        cal, ev = Encoded(parts["calibration"]), Encoded(parts["evaluation"])
        a, b = verified(BASE, i), verified(WINNER, i)
        ref = overlay(ev.rows, a, b)
        truth.extend(ev.rows)
        old.extend(ref)
        obs = list(observations(ev, a["body"], a["probabilities"]))
        for scope in ("local", "pooled"):
            offsets = calibrate(cal, a["oof"], a["row_probabilities"], scope == "pooled")
            for suffix in ("", "_veto"):
                new = ref.copy()
                for j, key, x, p in obs:
                    if ev.rows[j]["vertical"] != "Services" or key == "missing":
                        continue
                    adjusted = logistic(logit(p) + offsets.get(key, 0))
                    cut = a["thresholds"]["Services"]
                    if p >= cut > adjusted and new[j] == x:
                        new[j] = "NONE"
                    if not suffix and p < cut <= adjusted and new[j] == "NONE":
                        new[j] = x
                delta = metrics(ev.rows, new)["macro_f1"] - metrics(ev.rows, ref)["macro_f1"]
                runs[scope + suffix].append(dict(texts=new, delta=delta, offsets=offsets))
    require(metrics(truth, old)["macro_f1"] == 0.8743643510291849, "Base mismatch")
    results = {}
    for name, folds in runs.items():
        pred = [t for f in folds for t in f["texts"]]
        m = metrics(truth, pred)
        ci = paired_interval(truth, old, pred)
        wins = sum(f["delta"] > 0 for f in folds)
        print(name, m["macro_f1"], m["Services"], ci, wins)
        results[name] = dict(metrics=m, interval=ci, wins=wins, folds=folds)
    exclusive_write(OUT / "seven_bargain.json", dict(code=digest(__file__), results=results))


if __name__ == "__main__":
    main()
