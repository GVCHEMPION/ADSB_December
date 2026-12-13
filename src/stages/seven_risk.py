from collections import Counter

from baseline import Encoded, load_rows
from boosting_trial import read_json
from round2 import metrics, outer_split, paired_interval
from seven_bargain import observations
from seven_eval import BASE, verified
from seven_fit import WINNER
from seven_overlay import overlay
from seven_raise_candidate import ROOT, SIX, apply, gate
from sweep_trial import train_rows


MODES = ("echo2", "echo4", "above2", "above4", "budget", "counter")


def decisions(rows, base, ref):
    results = {m: ref.copy() for m in MODES}
    for j, k, x, p in observations(Encoded(rows), base["body"], base["probabilities"]):
        if rows[j]["vertical"] != "Services":
            continue
        if ref[j] == x:
            for name in MODES[:4]:
                if k == "echo" or (name.startswith("above") and k == "higher"):
                    f = int(name[-1])
                    if p / (p + f * (1 - p)) < 0.368:
                        results[name][j] = "NONE"
        elif ref[j] == "NONE" and k == "discount":
            if p >= 0.08:
                results["counter"][j] = x
            if p >= 0.12:
                results["budget"][j] = x
    return results


def compare(rows, ref, out):
    c = Counter()
    for r, x, y in zip(rows, ref, out, strict=True):
        if x != y:
            c["gain" if y == r["target"] else "loss" if x == r["target"] else "tie"] += 1
    return dict(c)


def main():
    rows = train_rows()
    truth, old = [], []
    results = {m: [] for m in MODES}
    wins = Counter()
    for i in range(5):
        ev = outer_split(rows, i)["evaluation"]
        a = verified(BASE, i)
        ref = overlay(ev, a, verified(WINNER, i))
        truth.extend(ev)
        old.extend(ref)
        for m, pred in decisions(ev, a, ref).items():
            results[m].extend(pred)
            wins[m] += metrics(ev, pred)["macro_f1"] > metrics(ev, ref)["macro_f1"]
    gate()
    a = read_json(SIX / "val.json")
    val, ref = apply("val", a, read_json(ROOT / "val_gpu_predictions.json"))
    gold = load_rows("val.csv")
    for m, out in decisions(val, a, ref).items():
        pred = results[m]
        ci = paired_interval(truth, old, pred)
        print(m, "cv", metrics(truth, pred)["macro_f1"], wins[m], compare(truth, old, pred),
              ci["low"], ci["high"], "val", metrics(gold, out)["macro_f1"], compare(gold, ref, out))


if __name__ == "__main__":
    main()
