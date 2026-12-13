from bge_signals import _seller_amounts
from candidates import extract_candidates
from round2 import digest, metrics, outer_split, paired_interval
from seven_eval import BASE, verified
from seven_fit import WINNER
from seven_joint import OTHER
from seven_overlay import overlay
from sweep_trial import OUT, train_rows
from timeline_trial import exclusive_write
from v5_final import require


def lower_offer(row, item):
    a = item.amount
    if not a:
        return False
    prior = [(item.message - j, v) for j, v in _seller_amounts(row["messages"])
             if v and v >= 100 and j < item.message and 0.25 <= v / a <= 4]
    return bool(prior) and a < min(prior)[1]


def main():
    rows = train_rows()
    truth, old = [], []
    runs = {k: [] for k in ("plain", "half", "agree", "both")}
    for i in range(5):
        ev = outer_split(rows, i)["evaluation"]
        a, b, expert = [verified(folder, i) for folder in (BASE, WINNER, OTHER)]
        ref = overlay(ev, a, b)
        truth.extend(ev)
        old.extend(ref)
        texts = {k: ref.copy() for k in runs}
        offset = 0
        for j, r in enumerate(ev):
            items = extract_candidates(r["messages"])
            start = offset
            offset += len(items)
            p = a["probabilities"][j]
            if not items or r["vertical"] != "Services" or ref[j] != "NONE" or p < 0.08:
                continue
            item = items[max(range(start, offset), key=a["body"].__getitem__) - start]
            if not lower_offer(r, item):
                continue
            agree = expert["records"][j]["text"] == item.text
            half = p >= a["thresholds"]["Services"] / 2
            for name, take in (("plain", True), ("half", half), ("agree", agree), ("both", half and agree)):
                if take:
                    texts[name][j] = item.text
        require(offset == len(a["body"]), "Body drift")
        for name, out in texts.items():
            runs[name].append(dict(texts=out, delta=metrics(ev, out)["macro_f1"] - metrics(ev, ref)["macro_f1"]))
    require(metrics(truth, old)["macro_f1"] == 0.8743643510291849, "Reference mismatch")
    results = {}
    for name, folds in runs.items():
        pred = [t for f in folds for t in f["texts"]]
        m = metrics(truth, pred)
        ci = paired_interval(truth, old, pred)
        wins = sum(f["delta"] > 0 for f in folds)
        print(name, m["macro_f1"], m["Services"], ci, wins)
        results[name] = dict(metrics=m, interval=ci, wins=wins, folds=folds)
    exclusive_write(OUT / "seven_counteroffer.json", dict(code=digest(__file__), results=results))


if __name__ == "__main__":
    main()
