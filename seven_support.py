from collections import Counter

from baseline import Encoded
from refusal import make_records
from round2 import digest, metrics, outer_split, paired_interval
from seven_eval import BASE, eligible, verified
from seven_math import smooth
from sweep_audit import replay
from sweep_trial import OUT, train_rows
from timeline_trial import exclusive_write
from v5_final import require


NAMES = ("kasya", "kasya_aux", "ru_base", "rosberta", "vertical_four",
         "multi_4_stack", "service_verify_5", "origin_body")
MODES = ("majority", "six", "all", "median", "exact", "lower")


def support(data, base, models, train):
    head, body = ("row_probabilities", "oof") if train else ("probabilities", "body")
    frame = make_records(data, base[body])
    alternatives = [make_records(data, m[body]) for m in models]
    output = []
    for j, r in enumerate(frame):
        if r["vertical"] != "Services" or r["text"] == "NONE":
            continue
        votes = 0
        values, exact = [], []
        for records, model in zip(alternatives, models, strict=True):
            p = model[head][j]
            cut = model["thresholds"]["Services"]
            votes += p >= cut
            values.append(p)
            exact.append(p if records[j]["text"] == r["text"] else 0)
        p = base[head][j]
        mid = sum(sorted(values)[3:5]) / 2
        match = sum(sorted(exact)[3:5]) / 2
        scores = dict(median=(p+mid)/2, exact=(p+match)/2, lower=(p+sorted(values)[1])/2)
        output.append((j, r["text"], p, votes, scores))
    return output


def run():
    rows = train_rows()
    truth, old = [], []
    results = {m: [] for m in MODES}
    for i in range(5):
        parts = outer_split(rows, i)
        cal, ev = Encoded(parts["calibration"]), Encoded(parts["evaluation"])
        base = verified(BASE, i)
        models = [verified(OUT / n, i) for n in NAMES]
        require(all([r["chat_id"] for r in m["records"]] == [r["chat_id"] for r in ev.rows]
                    for m in models), "Row drift")
        truth.extend(ev.rows)
        old.extend(replay(ev.rows, base))
        left, right = support(cal, base, models, True), support(ev, base, models, False)
        t = sum(r["vertical"] == "Services" and r["target"] != "NONE" for r in cal.rows)
        for mode in MODES:
            minimum = {"majority": 5, "six": 6, "all": 8}.get(mode)
            cut = None if minimum else smooth([(s[mode], x == cal.rows[j]["target"])
                                                for j, x, _, _, s in left], t)
            texts = base["texts"].copy()
            for j, x, _, votes, scores in right:
                if minimum:
                    if votes < minimum:
                        texts[j] = "NONE"
                else:
                    texts[j] = x if scores[mode] >= cut else "NONE"
            wins = metrics(ev.rows, texts)["macro_f1"] > base["metrics"]["macro_f1"]
            results[mode].append(dict(cut=cut, texts=texts, win=wins))
    ref = metrics(truth, old)
    reports = {}
    for mode, folds in results.items():
        texts = [x for f in folds for x in f["texts"]]
        m = metrics(truth, texts)
        require(all(m[v] == ref[v] for v in ("Goods", "Realty", "Transport")), "Other category changed")
        ci = paired_interval(truth, old, texts)
        wins = sum(f["win"] for f in folds)
        errors = Counter("correct" if r["target"] == x else "none" if r["target"] == "NONE" else "wrong"
                         for r, x, y in zip(truth, old, texts, strict=True) if x != y and y == "NONE")
        reports[mode] = dict(metrics=m, interval=ci, wins=wins, removed=dict(errors), folds=folds,
                             passed=eligible(m, ref, ci["low"], wins))
        print(mode, m["macro_f1"], m["Services"], ci["low"], ci["high"], wins, errors)
    exclusive_write(OUT / "seven_support.json", dict(code=digest(__file__), results=reports))


if __name__ == "__main__":
    run()
