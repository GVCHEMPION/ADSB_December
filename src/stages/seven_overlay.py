from boosting_trial import read_json
from candidates import extract_candidates
from round2 import digest, metrics, outer_split, paired_interval
from seven_eval import BASE, eligible, verified
from seven_fit import WINNER
from seven_raise import choose
from sweep_audit import replay
from sweep_trial import OUT, train_rows
from timeline_trial import exclusive_write
from v5_final import require


def overlay(rows, base, union):
    require(len(rows) == len(union["texts"]) == len(base["texts"]), "Missing rows")
    offset = 0
    result = []
    for r, x, y in zip(rows, base["texts"], union["texts"], strict=True):
        items = extract_candidates(r["messages"])
        end = offset + len(items)
        z = choose(items, base["body"][offset:end], x, "scaled")
        result.append(z if z != x else y)
        require((result[-1] == "NONE") == (y == "NONE"), "Price count changed")
        offset = end
    require(offset == len(base["body"]), "Body mismatch")
    return result


def main():
    rows = train_rows()
    truth, old, union, new = [], [], [], []
    wins = [0, 0]
    cached = read_json(OUT / "seven_raise.json")
    require(cached["code"] == digest("seven_raise.py"), "Rule drift")
    for i in range(5):
        ev = outer_split(rows, i)["evaluation"]
        a, b = verified(BASE, i), verified(WINNER, i)
        truth.extend(ev)
        old.extend(replay(ev, a))
        union.extend(replay(ev, b))
        texts = overlay(ev, a, b)
        check = cached["results"]["verify_all_scaled"]["folds"][i]["texts"]
        require(texts == [z if x != z else y for x, y, z in zip(a["texts"], b["texts"], check, strict=True)],
                "Overlay drift")
        new.extend(texts)
        m = metrics(ev, texts)
        for j, src in enumerate((a, b)):
            wins[j] += m["macro_f1"] > src["metrics"]["macro_f1"]
    m = metrics(truth, new)
    checks = []
    for w, src in zip(wins, (old, union), strict=True):
        ci = paired_interval(truth, src, new, repetitions=100000)
        checks.append(dict(interval=ci, wins=w, passed=eligible(m, metrics(truth, src), ci["low"], w)))
    report = dict(metrics=m, comparisons=checks, passed=all(c["passed"] for c in checks),
                  code=digest(__file__), rule=cached["code"])
    exclusive_write(OUT / "seven_overlay.json", report)
    print(report)


if __name__ == "__main__":
    main()
