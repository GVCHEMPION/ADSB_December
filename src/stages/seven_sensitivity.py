from collections import Counter

from candidates import extract_candidates
from round2 import metrics, outer_split, paired_interval
from seven_eval import BASE, verified
from seven_fit import WINNER
from sweep_audit import replay
from sweep_trial import train_rows
from v5_final import require


def main():
    rows = train_rows()
    truth, old, new, last = [], [], [], []
    transitions = Counter()
    for i in range(5):
        ev = outer_split(rows, i)["evaluation"]
        a, b = verified(BASE, i), verified(WINNER, i)
        truth.extend(ev)
        old.extend(replay(ev, a))
        new.extend(replay(ev, b))
        offset = 0
        for r, x, y in zip(ev, a["texts"], b["texts"], strict=True):
            v = r["vertical"]
            items = extract_candidates(r["messages"])
            z = x
            if v == "Services" and x != "NONE":
                accepted = [item for j, item in enumerate(items, offset)
                            if a["body"][j] >= a["thresholds"][v]]
                if accepted:
                    z = max(accepted, key=lambda item: (item.message, item.start)).text
            last.append(z)
            offset += len(items)
            if x != y:
                require(y != "NONE", "Lost original price")
                transitions[v, "add" if x == "NONE" else "switch"] += 1
                transitions[v, "net"] += int(y == r["target"]) - int(x != "NONE" and x == r["target"])
        require(offset == len(a["body"]), "Candidate mismatch")
    print("union", transitions)
    print("bootstrap", paired_interval(truth, old, new, repetitions=100000))
    print("last", metrics(truth, last), paired_interval(truth, old, last),
          sum(a != b for a, b in zip(old, last, strict=True)))


if __name__ == "__main__":
    main()
