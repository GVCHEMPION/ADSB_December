import argparse
from collections import Counter

from candidates import extract_candidates
from round2 import metrics, outer_split
from seven_eval import BASE, verified
from sweep_trial import OUT, train_rows
from v5_final import require


def report(rows, texts, sizes):
    counts = Counter()
    for r, x, n in zip(rows, texts, sizes, strict=True):
        if r["vertical"] != "Services":
            continue
        y = r["target"]
        counts["t"] += y != "NONE"
        counts["n"] += 1
        if x != "NONE":
            counts["p"] += 1
            counts["c"] += x == y
            counts["fp"] += y == "NONE"
            counts["wrong"] += y != "NONE" and x != y
            if n >= 4:
                counts["many_p"] += 1
                counts["many_c"] += x == y
                counts["many_fp"] += y == "NONE"
    t, n, p, c, fp = [counts[k] for k in ("t", "n", "p", "c", "fp")]
    require(p == c + fp + counts["wrong"] and 0 < t < n, "Invalid confusion counts")
    ratios = {}
    for q in (0.08, 0.10, 0.13):
        projected = q * (p - fp) / t + (1 - q) * fp / (n - t)
        ratios[q] = 2 * q * c / t / (q + projected)
    return dict(precision=c / p if p else 0, recall=c / t, stress=ratios, counts=dict(counts))


def main(names):
    rows = train_rows()
    truth = [r for i in range(5) for r in outer_split(rows, i)["evaluation"]]
    sizes = [len(extract_candidates(r["messages"])) if r["vertical"] == "Services" else 0 for r in truth]
    for folder in [BASE, *(OUT / f"seven_{name}" for name in names)]:
        texts = [x for i in range(5) for x in verified(folder, i)["texts"]]
        result = report(truth, texts, sizes)
        m = metrics(truth, texts)["Services"]
        require(all(m[k] == result["counts"][k.lower()] for k in ("T", "P", "C")), "Counts differ")
        print(folder.name, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    main(parser.parse_args().names)
