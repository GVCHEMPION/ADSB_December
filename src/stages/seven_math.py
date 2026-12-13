import math
import sys

from baseline import Encoded, VERTICALS
from boosting_trial import read_json
from decision_trial import decision_texts
from refusal import make_records
from round2 import digest, metrics, outer_split
from seven_eval import BASE, summarize, verified
from seven_llm import adjust, load
from seven_span_judge import PATH, key, prompts
from sweep_trial import OUT, save_fold, train_rows
from v5_final import require


def logit(p):
    p = min(1 - 1e-6, max(1e-6, p))
    return math.log(p / (1 - p))


def logistic(x):
    return 1 / (1 + math.exp(-x))


def smooth(items, total):
    def value(cut):
        hits = count = 0
        for p, correct in items:
            weight = 0.5 * math.erfc((cut - p) / (0.08 * math.sqrt(2)))
            count += weight
            hits += weight * correct
        return 2 * hits / (total + count)

    return max((i / 100 for i in range(1, 100)), key=value)


def pooled(groups, totals):
    data = [(logit(p), y, v) for v, items in groups.items() for p, y in items]
    slope = 1.0
    offsets = dict.fromkeys(groups, 0.0)
    for _ in range(40):
        grad, curvature = 10 * (slope - 1), 10
        g = {v: 10 * a for v, a in offsets.items()}
        h = dict.fromkeys(groups, 10.0)
        for x, y, v in data:
            p = logistic(slope * x + offsets[v])
            grad += x * (p - y)
            curvature += x * x * p * (1 - p)
            g[v] += p - y
            h[v] += p * (1 - p)
        slope -= 0.5 * grad / curvature
        for v in groups:
            offsets[v] -= 0.5 * g[v] / h[v]
    require(slope > 0, "Inverted calibration")
    cuts = {}
    for v, items in groups.items():
        scores = sorted((logistic(slope * logit(p) + offsets[v]) for p, _ in items), reverse=True)
        best = hits = 0
        for k, p in enumerate(scores, 1):
            hits += p
            best = max(best, hits / (totals[v] + k))
        cuts[v] = logistic((logit(best) - offsets[v]) / slope)
    return cuts


def thresholds(records, probs, method):
    groups = {v: [] for v in VERTICALS}
    totals = dict.fromkeys(groups, 0)
    for r, p in zip(records, probs, strict=True):
        v = r["vertical"]
        totals[v] += r["target"] != "NONE"
        if r["text"] != "NONE":
            groups[v].append((p, r["text"] == r["target"]))
    if method == "pool":
        return pooled(groups, totals)
    return {v: smooth(items, totals[v]) for v, items in groups.items()}


def change(data, body, scores, answers, mode):
    if mode.startswith("old"):
        return [adjust(mode[4:], p, answers[r["chat_id"]]) if r["vertical"] == "Services"
                and r["chat_id"] in answers else p
                for r, p in zip(data.rows, scores, strict=True)]
    result = []
    for p, prompt in zip(scores, prompts(data.rows, body, scores), strict=True):
        if prompt:
            factor = 1.5 if answers[key(prompt)] else 1 / 1.5
            p = p * factor / (1 - p + p * factor)
        result.append(p)
    return result


def main(stage):
    rows = train_rows()
    if stage == "span":
        payload = read_json(PATH)
        require(payload["source"] == digest("train.csv") and payload["client"] == digest("seven_judge.py")
                and payload["script"] == digest("seven_span_judge.py"), "Judge drift")
        answers, path = payload["answers"], PATH
        modes = ("span", "span_smooth")
    else:
        require(stage == "math", "Unknown stage")
        answers, path = load()
        modes = ("smooth", "pool", "four_smooth", "four_pool", "old_gate", "old_hard")
    folders = {m: OUT / f"seven_math_{m}" for m in modes}
    for folder in folders.values():
        folder.mkdir(exist_ok=False)
    for i in range(5):
        parts = outer_split(rows, i)
        cal, ev = Encoded(parts["calibration"]), Encoded(parts["evaluation"])
        for mode, folder in folders.items():
            src = OUT / "vertical_four" if mode.startswith("four") else BASE
            b = verified(src, i)
            meta = dict(source=digest(src / f"fold_{i}.json"), code=digest(__file__), mode=mode)
            oof, probs = b["row_probabilities"], b["probabilities"]
            limited = mode.startswith(("old", "span"))
            if limited:
                meta["judge"] = digest(path)
                oof = change(cal, b["oof"], oof, answers, mode)
                probs = change(ev, b["body"], probs, answers, mode)
            cuts = b["thresholds"].copy()
            records = make_records(cal, b["oof"])
            if mode.startswith("old"):
                from chain_crossfit import chain_thresholds
                cuts["Services"] = chain_thresholds(records, oof)["Services"]
            elif mode != "span":
                tuned = thresholds(records, oof, mode.split("_")[-1])
                cuts.update({"Services": tuned["Services"]} if limited else tuned)
            texts = decision_texts(b["records"], probs, cuts)
            if limited:
                require(all(x == y for x, y, r in zip(texts, b["texts"], ev.rows, strict=True)
                            if r["vertical"] != "Services"), "Non-Services changed")
            result = dict(b, thresholds=cuts, row_probabilities=oof, probabilities=probs,
                          texts=texts, metrics=metrics(ev.rows, texts))
            save_fold(folder, i, cal, ev, result, meta)
    for folder in folders.values():
        summarize(folder, rows)


if __name__ == "__main__":
    main(sys.argv[1])
