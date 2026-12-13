import re
import sys
from collections import Counter

from baseline import Encoded
from candidates import extract_candidates
from decision_trial import decision_texts
from refusal import make_records
from round2 import digest, metrics, outer_split, paired_interval
from service_roles import fit_text
from seven_eval import BASE, eligible, verified
from seven_math import smooth
from sweep_audit import replay
from sweep_trial import OUT, origin, train_rows
from timeline_trial import exclusive_write
from v5_final import require


POSITIVE = ("offer", "budget")
MODES = ("binary", "intent", "pairs")
TEMPLATES = (
    ("offer", "за {} сделаете?", "tariff", "у вас стоимость {}?"),
    ("budget", "мой бюджет {}", "other_price", "мне предлагали за {}"),
    ("offer", "готов заплатить {}", "expense", "за доставку ещё {}?"),
    ("budget", "у меня максимум {}", "tariff", "у вас минимум {}?"),
    ("offer", "давайте за {}", "other_price", "другие делают за {}"),
    ("budget", "рассчитываю на {}", "expense", "скидка будет {}?"),
    ("offer", "за {} сможете приехать?", "tariff", "выезд стоит {}?"),
    ("budget", "могу выделить только {}", "other_price", "раньше платил {}"),
)


def intent(row, item, flags):
    text = row["messages"][item.message]["text"].lower()
    if row["target"] == item.text:
        return "budget" if re.search(r"бюджет|максим|потолок|рассчитыв|не более|не выше|до\s*\d", text) else "offer"
    if flags[0]:
        return "echo"
    if re.search(r"доставк|скидк|доплат|предоплат|аванс", text):
        return "expense"
    if re.search(r"предлагал|другие|раньше|у других|конкурент|уже делал", text):
        return "other_price"
    if re.match(r"\s*(?:км|час|метр|минут|тонн|кг|шт|м2|м²|дней|человек)", text[item.end:]):
        return "quantity"
    if re.search(r"стоит|стоимость|тариф|цена|за час|сколько|у вас", text):
        return "tariff"
    return "rest"


def document(row, item, flags):
    messages = row["messages"]
    text = messages[item.message]["text"]
    require(not messages[item.message]["side"] and text[item.start:item.end] == item.text, "Bad span")
    marked = text[max(0, item.start-120):item.start] + " [сумма] " + text[item.end:item.end+120]
    parts = [marked, marked, "валюта" if re.search(r"[а-я₽]", item.text.lower()) else "число"]
    if flags[0]:
        parts.append("повтор продавца")
    for j in (item.message - 1, item.message + 1):
        if 0 <= j < len(messages):
            parts.append(("продавец " if messages[j]["side"] else "покупатель ") + messages[j]["text"][:120])
    return " ".join(re.sub(r"\d+", "#", " ".join(parts)).lower().split())


def synthetic(amount, index):
    a, left, b, right = TEMPLATES[index % len(TEMPLATES)]
    prefix = ("", "здравствуйте, ", "а ", "подскажите, ", "добрый день! ")[index // len(TEMPLATES) % 5]
    result = []
    for label, template in ((a, left), (b, right)):
        text = prefix + template.format(amount)
        row = dict(messages=[dict(side=False, text=text)])
        hits = [x for x in extract_candidates(row["messages"]) if x.text == amount]
        if len(hits) != 1:
            return []
        result.append((document(row, hits[0], (False,) * 3), label))
    return result


def natural_pairs(fit, flags):
    examples = {True: [], False: []}
    for r, (s, e) in zip(fit.rows, fit.row_ranges, strict=True):
        counts = Counter(c.message for c in fit.candidates[s:e])
        for i in range(s, e):
            c = fit.candidates[i]
            if flags[i][0] or counts[c.message] != 1 or not re.fullmatch(r"\d{3,6}", c.text):
                continue
            label = intent(r, c, flags[i])
            if label == "rest" or (label not in POSITIVE and r["target"] != "NONE"):
                continue
            examples[label in POSITIVE].append((r, c, label))
    require(all(examples.values()), "No donor examples")
    pairs, copies = [], []
    for i, (r, c, _) in enumerate(examples[True] + examples[False]):
        if c.message == 0:
            continue
        prefix = r["messages"][c.message - 1]
        if c.text in prefix["text"]:
            continue
        new, control = [], []
        for pool in examples.values():
            donor, item, label = pool[i % len(pool)]
            raw = donor["messages"][item.message]["text"]
            msg = dict(side=False, text=raw[:item.start] + c.text + raw[item.end:])
            row = dict(messages=[prefix, msg])
            hits = [x for x in extract_candidates(row["messages"]) if x.message == 1]
            if len(hits) != 1 or hits[0].text != c.text:
                break
            new.append((document(row, hits[0], (False,) * 3), label))
            control.append((document(donor, item, (False,) * 3), label))
        if len(new) == 2:
            pairs.extend(new)
            copies.extend(control)
    require(len(pairs) == len(copies) > 0, "Pair alignment failed")
    return pairs, copies


def training(rows, natural):
    fit = Encoded([r for r in rows if r["vertical"] == "Services"])
    flags = origin(fit)
    real, pairs = [], []
    for r, (s, e) in zip(fit.rows, fit.row_ranges, strict=True):
        for i in range(s, e):
            item = fit.candidates[i]
            label = intent(r, item, flags[i])
            real.append((document(r, item, flags[i]), label))
            if not natural and label in POSITIVE and re.fullmatch(r"\d[\d .,]*[а-яА-Я₽]*", item.text):
                pairs.extend(synthetic(item.text, i))
    if natural:
        pairs, copies = natural_pairs(fit, flags)
        return real, pairs, copies
    require(pairs and len(pairs) % 2 == 0, "Missing pairs")
    return real, pairs, []


def queries(data, scores):
    flags = origin(data)
    items = {}
    for j, (r, (s, e)) in enumerate(zip(data.rows, data.row_ranges, strict=True)):
        if r["vertical"] == "Services" and s < e:
            i = max(range(s, e), key=scores.__getitem__)
            items[j] = document(r, data.candidates[i], flags[i])
    return items


def classify(samples, docs, binary):
    train, labels = zip(*samples)
    outputs = {}
    for label in (["yes"] if binary else sorted(set(labels))):
        gold = [int(y in POSITIVE if binary else y == label) for y in labels]
        vectorizer, model = fit_text(train, gold)
        outputs[label] = model.predict_proba(vectorizer.transform(docs))[:, 1]
    if binary:
        return outputs["yes"].tolist()
    return ((outputs["offer"] + outputs["budget"]) / sum(outputs.values())).tolist()


def main(natural=False):
    rows = train_rows()
    truth, old, counts = [], [], []
    modes = ("intent", "copies", "natural") if natural else MODES
    results = {m + k: [] for m in modes for k in ("", "_fixed")}
    for i in range(5):
        split = outer_split(rows, i)
        groups = [set(r["group"] for r in split[k]) for k in ("fit", "calibration", "evaluation")]
        require(sum(map(len, groups)) == len(set.union(*groups)), "Group leakage")
        real, pairs, copies = training(split["fit"], natural)
        counts.append(dict(real=dict(Counter(y for _, y in real)), pairs=len(pairs)//2))
        cal, ev = Encoded(split["calibration"]), Encoded(split["evaluation"])
        base = verified(BASE, i)
        truth.extend(ev.rows)
        old.extend(replay(ev.rows, base))
        frame = make_records(cal, base["oof"])
        left, right = queries(cal, base["oof"]), queries(ev, base["body"])
        total = sum(r["target"] != "NONE" and r["vertical"] == "Services" for r in cal.rows)
        for mode in modes:
            extra = {"pairs": pairs, "natural": pairs, "copies": copies}.get(mode, [])
            scores = classify(real + extra,
                              [*left.values(), *right.values()], mode == "binary")
            probs = list(base["probabilities"])
            for j, p in zip(right, scores[len(left):], strict=True):
                probs[j] = 0.8 * probs[j] + 0.2 * p
            items = [(0.8 * base["row_probabilities"][j] + 0.2 * p, frame[j]["target"] == frame[j]["text"])
                     for j, p in zip(left, scores[:len(left)], strict=True)]
            for suffix, cut in (("", smooth(items, total)), ("_fixed", base["thresholds"]["Services"])):
                texts = decision_texts(base["records"], probs, dict(base["thresholds"], Services=cut))
                require(all(x == y for x, y, r in zip(texts, base["texts"], ev.rows, strict=True)
                            if r["vertical"] != "Services"), "Non-Services changed")
                delta = metrics(ev.rows, texts)["macro_f1"] - base["metrics"]["macro_f1"]
                results[mode + suffix].append(dict(texts=texts, delta=delta, cut=cut))
        print(i, counts[-1], flush=True)
    ref = metrics(truth, old)
    reports = {}
    for suffix in ("", "_fixed"):
        previous = old
        for mode in modes:
            name = mode + suffix
            folds = results[name]
            texts = [x for f in folds for x in f["texts"]]
            m = metrics(truth, texts)
            ci = paired_interval(truth, old, texts)
            wins = sum(f["delta"] > 0 for f in folds)
            report = dict(metrics=m, vs_v6=ci, vs_previous=paired_interval(truth, previous, texts),
                          wins=wins, passed=eligible(m, ref, ci["low"], wins))
            print(name, m["macro_f1"], m["Services"], wins, ci["low"], ci["high"], report["vs_previous"])
            reports[name] = dict(report, folds=folds)
            previous = texts
    name = "seven_natural.json" if natural else "seven_intent.json"
    exclusive_write(OUT / name, dict(code=digest(__file__), counts=counts, results=reports))


if __name__ == "__main__":
    main(sys.argv[1:] == ["natural"])
