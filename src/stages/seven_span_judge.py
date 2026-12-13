import hashlib
from concurrent.futures import ThreadPoolExecutor

from candidates import extract_candidates
from round2 import digest, outer_split
from seven_eval import BASE, verified
from seven_judge import ROOT, SYSTEM, ask
from sweep_trial import train_rows
from timeline_trial import exclusive_write
from v5_final import require


PATH = ROOT / "span.json"


def question(row, item):
    lines = []
    for i, msg in enumerate(row["messages"]):
        if abs(i - item.message) > 5:
            continue
        text = msg["text"][:280]
        if i == item.message:
            raw = msg["text"]
            require(not msg["side"] and raw[item.start:item.end] == item.text, "Bad buyer span")
            text = raw[max(0, item.start-220):item.start] + "[[" + item.text + "]]" + raw[item.end:item.end+220]
        lines.append(("Продавец: " if msg["side"] else "Покупатель: ") + text)
    return "\n".join(lines) + (
        "\nУслуги. Покупатель готов заплатить выделенную [[сумму]] за услугу? "
        "Предложение в форме вопроса тоже подходит. Уточнение тарифа, чужая цена, "
        "размер, количество и время не подходят. Учитывай ответ продавца.")


def key(text):
    return hashlib.sha256((SYSTEM + "\n" + text).encode()).hexdigest()


def prompts(rows, body, probs):
    pos = 0
    for row, p in zip(rows, probs, strict=True):
        items = extract_candidates(row["messages"])
        end = pos + len(items)
        if items and row["vertical"] == "Services" and 0.06 <= p < 0.90:
            item = items[max(range(pos, end), key=body.__getitem__) - pos]
            yield question(row, item)
        else:
            yield None
        pos = end
    require(pos == len(body), "Candidate drift")


def main():
    require(not PATH.exists(), "Existing span judgements")
    rows = train_rows()
    jobs = {}
    for i in range(5):
        parts = outer_split(rows, i)
        b = verified(BASE, i)
        for split, body, prob in (("calibration", "oof", "row_probabilities"),
                                  ("evaluation", "body", "probabilities")):
            for text in prompts(parts[split], b[body], b[prob]):
                if text:
                    jobs[key(text)] = text
    print(len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        answers = dict(zip(jobs, pool.map(ask, jobs.values()), strict=True))
    exclusive_write(PATH, dict(answers=answers, source=digest("train.csv"),
                               client=digest("seven_judge.py"), script=digest(__file__)))
    print(len(answers), sum(answers.values()))


if __name__ == "__main__":
    main()
