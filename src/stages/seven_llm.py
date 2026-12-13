import torch

from baseline import Encoded
from chain_crossfit import chain_thresholds
from decision_trial import decision_texts
from refusal import make_records
from round2 import digest, metrics, outer_split
from seven_eval import BASE, summarize, verified
from sweep_trial import OUT, inputs, save_fold
from v5_final import require


ROOT = OUT.parent / "seven_judge"
LOW, HIGH = 0.10, 0.73
NAMES = ("gate", "hard")


def load():
    paths = sorted(ROOT.glob("judge_*.json"))
    require(len(paths) == 1, "Exactly one judgement file is required")
    payload = __import__("boosting_trial").read_json(paths[0])
    require(payload["rows"] == len(payload["judgements"]) > 0, "Incomplete judgements")
    return payload["judgements"], paths[0]


def adjust(name, head, yes):
    if not (LOW <= head < HIGH):
        return head
    if name == "gate":
        return (head + (1.0 if yes else 0.0)) / 2
    return head if yes else LOW / 2


def main():
    torch.set_num_threads(1)
    rows, _ = inputs()
    judgements, path = load()
    folders = {name: OUT / f"seven_llm_{name}" for name in NAMES}
    for folder in folders.values():
        folder.mkdir(exist_ok=False)
    stats = {"accepted_yes": 0, "accepted_no": 0, "gold_none_yes": 0, "gold_none_no": 0}
    for i in range(5):
        parts = outer_split(rows, i)
        cal, ev = Encoded(parts["calibration"]), Encoded(parts["evaluation"])
        base = verified(BASE, i)
        require(all(r["chat_id"] in judgements for r, (s, e) in
                    zip(ev.rows, ev.row_ranges, strict=True)
                    if s < e and r["vertical"] == "Services"), "Missing judgement")
        for r, text in zip(ev.rows, base["texts"], strict=True):
            if r["vertical"] != "Services" or r["chat_id"] not in judgements:
                continue
            yes = judgements[r["chat_id"]]
            if text != "NONE":
                stats["accepted_yes" if yes else "accepted_no"] += 1
                if r["target"] == "NONE":
                    stats["gold_none_yes" if yes else "gold_none_no"] += 1
        for name, folder in folders.items():
            oof = [adjust(name, p, judgements.get(r["chat_id"], False))
                   for r, p in zip(cal.rows, base["row_probabilities"], strict=True)]
            probs = [adjust(name, p, judgements.get(r["chat_id"], False))
                     for r, p in zip(ev.rows, base["probabilities"], strict=True)]
            cut = chain_thresholds(make_records(cal, base["oof"]), oof)
            texts = decision_texts(base["records"], probs, cut)
            result = dict(base, row_probabilities=oof, probabilities=probs, thresholds=cut,
                          texts=texts, metrics=metrics(ev.rows, texts))
            save_fold(folder, i, cal, ev, result,
                      dict(v6=digest(BASE / f"fold_{i}.json"), judge=path.name,
                           judge_sha=digest(path), rule=name))
    for folder in folders.values():
        summarize(folder, rows)
    print(stats)


if __name__ == "__main__":
    main()
