import torch

import bge_smoke
import sweep_encoder
from baseline import Encoded
from bge_trial import encoder_predict
from boosting_trial import read_json
from encoder import MARK, Tokenized
from round2 import digest, outer_split
from service_roles import SOURCE, evaluate, save_adjusted
from sweep_gpu import clear
from sweep_models import model_dir
from sweep_trial import OUT, protected, train_rows
from v5_final import require


def conversation(row, candidates):
    messages = row["messages"]
    focus = {c.message for c in candidates}
    positions = sorted({i for j in focus for i in (j - 1, j, j + 1) if 0 <= i < len(messages)})
    lines = []
    for i in positions:
        role = "Продавец" if messages[i]["side"] else "Покупатель"
        text = MARK.sub("", messages[i]["text"])
        lines.append(f"{role}: {text}")
    return "\n".join(lines)


class Dialogues:
    batch = Tokenized.batch

    def __init__(self, data, tokenizer, training=False):
        self.tokenizer = tokenizer
        self.candidates = []
        self.features = []
        labels = []
        for row, (s, e) in zip(data.rows, data.row_ranges, strict=True):
            if row["vertical"] != "Services" or s == e:
                continue
            text = conversation(row, data.candidates[s:e])
            encoded = tokenizer("Услуги: [PRICE] бюджет покупателя [/PRICE]", text,
                                truncation="only_second", max_length=256, padding=False)
            self.features.append({k: list(v) for k, v in encoded.items()})
            self.candidates.append((s, e))
            labels.append(float(training and row["target"] != "NONE"))
        self.labels = torch.tensor(labels, dtype=torch.float32)


def score(model, tokenizer, data):
    dialogues = Dialogues(data, tokenizer)
    values = encoder_predict(model, dialogues, "cuda")
    scores = [0.0] * len(data.candidates)
    for (s, e), value in zip(dialogues.candidates, values, strict=True):
        scores[s:e] = [value] * (e - s)
    return scores


def main():
    torch.set_num_threads(4)
    rows = train_rows()
    proof = read_json(SOURCE / "decision_audit.json")
    folder = OUT / "service_intent"
    folder.mkdir(exist_ok=False)
    truth, old = [], []
    for i in range(5):
        source = SOURCE / f"fold_{i}.json"
        require(proof["verified"] and proof["hashes"][i] == digest(source), "Source changed")
        base = read_json(source)
        parts = outer_split(rows, i)
        groups = [{r["group"] for r in parts[k]} for k in ("fit", "calibration", "evaluation")]
        require(sum(map(len, groups)) == len(set.union(*groups)), "Outer group leakage")
        fit = Encoded([r for r in parts["fit"] if r["vertical"] == "Services"])
        cal, ev = Encoded(parts["calibration"]), Encoded(parts["evaluation"])
        clear()
        free, total = torch.cuda.mem_get_info()
        cap = bge_smoke.memory_cap(free, total)
        torch.cuda.memory.set_per_process_memory_fraction(cap / total)
        tok, model = sweep_encoder.build(model_dir("kasya"), "cuda", 2841 + i)
        tok.truncation_side = "left"
        train = Dialogues(fit, tok, True)
        history = sweep_encoder.train(model, train, "cuda", 2841 + i, micro=8, bf16=True)
        a, b = score(model, tok, cal), score(model, tok, ev)
        del model
        require(torch.cuda.max_memory_reserved() <= cap, "Memory cap exceeded")
        save_adjusted(folder, i, cal, ev, base, a, b, dict(source=digest(source), weight=0.25,
                      history=history, calibration=a, evaluation=b))
        truth.extend(ev.rows)
        old.extend(base["texts"])
    evaluate(folder, rows, truth, old)
    protected()


if __name__ == "__main__":
    main()
