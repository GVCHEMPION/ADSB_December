import numpy as np
import torch

from baseline import Encoded
from boosting_trial import read_json
from decision_trial import decision_texts
from round2 import digest, metrics, outer_split
from seven_eval import BASE, summarize, verified
from sweep_trial import OUT, inputs, save_fold
from v5_final import require


OTHER = OUT / "service_verify_5"
NAMES = ("mean", "geo")


def mix(name, a, b):
    if name == "mean":
        return [(x + y) / 2 for x, y in zip(a, b, strict=True)]
    return [float(np.sqrt(x * y)) for x, y in zip(a, b, strict=True)]


def main():
    torch.set_num_threads(1)
    rows, _ = inputs()
    folders = [OUT / f"seven_blend_{name}" for name in NAMES]
    for folder in folders:
        folder.mkdir(exist_ok=False)
    proof = read_json(OTHER / "decision_audit.json")
    for i in range(5):
        base = verified(BASE, i)
        alt = read_json(OTHER / f"fold_{i}.json")
        require(proof["verified"] and proof["full"] and
                proof["hashes"][i] == digest(OTHER / f"fold_{i}.json"), "Other variant drift")
        require([(r["chat_id"], r["vertical"]) for r in alt["records"]] ==
                [(r["chat_id"], r["vertical"]) for r in base["records"]], "Row frames differ")
        ev = Encoded(outer_split(rows, i)["evaluation"])
        cal = Encoded(outer_split(rows, i)["calibration"])
        for name, folder in zip(NAMES, folders, strict=True):
            probs = mix(name, base["probabilities"], alt["probabilities"])
            oof = mix(name, base["row_probabilities"], alt["row_probabilities"])
            texts = decision_texts(base["records"], probs, base["thresholds"])
            result = dict(base, probabilities=probs, row_probabilities=oof, texts=texts,
                          metrics=metrics(ev.rows, texts))
            save_fold(folder, i, cal, ev, result,
                      dict(v6=digest(BASE / f"fold_{i}.json"),
                           other=digest(OTHER / f"fold_{i}.json")))
    for folder in folders:
        summarize(folder, rows)


if __name__ == "__main__":
    main()
