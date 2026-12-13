import numpy as np
import torch

from multi_encoder import direct, fold, NAMES
from service_verify import blend, verify_one
from sweep_audit import audit
from sweep_trial import OUT, V5, finish, inputs, read_json, save_fold
from round2 import metrics, paired_interval, digest
from refusal import make_records
from chain_crossfit import chain_thresholds
from decision_trial import decision_texts
from v5_final import require


def main():
    torch.set_num_threads(3)
    rows, tags = inputs()
    folders = [OUT / name for name in ("verify_all", "verify_rerank")]
    for folder in folders:
        folder.mkdir(exist_ok=False)
    truth, reference = [], []
    for i in range(5):
        cal, ev, left, right, hashes = fold(rows, i, NAMES[:3])
        src = OUT / "multi_4_stack" / f"fold_{i}.json"
        result = read_json(src)
        prior = read_json(OUT / "service_trio" / src.name)
        require(prior["metadata"]["source"] == digest(src) and
                result["metadata"]["sources"] == hashes, "Different sources")
        replay = [verify_one(key, i, cal, ev, tags, left, right, "cuda", True) for key in NAMES[:3]]
        a, b = [np.mean([item[j] for item in replay], axis=0) for j in (0, 1)]
        metadata = {"source": digest(src), "max_delta": max(item[2] for item in replay)}
        oof = blend(cal, result["oof"], result["row_probabilities"], a, True)
        probs = blend(ev, result["body"], result["probabilities"], b, True)
        cut = chain_thresholds(make_records(cal, result["oof"]), oof)
        texts = decision_texts(result["records"], probs, cut)
        require(all(r["vertical"] != "Services" or x == y for r, x, y in
                    zip(ev.rows, texts, prior["texts"], strict=True)), "Services replay differs")
        result.update(texts=texts, probabilities=probs, thresholds=cut, row_probabilities=oof,
                      metrics=metrics(ev.rows, texts))
        save_fold(folders[0], i, cal, ev, result, metadata)
        rerank = direct(cal, ev, ((a + result["oof"]) / 2).tolist(), ((b + result["body"]) / 2).tolist())
        save_fold(folders[1], i, cal, ev, rerank, metadata)
        truth.extend(ev.rows)
        reference.extend(prior["texts"])
    for folder in folders:
        goal = finish(folder, rows)
        audit(folder, rows, read_json(V5 / "folds.json"))
        texts = [t for i in range(5) for t in read_json(folder / f"fold_{i}.json")["texts"]]
        print("vs service_trio", paired_interval(truth, reference, texts))
        if goal:
            break


if __name__ == "__main__":
    main()
