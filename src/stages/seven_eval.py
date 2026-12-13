import argparse
import math

import torch

from baseline import Encoded
from boosting_trial import candidate_labels, candidate_signature, read_json
from chain_crossfit import chain_thresholds
from decision_trial import decision_texts
from refusal import make_records
from reserve_common import VERTICALS, metric_line
from round2 import digest, metrics, outer_split, paired_interval
from service_roles import adjust, errors
from seven_gpu import ROOT
from sweep_audit import audit, replay
from sweep_trial import OUT, V5, finish, save_fold, train_rows
from timeline_trial import exclusive_write
from v5_final import require
from vertical_experts import corpus, mix, predict


BASE = OUT / "verify_all"


def verified(folder, i):
    proof = read_json(folder / "decision_audit.json")
    src = folder / f"fold_{i}.json"
    require(proof["verified"] and proof["full"] and proof["hashes"][i] == digest(src), "Source drift")
    return read_json(src)


def eligible(m, ref, low, wins):
    return (low > 0 and wins >= 3 and m["macro_f1"] > ref["macro_f1"]
            and m["Services"]["f1"] >= ref["Services"]["f1"]
            and all(m[v]["f1"] >= ref[v]["f1"] - 0.01 for v in VERTICALS))


def summarize(folder, rows):
    finish(folder, rows)
    audit(folder, rows, read_json(V5 / "folds.json"))
    truth, old, new, deltas = [], [], [], []
    for i in range(5):
        ev = outer_split(rows, i)["evaluation"]
        a, b = verified(BASE, i), verified(folder, i)
        truth.extend(ev)
        old.extend(replay(ev, a))
        new.extend(replay(ev, b))
        deltas.append(b["metrics"]["macro_f1"] - a["metrics"]["macro_f1"])
    m, ref = metrics(truth, new), metrics(truth, old)
    require(ref["macro_f1"] == 0.8686149877137089, "Wrong baseline")
    interval = paired_interval(truth, old, new)
    wins = sum(d > 0 for d in deltas)
    report = dict(metrics=m, delta=m["macro_f1"] - ref["macro_f1"], interval=interval, wins=wins,
                  folds=deltas, errors=errors(truth, new), changed=sum(a != b for a, b in zip(old, new, strict=True)),
                  passed=eligible(m, ref, interval["low"], wins), reference=digest(BASE / "decision_audit.json"),
                  audit=digest(folder / "decision_audit.json"))
    exclusive_write(folder / "vs_v6.json", report)
    print("V6", folder.name, metric_line(m), interval, wins, report["passed"], report["errors"], flush=True)


def agreement(data, body, head, other_body, other_head, geometric):
    out = list(head)
    for i, (row, (s, e)) in enumerate(zip(data.rows, data.row_ranges, strict=True)):
        if row["vertical"] != "Services" or s == e:
            continue
        top = [data.candidates[max(range(s, e), key=a.__getitem__)].text for a in (body, other_body)]
        if top[0] == top[1]:
            a, b = head[i], other_head[i]
            out[i] = math.sqrt(a * b) if geometric else (a + b) / 2
    return out


def decide(folder, i, cal, ev, base, oof, probs, metadata):
    cut = chain_thresholds(make_records(cal, base["oof"]), oof)
    texts = decision_texts(base["records"], probs, cut)
    result = dict(base, row_probabilities=oof, probabilities=probs, thresholds=cut,
                  texts=texts, metrics=metrics(ev.rows, texts))
    save_fold(folder, i, cal, ev, result, metadata)


def main(mode):
    torch.set_num_threads(2)
    rows = train_rows()
    names = {"cpu": ("context", "context_all", "agree", "geo"), "hard": ("hard", "plain"),
             "seed": ("seed", "seed_all")}[mode]
    folders = {k: OUT / f"seven_{k}" for k in names}
    for folder in folders.values():
        folder.mkdir(exist_ok=False)
    for i in range(5):
        parts = outer_split(rows, i)
        groups = [{r["group"] for r in parts[k]} for k in ("fit", "calibration", "evaluation")]
        require(sum(map(len, groups)) == len(set.union(*groups)), "Outer group leakage")
        cal, ev = Encoded(parts["calibration"]), Encoded(parts["evaluation"])
        base = verified(BASE, i)
        replay(ev.rows, base)
        meta = dict(v6=digest(BASE / f"fold_{i}.json"), code=digest("seven_eval.py"))
        if mode == "cpu":
            fit = Encoded(parts["fit"])
            a, b = predict([corpus(d) for d in (fit, cal, ev)], candidate_labels(fit), True, False)
            other = verified(OUT / "vertical_four", i)
            meta["other"] = digest(OUT / "vertical_four" / f"fold_{i}.json")
        for key, folder in folders.items():
            if mode != "cpu":
                path = ROOT / f"{key.split('_')[0]}_{i}.json"
                payload = read_json(path)
                require(payload["signatures"] == [candidate_signature(d) for d in (cal, ev)]
                        and all(digest(f) == h for f, h in payload["binding"].items()), "Cache mismatch")
                meta["cache"] = digest(path)
                a, b = payload["scores"]
            outputs = []
            for data, body, head, scores in ((cal, "oof", "row_probabilities", a),
                                             (ev, "body", "probabilities", b)):
                if key in ("agree", "geo"):
                    updated = agreement(data, base[body], base[head], other[body], other[head], key == "geo")
                elif key.endswith("_all"):
                    updated = mix(data, base[body], base[head], scores)
                else:
                    updated = adjust(data, base[body], base[head], scores, 0.25)
                outputs.append(updated)
            decide(folder, i, cal, ev, base, *outputs, meta)
    for folder in folders.values():
        summarize(folder, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("cpu", "hard", "seed"))
    main(parser.parse_args().mode)
