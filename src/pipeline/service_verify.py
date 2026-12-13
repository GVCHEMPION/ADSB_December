import argparse

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

import sweep_encoder
from bge_trial import encode_split
from boosting_trial import candidate_indices, read_json
from cb_crossfit import row_folds
from chain_crossfit import chain_thresholds
from decision_trial import decision_texts
from fusion_trial import check_alignment
from multi_encoder import NAMES, fold, pool
from refusal import make_records
from round2 import digest, metrics, paired_interval
from sweep_audit import audit
from sweep_models import model_dir
from sweep_trial import OUT, V5, finish, inputs, save_fold
from v5_final import require


def replay_batches(ids, size, device):
    if device == "cuda":
        for start in sorted({i // 4 * 4 for i in ids}):
            yield list(range(start, min(start + 4, size)))
    else:
        for start in range(0, len(ids), 16):
            yield ids[start:start + 16]


def vectors(data, tags, tokenizer, model, columns, slot, device, all_rows=False):
    encoded = encode_split(data.rows, tokenizer, tags)
    check_alignment(data, encoded)
    ids = candidate_indices(data, [i for i, r in enumerate(data.rows) if all_rows or r["vertical"] == "Services"])
    ids.sort(key=lambda i: len(encoded.features[i]["input_ids"]))
    mean = pool(columns)
    x = np.zeros((len(data.candidates), model.head.in_features + 1), dtype=np.float32)
    delta = 0.0
    with torch.no_grad():
        for batch_ids in replay_batches(ids, len(data.candidates), device):
            batch, _ = encoded.batch(batch_ids, device)
            hidden = model.encoder(**batch).last_hidden_state
            mask = batch["input_ids"] == model.marker_id
            require(bool((mask.sum(1) == 1).all()), "Missing marker")
            state = torch.cat((hidden[:, 0], hidden[mask]), dim=1)
            scores = torch.sigmoid(model.head(state).flatten()).tolist()
            delta = max(delta, max(abs(p - columns[slot][j]) for p, j in zip(scores, batch_ids, strict=True)))
            x[batch_ids, :-1] = state.cpu().numpy()
    require(delta <= 1e-4, f"Encoder score drift {delta}")
    norms = np.linalg.norm(x[ids, :-1], axis=1, keepdims=True)
    require(np.isfinite(norms).all() and (norms > 0).all(), "Invalid hidden vector")
    x[ids, :-1] /= norms
    x[ids, -1] = [mean[j] for j in ids]
    return x, encoded.labels.numpy(), delta


def predict(cal, ev, x, y, labels, vertical="Services"):
    def selected(data, indices):
        return candidate_indices(data, [i for i in indices if data.rows[i]["vertical"] == vertical])

    def fit(indices):
        return LogisticRegression(C=1, solver="liblinear", random_state=731, max_iter=500).fit(
            x[indices], labels[indices])

    oof = np.full(len(x), np.nan)
    all_ids = selected(cal, range(len(cal.rows)))
    for held in row_folds(cal.rows):
        select = selected(cal, held)
        train = sorted(set(all_ids) - set(select))
        oof[select] = fit(train).predict_proba(x[select])[:, 1]
    require(np.isfinite(oof[all_ids]).all(), "Incomplete OOF")
    ids = selected(ev, range(len(ev.rows)))
    out = np.full(len(y), np.nan)
    out[ids] = fit(all_ids).predict_proba(y[ids])[:, 1]
    return oof, out


def blend(data, body, head, verifier, all_rows=False):
    result = list(head)
    for i, (row, (s, e)) in enumerate(zip(data.rows, data.row_ranges, strict=True)):
        if (all_rows or row["vertical"] == "Services") and s < e:
            j = max(range(s, e), key=body.__getitem__)
            require(0 <= verifier[j] <= 1, "Missing verifier probability")
            result[i] = (head[i] + float(verifier[j])) / 2
    return result


def verify_one(name, i, cal, ev, tags, left, right, device, all_rows=False):
    checkpoint = OUT / name / f"fold_{i}.pt"
    ref = read_json(checkpoint.with_suffix(".json"))
    require(digest(checkpoint) == ref["metadata"]["checkpoint_sha256"], "Checkpoint drift")
    path = model_dir("kasya" if name == "kasya_aux" else name)
    tokenizer, model = sweep_encoder.build(path, "cpu", 2841 + i, auxiliary=name == "kasya_aux")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device).eval()
    slot = NAMES.index(name) + 1
    x, labels, dc = vectors(cal, tags, tokenizer, model, left, slot, device, all_rows)
    y, _, de = vectors(ev, tags, tokenizer, model, right, slot, device, all_rows)
    del model
    a, b = predict(cal, ev, x, y, labels)
    if all_rows:
        for vertical in ("Goods", "Realty", "Transport"):
            u, v = predict(cal, ev, x, y, labels, vertical)
            for dest, src in ((a, u), (b, v)):
                mask = np.isfinite(src)
                require(np.isnan(dest[mask]).all(), "Overlapping categories")
                dest[mask] = src[mask]
        require(np.isfinite(a).all() and np.isfinite(b).all(), "Missing category")
    return a, b, max(dc, de)


def main(count=4, trio=False):
    torch.set_num_threads(4)
    rows, tags = inputs()
    name = "service_trio" if trio else "service_verify"
    folder = OUT / (name if count == 4 else f"{name}_{count}")
    source = OUT / f"multi_{count}_stack"
    proof = read_json(source / "decision_audit.json")
    folder.mkdir(exist_ok=False)
    models = NAMES[:3] if trio else NAMES[:1]
    device = "cuda" if trio else "cpu"
    truth, old, new = [], [], []
    for i in range(5):
        cal, ev, left, right, hashes = fold(rows, i, NAMES[:count - 1])
        src = source / f"fold_{i}.json"
        require(proof["verified"] and proof["hashes"][i] == digest(src), "Stack changed")
        result = read_json(src)
        require(result["metadata"]["sources"] == hashes, "Different encoders")
        replay = [verify_one(key, i, cal, ev, tags, left, right, device) for key in models]
        a, b = [np.mean([item[j] for item in replay], axis=0) for j in (0, 1)]
        oof = blend(cal, result["oof"], result["row_probabilities"], a)
        probs = blend(ev, result["body"], result["probabilities"], b)
        cut = chain_thresholds(make_records(cal, result["oof"]), oof)
        texts = decision_texts(result["records"], probs, cut)
        for r, u, v in zip(ev.rows, result["texts"], texts, strict=True):
            require(r["vertical"] == "Services" or u == v, "Changed other category")
        truth.extend(ev.rows)
        old.extend(result["texts"])
        new.extend(texts)
        result.update(texts=texts, probabilities=probs, thresholds=cut, row_probabilities=oof,
                      metrics=metrics(ev.rows, texts))
        save_fold(folder, i, cal, ev, result, {"source": digest(src), "models": list(models), "device": device,
                                               "max_delta": max(item[2] for item in replay)})
    finish(folder, rows)
    audit(folder, rows, read_json(V5 / "folds.json"))
    print("vs stack", paired_interval(truth, old, new))
    if trio:
        single = [t for i in range(5) for t in read_json(OUT / "service_verify" / f"fold_{i}.json")["texts"]]
        print("vs single", paired_interval(truth, single, new))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, choices=(4, 5, 6), default=4)
    parser.add_argument("--trio", action="store_true")
    args = parser.parse_args()
    require(not args.trio or args.count == 4, "Trio is registered only for four encoders")
    main(args.count, args.trio)
