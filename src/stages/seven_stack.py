import argparse

import numpy as np
import torch

import sweep_encoder
from boosting_trial import candidate_labels, candidate_signature, read_json
from multi_encoder import NAMES, fold, pool
from round2 import digest
from service_verify import blend, vectors
from seven_eval import BASE, decide, summarize, verified
from seven_gpu import ROOT
from sixth_check import checks
from sweep_body import matrices, run_body
from sweep_gpu import clear
from sweep_models import model_dir
from sweep_trial import OUT, inputs, origin
from timeline_trial import exclusive_write
from v5_final import require


def hidden(i, cal, ev, tags, left, right, hashes):
    path = ROOT / f"vectors_{i}.pt"
    manifest = path.with_suffix(".json")
    state = dict(hashes=hashes, code=digest("service_verify.py"), train=digest("train.csv"),
                 signatures=[candidate_signature(d) for d in (cal, ev)])
    if not manifest.exists():
        blocks = []
        for slot, name in enumerate(NAMES[:3], 1):
            clear()
            checkpoint = OUT / name / f"fold_{i}.pt"
            ref = read_json(checkpoint.with_suffix(".json"))
            require(digest(checkpoint) == ref["metadata"]["checkpoint_sha256"], "Checkpoint drift")
            aux = name == "kasya_aux"
            tok, model = sweep_encoder.build(model_dir("kasya" if aux else name), "cpu", 2841 + i, auxiliary=aux)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            model.to("cuda").eval()
            x, gold, dc = vectors(cal, tags, tok, model, left, slot, "cuda", True)
            y, _, de = vectors(ev, tags, tok, model, right, slot, "cuda", True)
            del model
            require(dc == de == 0 and np.array_equal(gold, candidate_labels(cal)), "Replay drift")
            blocks.append((torch.from_numpy(x), torch.from_numpy(y)))
        with path.open("xb") as stream:
            torch.save(blocks, stream)
        exclusive_write(manifest, dict(state=state, sha=digest(path)))
    require(read_json(manifest) == dict(state=state, sha=digest(path)), "Vector binding drift")
    return [(x.numpy(), y.numpy()) for x, y in torch.load(path, map_location="cpu", weights_only=True)]


def verify(cal, ev, blocks, left, right, stack):
    a, b = pool(left), pool(right)
    scores = []
    for x, y in blocks:
        x[:, -1] = a
        y[:, -1] = b
        scores.append(checks(cal, ev, x, y, candidate_labels(cal)))
    u, v = [np.mean([s[j] for s in scores], axis=0) for j in (0, 1)]
    return (blend(cal, stack["oof"], stack["row_probabilities"], u, True),
            blend(ev, stack["body"], stack["probabilities"], v, True))


def main(mode):
    torch.set_num_threads(3)
    rows, tags = inputs()
    folder = OUT / f"seven_{mode}"
    folder.mkdir(exist_ok=True)
    for i in range(5):
        cal, ev, left, right, hashes = fold(rows, i, NAMES[:4])
        blocks = hidden(i, cal, ev, tags, left, right, hashes)
        original = verified(OUT / "multi_4_stack", i)
        ref = verified(BASE, i)
        a, b = verify(cal, ev, blocks, left[:4], right[:4], original)
        require(a == ref["row_probabilities"] and b == ref["probabilities"], "V6 replay failed")
        print("EXACT V6", i, flush=True)
        meta = dict(vectors=digest(ROOT / f"vectors_{i}.json"), code=digest("seven_stack.py"), sources=hashes)
        if mode == "ros":
            stack = verified(OUT / "multi_5_stack", i)
            require(stack["metadata"]["sources"] == hashes, "Rosberta source drift")
        else:
            path = ROOT / f"seed_{i}.json"
            extra = read_json(path)
            require(extra["signatures"] == [candidate_signature(d) for d in (cal, ev)] and
                    extra["seed"] == 17281 + i, "Seed alignment drift")
            meta["seed"] = digest(path)
            left, right = left[:4], right[:4]
            for cols, added in zip((left, right), extra["scores"], strict=True):
                cols[1] = pool([cols[1], added])
            x, y = matrices(i, cal, ev, pool(left), pool(right), tags)
            stack = run_body(cal, ev, np.column_stack((x, *left, origin(cal))).astype(np.float32),
                             np.column_stack((y, *right, origin(ev))).astype(np.float32))
        u, v = verify(cal, ev, blocks, left, right, stack)
        file = folder / f"fold_{i}.json"
        if file.exists():
            saved = read_json(file)
            require(saved["metadata"] == meta and saved["row_probabilities"] == u
                    and saved["probabilities"] == v and saved["body"] == stack["body"], "Restart drift")
        else:
            decide(folder, i, cal, ev, stack, u, v, meta)
    summarize(folder, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("ros", "seed_stack"))
    main(parser.parse_args().mode)
