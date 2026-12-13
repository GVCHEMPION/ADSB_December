import argparse
import time
from pathlib import Path

import torch

import bge_smoke
import sweep_encoder
from baseline import Encoded
from bge_trial import encode_split, encoder_predict
from boosting_trial import candidate_signature, read_json
from fusion_trial import check_alignment
from round2 import digest, outer_split
from sweep_gpu import clear
from sweep_models import model_dir
from sweep_trial import OUT, inputs, protected
from timeline_trial import exclusive_write
from v5_final import require


ROOT = Path("artifacts/seven")


def mining(labels, scores):
    require(len(labels) == len(scores), "Mining scores misaligned")
    positive = [j for j, y in enumerate(labels) if y == 1]
    negative = [j for j, y in enumerate(labels) if y == 0]
    require(0 < len(positive) <= len(negative), "Invalid mining class counts")
    return positive + sorted(negative, key=scores.__getitem__, reverse=True)[:len(positive)]


class Resampled:
    def __init__(self, data, extra):
        self.data = data
        self.candidates = list(range(len(data.candidates))) + extra

    def batch(self, indices, device):
        return self.data.batch([self.candidates[i] for i in indices], device)


def setup(i, mode):
    clear()
    free, total = torch.cuda.mem_get_info()
    cap = bge_smoke.memory_cap(free, total)
    torch.cuda.memory.set_per_process_memory_fraction(cap / total)
    seed = (17281 if mode == "seed" else 7281) + i
    tok, model = sweep_encoder.build(model_dir("kasya"), "cuda", seed)
    checkpoint = None
    if mode != "seed":
        path = OUT / "kasya" / f"fold_{i}.pt"
        checkpoint = digest(path)
        require(checkpoint == read_json(path.with_suffix(".json"))["metadata"]["checkpoint_sha256"],
                "Kasya checkpoint mismatch")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return tok, model, seed, cap, checkpoint


def run_fold(i, mode, parts, tags):
    tok, model, seed, cap, checkpoint = setup(i, mode)
    rows = [r for r in parts["fit"] if mode == "seed" or r["vertical"] == "Services"]
    fit = encode_split(rows, tok, tags)
    extra = []
    if mode == "hard":
        extra = mining(fit.labels.tolist(), encoder_predict(model, fit, "cuda"))
    torch.manual_seed(seed)
    history = sweep_encoder.train(model, Resampled(fit, extra), "cuda", seed,
                                  epochs=3 if mode == "seed" else 1, micro=8, bf16=True)
    scores, signatures = [], []
    for key in ("calibration", "evaluation"):
        data = Encoded(parts[key])
        tokenized = encode_split(data.rows, tok, tags)
        check_alignment(data, tokenized)
        scores.append(encoder_predict(model, tokenized, "cuda"))
        signatures.append(candidate_signature(data))
    peak = torch.cuda.max_memory_reserved()
    require(peak <= cap, "Memory cap exceeded")
    return dict(seed=seed, mode=mode, checkpoint=checkpoint, history=history, extra=extra,
                fit=candidate_signature(fit), signatures=signatures, scores=scores, peak=peak)


def main(modes, until):
    torch.set_num_threads(3)
    rows, tags = inputs()
    ROOT.mkdir(exist_ok=True)
    files = ["seven_gpu.py", "seventh-plan.md", "train.csv", "sweep_encoder.py", "bge_trial.py",
             "llm_rewriting.py", "round2.py", OUT / "kasya/smoke.json"]
    binding = {str(f): digest(f) for f in files}
    for mode in modes:
        for i in range(5):
            path = ROOT / f"{mode}_{i}.json"
            if path.exists():
                require(read_json(path)["binding"] == binding, "Cache drift")
                continue
            if until and time.time() >= until:
                print("Stopped before next fold", mode, i)
                return
            parts = outer_split(rows, i)
            groups = [{r["group"] for r in parts[k]} for k in ("fit", "calibration", "evaluation")]
            require(sum(map(len, groups)) == len(set.union(*groups)), "Outer group leakage")
            start = time.monotonic()
            print("START", mode, i, flush=True)
            result = run_fold(i, mode, parts, tags)
            exclusive_write(path, dict(result, binding=binding))
            print("DONE", mode, i, len(result["extra"]), digest(path), round(time.monotonic() - start), flush=True)
        protected()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("modes", nargs="+", choices=("hard", "plain", "seed"))
    parser.add_argument("--until", type=int)
    args = parser.parse_args()
    main(args.modes, args.until)
