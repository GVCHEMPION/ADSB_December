import argparse
import gc
import time

import torch

import bge_smoke
import bge_trial
import sweep_encoder
from baseline import Encoded
from bge_setup import sha256_file
from boosting_trial import candidate_signature, read_json
from fusion_trial import check_alignment
from reserve_common import metric_line
from round2 import digest, outer_split
from sweep_body import matrices, run_body
from sweep_models import PLAN, REPOS, model_dir
from sweep_trial import OUT, V5, finish, inputs, protected, save_fold
from timeline_trial import exclusive_write
from v5_final import require


VARIANTS = (*REPOS, "kasya_aux")
DEVICE = "cuda"


def build(path, seed, auxiliary, checkpoint):
    tokenizer, model = sweep_encoder.build(path, DEVICE, seed, auxiliary=auxiliary)
    if checkpoint:
        bge_smoke.enable_checkpointing(model.encoder)
    return tokenizer, model


def clear():
    gc.collect()
    torch.cuda.empty_cache()


def probe(path, rows, tags, auxiliary, bf16, micro, checkpoint):
    torch.cuda.reset_peak_memory_stats()
    tokenizer, model = build(path, 2841, auxiliary, checkpoint)
    subset, _ = bge_smoke.choose_fit_rows(rows, 64)
    data = bge_trial.encode_split(subset, tokenizer, tags)
    check_alignment(Encoded(subset), data)
    history = sweep_encoder.train(model, data, DEVICE, 2841, epochs=1, micro=micro,
                                  bf16=bf16, auxiliary=auxiliary)
    scores = bge_trial.encoder_predict(model, data, DEVICE)
    require(len(scores) >= 64 and all(0 <= x <= 1 for x in scores), "Smoke predictions invalid")
    return {"micro": micro, "checkpoint": checkpoint, "bf16": bf16, "auxiliary": auxiliary,
            "history": history, "candidates": len(scores), "fallbacks": data.marker_fallbacks,
            "peak": torch.cuda.max_memory_reserved(), "parameters": sum(p.numel() for p in model.parameters())}


def smoke(path, rows, tags, auxiliary, bf16):
    clear()
    free, total = torch.cuda.mem_get_info()
    cap = bge_smoke.memory_cap(free, total)
    torch.cuda.memory.set_per_process_memory_fraction(cap / total)
    for micro, checkpoint in ((8, False), (4, False), (4, True)):
        try:
            profile = probe(path, rows, tags, auxiliary, bf16, micro, checkpoint)
            print("SMOKE", path.name, profile, flush=True)
            if profile["peak"] <= cap:
                return dict(profile, cap=cap)
        except torch.cuda.OutOfMemoryError:
            print("OOM", path.name, micro, checkpoint, flush=True)
        finally:
            clear()
    raise RuntimeError("No compatible memory profile")


def fold_run(folder, path, i, rows, tags, config):
    start = time.monotonic()
    clear()
    free, total = torch.cuda.mem_get_info()
    cap = min(config["cap"], bge_smoke.memory_cap(free, total))
    torch.cuda.memory.set_per_process_memory_fraction(cap / total)
    torch.cuda.reset_peak_memory_stats()
    seed = 2841 + i
    parts = outer_split(rows, i)
    aux = config["auxiliary"]
    tokenizer, model = build(path, seed, aux, config["checkpoint"])
    fit = bge_trial.encode_split(parts["fit"], tokenizer, tags)
    require(candidate_signature(fit) == read_json(bge_trial.OUTPUT / f"cv/fold_{i}/fit.json")["candidate_signature"],
            "Training candidates differ")
    history = sweep_encoder.train(model, fit, DEVICE, seed, micro=config["micro"],
                                  bf16=config["bf16"], auxiliary=aux)
    scores, frames = [], []
    for split in ("calibration", "evaluation"):
        data = Encoded(parts[split])
        tokenized = bge_trial.encode_split(parts[split], tokenizer, tags)
        check_alignment(data, tokenized)
        scores.append(bge_trial.encoder_predict(model, tokenized, DEVICE))
        frames.append(data)
    peak = torch.cuda.max_memory_reserved()
    require(peak <= cap, "Training exceeded memory profile")
    weights = folder / f"fold_{i}.pt"
    with weights.open("xb") as stream:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, stream)
    del model, tokenizer, fit, tokenized
    clear()
    cal, ev = frames
    x, y = matrices(i, cal, ev, *scores, tags)
    result = run_body(cal, ev, x, y)
    result["encoder_scores"] = scores
    save_fold(folder, i, cal, ev, result, {"history": history, "peak": peak, "seed": seed,
              "checkpoint_sha256": sha256_file(weights), "seconds": time.monotonic() - start})


def run(name, rows, tags, bf16):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    path = model_dir("kasya" if name == "kasya_aux" else name)
    binding = {p: digest(p) for p in ("sweep_encoder.py", "sweep_gpu.py", "sweep_body.py",
                                       "sweep_trial.py", "sweep-plan.md", str(PLAN))}
    profile = folder / "smoke.json"
    if not profile.exists():
        config = smoke(path, outer_split(rows, 0)["fit"], tags, name == "kasya_aux", bf16)
        exclusive_write(profile, dict(config, binding=binding))
    config = read_json(profile)
    require(config["binding"] == binding and config["bf16"] == bf16, "Smoke profile changed")
    for i in range(5):
        record = folder / f"fold_{i}.json"
        if not record.exists():
            print("START", name, i, flush=True)
            fold_run(folder, path, i, rows, tags, config)
        result = read_json(record)
        require(result["metadata"]["checkpoint_sha256"] == sha256_file(folder / f"fold_{i}.pt"),
                "Checkpoint mismatch")
        if i == 0:
            floor = read_json(V5 / "folds.json")[0]["metrics"]["odds"]["macro_f1"]
            if result["metrics"]["macro_f1"] < floor:
                print("SCREEN_ONLY", name, metric_line(result["metrics"]), flush=True)
                return False
    if not (folder / "report.json").exists():
        return finish(folder, rows)
    return read_json(folder / "report.json")["goal"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--models", nargs="+", choices=VARIANTS, default=VARIANTS)
    args = parser.parse_args()
    torch.set_num_threads(4)
    require(torch.cuda.is_available(), "CUDA unavailable")
    rows, tags = inputs()
    for name in args.models:
        if run(name, rows, tags, args.bf16):
            print("GOAL", name, flush=True)
            break
        protected()
        clear()
