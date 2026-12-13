import argparse
import gc
import hashlib
import time

import torch

import bge_smoke
import bge_trial
import extra_models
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


def freeze_lower_half(model):
    stack = model.encoder.encoder
    require(len(stack.block) == 24, "Unexpected FRIDA depth")
    model.encoder.get_input_embeddings().requires_grad_(False)
    for block in stack.block[:12]:
        block.requires_grad_(False)
    require(all(p.requires_grad for p in stack.block[12:].parameters()), "Frozen upper block")


def build(path, seed, auxiliary, checkpoint):
    if path.name == "frida":
        import frida_adapter
        tokenizer, model = frida_adapter.build(path, DEVICE, seed)
        freeze_lower_half(model)
    else:
        tokenizer, model = sweep_encoder.build(path, DEVICE, seed, auxiliary=auxiliary)
    if checkpoint:
        bge_smoke.enable_checkpointing(model.encoder)
    return tokenizer, model


def clear():
    gc.collect()
    torch.cuda.empty_cache()


def frozen_digest(model):
    checksum = hashlib.sha256()
    for parameter in model.parameters():
        if not parameter.requires_grad:
            checksum.update(parameter.detach().cpu().contiguous().numpy())
    return checksum.hexdigest()


def padding_probe(tokenizer, model):
    model.eval()
    with torch.no_grad():
        pair = sweep_encoder.PROBE
        plain = tokenizer(*pair, return_tensors="pt")
        padded = tokenizer(*pair, padding="max_length", max_length=64, return_tensors="pt")
        length = plain["input_ids"].shape[1]
        require(length < 64 and torch.equal(padded["input_ids"][:, :length], plain["input_ids"])
                and padded["attention_mask"].sum().item() == length, "Padding mask mismatch")
        values = [model(**{k: v.to(DEVICE) for k, v in batch.items()}) for batch in (plain, padded)]
        error = (values[0] - values[1]).abs().max().item()
        require(error <= 1e-4, "Right padding changed the prediction")
        return error


def probe(path, rows, tags, auxiliary, bf16, micro, checkpoint):
    torch.cuda.reset_peak_memory_stats()
    tokenizer, model = build(path, 2841, auxiliary, checkpoint)
    subset, _ = bge_smoke.choose_fit_rows(rows, 64)
    data = bge_trial.encode_split(subset, tokenizer, tags)
    check_alignment(Encoded(subset), data)
    padding_error = padding_probe(tokenizer, model) if path.name in extra_models.REPOS else None
    frozen = frozen_digest(model)
    history = sweep_encoder.train(model, data, DEVICE, 2841, epochs=1, micro=micro,
                                  bf16=bf16, auxiliary=auxiliary)
    require(frozen_digest(model) == frozen, "Frozen weights changed")
    scores = bge_trial.encoder_predict(model, data, DEVICE)
    require(len(scores) >= 64 and all(0 <= x <= 1 for x in scores), "Smoke predictions invalid")
    return {"micro": micro, "checkpoint": checkpoint, "bf16": bf16, "auxiliary": auxiliary,
            "history": history, "candidates": len(scores), "fallbacks": data.marker_fallbacks,
            "padding_error": padding_error, "frozen_sha256": frozen,
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "peak": torch.cuda.max_memory_reserved(), "parameters": sum(p.numel() for p in model.parameters())}


def smoke(path, rows, tags, auxiliary, bf16):
    clear()
    free, total = torch.cuda.mem_get_info()
    cap = bge_smoke.memory_cap(free, total)
    torch.cuda.memory.set_per_process_memory_fraction(cap / total)
    profiles = ((4, True), (2, True), (1, True)) if path.name == "frida" else ((8, False), (4, False), (4, True))
    for micro, checkpoint in profiles:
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
    frozen_before = frozen_digest(model)
    fit = bge_trial.encode_split(parts["fit"], tokenizer, tags)
    require(candidate_signature(fit) == read_json(bge_trial.OUTPUT / f"cv/fold_{i}/fit.json")["candidate_signature"],
            "Training candidates differ")
    history = sweep_encoder.train(model, fit, DEVICE, seed, micro=config["micro"],
                                  bf16=config["bf16"], auxiliary=aux)
    require(frozen_digest(model) == frozen_before, "Frozen parameters changed during training")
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
    save_fold(folder, i, cal, ev, result, {"history": history, "peak": peak, "seed": seed, "frozen_sha256": frozen_before,
              "checkpoint_sha256": sha256_file(weights), "seconds": time.monotonic() - start})


def run(name, rows, tags, bf16):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    if name in extra_models.REPOS:
        path = extra_models.model_dir(name)
        sources = ["extra_models.py", "extra-sweep.md"]
        if name == "frida":
            sources.append("frida_adapter.py")
    else:
        path = model_dir("kasya" if name == "kasya_aux" else name)
        sources = [str(PLAN)]
    binding = {p: digest(p) for p in ("sweep_encoder.py", "sweep_gpu.py", "sweep_body.py",
                                       "sweep_trial.py", "sweep-plan.md", *sources)}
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
    parser.add_argument("--models", nargs="+", choices=(*VARIANTS, *extra_models.REPOS), default=VARIANTS)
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
