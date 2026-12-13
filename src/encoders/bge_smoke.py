import argparse
import gc
import hashlib
import inspect
import json
import math
import time
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from candidates import extract_candidates
from encoder import PriceModel
from encoder_trial import SETTINGS
from round2 import outer_split


MODEL = Path("artifacts/models/bge-m3")
SOURCE = Path("artifacts/models/bge-m3-source")
GENERATION = Path("artifacts/llm_rewriting")
OUTPUT = Path("artifacts/stronger_encoder_setup/smoke.json")
PROTOCOL = "stronger-encoder-smoke-v1"
REPO_ID = "BAAI/bge-m3"
REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
MARKERS = ("[PRICE]", "[/PRICE]")
MARKER_IDS = (250002, 250003)
VOCAB_SIZE = 250002
RESIZED_VOCAB = 250004
MAX_LENGTH = SETTINGS["max_length"]
EXAMPLES = SETTINGS["batch_size"]
PROFILES = ((8, 4), (4, 8))
CHECKPOINTING_PROFILES = ((4, 8),)
STEPS = 2
CHUNK = 1024 * 1024
ALLOC_CAP = 0.80
FREE_CAP = 0.90
LOAD_KEYS = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
PINNED_CONFIG = {
    "architectures": ["XLMRobertaModel"],
    "model_type": "xlm-roberta",
    "hidden_size": 1024,
    "num_hidden_layers": 24,
    "num_attention_heads": 16,
    "vocab_size": VOCAB_SIZE,
    "max_position_embeddings": 8194,
    "type_vocab_size": 1,
}


def sha256_file(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            hasher.update(block)
    return hasher.hexdigest()


def exclusive_write(path, payload):
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as stream:
        stream.write(text)


def check_manifest_unchanged(before, after):
    if before != after:
        raise ValueError("Model or source manifest changed during smoke")


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU is unavailable; smoke stops before model or data effects")
    return torch.device("cuda")


def select_profiles(checkpointing):
    return CHECKPOINTING_PROFILES if checkpointing else PROFILES


def manifest_verify(model_dir=MODEL, verifier=None):
    if verifier is None:
        from bge_setup import verify_manifest
        verifier = verify_manifest
    return verifier(Path(model_dir))


def load_tokenizer(model_dir=MODEL):
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False, use_fast=True)
    if len(tokenizer) != VOCAB_SIZE:
        raise ValueError("Unexpected pinned tokenizer vocabulary")
    tokenizer.add_special_tokens({"additional_special_tokens": list(MARKERS)})
    ids = tuple(tokenizer.convert_tokens_to_ids(token) for token in MARKERS)
    if ids != MARKER_IDS or len(tokenizer) != RESIZED_VOCAB:
        raise ValueError("Unexpected price marker token ids")
    return tokenizer


def check_loading_info(info):
    if not isinstance(info, dict):
        raise ValueError("Weight loading info is missing")
    for key in LOAD_KEYS:
        if info.get(key):
            raise ValueError(f"Unsafe model weight load: {key}={info[key]}")


def check_config(config):
    for name, expected in PINNED_CONFIG.items():
        actual = getattr(config, name, None)
        if actual != expected:
            raise ValueError(f"Pinned model config changed: {name}={actual!r}")


def config_snapshot(config):
    return {name: getattr(config, name, None) for name in PINNED_CONFIG}


def load_weights(model_dir=MODEL):
    encoder, info = AutoModel.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, output_loading_info=True)
    check_loading_info(info)
    check_config(encoder.config)
    return encoder, info


def model_detail(encoder, info, tokenizer, snapshot):
    return {
        "model_class": type(encoder).__name__,
        "config_class": type(encoder.config).__name__,
        "config": snapshot,
        "input_names": list(inspect.signature(encoder.forward).parameters),
        "loading_info": {key: list(info.get(key, [])) for key in LOAD_KEYS},
        "tokenizer": {
            "base_vocab": VOCAB_SIZE,
            "marker_ids": list(MARKER_IDS),
            "resized_vocab": len(tokenizer),
        },
    }


def build_model(model_dir=MODEL, device="cpu"):
    tokenizer = load_tokenizer(model_dir)
    encoder, info = load_weights(model_dir)
    snapshot = config_snapshot(encoder.config)
    if len(encoder.get_input_embeddings().weight) != VOCAB_SIZE:
        raise ValueError("Unexpected pinned embedding size")
    encoder.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    if len(encoder.get_input_embeddings().weight) != RESIZED_VOCAB:
        raise ValueError("Unexpected resized embedding size")
    model = PriceModel(encoder, tokenizer.convert_tokens_to_ids(MARKERS[0]))
    return tokenizer, model.to(device), model_detail(encoder, info, tokenizer, snapshot)


def fit_rows(context):
    return outer_split(context["rows"], 0)["fit"]


def choose_fit_rows(rows, limit=EXAMPLES):
    chosen = []
    total = 0
    for row in rows:
        count = len(extract_candidates(row["messages"]))
        if count == 0:
            continue
        chosen.append(row)
        total += count
        if total >= limit:
            break
    if total < limit:
        raise ValueError("Not enough fit candidates for smoke")
    return chosen, total


def build_examples(tokenizer, rows, annotations, tokenized_cls=None):
    if tokenized_cls is None:
        from llm_rewriting import LLMRewriteTokenized
        tokenized_cls = LLMRewriteTokenized
    return tokenized_cls(rows, tokenizer, annotations, max_length=MAX_LENGTH)


def check_batch(batch, labels, open_id, close_id, total=EXAMPLES):
    ids = batch.get("input_ids")
    if ids is None or ids.shape != (total, MAX_LENGTH):
        raise ValueError("Smoke batch does not cover the fixed padded width")
    if bool(torch.any((ids == open_id).sum(dim=1) != 1)):
        raise ValueError("Each smoke row needs exactly one open marker")
    if bool(torch.any((ids == close_id).sum(dim=1) != 1)):
        raise ValueError("Each smoke row needs exactly one close marker")
    if labels.shape != (total,):
        raise ValueError("Smoke labels do not cover the fixed batch")
    types = batch.get("token_type_ids")
    if types is not None and bool(torch.any(types != 0)):
        raise ValueError("Pinned config expects zero token type ids")


def prepare_batch(tokenizer, data):
    labels = data.labels[:EXAMPLES]
    if labels.shape != (EXAMPLES,):
        raise ValueError("Not enough smoke candidates")
    batch = tokenizer.pad(
        list(data.features[:EXAMPLES]), padding="max_length", max_length=MAX_LENGTH,
        return_tensors="pt")
    check_batch(batch, labels, tokenizer.convert_tokens_to_ids(MARKERS[0]),
                tokenizer.convert_tokens_to_ids(MARKERS[1]))
    return batch, labels


def data_report(data, rows, available, annotations):
    from llm_rewriting import source_sha256
    hashes = {row["chat_id"]: source_sha256(row) for row in rows}
    bound = sum(1 for row in rows
                if (annotations.get(row["chat_id"]) or {}).get("source_sha256")
                == hashes[row["chat_id"]])
    sources = Counter(item["annotation_source"]
                      for item in data.rewrite_metadata[:EXAMPLES])
    return {
        "fit_rows": len(rows),
        "candidates_available": available,
        "candidates_used": EXAMPLES,
        "marker_fallbacks": data.marker_fallbacks,
        "annotation_sources": dict(sorted(sources.items())),
        "annotation_bindings": bound,
        "row_source_sha256": hashes,
        "rewrite_summary": data.rewrite_summary,
        "max_length": MAX_LENGTH,
    }


def load_generation():
    from boosting_trial import load_context
    from llm_rewriting import load_annotations
    context = load_context()
    return context, load_annotations(GENERATION, context["rows"])


def memory_cap(free, total):
    return min(int(ALLOC_CAP * total), int(FREE_CAP * free))


def profile_fits(stats):
    return (not stats.get("oom", False)
            and stats["max_memory_allocated"] <= stats["cap_bytes"]
            and stats["max_memory_reserved"] <= stats["cap_bytes"])


def choose_profile(stats):
    for item in stats:
        if profile_fits(item):
            return item
    return None


def make_optimizer(model):
    return torch.optim.AdamW(
        [
            {"params": list(model.encoder.parameters()), "lr": SETTINGS["encoder_lr"]},
            {"params": list(model.head.parameters()), "lr": SETTINGS["head_lr"]},
        ],
        weight_decay=SETTINGS["weight_decay"], foreach=False)


def micro_loss(logits, labels, total=EXAMPLES):
    return F.binary_cross_entropy_with_logits(logits, labels) * (len(labels) / total)


def run_steps(model, batch, labels, micro, accumulation, device, total=EXAMPLES):
    if micro * accumulation != total:
        raise ValueError("Smoke microbatches do not cover the effective batch")
    model.train()
    model.requires_grad_(True)
    optimizer = make_optimizer(model)
    losses = []
    norms = []
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for start in range(0, total, micro):
            end = min(start + micro, total)
            part = {key: value[start:end].to(device) for key, value in batch.items()}
            target = labels[start:end].to(device)
            logits = model(**part)
            if not bool(torch.isfinite(logits).all()):
                raise ValueError("Non-finite smoke logits")
            loss = micro_loss(logits, target, total)
            if not math.isfinite(float(loss.detach())):
                raise ValueError("Non-finite smoke loss")
            step_loss += float(loss.detach())
            loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):
            raise ValueError("Non-finite or missing smoke gradients")
        if any(p.grad is None for p in model.head.parameters()):
            raise ValueError("Smoke head received no gradient")
        encoder = [p.grad for p in model.encoder.parameters() if p.grad is not None]
        if not encoder or not all(bool(torch.isfinite(g).all()) for g in encoder):
            raise ValueError("Smoke encoder received no finite gradient")
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), SETTINGS["clip_norm"]))
        if not math.isfinite(norm):
            raise ValueError("Non-finite smoke gradient norm")
        optimizer.step()
        for parameter in model.head.parameters():
            if not bool(torch.isfinite(parameter).all()):
                raise ValueError("Non-finite smoke head parameters")
        losses.append(step_loss)
        norms.append(norm)
    return {"steps": len(losses), "losses": losses, "grad_norms": norms}


def enable_checkpointing(encoder):
    if hasattr(encoder.config, "use_cache"):
        encoder.config.use_cache = False
    encoder.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    if not bool(encoder.is_gradient_checkpointing):
        raise RuntimeError("Gradient checkpointing did not enable")
    return {
        "gradient_checkpointing": True,
        "use_reentrant": False,
        "use_cache": getattr(encoder.config, "use_cache", None),
    }


def profile(model_dir, device, batch, labels, micro, accumulation, total=EXAMPLES,
            checkpointing=False):
    torch.cuda.empty_cache()
    free, total_bytes = torch.cuda.mem_get_info(device)
    stats = {
        "micro_batch": micro,
        "accumulation": accumulation,
        "effective_batch": micro * accumulation,
        "steps": 0,
        "gradient_checkpointing": bool(checkpointing),
        "use_reentrant": False if checkpointing else None,
        "use_cache": None,
        "free_bytes_at_start": int(free),
        "total_bytes": int(total_bytes),
        "cap_bytes": memory_cap(free, total_bytes),
        "oom": False,
    }
    torch.cuda.reset_peak_memory_stats(device)
    model = None
    detail = None
    try:
        torch.manual_seed(SETTINGS["seed"])
        tokenizer, model, detail = build_model(model_dir, device)
        if checkpointing:
            stats.update(enable_checkpointing(model.encoder))
        stats.update(run_steps(model, batch, labels, micro, accumulation, device, total))
        torch.cuda.synchronize(device)
        stats["max_memory_allocated"] = int(torch.cuda.max_memory_allocated(device))
        stats["max_memory_reserved"] = int(torch.cuda.max_memory_reserved(device))
    except torch.cuda.OutOfMemoryError:
        stats["oom"] = True
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    stats["peak_ok"] = profile_fits(stats)
    return stats, detail


def execution_metadata(checkpointing):
    return {
        "gradient_checkpointing": bool(checkpointing),
        "use_reentrant": False if checkpointing else None,
        "profile_plan": [list(pair) for pair in select_profiles(checkpointing)],
    }


def verify_after(manifest, report):
    after = manifest_verify()
    check_manifest_unchanged(manifest, after)
    report["source"]["verified_after"] = True


def finalize_profiles(report, manifest, attempts, detail, selected):
    report["profiles"] = attempts
    report["load"] = detail
    if selected is None:
        verify_after(manifest, report)
        return None
    report["selected"] = {
        key: selected[key] for key in (
            "micro_batch", "accumulation", "effective_batch", "steps",
            "max_memory_allocated", "max_memory_reserved", "cap_bytes", "peak_ok")
    }
    verify_after(manifest, report)
    return selected


def base_report(manifest, checkpointing=False):
    if manifest.get("repo") != REPO_ID or manifest.get("revision") != REVISION:
        raise ValueError("Model manifest is not the pinned revision")
    return {
        "protocol": PROTOCOL,
        "technical_gate_only": True,
        "cv_training_performed": False,
        "saved_weights_modified": False,
        "precision": "fp32",
        "optimizer": {
            "name": "AdamW",
            "foreach": False,
            "encoder_lr": SETTINGS["encoder_lr"],
            "head_lr": SETTINGS["head_lr"],
            "weight_decay": SETTINGS["weight_decay"],
            "clip_norm": SETTINGS["clip_norm"],
            "optimizer_steps_per_profile": STEPS,
        },
        "repo": REPO_ID,
        "revision": manifest["revision"],
        "model": {
            "path": str(MODEL),
            "manifest_sha256": sha256_file(MODEL / "download_manifest.json"),
            "weights_sha256": next(entry["sha256"] for entry in manifest["files"]
                                   if entry["name"] == "model.safetensors"),
        },
        "source": {
            "path": str(SOURCE),
            "original": manifest["source"]["original"],
            "verified_before": True,
            "verified_after": False,
        },
        **execution_metadata(checkpointing),
    }


def run(output=OUTPUT, checkpointing=False):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Smoke report already exists: {output}")
    started = time.monotonic()
    torch.set_num_threads(4)
    report = {"protocol": PROTOCOL, "technical_gate_only": True,
              "passed": False, **execution_metadata(checkpointing)}
    try:
        device = require_cuda()
        manifest = manifest_verify()
        report = base_report(manifest, checkpointing)
        tokenizer = load_tokenizer()
        context, annotations = load_generation()
        rows = fit_rows(context)
        chosen, available = choose_fit_rows(rows)
        data = build_examples(tokenizer, chosen, annotations)
        batch, labels = prepare_batch(tokenizer, data)
        report["data"] = data_report(data, chosen, available, annotations)
        report["data"]["shapes"] = {key: list(value.shape) for key, value in batch.items()}
        attempts = []
        detail = None
        selected = None
        for micro, accumulation in select_profiles(checkpointing):
            stats, attempt_detail = profile(MODEL, device, batch, labels, micro,
                                            accumulation, checkpointing=checkpointing)
            attempts.append(stats)
            if detail is None:
                detail = attempt_detail
            selected = choose_profile(attempts)
            if selected is not None:
                break
        selected = finalize_profiles(report, manifest, attempts, detail, selected)
        if selected is None:
            raise RuntimeError("Fixed smoke profiles exceeded the VRAM cap")
        report["passed"] = True
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        exclusive_write(output, report)
        return report
    except Exception as exc:
        report["passed"] = False
        report["failed"] = True
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        try:
            exclusive_write(output, report)
        except FileExistsError:
            pass
        raise


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(OUTPUT))
    parser.add_argument("--checkpointing", action="store_true")
    args = parser.parse_args(argv)
    report = run(args.output, checkpointing=args.checkpointing)
    print(json.dumps({
        "passed": report["passed"],
        "gradient_checkpointing": report["gradient_checkpointing"],
        "selected": report["selected"],
        "output": str(args.output),
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
