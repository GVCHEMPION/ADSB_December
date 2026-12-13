import gc
import math
import random

import torch
from torch.nn import functional as F

import bge_smoke
import encoder

SETTINGS = {
    "epochs": 3,
    "max_length": 256,
    "micro_batch": 4,
    "effective_batch": 32,
    "encoder_lr": 2e-5,
    "head_lr": 3e-4,
    "weight_decay": 0.01,
    "clip_norm": 1.0,
    "seed": 2841,
    "predict_batch": 4,
    "checkpointing": True,
    "precision": "fp32",
}


def cuda_device(device):
    return torch.device(device).type == "cuda" and torch.cuda.is_available()


def make_optimizer(model):
    return torch.optim.AdamW(
        [
            {"params": list(model.encoder.parameters()), "lr": SETTINGS["encoder_lr"]},
            {"params": list(model.head.parameters()), "lr": SETTINGS["head_lr"]},
        ],
        weight_decay=SETTINGS["weight_decay"], foreach=False)


def check_gradients(model):
    head = [parameter.grad for parameter in model.head.parameters()]
    if not head or any(gradient is None for gradient in head):
        raise ValueError("Head received no gradient")
    gradients = [parameter.grad for parameter in model.parameters()
                 if parameter.grad is not None]
    if len(gradients) <= len(head):
        raise ValueError("Encoder received no gradient")
    if not all(bool(torch.isfinite(gradient).all()) for gradient in gradients):
        raise ValueError("Non-finite training gradients")


def train_model(model, data, device, epochs=SETTINGS["epochs"], seed=SETTINGS["seed"]):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    micro = SETTINGS["micro_batch"]
    effective = SETTINGS["effective_batch"]
    if micro < 1 or effective % micro:
        raise ValueError("Micro batch must divide the effective batch")
    if not data.candidates:
        raise ValueError("No training candidates")
    order = list(range(len(data.candidates)))
    rng = random.Random(seed)
    optimizer = make_optimizer(model)
    if cuda_device(device):
        torch.cuda.reset_peak_memory_stats(device)
    history = []
    try:
        for epoch in range(1, epochs + 1):
            rng.shuffle(order)
            model.train()
            model.requires_grad_(True)
            total = 0.0
            steps = 0
            for start in range(0, len(order), effective):
                chunk = order[start:start + effective]
                optimizer.zero_grad(set_to_none=True)
                chunk_loss = 0.0
                for offset in range(0, len(chunk), micro):
                    part = chunk[offset:offset + micro]
                    batch, labels = data.batch(part, device)
                    logits = model(**batch)
                    if not bool(torch.isfinite(logits).all()):
                        raise ValueError("Non-finite training logits")
                    loss = F.binary_cross_entropy_with_logits(logits, labels)
                    if not math.isfinite(float(loss.detach())):
                        raise ValueError("Non-finite training loss")
                    scaled = loss * (len(part) / len(chunk))
                    scaled.backward()
                    chunk_loss += float(scaled.detach())
                check_gradients(model)
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), SETTINGS["clip_norm"])
                if not math.isfinite(float(norm)):
                    raise ValueError("Non-finite gradient norm")
                optimizer.step()
                steps += 1
                total += chunk_loss * len(chunk)
            entry = {"epoch": epoch, "loss": total / len(order),
                     "optimizer_steps": steps, "candidates": len(order)}
            if cuda_device(device):
                entry["peak_vram"] = int(torch.cuda.max_memory_allocated(device))
            history.append(entry)
            print(f"epoch {epoch}/{epochs} loss {entry['loss']:.6f} "
                  f"optimizer_steps {steps}", flush=True)
    finally:
        model.zero_grad(set_to_none=True)
        del optimizer
        gc.collect()
        if cuda_device(device):
            torch.cuda.empty_cache()
    return history


def predict_scores(model, data, device, batch_size=SETTINGS["predict_batch"]):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    return encoder.predict_scores(model, data, device, batch_size=batch_size)


def build_fit(rows, tokenizer, annotations, tokenized_cls=None):
    if tokenized_cls is None:
        from llm_rewriting import LLMRewriteTokenized
        tokenized_cls = LLMRewriteTokenized
    return tokenized_cls(rows, tokenizer, annotations,
                         max_length=SETTINGS["max_length"])


def load_components(model_dir=None, device="cpu"):
    target = bge_smoke.MODEL if model_dir is None else model_dir
    tokenizer, model, _ = bge_smoke.build_model(target, device)
    model.float()
    if SETTINGS["checkpointing"]:
        bge_smoke.enable_checkpointing(model.encoder)
    return tokenizer, model


def train_bge(rows, annotations, seed, device):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    bge_smoke.manifest_verify()
    tokenizer, model, _ = bge_smoke.build_model(bge_smoke.MODEL, device)
    model.float()
    if SETTINGS["checkpointing"]:
        bge_smoke.enable_checkpointing(model.encoder)
    fit = build_fit(rows, tokenizer, annotations)
    history = train_model(model, fit, device,
                          epochs=SETTINGS["epochs"], seed=seed)
    return tokenizer, model, fit, history
