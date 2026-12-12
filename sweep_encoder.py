import gc
import inspect
import json
import math
import random
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedTokenizerFast

import bge_encoder
import encoder

MARKERS = ("[PRICE]", "[/PRICE]")
AUX_WEIGHT = 0.25
ALLOWED_WEIGHT = re.compile(r"^(?:pooler|decoder|classifier|lm_head|head)(?:\.|$)")
PROBE = ("Товары: 100", "Продавец: [PRICE]100[/PRICE]")
TOKENIZER_BACKEND = "TokenizersBackend"


def read_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def is_backend_tokenizer(path):
    settings = Path(path) / "tokenizer_config.json"
    return settings.is_file() and read_json(settings).get("tokenizer_class") == TOKENIZER_BACKEND


def load_backend_tokenizer(path):
    if not (Path(path) / "tokenizer.json").is_file():
        raise ValueError("Backend tokenizer checkpoint lacks tokenizer.json")
    return PreTrainedTokenizerFast.from_pretrained(str(path), local_files_only=True)


def check_backend_tokenizer(tokenizer):
    special = [tokenizer.pad_token_id, tokenizer.unk_token_id, tokenizer.cls_token_id,
               tokenizer.sep_token_id, tokenizer.mask_token_id]
    if any(value is None for value in special) or len(set(special)) != 5:
        raise ValueError("Unexpected special tokens in backend tokenizer")
    ids = tokenizer(*PROBE)["input_ids"]
    if ids[0] != tokenizer.cls_token_id or ids[-1] != tokenizer.sep_token_id:
        raise ValueError("Backend tokenizer does not format paired input")


def load_tokenizer(path):
    path = Path(path)
    backend = is_backend_tokenizer(path)
    if backend:
        tokenizer = load_backend_tokenizer(path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required")
    tokenizer.add_special_tokens({"additional_special_tokens": list(MARKERS)})
    ids = tuple(tokenizer.convert_tokens_to_ids(token) for token in MARKERS)
    if (any(not isinstance(value, int) or value == tokenizer.unk_token_id for value in ids)
            or ids[0] == ids[1]):
        raise ValueError("Price markers are not distinct vocabulary entries")
    if backend:
        check_backend_tokenizer(tokenizer)
    return tokenizer, ids


def reconcile_modernbert(config, raw):
    layers = raw.get("layer_types")
    if layers is not None:
        every = int(config.global_attn_every_n_layers)
        expected = ["full_attention" if index % every == 0 else "sliding_attention"
                    for index in range(int(config.num_hidden_layers))]
        if list(layers) != expected:
            raise ValueError("Unsupported ModernBert layer_types layout")
        config.layer_types = list(layers)
    rope = raw.get("rope_parameters")
    if rope is not None:
        full = rope.get("full_attention")
        sliding = rope.get("sliding_attention")
        if not isinstance(full, dict) or not isinstance(sliding, dict):
            raise ValueError("ModernBert rope_parameters need full_attention and sliding_attention")
        if "rope_theta" not in full or "rope_theta" not in sliding:
            raise ValueError("ModernBert rope_parameters lack rope_theta")
        if any(part.get("rope_type", "default") != "default" for part in (full, sliding)):
            raise ValueError("Unsupported ModernBert rope type")
        config.global_rope_theta = float(full["rope_theta"])
        config.local_rope_theta = float(sliding["rope_theta"])
        config.rope_parameters = dict(rope)


def load_config(path):
    raw = read_json(Path(path) / "config.json")
    if raw.get("model_type") != "modernbert":
        return None
    if "rope_parameters" not in raw and "layer_types" not in raw:
        return None
    config = AutoConfig.from_pretrained(
        str(path), local_files_only=True, trust_remote_code=False)
    reconcile_modernbert(config, raw)
    return config


def check_loading_info(info):
    if not isinstance(info, dict):
        raise ValueError("Weight loading info is missing")
    if info.get("mismatched_keys") or info.get("error_msgs"):
        raise ValueError(f"Unsafe model weight load: {info.get('mismatched_keys')!r} "
                         f"{info.get('error_msgs')!r}")
    for key in ("missing_keys", "unexpected_keys"):
        bad = [name for name in info.get(key) or [] if not ALLOWED_WEIGHT.match(str(name))]
        if bad:
            raise ValueError(f"Unsafe model weight load: {key}={bad}")


def check_inputs(model, tokenizer, marker_ids):
    names = list(tokenizer.model_input_names)
    if model.config.model_type == "modernbert" and "token_type_ids" in names:
        tokenizer.model_input_names = [name for name in names if name != "token_type_ids"]
        names = list(tokenizer.model_input_names)
    accepted = set(inspect.signature(model.forward).parameters)
    rejected = [name for name in names if name not in accepted]
    if "input_ids" not in names or "attention_mask" not in names or rejected:
        raise ValueError(f"Tokenizer inputs are incompatible: {names}, rejected={rejected}")
    encoded = tokenizer(*PROBE)
    if set(encoded) != set(names):
        raise ValueError(f"Tokenizer produced unexpected inputs: {sorted(encoded)}")
    ids = encoded.get("input_ids") or []
    if ids.count(marker_ids[0]) != 1 or ids.count(marker_ids[1]) != 1:
        raise ValueError("Price markers do not survive tokenization")


def fit_embeddings(model, tokenizer, marker_ids):
    before = int(model.get_input_embeddings().weight.shape[0])
    target = len(tokenizer)
    if before < target:
        model.resize_token_embeddings(target, mean_resizing=False)
    after = int(model.get_input_embeddings().weight.shape[0])
    if after < before or after < target or max(marker_ids) >= after:
        raise ValueError("Tokenizer and embedding vocabulary are incompatible")


class SweepPriceModel(encoder.PriceModel):
    def __init__(self, base, marker_id, auxiliary=False):
        super().__init__(base, marker_id)
        self.auxiliary = bool(auxiliary)
        self.aux_head = nn.Linear(self.head.in_features, 1) if self.auxiliary else None

    def forward_both(self, **batch):
        input_ids = batch.get("input_ids")
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must be a non-empty rank-2 tensor")
        output = self.encoder(**batch).last_hidden_state
        if output.ndim != 3 or output.shape[-1] * 2 != self.head.in_features or output.shape[0] != input_ids.shape[0]:
            raise ValueError("Unexpected encoder output shape")
        mask = input_ids == self.marker_id
        counts = mask.sum(dim=1)
        if counts.numel() == 0 or not bool(torch.all(counts == 1)):
            raise ValueError("Each row must contain exactly one price marker")
        positions = mask.float().argmax(dim=1)
        rows = torch.arange(output.shape[0], device=output.device)
        hidden = torch.cat((output[:, 0], output[rows, positions]), dim=-1)
        logits = self.head(hidden).flatten()
        auxiliary_logits = self.aux_head(hidden).flatten() if self.auxiliary else None
        return logits, auxiliary_logits

    def forward(self, **batch):
        return self.forward_both(**batch)[0]


def build(path, device="cpu", seed=2841, auxiliary=False):
    torch.manual_seed(seed)
    tokenizer, marker_ids = load_tokenizer(path)
    config = load_config(path)
    extra = {} if config is None else {"config": config}
    base, info = AutoModel.from_pretrained(
        str(path), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, output_loading_info=True, **extra)
    check_loading_info(info)
    if hasattr(base.config, "reference_compile"):
        base.config.reference_compile = False
    fit_embeddings(base, tokenizer, marker_ids)
    check_inputs(base, tokenizer, marker_ids)
    base.float().to(device)
    model = SweepPriceModel(base, marker_ids[0], auxiliary=auxiliary).to(device)
    model.float()
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise ValueError("Sweep encoder must run in float32")
    return tokenizer, model


def row_indicators(data):
    rows = getattr(data, "rows", None)
    ranges = getattr(data, "row_ranges", None)
    if rows is None or ranges is None or len(rows) != len(ranges):
        raise ValueError("Auxiliary loss needs rows and row_ranges")
    values = []
    for row, (start, end) in zip(rows, ranges):
        values.extend([float(row.get("target", "NONE") != "NONE")] * (end - start))
    if len(values) != len(data.candidates):
        raise ValueError("Auxiliary indicators do not match candidates")
    return torch.tensor(values, dtype=torch.float32)


def make_optimizer(model):
    head = list(model.head.parameters())
    if getattr(model, "aux_head", None) is not None:
        head += list(model.aux_head.parameters())
    return torch.optim.AdamW(
        [
            {"params": list(model.encoder.parameters()), "lr": bge_encoder.SETTINGS["encoder_lr"]},
            {"params": head, "lr": bge_encoder.SETTINGS["head_lr"]},
        ],
        weight_decay=bge_encoder.SETTINGS["weight_decay"], foreach=False)


def check_gradients(model, auxiliary=False):
    bge_encoder.check_gradients(model)
    if auxiliary:
        gradients = [parameter.grad for parameter in model.aux_head.parameters()]
        if any(gradient is None for gradient in gradients):
            raise ValueError("Auxiliary head received no gradient")
        if not all(bool(torch.isfinite(gradient).all()) for gradient in gradients):
            raise ValueError("Non-finite auxiliary gradients")


def train(model, data, device, seed, *, epochs=3, micro=8, bf16=False, auxiliary=False):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    effective = bge_encoder.SETTINGS["effective_batch"]
    if micro < 1 or effective % micro:
        raise ValueError("Micro batch must divide the effective batch")
    if not data.candidates:
        raise ValueError("No training candidates")
    if not hasattr(model, "forward_both"):
        raise ValueError("train requires a model built by sweep_encoder.build")
    if auxiliary and getattr(model, "aux_head", None) is None:
        raise ValueError("Auxiliary loss needs a model built with auxiliary=True")
    indicators = row_indicators(data) if auxiliary else None
    order = list(range(len(data.candidates)))
    rng = random.Random(seed)
    optimizer = make_optimizer(model)
    device_type = torch.device(device).type
    if bge_encoder.cuda_device(device):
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
                    with torch.autocast(device_type=device_type, dtype=torch.bfloat16,
                                        enabled=bool(bf16)):
                        logits, auxiliary_logits = model.forward_both(**batch)
                    logits = logits.float()
                    if not bool(torch.isfinite(logits).all()):
                        raise ValueError("Non-finite training logits")
                    loss = F.binary_cross_entropy_with_logits(logits, labels)
                    if auxiliary:
                        auxiliary_logits = auxiliary_logits.float()
                        if not bool(torch.isfinite(auxiliary_logits).all()):
                            raise ValueError("Non-finite auxiliary logits")
                        row_labels = indicators[part].to(device)
                        auxiliary_loss = F.binary_cross_entropy_with_logits(
                            auxiliary_logits, row_labels)
                        if not math.isfinite(float(auxiliary_loss.detach())):
                            raise ValueError("Non-finite auxiliary loss")
                        loss = loss + AUX_WEIGHT * auxiliary_loss
                    if not math.isfinite(float(loss.detach())):
                        raise ValueError("Non-finite training loss")
                    scaled = loss * (len(part) / len(chunk))
                    scaled.backward()
                    chunk_loss += float(scaled.detach())
                check_gradients(model, auxiliary)
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), bge_encoder.SETTINGS["clip_norm"])
                if not math.isfinite(float(norm)):
                    raise ValueError("Non-finite gradient norm")
                optimizer.step()
                steps += 1
                total += chunk_loss * len(chunk)
            entry = {"epoch": epoch, "loss": total / len(order),
                     "optimizer_steps": steps, "candidates": len(order)}
            if bge_encoder.cuda_device(device):
                entry["peak_vram"] = int(torch.cuda.max_memory_allocated(device))
            history.append(entry)
            print(f"epoch {epoch}/{epochs} loss {entry['loss']:.6f} "
                  f"optimizer_steps {steps}", flush=True)
    finally:
        model.zero_grad(set_to_none=True)
        del optimizer
        gc.collect()
        if bge_encoder.cuda_device(device):
            torch.cuda.empty_cache()
    return history
