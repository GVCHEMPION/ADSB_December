from pathlib import Path

import torch
from transformers import T5Config, T5EncoderModel

import sweep_encoder


def load_config(path):
    raw = sweep_encoder.read_json(Path(path) / "config.json")
    if raw.get("model_type") != "t5":
        raise ValueError("FRIDA adapter requires a t5 encoder config")
    return T5Config.from_pretrained(
        str(path), local_files_only=True, trust_remote_code=False)


def build(path, device="cpu", seed=2841, auxiliary=False):
    torch.manual_seed(seed)
    tokenizer, marker_ids = sweep_encoder.load_tokenizer(path)
    sweep_encoder.check_backend_tokenizer(tokenizer)
    config = load_config(path)
    base, info = T5EncoderModel.from_pretrained(
        str(path), config=config, local_files_only=True, trust_remote_code=False,
        use_safetensors=True, output_loading_info=True)
    sweep_encoder.check_loading_info(info)
    sweep_encoder.fit_embeddings(base, tokenizer, marker_ids)
    sweep_encoder.check_inputs(base, tokenizer, marker_ids)
    base.float().to(device)
    model = sweep_encoder.SweepPriceModel(base, marker_ids[0], auxiliary=auxiliary).to(device)
    model.float()
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise ValueError("FRIDA encoder must run in float32")
    return tokenizer, model
