import math
import random
import re

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from candidates import extract_candidates

CATEGORIES = {"Goods": "Товары", "Transport": "Транспорт", "Realty": "Недвижимость", "Services": "Услуги"}
MASK = re.compile(r"<[^>]*>|\\u[0-9a-fA-F]{4}")
MARK = re.compile(r"\[/?PRICE\]")
SPACES = re.compile(r"\s+")


def _clean(text):
    return SPACES.sub(" ", MARK.sub("", MASK.sub(" ", text))).strip()


def _role(message):
    return "Покупатель" if message.get("side") is False else "Продавец"


def _text_pair(row, candidate, radius, neighbors):
    messages = row.get("messages")
    if not isinstance(messages, list) or not 0 <= candidate.message < len(messages):
        raise ValueError("Invalid candidate message")
    side = getattr(candidate, "side", None)
    if side is not None and side is not False:
        raise ValueError("Candidate must belong to a buyer")
    message = messages[candidate.message]
    if message.get("side") is not False or not isinstance(message.get("text"), str):
        raise ValueError("Candidate must belong to a buyer message")
    text = message["text"]
    if not 0 <= candidate.start <= candidate.end <= len(text):
        raise ValueError("Invalid candidate span")
    price = MARK.sub("", candidate.text)
    category = CATEGORIES.get(row.get("vertical"), row.get("vertical"))
    query = f"{category}: {price}"
    left = _clean(text[max(0, candidate.start - radius):candidate.start])
    right = _clean(text[candidate.end:candidate.end + radius])
    context = f"{_role(message)}: {left} [PRICE]{price}[/PRICE] {right}".strip()
    if neighbors:
        index = candidate.message
        for step, label in ((-2, "Ранее"), (-1, "Ранее"), (1, "Затем"), (2, "Затем")):
            other = index + step
            if 0 <= other < len(messages):
                fragment = _clean(messages[other].get("text") or "")
                if fragment:
                    context += f"\n{label} {_role(messages[other])}: {fragment[:110]}"
    return query, context


def make_text_pair(row, candidate):
    return _text_pair(row, candidate, 200, True)


class Tokenized:
    def __init__(self, rows, tokenizer, max_length=256):
        if max_length < 8:
            raise ValueError("max_length must be at least 8")
        self.rows = list(rows)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.candidates = []
        self.row_ranges = []
        self.features = []
        self.marker_fallbacks = 0
        labels = []
        open_id = tokenizer.convert_tokens_to_ids("[PRICE]")
        close_id = tokenizer.convert_tokens_to_ids("[/PRICE]")
        for row in self.rows:
            start = len(self.candidates)
            for candidate in extract_candidates(row["messages"]):
                self.candidates.append(candidate)
                encoded = self._encode(row, candidate, 200, True)
                if not self._has_markers(encoded["input_ids"], open_id, close_id):
                    self.marker_fallbacks += 1
                    encoded = self._encode(row, candidate, 60, False)
                    if not self._has_markers(encoded["input_ids"], open_id, close_id):
                        raise ValueError("Price markers lost during truncation")
                self.features.append(encoded)
                labels.append(float(candidate.text == row.get("target", "NONE")))
            self.row_ranges.append((start, len(self.candidates)))
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def _encode(self, row, candidate, radius, neighbors):
        query, context = _text_pair(row, candidate, radius, neighbors)
        encoded = self.tokenizer(
            query, context, truncation="only_second", padding=False,
            max_length=self.max_length, return_attention_mask=True,
        )
        return {key: list(value) for key, value in encoded.items()}

    @staticmethod
    def _has_markers(ids, open_id, close_id):
        return ids.count(open_id) == 1 and ids.count(close_id) == 1

    def batch(self, indices, device):
        order = list(indices)
        labels = self.labels[order].to(device)
        if not order:
            return {}, labels
        padded = self.tokenizer.pad(
            [self.features[index] for index in order], padding=True, return_tensors="pt",
        )
        return {key: value.to(device) for key, value in padded.items()}, labels


class PriceModel(nn.Module):
    def __init__(self, encoder, marker_id):
        super().__init__()
        self.encoder = encoder
        self.marker_id = int(marker_id)
        self.head = nn.Linear(2 * encoder.config.hidden_size, 1)

    def forward(self, **batch):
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
        marker = output[rows, positions]
        return self.head(torch.cat((output[:, 0], marker), dim=-1)).flatten()


def load_components(model_dir, device="cpu"):
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False, use_fast=True,
    )
    tokenizer.add_special_tokens({"additional_special_tokens": ["[PRICE]", "[/PRICE]"]})
    encoder = AutoModel.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True,
    )
    encoder.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    model = PriceModel(encoder, tokenizer.convert_tokens_to_ids("[PRICE]"))
    return tokenizer, model.to(device)


def train_model(model, data, device, epochs=3, batch_size=32, seed=2841):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not data.candidates:
        raise ValueError("No training candidates")
    order = list(range(len(data.candidates)))
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.encoder.parameters()), "lr": 2e-5},
            {"params": list(model.head.parameters()), "lr": 3e-4},
        ],
        weight_decay=0.01,
    )
    history = []
    for epoch in range(1, epochs + 1):
        rng.shuffle(order)
        model.train()
        total = 0.0
        for start in range(0, len(order), batch_size):
            chunk = order[start:start + batch_size]
            batch, labels = data.batch(chunk, device)
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(**batch), labels)
            if not bool(torch.isfinite(loss)):
                raise ValueError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(chunk)
        history.append({"epoch": epoch, "loss": total / len(order)})
    return history


def predict_scores(model, data, device, batch_size=64):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(data.candidates), batch_size):
            chunk = list(range(start, min(start + batch_size, len(data.candidates))))
            batch, _ = data.batch(chunk, device)
            values = torch.sigmoid(model(**batch)).cpu().tolist()
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Non-finite model score")
            scores.extend(values)
    return scores
