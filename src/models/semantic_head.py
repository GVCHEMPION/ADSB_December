import math

import torch
from torch import nn

from llm_stack import TAG_KEYS, _annotation_tags
from refusal import N_FEATURES as BASE_FEATURES
from refusal import _features as base_features
from refusal import make_records


TAG_WIDTH = len(TAG_KEYS)
N_FEATURES = BASE_FEATURES + TAG_WIDTH + 1
STEPS = 200
LR = 0.03
WEIGHT_DECAY = 0.1
SEED = 731


def selected_index(scores, start, end):
    if not 0 <= start < end <= len(scores):
        raise ValueError("Row candidate range is invalid")
    best = start
    for index in range(start, end):
        if scores[index] > scores[best]:
            best = index
    return best


def make_semantic_records(data, raw_scores, annotations):
    records = make_records(data, raw_scores)
    if len(records) != len(data.rows):
        raise ValueError("Semantic records are not row aligned")
    if not isinstance(annotations, dict):
        raise ValueError("Annotations must be a mapping")
    for record, row, (start, end) in zip(records, data.rows, data.row_ranges):
        tags, available = _annotation_tags(row, data.candidates[start:end], annotations)
        if start == end:
            record["tags"] = [0.0] * TAG_WIDTH
            record["annotation_available"] = float(available)
            continue
        offset = selected_index(raw_scores, start, end) - start
        record["tags"] = [1.0 if name in tags[offset] else 0.0 for name in TAG_KEYS]
        record["annotation_available"] = float(available)
    return records


def features(record):
    tags = record.get("tags")
    if not isinstance(tags, (list, tuple)) or len(tags) != TAG_WIDTH:
        raise ValueError("Semantic tag vector width differs")
    available = record.get("annotation_available")
    if isinstance(available, bool) or not isinstance(available, (int, float)):
        raise ValueError("Annotation availability is not numeric")
    extra = []
    for value in tags:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Semantic tag value is not numeric")
        extra.append(float(value))
    extra.append(float(available))
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in extra):
        raise ValueError("Semantic tag features must be finite and within [0, 1]")
    return list(base_features(record)) + extra


def train_labels(records):
    labels = []
    for record in records:
        if "target" not in record:
            raise ValueError("Semantic training records need targets")
        labels.append(float(record["target"] == record["text"] and record["target"] != "NONE"))
    return labels


class SemanticRejectionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(N_FEATURES, 1)
        self.register_buffer("mean", torch.zeros(N_FEATURES))
        self.register_buffer("std", torch.ones(N_FEATURES))

    def forward(self, matrix):
        return self.linear((matrix - self.mean) / self.std).flatten()


def fit_semantic_rejector(records, seed=SEED):
    training = [record for record in records if record["text"] != "NONE"]
    if not training:
        raise ValueError("no training records")
    labels = torch.tensor(train_labels(training))
    if float(labels.sum()) == 0.0 or float(labels.sum()) == len(training):
        raise ValueError("training records need both classes")
    matrix = torch.tensor([features(record) for record in training], dtype=torch.float32)
    torch.manual_seed(seed)
    model = SemanticRejectionModel()
    model.mean.copy_(matrix.mean(dim=0))
    std = matrix.std(dim=0, unbiased=False)
    model.std.copy_(torch.where(std < 1e-6, torch.ones_like(std), std))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    model.train()
    for _ in range(STEPS):
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(model(matrix), labels)
        loss.backward()
        optimizer.step()
    model.eval()
    return model


def semantic_scores(model, records):
    model.eval()
    result = []
    with torch.no_grad():
        for record in records:
            if record["text"] == "NONE":
                result.append(0.0)
                continue
            matrix = torch.tensor([features(record)], dtype=torch.float32)
            score = float(torch.sigmoid(model(matrix))[0])
            if not math.isfinite(score):
                raise ValueError("non-finite semantic score")
            result.append(score)
    return result
