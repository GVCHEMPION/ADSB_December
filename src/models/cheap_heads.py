import math

import torch
from torch import nn

from baseline import VERTICALS
from refusal import N_FEATURES as BALANCED_FEATURES
from refusal import RejectionModel
from refusal import _features as balanced_features
from semantic_head import N_FEATURES as NONLINEAR_FEATURES
from semantic_head import features as semantic_features


HIDDEN_WIDTH = 8
STEPS = 200
LR = 0.03
WEIGHT_DECAY = 0.1
SEED = 731


class NonlinearRejectionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(NONLINEAR_FEATURES, HIDDEN_WIDTH)
        self.output = nn.Linear(HIDDEN_WIDTH, 1)
        self.register_buffer("mean", torch.zeros(NONLINEAR_FEATURES))
        self.register_buffer("std", torch.ones(NONLINEAR_FEATURES))

    def forward(self, matrix):
        return self.output(torch.tanh(self.hidden((matrix - self.mean) / self.std))).flatten()


def train_labels(records):
    labels = []
    for record in records:
        if "target" not in record:
            raise ValueError("Training records need targets")
        labels.append(float(record["target"] == record["text"] and record["target"] != "NONE"))
    return labels


def training_records(records):
    training = [record for record in records if record["text"] != "NONE"]
    if not training:
        raise ValueError("no training records")
    labels = train_labels(training)
    if float(sum(labels)) == 0.0 or float(sum(labels)) == len(training):
        raise ValueError("training records need both classes")
    return training, labels


def nonlinear_matrix(records):
    return torch.tensor([semantic_features(record) for record in records], dtype=torch.float32)


def balanced_matrix(records):
    return torch.tensor([balanced_features(record) for record in records], dtype=torch.float32)


def category_counts(records):
    counts = {vertical: 0 for vertical in VERTICALS}
    for record in records:
        vertical = record["vertical"]
        if vertical not in counts:
            raise ValueError("Training record has an unknown category")
        counts[vertical] += 1
    if any(count == 0 for count in counts.values()):
        raise ValueError("Every category needs fit rows")
    return counts


def category_weights(records):
    counts = category_counts(records)
    total = len(records)
    weights = [total / (len(VERTICALS) * counts[record["vertical"]]) for record in records]
    return counts, weights


def fit_metadata(records):
    training = [record for record in records if record["text"] != "NONE"]
    counts, weights = category_weights(training)
    weight_sums = {vertical: 0.0 for vertical in VERTICALS}
    for record, weight in zip(training, weights):
        weight_sums[record["vertical"]] += weight
    return {
        "rows": len(training),
        "categories": counts,
        "weights": weights,
        "weight_sums": weight_sums,
    }


def weighted_bce(logits, targets, weights):
    losses = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (losses * weights).sum() / weights.sum()


def _set_normalization(model, matrix):
    model.mean.copy_(matrix.mean(dim=0))
    std = matrix.std(dim=0, unbiased=False)
    model.std.copy_(torch.where(std < 1e-6, torch.ones_like(std), std))


def _fit(model, matrix, labels, objective, seed):
    torch.manual_seed(seed)
    _set_normalization(model, matrix)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    model.train()
    for _ in range(STEPS):
        optimizer.zero_grad()
        loss = objective(model(matrix), labels)
        loss.backward()
        optimizer.step()
    model.eval()
    return model


def fit_nonlinear_rejector(records, seed=SEED):
    training, labels = training_records(records)
    torch.manual_seed(seed)
    model = NonlinearRejectionModel()
    matrix = nonlinear_matrix(training)
    return _fit(
        model, matrix, torch.tensor(labels),
        lambda logits, targets: nn.functional.binary_cross_entropy_with_logits(
            logits, targets),
        seed)


def fit_balanced_rejector(records, seed=SEED):
    training, labels = training_records(records)
    counts, weights = category_weights(training)
    matrix = balanced_matrix(training)
    label_tensor = torch.tensor(labels)
    weight_tensor = torch.tensor(weights)
    torch.manual_seed(seed)
    model = _fit(
        RejectionModel(), matrix, label_tensor,
        lambda logits, targets: weighted_bce(logits, targets, weight_tensor),
        seed)
    model.fit_metadata = fit_metadata(records)
    return model


def _scores(model, records, matrix_builder):
    model.eval()
    result = []
    with torch.no_grad():
        for record in records:
            if record["text"] == "NONE":
                result.append(0.0)
                continue
            matrix = matrix_builder([record])
            score = float(torch.sigmoid(model(matrix))[0])
            if not math.isfinite(score):
                raise ValueError("non-finite cheap head score")
            result.append(score)
    return result


def nonlinear_scores(model, records):
    return _scores(model, records, nonlinear_matrix)


def balanced_scores(model, records):
    return _scores(model, records, balanced_matrix)


def fit_head(records, variant, seed=SEED):
    if variant == "nonlinear":
        return fit_nonlinear_rejector(records, seed=seed)
    if variant == "balanced":
        return fit_balanced_rejector(records, seed=seed)
    raise ValueError("Unknown cheap head variant")


def head_scores(model, records, variant):
    if variant == "nonlinear":
        return nonlinear_scores(model, records)
    if variant == "balanced":
        return balanced_scores(model, records)
    raise ValueError("Unknown cheap head variant")
