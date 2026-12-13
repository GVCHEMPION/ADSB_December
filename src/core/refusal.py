import math
import re

import torch
from torch import nn

from baseline import VERTICALS


UNIT = re.compile(r"[а-яёa-z₽$€]", re.I)
VERTICAL_INDEX = {vertical: index for index, vertical in enumerate(VERTICALS)}
N_NUMERIC = 9
N_FEATURES = N_NUMERIC + 2 * len(VERTICALS)


def stable_thresholds(best, tolerance=0.01):
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative")
    for _, score, _ in best:
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("score must be finite and within [0, 1]")
    result = {}
    for vertical in VERTICALS:
        subset = [(row, score, text) for row, score, text in best if row["vertical"] == vertical]
        positives = sum(row["target"] != "NONE" for row, _, _ in subset)
        items = sorted((item for item in subset if item[2] != "NONE"), key=lambda item: -item[1])
        correct = sum(text == row["target"] for row, _, text in items)
        if positives == 0 or correct == 0:
            result[vertical] = 1.1
            continue
        positions = []
        predicted = hits = 0
        index = 0
        while index < len(items):
            score = items[index][1]
            while index < len(items) and items[index][1] == score:
                row, _, text = items[index]
                predicted += 1
                hits += text == row["target"]
                index += 1
            positions.append((score, 2 * hits / (predicted + positives)))
        peak = max(value for _, value in positions)
        near = peak - tolerance
        segments = []
        current = []
        for position in positions:
            if position[1] >= near:
                current.append(position)
            elif current:
                segments.append(current)
                current = []
        if current:
            segments.append(current)

        def rank(segment):
            return len(segment), max(value for _, value in segment), segment[(len(segment) - 1) // 2][0]

        chosen = max(segments, key=rank)
        result[vertical] = float(chosen[(len(chosen) - 1) // 2][0])
    return result


def make_records(data, scores):
    if len(scores) != len(data.candidates):
        raise ValueError("score count does not match candidate count")
    if any(not math.isfinite(score) or not 0.0 <= score <= 1.0 for score in scores):
        raise ValueError("score must be finite and within [0, 1]")
    records = []
    for row, (start, end) in zip(data.rows, data.row_ranges):
        record = {
            "chat_id": row["chat_id"],
            "group": row.get("group", row["chat_id"]),
            "vertical": row["vertical"],
        }
        if "target" in row:
            record["target"] = row["target"]
        if start == end:
            record.update(text="NONE", score=0.0, second_score=0.0, n_unique=0,
                          n_candidates=0, best_occurrences=0, n_messages=len(row["messages"]),
                          has_unit=False)
            records.append(record)
            continue
        best = start
        for index in range(start, end):
            if scores[index] > scores[best]:
                best = index
        text = data.candidates[best].text
        unique = {}
        for index in range(start, end):
            candidate = data.candidates[index].text
            unique[candidate] = max(unique.get(candidate, 0.0), scores[index])
        second = max((value for key, value in unique.items() if key != text), default=0.0)
        record.update(text=text, score=scores[best], second_score=second, n_unique=len(unique),
                      n_candidates=end - start,
                      best_occurrences=sum(data.candidates[index].text == text
                                           for index in range(start, end)),
                      n_messages=len(row["messages"]), has_unit=bool(UNIT.search(text)))
        records.append(record)
    return records


def _logit(score):
    clipped = min(1.0 - 1e-5, max(1e-5, score))
    return math.log(clipped / (1.0 - clipped))


def _features(record):
    score = _logit(record["score"])
    second = _logit(record["second_score"])
    candidates = record["n_candidates"]
    repeatability = record["best_occurrences"] / candidates if candidates else 0.0
    values = [
        score,
        second,
        record["score"] - record["second_score"],
        math.log1p(record["n_unique"]),
        math.log1p(candidates),
        math.log1p(record["best_occurrences"]),
        math.log1p(record["n_messages"]),
        repeatability,
        1.0 if record["has_unit"] else 0.0,
    ]
    onehot = [0.0] * len(VERTICALS)
    index = VERTICAL_INDEX.get(record["vertical"])
    if index is not None:
        onehot[index] = 1.0
    values.extend(onehot)
    values.extend(value * score for value in onehot)
    return values


class RejectionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(N_FEATURES, 1)
        self.register_buffer("mean", torch.zeros(N_FEATURES))
        self.register_buffer("std", torch.ones(N_FEATURES))

    def forward(self, features):
        return self.linear((features - self.mean) / self.std).flatten()


def fit_rejector(records, seed=731):
    train = [record for record in records if record["text"] != "NONE"]
    if not train:
        raise ValueError("no training records")
    if any("target" not in record for record in train):
        raise ValueError("training records need targets")
    labels = torch.tensor([float(record.get("target") == record["text"]
                                 and record.get("target") != "NONE") for record in train])
    if float(labels.sum()) == 0.0 or float(labels.sum()) == len(train):
        raise ValueError("training records need both classes")
    features = torch.tensor([_features(record) for record in train], dtype=torch.float32)
    torch.manual_seed(seed)
    model = RejectionModel()
    model.mean.copy_(features.mean(dim=0))
    std = features.std(dim=0, unbiased=False)
    model.std.copy_(torch.where(std < 1e-6, torch.ones_like(std), std))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03, weight_decay=0.1)
    model.train()
    for _ in range(200):
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(model(features), labels)
        loss.backward()
        optimizer.step()
    model.eval()
    return model


def reject_scores(model, records):
    model.eval()
    result = []
    with torch.no_grad():
        for record in records:
            if record["text"] == "NONE":
                result.append(0.0)
                continue
            features = torch.tensor([_features(record)], dtype=torch.float32)
            score = float(torch.sigmoid(model(features))[0])
            if not math.isfinite(score):
                raise ValueError("non-finite rejection score")
            result.append(score)
    return result
