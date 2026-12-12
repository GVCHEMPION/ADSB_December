import math

import torch
from torch import nn

from bge_signal_trial import Head
from cheap_heads import SEED, _fit
from refusal import UNIT, _logit, make_records


N_PAIR = 6


def _check_bge(bge, count):
    if len(bge) != count:
        raise ValueError("BGE score count does not match candidate count")
    if any(not math.isfinite(score) or not 0.0 <= score <= 1.0 for score in bge):
        raise ValueError("BGE score must be finite and within [0, 1]")


def _aggregate(data, start, end, body, bge):
    unique = {}
    for index in range(start, end):
        candidate = data.candidates[index]
        entry = unique.setdefault(candidate.text, {
            "body": body[index], "bge": bge[index], "count": 0, "message": candidate.message})
        entry["body"] = max(entry["body"], body[index])
        entry["bge"] = max(entry["bge"], bge[index])
        entry["count"] += 1
        entry["message"] = candidate.message
    return unique


def _second(unique, first):
    best = None
    for text, entry in unique.items():
        if text == first:
            continue
        if best is None or entry["body"] > unique[best]["body"]:
            best = text
    return "NONE" if best is None else best


def _position(entry, n_messages):
    if n_messages <= 1:
        return 0.0
    return entry["message"] / (n_messages - 1)


def _pair(unique, first, second, n_messages):
    if second == "NONE":
        return [0.0] * N_PAIR
    one, two = unique[first], unique[second]
    return [
        _logit(one["body"]) - _logit(two["body"]),
        _logit(one["bge"]) - _logit(two["bge"]),
        math.log1p(len(first)) - math.log1p(len(second)),
        math.log1p(one["count"]) - math.log1p(two["count"]),
        _position(one, n_messages) - _position(two, n_messages),
        float(bool(UNIT.search(first))) - float(bool(UNIT.search(second))),
    ]


def pair_records(data, body, bge):
    records = make_records(data, body)
    _check_bge(bge, len(data.candidates))
    for record, (start, end) in zip(records, data.row_ranges, strict=True):
        unique = _aggregate(data, start, end, body, bge)
        record["second"] = _second(unique, record["text"])
        record["pair"] = _pair(unique, record["text"], record["second"], record["n_messages"])
    return records


def _checked(records):
    for record in records:
        if "pair" not in record or "second" not in record:
            raise ValueError("records need pair features and second text")
        if len(record["pair"]) != N_PAIR:
            raise ValueError("pair features have the wrong length")
        if any(not math.isfinite(value) for value in record["pair"]):
            raise ValueError("pair features must be finite")
    return records


def pair_matrix(records):
    _checked(records)
    return torch.tensor([record["pair"] for record in records], dtype=torch.float32)


def pair_training(records):
    selected = [record for record in _checked(records)
                if record["second"] != "NONE"
                and record.get("target") in (record["text"], record["second"])]
    if not selected:
        raise ValueError("no pair training records")
    labels = [float(record["target"] == record["text"]) for record in selected]
    if sum(labels) == 0.0 or sum(labels) == float(len(labels)):
        raise ValueError("pair training records need both classes")
    return selected, labels


def fit_pair(records, seed=SEED):
    selected, labels = pair_training(records)
    features = pair_matrix(selected)
    torch.manual_seed(seed)
    return _fit(Head(N_PAIR), features, torch.tensor(labels),
                nn.functional.binary_cross_entropy_with_logits, seed)


def pair_probabilities(model, records):
    matrix = pair_matrix(records)
    model.eval()
    with torch.no_grad():
        values = torch.sigmoid(model(matrix))
    if not bool(torch.isfinite(values).all()):
        raise ValueError("non-finite pair probability")
    return [float(value) for value in values]


def rerank(training, evaluation, predictions):
    if len(predictions) != len(evaluation):
        raise ValueError("prediction count does not match evaluation count")
    for record, prediction in zip(evaluation, predictions, strict=True):
        if "text" not in record or "second" not in record:
            raise ValueError("evaluation records need first and second texts")
        if prediction != "NONE" and prediction != record["text"]:
            raise ValueError("prediction must be the original first text or NONE")
    indices = [index for index, record in enumerate(evaluation)
               if predictions[index] != "NONE" and record["second"] != "NONE"]
    result = list(predictions)
    if not indices:
        return result
    model = fit_pair(training)
    probabilities = pair_probabilities(model, [evaluation[index] for index in indices])
    for index, probability in zip(indices, probabilities, strict=True):
        if probability < 0.5:
            result[index] = evaluation[index]["second"]
    return result
