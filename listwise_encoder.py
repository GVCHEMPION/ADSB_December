import math
import random

import torch

from llm_rewriting import LLMRewriteTokenized
from rewriting import REWRITE_SUFFIX_BUDGET


LOSS_NAME = "row_listwise_none_logit"
CANDIDATE_BUDGET = 32
MAX_SINGLE_GROUP = 62
NONE_LOGIT = 0.0


class ListwiseTokenized(LLMRewriteTokenized):
    def __init__(self, rows, tokenizer, annotations, max_length=256,
                 suffix_budget=REWRITE_SUFFIX_BUDGET):
        super().__init__(
            rows, tokenizer, annotations, max_length=max_length, suffix_budget=suffix_budget)
        self.row_groups = row_groups(self)


def row_groups(data):
    rows = list(getattr(data, "rows", []))
    ranges = list(getattr(data, "row_ranges", []))
    if len(rows) != len(ranges):
        raise ValueError("Row and range counts differ")
    candidates = getattr(data, "candidates", [])
    groups = []
    for row, (start, end) in zip(rows, ranges):
        if not 0 <= start <= end <= len(candidates):
            raise ValueError("Invalid row range")
        target = row.get("target", "NONE")
        positives = [
            index - start for index in range(start, end)
            if candidates[index].text == target
        ]
        groups.append({
            "start": start, "end": end, "positives": positives,
            "none_gold": target == "NONE",
            "missing_gold": target != "NONE" and not positives,
        })
    return groups


def row_listwise_loss(logits, positives):
    if logits.ndim != 1 or logits.numel() == 0:
        raise ValueError("Listwise logits must be a non-empty rank-1 tensor")
    joined = torch.cat((logits, logits.new_zeros(1)))
    denominator = torch.logsumexp(joined, dim=0)
    if positives is None:
        return denominator
    positives = list(positives)
    if not positives:
        raise ValueError("Gold NONE must be encoded as a zero numerator")
    if any(not 0 <= index < logits.numel() for index in positives):
        raise ValueError("Gold positive index is outside the row")
    numerator = torch.logsumexp(logits[positives], dim=0)
    return denominator - numerator


def batch_loss(logits, groups):
    if logits.ndim != 1:
        raise ValueError("Batch logits must be rank-1")
    values = []
    for group in groups:
        start, end = group["start"], group["end"]
        subset = logits[start:end]
        if group["missing_gold"]:
            continue
        if subset.numel() == 0:
            continue
        if group["none_gold"]:
            values.append(row_listwise_loss(subset, None))
        else:
            values.append(row_listwise_loss(subset, group["positives"]))
    if not values:
        return None
    return torch.stack(values).mean()


def group_batches(data, budget=CANDIDATE_BUDGET, max_single=MAX_SINGLE_GROUP, rng=None):
    if budget < 1 or max_single < 1:
        raise ValueError("Batch limits must be positive")
    order = [
        index for index in range(len(data.rows))
        if data.row_ranges[index][1] > data.row_ranges[index][0]
    ]
    if rng is not None:
        rng.shuffle(order)
    batches = []
    current = []
    total = 0
    for index in order:
        start, end = data.row_ranges[index]
        size = end - start
        if size > max_single:
            raise ValueError("Dialogue candidate count exceeds the single-batch limit")
        if size > budget:
            if current:
                batches.append(current)
            batches.append([index])
            current = []
            total = 0
        elif total + size > budget:
            batches.append(current)
            current = [index]
            total = size
        else:
            current.append(index)
            total += size
    if current:
        batches.append(current)
    return batches


def listwise_counts(data):
    groups = row_groups(data)
    positives = [len(group["positives"]) for group in groups]
    return {
        "rows": len(groups), "candidates": len(data.candidates),
        "rows_with_candidates": sum(
            group["end"] > group["start"] for group in groups),
        "empty_rows": sum(group["end"] == group["start"] for group in groups),
        "none_gold_rows": sum(group["none_gold"] for group in groups),
        "gold_rows": sum(
            not group["none_gold"] and not group["missing_gold"] for group in groups),
        "missing_gold_rows": sum(group["missing_gold"] for group in groups),
        "positive_mentions": sum(positives),
        "multi_positive_rows": sum(count > 1 for count in positives),
    }


def train_listwise(model, data, device, epochs=3, seed=2841,
                   budget=CANDIDATE_BUDGET, max_single=MAX_SINGLE_GROUP):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if not data.candidates:
        raise ValueError("No training candidates")
    groups = row_groups(data)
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
        batches = group_batches(data, budget, max_single, rng)
        model.train()
        total = 0.0
        count = 0
        for batch in batches:
            indices = []
            local = []
            for row_index in batch:
                start, end = data.row_ranges[row_index]
                offset = len(indices)
                indices.extend(range(start, end))
                group = dict(groups[row_index])
                group["start"] = offset
                group["end"] = offset + end - start
                local.append(group)
            batch_tensors, _ = data.batch(indices, device)
            logits = model(**batch_tensors)
            loss = batch_loss(logits, local)
            if loss is None:
                continue
            if not bool(torch.isfinite(loss)):
                raise ValueError("Non-finite training loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            learned = sum(
                not group["missing_gold"] and group["end"] > group["start"]
                for group in local
            )
            total += float(loss.detach()) * learned
            count += learned
        if count == 0:
            raise ValueError("No learnable dialogue in the fit partition")
        history.append({"epoch": epoch, "loss": total / count, "batches": len(batches)})
    return history


def predict_logits(model, data, device, batch_size=64):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    model.eval()
    result = []
    with torch.no_grad():
        for start in range(0, len(data.candidates), batch_size):
            chunk = list(range(start, min(start + batch_size, len(data.candidates))))
            batch, _ = data.batch(chunk, device)
            values = model(**batch).cpu().tolist()
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Non-finite model logit")
            result.extend(values)
    return result


def row_softmax(data, logits):
    if len(logits) != len(data.candidates):
        raise ValueError("Logit count does not match candidate count")
    rows = []
    for row, (start, end) in zip(data.rows, data.row_ranges):
        entry = {"chat_id": row["chat_id"], "candidates": end - start}
        if start == end:
            entry.update(max_probability=0.0, argmax_text=None)
            rows.append(entry)
            continue
        subset = torch.tensor(logits[start:end], dtype=torch.float64)
        probabilities = torch.softmax(subset, dim=0)
        best = int(torch.argmax(probabilities))
        entry.update(
            max_probability=float(probabilities[best]),
            argmax_text=data.candidates[start + best].text)
        rows.append(entry)
    return rows
