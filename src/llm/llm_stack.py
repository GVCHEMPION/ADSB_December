import math

import numpy as np

import structural_features
from candidates import extract_candidates
from llm_rewriting import source_sha256
from rewriting import CUE_LABELS
from structural_features import STACK_DIM


TAG_KEYS = tuple(name for name, _ in CUE_LABELS)
EXTRA_KEYS = (
    "llm_score", "llm_base_mean", "llm_base_absdiff", "llm_margin", "llm_base_margin",
    "llm_rank", "llm_base_rank", "legacy_llm_absdiff", *TAG_KEYS, "annotation_available",
)
LLM_DIM = STACK_DIM + len(EXTRA_KEYS)


def _scores(values, expected, label):
    if values is None:
        raise ValueError(f"{label} scores are required")
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{label} scores must be a sequence")
    try:
        sequence = list(values)
    except TypeError:
        raise ValueError(f"{label} scores must be a sequence") from None
    if expected is not None and len(sequence) != expected:
        raise ValueError(f"{label} score count does not match candidate count")
    result = []
    for value in sequence:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{label} score is not numeric")
        if not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"{label} score is not numeric")
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError(f"{label} score must be finite and within [0, 1]")
        result.append(number)
    return result


def check_alpha(alpha):
    if isinstance(alpha, (bool, np.bool_)):
        raise ValueError("alpha must be numeric")
    if not isinstance(alpha, (int, float, np.integer, np.floating)):
        raise ValueError("alpha must be numeric")
    value = float(alpha)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("alpha must be finite and within [0, 1]")
    return value


def mix(base, legacy, llm, alpha):
    weight = check_alpha(alpha)
    baseline = _scores(base, None, "base")
    old = _scores(legacy, None, "legacy")
    new = _scores(llm, None, "llm")
    if not len(baseline) == len(old) == len(new):
        raise ValueError("mix score counts differ")
    return [
        0.5 * b + 0.5 * ((1.0 - weight) * o + weight * n)
        for b, o, n in zip(baseline, old, new)
    ]


def _verify_candidate(row, candidate):
    messages = row.get("messages")
    if not isinstance(messages, list) or not 0 <= candidate.message < len(messages):
        raise ValueError("Invalid candidate message")
    message = messages[candidate.message]
    if message.get("side") is not False:
        raise ValueError("Candidate does not come from a buyer message")
    text = message.get("text")
    if not isinstance(text, str):
        raise ValueError("Invalid candidate message text")
    if not 0 <= candidate.start <= candidate.end <= len(text):
        raise ValueError("Invalid candidate span")
    if text[candidate.start:candidate.end] != candidate.text:
        raise ValueError("Candidate is not the original buyer source slice")


def _verify_source_order(row, candidates):
    extracted = extract_candidates(row["messages"])
    ordered = [
        (candidate.message, candidate.start, candidate.end, candidate.text, candidate.amount)
        for candidate in candidates
    ]
    source = [
        (candidate.message, candidate.start, candidate.end, candidate.text, candidate.amount)
        for candidate in extracted
    ]
    if ordered != source:
        raise ValueError("Candidate order differs from source extraction")


def _annotation_tags(row, candidates, annotations):
    annotation = annotations.get(row["chat_id"])
    expected = [f"c{index}" for index in range(len(candidates))]
    if annotation is None:
        return [frozenset() for _ in expected], 0
    if not isinstance(annotation, dict):
        raise ValueError("Annotation must be a mapping")
    if set(annotation) != {"source_sha256", "tags"}:
        raise ValueError("Annotation fields differ")
    if annotation["source_sha256"] != source_sha256(row):
        raise ValueError("Annotation source hash differs")
    tags = annotation["tags"]
    if not isinstance(tags, dict):
        raise ValueError("Annotation tags must be a mapping")
    if set(tags) != set(expected):
        raise ValueError("Annotation candidate ids differ")
    known = dict(CUE_LABELS)
    result = []
    for candidate_id in expected:
        values = tags[candidate_id]
        if not isinstance(values, (list, tuple)):
            raise ValueError("Annotation candidate tags must be a sequence")
        names = []
        for name in values:
            if not isinstance(name, str):
                raise ValueError("Annotation tag is not a string")
            if name not in known:
                raise ValueError("Annotation tag is unknown")
            names.append(name)
        if len(set(names)) != len(names):
            raise ValueError("Annotation tags contain duplicates")
        result.append(frozenset(names))
    return result, 1


def matrix(data, base, legacy, llm, annotations=None):
    total = len(data.candidates)
    baseline = _scores(base, total, "base")
    old = _scores(legacy, total, "legacy")
    new = _scores(llm, total, "llm")
    if annotations is None:
        annotations = {}
    if not isinstance(annotations, dict):
        raise ValueError("Annotations must be a mapping")
    original = structural_features.matrix(data, baseline, old, stacked=True)
    rows = []
    for row, (start, end) in zip(data.rows, data.row_ranges):
        candidates = data.candidates[start:end]
        for candidate in candidates:
            _verify_candidate(row, candidate)
        _verify_source_order(row, candidates)
        tags, available = _annotation_tags(row, candidates, annotations)
        texts = [candidate.text for candidate in candidates]
        for offset, index in enumerate(range(start, end)):
            stack = structural_features.stack_vector(baseline, new, index, texts, start, end)
            vector = [
                stack[1], stack[2], stack[3], stack[5], stack[6], stack[8], stack[9],
                abs(old[index] - new[index]),
            ]
            vector.extend(1.0 if name in tags[offset] else 0.0 for name in TAG_KEYS)
            vector.append(float(available))
            rows.append(vector)
    if not rows:
        return np.empty((0, LLM_DIM), dtype=np.float32)
    extra = np.asarray(rows, dtype=np.float32)
    result = np.column_stack([original, extra])
    if result.shape != (total, LLM_DIM):
        raise ValueError("LLM feature matrix is not aligned with candidates")
    if not np.isfinite(result).all():
        raise ValueError("LLM feature matrix contains non-finite values")
    return np.asarray(result, dtype=np.float32)
