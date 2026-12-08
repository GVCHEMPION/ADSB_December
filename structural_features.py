import hashlib
import math
import re
from collections import Counter

import numpy as np

from baseline import VERTICALS
from candidates import extract_candidates
from semantic_features import semantic_features


SEMANTIC_DIM = 48
UNIT_WORD = re.compile(
    r"(?<![а-яё])(?:тыс[а-яё]*|тысяч[а-яё]*|тысящ[а-яё]*|млн[а-яё]*|миллион[а-яё]*|"
    r"млрд[а-яё]*|руб[а-яё]*|р|к|т|k)(?![а-яё])", re.I)
CURRENCY = re.compile(r"[₽$€]")
LETTER = re.compile(r"[а-яёa-z]", re.I)
WORD = re.compile(r"[а-яёa-z]+", re.I)

NUMERIC_KEYS = (
    "amount_present", "amount_log", "amount_relative", "amount_is_max", "amount_rank",
    "amount_repeat_buyer", "amount_repeat_seller", "amount_unique",
    "unique_exact_count", "unique_amount_count",
    "exact_count", "exact_repeat", "exact_unique",
    "candidate_index", "candidate_rank", "candidate_count_log",
    "message_index", "message_rank", "messages_after", "buyer_position",
    "candidates_in_message", "candidate_start", "candidate_end", "candidate_length",
    "start_zero", "end_text", "distance_end", "word_count",
    "has_digit", "digits", "digit_fraction", "has_letter", "has_currency", "has_unit_word",
    "has_space", "has_dot", "has_comma", "ends_dot", "left_digit", "right_digit",
    "prev_amount_ratio", "next_amount_ratio", "prev_amount_present", "next_amount_present",
    "seller_exact_match", "seller_amount_match", "seller_candidates", "seller_amount_present",
)

STACK_KEYS = (
    "score_baseline", "score_encoder", "score_mean", "score_disagreement",
    "margin_baseline", "margin_encoder", "margin_mean",
    "rank_baseline", "rank_encoder", "rank_mean", "same_text_others",
)

STRUCTURAL_DIM = len(NUMERIC_KEYS) + len(VERTICALS) + SEMANTIC_DIM
STACK_DIM = STRUCTURAL_DIM + len(STACK_KEYS)


def _key(candidate):
    return (candidate.message, candidate.start, candidate.end)


def _present(value):
    return value is not None and math.isfinite(float(value))


def _seller_candidates(messages):
    result = []
    for message in messages:
        if message.get("side") is not True:
            continue
        copied = {"side": False, "text": message.get("text") or ""}
        result.extend(extract_candidates([copied]))
    return result


def _safe_ratio(numerator, denominator):
    if not (_present(numerator) and _present(denominator)) or denominator <= 0:
        return 0.0
    value = float(numerator) / float(denominator)
    return math.log1p(value) if math.isfinite(value) and value >= 0 else 0.0


def row_context(row, candidates):
    messages = row["messages"]
    exact = Counter(candidate.text for candidate in candidates)
    amounts = Counter(candidate.amount for candidate in candidates if _present(candidate.amount))
    seller = _seller_candidates(messages)
    seller_exact = Counter(candidate.text for candidate in seller)
    seller_amounts = Counter(candidate.amount for candidate in seller if _present(candidate.amount))
    buyer_messages = [index for index, message in enumerate(messages) if message.get("side") is False]
    buyer_rank = {index: rank for rank, index in enumerate(buyer_messages)}
    ordered = sorted(range(len(candidates)),
                     key=lambda index: (candidates[index].message, candidates[index].start,
                                        candidates[index].end, index))
    position = {_key(candidates[index]): rank for rank, index in enumerate(ordered)}
    present_amounts = [index for index in ordered if _present(candidates[index].amount)]
    amount_rank = {}
    for rank, index in enumerate(present_amounts):
        amount_rank[_key(candidates[index])] = rank / max(1, len(present_amounts) - 1)
    positive = [candidates[index].amount for index in ordered if _present(candidates[index].amount)]
    maximum = max(positive) if positive else None
    neighbor = {}
    for rank, index in enumerate(ordered):
        key = _key(candidates[index])
        previous = candidates[ordered[rank - 1]].amount if rank else None
        following = candidates[ordered[rank + 1]].amount if rank + 1 < len(ordered) else None
        neighbor[key] = (previous, following)
    return {
        "exact": exact, "amounts": amounts, "seller_exact": seller_exact,
        "seller_amounts": seller_amounts, "seller_count": len(seller), "buyer_rank": buyer_rank,
        "position": position, "amount_rank": amount_rank, "maximum": maximum,
        "neighbor": neighbor, "ordered": ordered,
    }


def candidate_values(row, candidate, candidates, context=None):
    if context is None:
        context = row_context(row, candidates)
    messages = row["messages"]
    text = messages[candidate.message]["text"]
    key = _key(candidate)
    current = candidate.amount if _present(candidate.amount) else None
    maximum = context["maximum"]
    previous, following = context["neighbor"].get(key, (None, None))
    count = len(candidates)
    index = context["position"].get(key, 0)
    exact = context["exact"][candidate.text]
    unique_exact = len(context["exact"])
    unique_amount = len(context["amounts"])
    amount_repeat_buyer = context["amounts"][current] - 1 if current is not None else 0
    amount_repeat_seller = context["seller_amounts"][current] if current is not None else 0
    values = {
        "amount_present": 1.0 if current is not None else 0.0,
        "amount_log": math.log1p(current) if current is not None else 0.0,
        "amount_relative": current / maximum if current is not None and maximum else 0.0,
        "amount_is_max": 1.0 if current is not None and current == maximum else 0.0,
        "amount_rank": context["amount_rank"].get(key, 0.0),
        "amount_repeat_buyer": float(amount_repeat_buyer),
        "amount_repeat_seller": float(amount_repeat_seller),
        "amount_unique": unique_amount / max(1, count),
        "unique_exact_count": float(unique_exact),
        "unique_amount_count": float(unique_amount),
        "exact_count": float(exact),
        "exact_repeat": float(exact - 1),
        "exact_unique": unique_exact / max(1, count),
        "candidate_index": float(index),
        "candidate_rank": index / max(1, count - 1),
        "candidate_count_log": math.log1p(count),
        "message_index": float(candidate.message),
        "message_rank": context["buyer_rank"].get(candidate.message, 0) / max(1, len(context["buyer_rank"]) - 1),
        "messages_after": float(len(messages) - candidate.message - 1),
        "buyer_position": context["buyer_rank"].get(candidate.message, 0) / max(1, len(messages) - 1),
        "candidates_in_message": float(sum(c.message == candidate.message for c in candidates)),
        "candidate_start": float(candidate.start),
        "candidate_end": float(candidate.end),
        "candidate_length": float(len(candidate.text)),
        "start_zero": 1.0 if candidate.start == 0 else 0.0,
        "end_text": 1.0 if candidate.end == len(text) else 0.0,
        "distance_end": float(len(text) - candidate.end),
        "word_count": float(len(WORD.findall(candidate.text))),
        "has_digit": 1.0 if any(character.isdigit() for character in candidate.text) else 0.0,
        "digits": float(sum(character.isdigit() for character in candidate.text)),
        "digit_fraction": sum(character.isdigit() for character in candidate.text) / max(1, len(candidate.text)),
        "has_letter": 1.0 if LETTER.search(candidate.text) else 0.0,
        "has_currency": 1.0 if CURRENCY.search(candidate.text) else 0.0,
        "has_unit_word": 1.0 if UNIT_WORD.search(candidate.text) else 0.0,
        "has_space": 1.0 if " " in candidate.text else 0.0,
        "has_dot": 1.0 if "." in candidate.text else 0.0,
        "has_comma": 1.0 if "," in candidate.text else 0.0,
        "ends_dot": 1.0 if candidate.text.endswith(".") else 0.0,
        "left_digit": 1.0 if candidate.start > 0 and text[candidate.start - 1].isdigit() else 0.0,
        "right_digit": 1.0 if candidate.end < len(text) and text[candidate.end].isdigit() else 0.0,
        "prev_amount_ratio": _safe_ratio(previous, current),
        "next_amount_ratio": _safe_ratio(following, current),
        "prev_amount_present": 1.0 if _present(previous) else 0.0,
        "next_amount_present": 1.0 if _present(following) else 0.0,
        "seller_exact_match": float(context["seller_exact"][candidate.text]),
        "seller_amount_match": float(context["seller_amounts"][current]) if current is not None else 0.0,
        "seller_candidates": math.log1p(context["seller_count"]),
        "seller_amount_present": 1.0 if context["seller_amounts"] else 0.0,
    }
    return values


def semantic_vector(row, candidate, candidates):
    vector = [0.0] * SEMANTIC_DIM
    for feature in sorted(semantic_features(row, candidate, candidates)):
        digest = hashlib.sha256(feature.encode("utf-8")).digest()
        vector[int.from_bytes(digest[:4], "big") % SEMANTIC_DIM] += 1.0
    return vector


def structural_vector(row, candidate, candidates, context=None):
    values = candidate_values(row, candidate, candidates, context)
    vector = [values[name] for name in NUMERIC_KEYS]
    vertical = row["vertical"]
    vector.extend(1.0 if name == vertical else 0.0 for name in VERTICALS)
    vector.extend(semantic_vector(row, candidate, candidates))
    return vector


def _checked_scores(scores, expected, label):
    if scores is None:
        raise ValueError(f"{label} scores are required")
    values = list(scores)
    if len(values) != expected:
        raise ValueError(f"{label} score count does not match candidate count")
    result = []
    for value in values:
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError(f"{label} score must be finite and within [0, 1]")
        result.append(number)
    return result


def _margin(values, index, texts, start, end):
    text = texts[index - start]
    other = [values[j] for j in range(start, end) if texts[j - start] != text]
    return values[index] - max(other) if other else 0.0


def _rank_vector(values, start, end):
    order = sorted(range(start, end), key=lambda index: (values[index], index))
    return {index: rank / max(1, len(order) - 1) for rank, index in enumerate(order)}


def stack_vector(base, encoder, index, texts, start, end):
    blended = {j: 0.5 * (base[j] + encoder[j]) for j in range(start, end)}
    base_rank = _rank_vector(base, start, end)
    encoder_rank = _rank_vector(encoder, start, end)
    blended_rank = _rank_vector(blended, start, end)
    same = sum(texts[j - start] == texts[index - start] for j in range(start, end)) - 1
    return [
        base[index], encoder[index], blended[index], abs(base[index] - encoder[index]),
        _margin(base, index, texts, start, end), _margin(encoder, index, texts, start, end),
        _margin(blended, index, texts, start, end),
        base_rank[index], encoder_rank[index], blended_rank[index],
        float(max(0, same)),
    ]


def matrix(data, baseline_scores=None, encoder_scores=None, stacked=False):
    total = len(data.candidates)
    if stacked:
        baseline = _checked_scores(baseline_scores, total, "baseline")
        encoder = _checked_scores(encoder_scores, total, "encoder")
    rows = []
    for row, (start, end) in zip(data.rows, data.row_ranges):
        candidates = data.candidates[start:end]
        context = row_context(row, candidates)
        texts = [candidate.text for candidate in candidates]
        for index in range(start, end):
            vector = structural_vector(row, data.candidates[index], candidates, context)
            if stacked:
                vector = vector + stack_vector(baseline, encoder, index, texts, start, end)
            rows.append(vector)
    width = STACK_DIM if stacked else STRUCTURAL_DIM
    if not rows:
        return np.empty((0, width), dtype=np.float32)
    result = np.asarray(rows, dtype=np.float32)
    if result.shape[0] != total:
        raise ValueError("Feature matrix is not aligned with candidates")
    if not np.isfinite(result).all():
        raise ValueError("Feature matrix contains non-finite values")
    return result
