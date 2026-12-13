import math

from candidates import extract_candidates


def _seller_amounts(messages):
    copies = [dict(message) for message in messages]
    for message in copies:
        message["side"] = not message["side"]
    return [(candidate.message, candidate.amount) for candidate in extract_candidates(copies)]


def _validate(name, values, count):
    if len(values) != count:
        raise ValueError(f"{name} length does not match candidate count")
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
        raise ValueError(f"{name} must be finite and within [0, 1]")


def signals(row, candidates, body, bge):
    _validate("body", body, len(candidates))
    _validate("bge", bge, len(candidates))
    if not candidates:
        return {"confidence": [0.0, 0.0], "origin": [0, 0, 0], "second": "NONE"}
    best = 0
    for index in range(1, len(candidates)):
        if body[index] > body[best]:
            best = index
    chosen = candidates[best]
    p = max(score for candidate, score in zip(candidates, bge) if candidate.text == chosen.text)
    q = max((score for candidate, score in zip(candidates, bge) if candidate.text != chosen.text),
            default=0.0)
    alternatives = {}
    for candidate, value in zip(candidates, body):
        if candidate.text != chosen.text:
            alternatives[candidate.text] = max(alternatives.get(candidate.text, 0.0), value)
    second = max(alternatives, key=lambda text: alternatives[text]) if alternatives else "NONE"
    seller_before = seller_after = buyer_repeat = 0
    if chosen.amount is not None:
        for number, amount in _seller_amounts(row["messages"]):
            if amount == chosen.amount:
                seller_before = seller_before or int(number < chosen.message)
                seller_after = seller_after or int(number > chosen.message)
        buyer_repeat = int(any(candidate.amount == chosen.amount
                               and candidate.message != chosen.message for candidate in candidates))
    return {"confidence": [p, p - q],
            "origin": [seller_before, seller_after, buyer_repeat],
            "second": second}
