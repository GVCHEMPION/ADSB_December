import hashlib
import re
from functools import lru_cache

import numpy as np

from semantic_features import (
    BUDGET, BUY_SERVICE, COMPARISON, FEE, HISTORICAL, QUESTION, REFERENCE, REFUSAL,
    SELL_CLIENT, _amount_like, _clause, _cluster_index, _exact, _neighbor_buyer, _pattern,
)
from structural_features import SEMANTIC_DIM


BID_STEMS = (
    "дам", "даю", "забер", "беру", "возьм", "купл", "заплач", "отдам", "отдаю",
    "максимум", "бюджет", "рассчит", "рассмотр", "могу", "устроит", "подойд",
    "соглас", "договор",
)
ACCEPT_STEMS = (
    "беру", "забер", "забира", "соглас", "договорил", "устроит", "подойд", "дам",
    "плачу", "возьм",
)
REFUSAL_STEMS = REFUSAL + ("лишн", "перебор", "дороговат")
READY = re.compile(r"(?<![а-яё])(?:готов|готова|готовы|готово)(?![а-яё])", re.I)
BID_WORDS = re.compile(
    r"(?<![а-яё])(?:"
    r"предлагаю|предлагаем|предложу|предложим|"
    r"я\s+(?:предлагал[а]?|предложил[а]?)|"
    r"мы\s+(?:предлагали|предложили)|"
    r"хочу"
    r")(?![а-яё])",
    re.I,
)


def _stem(text, stems):
    return bool(_pattern(stems).search(text))


def _new_bid(text):
    return _stem(text, BID_STEMS) or bool(BID_WORDS.search(text)) or bool(READY.search(text))


def _new_accept(text):
    return _stem(text, ACCEPT_STEMS) or bool(READY.search(text))


def _new_refusal(text):
    return _stem(text, REFUSAL_STEMS)


def _new_bid_context(text):
    return (_new_bid(text) or _stem(text, BUDGET) or _new_accept(text)
            or _new_refusal(text))


@lru_cache(maxsize=4096)
def _new_present(window):
    result = set()
    if _new_bid(window) or _exact(window, ("за", "дам")):
        result.add("bid")
    if _stem(window, BUDGET) or _exact(window, ("до",)):
        result.add("budget")
    if _new_accept(window) or _exact(window, ("да",)):
        result.add("accept")
    if _stem(window, REFERENCE):
        result.add("reference")
    if _stem(window, HISTORICAL):
        result.add("historical")
    if _stem(window, COMPARISON):
        result.add("comparison")
    if _new_refusal(window) or _exact(window, ("нет",)):
        result.add("refusal")
    if _stem(window, QUESTION) or "?" in window:
        result.add("question")
    if _stem(window, FEE):
        result.add("fee")
    if _stem(window, SELL_CLIENT):
        result.add("sell_client")
    if _stem(window, BUY_SERVICE):
        result.add("buy_service")
    return frozenset(result)


@lru_cache(maxsize=4096)
def _new_intent(window):
    present = _new_present(window)
    for name in ("sell_client", "buy_service", "refusal", "question", "fee", "reference",
                 "historical", "comparison", "budget", "bid", "accept"):
        if name in present:
            return name
    return "neutral"


def _slot(feature):
    digest = hashlib.sha256(feature.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % SEMANTIC_DIM


def semantic_features(row, candidate, candidates):
    messages = row["messages"]
    text = messages[candidate.message]["text"]
    window = _clause(text, candidate.start, candidate.end)
    present = _new_present(window)
    intent = _new_intent(window)
    vertical = row["vertical"]
    features = {f"sem:intent={intent}", f"sem:cat|{vertical}|{intent}"}
    features.update(f"sem:cue={name}" for name in present)
    buyer_texts = [m["text"].lower() for m in messages if m.get("side") is False]
    seller_texts = [m["text"].lower() for m in messages if m.get("side") is True]
    dialog_sell = any(_stem(t, SELL_CLIENT) for t in buyer_texts)
    dialog_buy = any(_stem(t, BUY_SERVICE) for t in buyer_texts)
    if dialog_sell:
        features.add("sem:dialog=client_sell")
    if dialog_buy:
        features.add("sem:dialog=buy_service")
    if dialog_sell and vertical == "Services":
        features.add(f"sem:client_sell|{vertical}")
    if dialog_buy:
        features.add(f"sem:buy_service|{vertical}")
    seller_price = any(_amount_like(t) for t in seller_texts)
    features.add(f"sem:seller_price={'yes' if seller_price else 'no'}")
    refs = present & {"reference", "historical", "comparison"}
    for name in refs:
        features.add(f"sem:{name}|{vertical}")
    if refs:
        features.add(f"sem:ref|{vertical}|{'seller' if seller_price else 'noseller'}")
    before = text[max(0, candidate.start - 24):candidate.start].lower()
    after = text[candidate.end:candidate.end + 24].lower()
    neg_before = _exact(before, ("не", "ни", "без"))
    neg_after = _exact(after, ("не", "ни", "без"))
    neg = ("both" if neg_before and neg_after else "before" if neg_before
           else "after" if neg_after else "none")
    features.add(f"sem:neg={neg}")
    accept_after = _exact(after, ("да", "беру", "забираю", "согласен"))
    if accept_after:
        features.add("sem:accept=after")
    if neg_before or neg_after:
        features.add(f"sem:{vertical}|{intent}|neg")
    if accept_after:
        features.add(f"sem:{vertical}|{intent}|accept")
    index, total = _cluster_index(tuple(candidates))
    number = index.get(candidate)
    position = ("first" if number == 0 else "last" if number == total - 1
                else "middle" if number is not None else "other")
    features.add(f"sem:pos={position}")
    features.add(f"sem:offers={min(4, total)}")
    for label, step in (("prev", -1), ("next", 1)):
        low = _neighbor_buyer(messages, candidate.message, step).lower()
        if _amount_like(low) and (_new_bid_context(low) or _exact(low, ("да", "нет"))):
            features.add(f"sem:bargain={label}")
    role = "buyer" if messages[candidate.message].get("side") is False else "seller"
    features.add(f"sem:source={role}")
    return features


def semantic_vector(row, candidate, candidates):
    vector = [0.0] * SEMANTIC_DIM
    for feature in sorted(semantic_features(row, candidate, candidates)):
        vector[_slot(feature)] += 1.0
    return vector


def semantic_block(data):
    rows = []
    for row, (start, end) in zip(data.rows, data.row_ranges):
        candidates = data.candidates[start:end]
        for candidate in candidates:
            rows.append(semantic_vector(row, candidate, candidates))
    if not rows:
        return np.empty((0, SEMANTIC_DIM), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)
