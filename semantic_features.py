import re
from functools import lru_cache

BID = ("предлаг", "предлож", "дам", "даю", "готов", "забер", "беру", "возьм", "купл", "заплач", "отдам", "отдаю", "максимум", "бюджет", "рассчит", "рассмотр", "могу", "устроит", "подойд", "соглас", "договор")
BUDGET = ("бюджет", "максимум", "потолок", "рассчит", "располаг", "устроит", "подойд", "приемлем", "ориентир", "не более", "не дороже")
ACCEPT = ("беру", "забер", "забира", "соглас", "договорил", "устроит", "подойд", "готов", "дам", "плачу", "возьм")
REFERENCE = ("стоит", "стоил", "стоимост", "ценник", "прайс", "рыночн", "аналог", "похож", "видел", "видела", "нашел", "нашла", "объявлен", "сайт", "авито", "рынок")
HISTORICAL = ("был", "продал", "продана", "продано", "продают", "покупал", "купил", "брал", "взял", "раньше", "прошл", "вчера", "летом", "ранее", "уже")
COMPARISON = ("дороже", "дешевле", "сравн", "разниц", "аналогичн", "конкурент", "средн", "против", "вместо", "друг")
REFUSAL = ("дорого", "неподход", "неустраива", "неинтерес", "передума", "отмен", "неактуально", "небуду", "неготов", "отказ", "спасибо")
QUESTION = ("сколько", "почем", "почём", "торг", "скин", "уступ", "возможен", "какая", "какой")
FEE = ("доставк", "комисси", "сбор", "налог", "процент", "пересыл", "оформлен", "сервисн", "страхов", "доплат", "растамож", "пошлин")
SELL_CLIENT = ("выкуп", "выкупа", "оцените", "оценк", "оценива", "сколько дадите", "сколько дадут", "готов отдать", "продать", "продаю", "продам", "сдам", "сдаю", "сдать", "принимаете", "берете", "берёте", "заберете", "минимум", "отдам")
BUY_SERVICE = ("ищу", "нужен", "нужна", "нужно", "требует", "заказать", "услуг", "сделайте", "сделать", "ремонт", "уборк", "перевозк", "грузчик", "мастер", "специалист", "консультац", "обучен", "курс", "сопровожд", "подготов")
BID_CONTEXT = BID + BUDGET + ACCEPT + REFUSAL

@lru_cache(maxsize=64)
def _pattern(stems):
    return re.compile(rf"(?<![а-яё])(?:{'|'.join(re.escape(s) for s in stems)})")

def _cue(text, stems):
    return bool(_pattern(stems).search(text))

def _exact(text, words):
    return bool(set(re.findall(r"[а-яёa-z]+", text)) & set(words))

def _in_number(text, index):
    if not 0 <= index < len(text):
        return False
    if text[index].isdigit():
        return True
    return (text[index] in ".," and 0 < index < len(text) - 1
            and text[index - 1].isdigit() and text[index + 1].isdigit())

def _left_bound(text, position):
    while position > 0 and _in_number(text, position - 1):
        position -= 1
    return position

def _right_bound(text, position):
    while position < len(text) and _in_number(text, position):
        position += 1
    return position

def _clause(text, start, end, radius=70):
    left = _left_bound(text, max(0, start - radius))
    right = _right_bound(text, min(len(text), end + radius))
    prefix = text[left:start]
    boundary = list(re.finditer(r"(?<!\d)[.!?;…](?!\d)|[,:]\s", prefix))
    if boundary:
        left += boundary[-1].end()
    suffix = text[end:right]
    match = re.search(r"(?<!\d)[.!?;…](?!\d)|[,:]\s", suffix)
    if match:
        right = end + match.start()
    return text[left:right].lower()

@lru_cache(maxsize=4096)
def _present(window):
    result = set()
    if _cue(window, BID) or _exact(window, ("за", "дам")): result.add("bid")
    if _cue(window, BUDGET) or _exact(window, ("до",)): result.add("budget")
    if _cue(window, ACCEPT) or _exact(window, ("да",)): result.add("accept")
    if _cue(window, REFERENCE): result.add("reference")
    if _cue(window, HISTORICAL): result.add("historical")
    if _cue(window, COMPARISON): result.add("comparison")
    if _cue(window, REFUSAL) or _exact(window, ("нет",)): result.add("refusal")
    if _cue(window, QUESTION) or "?" in window: result.add("question")
    if _cue(window, FEE): result.add("fee")
    if _cue(window, SELL_CLIENT): result.add("sell_client")
    if _cue(window, BUY_SERVICE): result.add("buy_service")
    return frozenset(result)

@lru_cache(maxsize=4096)
def _intent(window):
    present = _present(window)
    for name in ("sell_client", "buy_service", "refusal", "question", "fee", "reference",
                 "historical", "comparison", "budget", "bid", "accept"):
        if name in present:
            return name
    return "neutral"

@lru_cache(maxsize=4096)
def _cluster_index(candidates):
    ordered = sorted(candidates, key=lambda c: (c.message, c.start, c.end))
    clusters, ends, message = [], [], None
    for candidate in ordered:
        if clusters and candidate.message == message and candidate.start < ends[-1]:
            clusters[-1].append(candidate)
            ends[-1] = max(ends[-1], candidate.end)
        else:
            clusters.append([candidate])
            ends.append(candidate.end)
            message = candidate.message
    index = {candidate: number for number, cluster in enumerate(clusters) for candidate in cluster}
    return index, len(clusters)

def _neighbor_buyer(messages, index, step):
    position = index + step
    while 0 <= position < len(messages):
        if messages[position].get("side") is False:
            return messages[position].get("text") or ""
        position += step
    return ""

def _amount_like(text):
    return bool(re.search(r"\d|тысяч|тыс|млн|миллион|руб|цен", text.lower()))

def semantic_features(row, candidate, candidates):
    messages = row["messages"]
    text = messages[candidate.message]["text"]
    window = _clause(text, candidate.start, candidate.end)
    present = _present(window)
    intent = _intent(window)
    vertical = row["vertical"]
    features = {f"sem:intent={intent}", f"sem:cat|{vertical}|{intent}"}
    features.update(f"sem:cue={name}" for name in present)
    buyer_texts = [m["text"].lower() for m in messages if m.get("side") is False]
    seller_texts = [m["text"].lower() for m in messages if m.get("side") is True]
    dialog_sell = any(_cue(t, SELL_CLIENT) for t in buyer_texts)
    dialog_buy = any(_cue(t, BUY_SERVICE) for t in buyer_texts)
    if dialog_sell: features.add("sem:dialog=client_sell")
    if dialog_buy: features.add("sem:dialog=buy_service")
    if dialog_sell and vertical == "Services": features.add(f"sem:client_sell|{vertical}")
    if dialog_buy: features.add(f"sem:buy_service|{vertical}")
    seller_price = any(_amount_like(t) for t in seller_texts)
    features.add(f"sem:seller_price={'yes' if seller_price else 'no'}")
    refs = present & {"reference", "historical", "comparison"}
    for name in refs: features.add(f"sem:{name}|{vertical}")
    if refs: features.add(f"sem:ref|{vertical}|{'seller' if seller_price else 'noseller'}")
    before = text[max(0, candidate.start - 24):candidate.start].lower()
    after = text[candidate.end:candidate.end + 24].lower()
    neg_before = _exact(before, ("не", "ни", "без"))
    neg_after = _exact(after, ("не", "ни", "без"))
    neg = "both" if neg_before and neg_after else "before" if neg_before else "after" if neg_after else "none"
    features.add(f"sem:neg={neg}")
    accept_after = _exact(after, ("да", "беру", "забираю", "согласен"))
    if accept_after: features.add("sem:accept=after")
    if neg_before or neg_after: features.add(f"sem:{vertical}|{intent}|neg")
    if accept_after: features.add(f"sem:{vertical}|{intent}|accept")
    index, total = _cluster_index(tuple(candidates))
    number = index.get(candidate)
    position = "first" if number == 0 else "last" if number == total - 1 else "middle" if number is not None else "other"
    features.add(f"sem:pos={position}")
    features.add(f"sem:offers={min(4, total)}")
    for label, step in (("prev", -1), ("next", 1)):
        low = _neighbor_buyer(messages, candidate.message, step).lower()
        if _amount_like(low) and (_cue(low, BID_CONTEXT) or _exact(low, ("да", "нет"))):
            features.add(f"sem:bargain={label}")
    role = "buyer" if messages[candidate.message].get("side") is False else "seller"
    features.add(f"sem:source={role}")
    return features
