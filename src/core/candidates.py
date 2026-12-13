import re
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Candidate:
    message: int
    start: int
    end: int
    text: str
    amount: Optional[float]


_SP = "[ \u00a0\u2009\u202f]"
_NUM = rf"\d+(?:(?:{_SP}|[.,:] ?)\d+)*"
_GAP = rf"[ \u00a0\u2009\u202f.]*"

_UNITW = (
    r"млрд[а-яё]*|млн[а-яё]*|миллион[а-яё]*|мильон[а-яё]*|милион[а-яё]*|"
    r"мил[а-яё]*|мл|лимон|лям[а-яё]*|лямон|дирхам[а-яё]*|"
    r"тысяч[а-яё]*|тысящ[а-яё]*|тысч[а-яё]*|тыщ[а-яё]*|тыч[а-яё]*|"
    r"тисяч[а-яё]*|тис[а-яё]*|тсч[а-яё]*|тыс[а-яё]*|"
    r"тр|тг|т|кк|к|k|"
    r"рублей|рубля|рубл[а-яё]*|руб|рэ|р|"
    r"сот[а-яё]*|десят[а-яё]*|косар[а-яё]*|штук[а-яё]*|нал|ку|"
    r"о+|л|м"
)
_U = rf"(?:(?:{_UNITW})(?![а-яё])|[₽€\$])"
_PERIOD = rf"(?:{_SP}*/{_SP}*[а-яё][а-яё0-9]*)?"
_SUFFIX = rf"{_GAP}{_U}(?:{_GAP}(?:{_U}|{_NUM}))*\.?"
_NUMEXPR = rf"(?<!\d){_NUM}(?:{_SUFFIX})?{_PERIOD}\.?(?!\d)"
_DASH = r"[-–—/]"
_RANGEEXPR = rf"(?<!\d){_NUM}{_GAP}{_DASH}{_GAP}{_NUM}(?:{_SUFFIX})?{_PERIOD}\.?(?!\d)"

_WORDNUM = (
    r"(?:один|одна|одну|одного|одной|единичк[а-яё]*|два|две|двух|двум|двумя|"
    r"три|трёх|трех|трём|тремя|четыре|четырёх|четырех|четырём|четырьмя|"
    r"пять|пяти|пятью|шесть|шести|шестью|семь|семи|семью|восемь|восьми|"
    r"девять|девяти|девятью|десять|десяти|десятью|"
    r"одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|"
    r"шестнадцать|семнадцать|восемнадцать|девятнадцать|"
    r"двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|"
    r"восемьдесят|девяносто|"
    r"сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|"
    r"девятьсот|двухсот|трёхсот|трехсот|четырёхсот|четырехсот|пятисот|"
    r"шестисот|семисот|восьмисот|девятисот|"
    r"полтора|полторы|полтинник|пятёрк[а-яё]*|пятерк[а-яё]*|"
    r"десятк[а-яё]*|сотк[а-яё]*|сотн[а-яё]*|косар[а-яё]*|"
    r"тысяч[а-яё]*|тысящ[а-яё]*|тыщ[а-яё]*|тыс[а-яё]*|"
    r"миллион[а-яё]*|мильон[а-яё]*|милион[а-яё]*|лимон[а-яё]*|"
    r"лям[а-яё]*|полмиллиона|мил)"
)
_WORD = (
    rf"(?<![а-яё]){_WORDNUM}((?:{_SP}+{_WORDNUM}){{0,3}})(?![а-яё])"
    rf"(?:{_SP}+(?:руб[а-яё]*|рэ|₽|€|\$))?\.?"
)
_WORDMIX = rf"(?<![а-яё])(?:{_WORDNUM})(?:{_SP}+{_NUM}){{1,2}}(?![а-яё])"


def _to_number(raw: str) -> Optional[float]:
    s = re.sub(rf"{_SP}", "", raw)
    segs = re.split(r"[.,:]", s)
    if not segs or not all(x.isdigit() for x in segs):
        return None
    if len(segs) == 1:
        return float(segs[0])
    if len(segs) > 2:
        if all(len(p) == 3 for p in segs[1:]):
            return float("".join(segs))
        return float("".join(segs[:-1]) + "." + segs[-1])
    if len(segs[1]) == 3:
        return float("".join(segs))
    return float(segs[0] + "." + segs[1])


def parse_amount(text: str) -> Optional[float]:
    if not text:
        return None
    t = text.lower().replace("\u00a0", " ").replace("\u2009", " ").replace("\u202f", " ")
    m = re.search(r"\d+(?:(?:[ .,:] ?)\d+)*", t)
    if not m:
        return None
    value = _to_number(m.group(0))
    if value is None:
        return None
    after = t[m.end():]
    if re.search(r"кк|млрд", after):
        value *= 1e6 if "кк" in after else 1e9
    elif re.search(r"млн|миллион|мильон|милион|мил|мл\b|лям|лимон|(?<![а-яё])м(?![а-яё])", after):
        value *= 1e6
    elif re.search(r"тыс|тыщ|тыч|тис|тсч|тр\b|т\b|к\b|k\b", after):
        value *= 1e3
    elif re.search(r"сот", after):
        value *= 100
    elif re.search(r"десят", after):
        value *= 10
    return value


def _scrub(text: str) -> str:
    chars = list(text)
    for m in re.finditer(r"<MASK[^>]*>.*?</MASK>|<[^>]*>|\\u[0-9a-fA-F]{4}", text, re.S):
        for i in range(m.start(), m.end()):
            chars[i] = "\x00"
    return "".join(chars)


def _add(out, text, s, e):
    if e <= s:
        return
    frag = text[s:e]
    if frag != frag.strip() or "\x00" in frag:
        return
    out.add((s, e))


def _spans(text: str):
    found = set()
    scrub = _scrub(text)
    for pattern in (_RANGEEXPR, _NUMEXPR):
        for m in re.finditer(pattern, scrub, re.IGNORECASE):
            s, e = m.span()
            _add(found, text, s, e)
            frag = text[s:e]
            core = re.match(_NUM, frag)
            if core:
                _add(found, text, s, s + core.end())
            if frag.endswith("."):
                _add(found, text, s, e - 1)
            if re.search(rf"[.,:]{_SP}", frag):
                for digit in re.finditer(r"\d+", frag):
                    _add(found, text, s + digit.start(), s + digit.end())
            nal = re.search(rf"(?:{_SP}?нал)\.?$", frag, re.IGNORECASE)
            if nal:
                _add(found, text, s, s + nal.start())
            period = re.search(rf"{_SP}*/{_SP}*[а-яё][а-яё0-9]*\.?$", frag, re.IGNORECASE)
            if period:
                _add(found, text, s, s + period.start())
    for pattern in (_WORD, _WORDMIX):
        for m in re.finditer(pattern, scrub, re.IGNORECASE):
            s, e = m.span()
            _add(found, text, s, e)
            frag = text[s:e]
            if frag.endswith("."):
                _add(found, text, s, e - 1)
            tail = re.search(rf"(?:{_SP}+(?:руб[а-яё]*|рэ|₽|€|\$))\.?$", frag, re.IGNORECASE)
            if tail:
                _add(found, text, s, s + tail.start())
    return found


def extract_candidates(messages: list[dict]) -> list[Candidate]:
    result = []
    seen = set()
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("side") is not False:
            continue
        text = message.get("text") or ""
        for s, e in _spans(text):
            key = (index, s, e)
            if key in seen:
                continue
            seen.add(key)
            frag = text[s:e]
            result.append(Candidate(index, s, e, frag, parse_amount(frag)))
    result.sort(key=lambda c: (c.message, c.start, c.end))
    return result
