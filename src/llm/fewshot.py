import hashlib
import json
from pathlib import Path

from candidates import extract_candidates
from llm_extraction import build_messages, validate_decision
from round2 import bucket, outer_split


BANK_SALT = "llm-fewshot-bank-v1:"
FRAME_SALT = "llm-sgr-reason-fewshot-v1:"
BUCKET_PREFIX = "round2-v1:"
FOLDS = 5
SHOTS = 4
POSITIVE_SHOTS = 2
NEGATIVE_SHOTS = 2
MAX_MESSAGES = 4
MAX_TEXT_CHARS = 600
MIN_CANDIDATES = 1
MAX_CANDIDATES = 8
BUDGET_KEYWORDS = ("бюджет", "рассчит", "максимум", "потолок", "готов")


def stable_key(salt, *parts):
    text = salt + ":".join(str(part) for part in parts)
    return hashlib.sha256(text.encode()).hexdigest()


def fold_of(row):
    return bucket(row["group"], BUCKET_PREFIX, FOLDS)


def representatives(rows):
    groups = {}
    for row in rows:
        group = row["group"]
        current = groups.get(group)
        if current is None or row["chat_id"] < current["chat_id"]:
            groups[group] = row
    return list(groups.values())


def compact_candidates(row):
    messages = row["messages"]
    if not MIN_CANDIDATES <= len(messages) <= MAX_MESSAGES:
        return None
    text = sum(len(message["text"]) for message in messages)
    if text > MAX_TEXT_CHARS:
        return None
    candidates = extract_candidates(messages)
    if not MIN_CANDIDATES <= len(candidates) <= MAX_CANDIDATES:
        return None
    return candidates


def compact(row):
    return compact_candidates(row) is not None


def _kind(row, candidate):
    text = row["messages"][candidate.message]["text"].lower()
    return "budget" if any(word in text for word in BUDGET_KEYWORDS) else "offer"


def classify(row):
    candidates = compact_candidates(row)
    if candidates is None:
        return None, None
    if row["target"] == "NONE":
        return ("none", None) if candidates else (None, None)
    matches = [(index, candidate) for index, candidate in enumerate(candidates)
               if candidate.text == row["target"]]
    if len(matches) != 1:
        return None, None
    index, candidate = matches[0]
    decision = {
        "kind": _kind(row, candidate),
        "candidate_id": f"c{index}",
        "message": candidate.message,
    }
    result = validate_decision(decision, row["messages"])
    if not result["valid"] or result["text"] != row["target"]:
        return None, None
    return "positive", decision


def gold_decision(row):
    label, decision = classify(row)
    return decision if label == "positive" else None


def is_negative(row):
    label, _ = classify(row)
    return label == "none"


def _gold(row):
    decision = gold_decision(row)
    if decision is not None:
        return "positive", decision
    if is_negative(row):
        return "none", {"kind": "none", "candidate_id": "NONE", "message": None}
    raise ValueError(f"row is not a few-shot example: {row['chat_id']}")


def build_bank(rows, fold, vertical, excluded_groups):
    excluded_groups = set(excluded_groups)
    fit = outer_split(rows, fold)["fit"]
    pool = []
    for row in representatives(fit):
        if row["vertical"] != vertical:
            continue
        if row["group"] in excluded_groups:
            continue
        label, _ = classify(row)
        if label is not None:
            pool.append((label, row))
    positives = [item for item in pool if item[0] == "positive"]
    negatives = [item for item in pool if item[0] == "none"]

    def order(item):
        row = item[1]
        return (stable_key(BANK_SALT, fold, vertical, row["group"]), row["group"], row["chat_id"])

    positives.sort(key=order)
    negatives.sort(key=order)
    if len(positives) < POSITIVE_SHOTS or len(negatives) < NEGATIVE_SHOTS:
        raise ValueError(
            f"few-shot bank is incomplete for fold {fold} vertical {vertical}: "
            f"{len(positives)} positive, {len(negatives)} none"
        )
    chosen = positives[:POSITIVE_SHOTS] + negatives[:NEGATIVE_SHOTS]
    examples = []
    for expected, row in chosen:
        label, decision = _gold(row)
        if label != expected:
            raise ValueError("few-shot example class differs from its slot")
        examples.append({
            "row": row, "chat_id": row["chat_id"], "group": row["group"],
            "vertical": vertical, "class": label, "gold": decision,
            "gold_json": json.dumps(decision, ensure_ascii=False),
        })
    groups = [example["group"] for example in examples]
    if len(set(groups)) != SHOTS:
        raise ValueError("few-shot bank groups are not unique")
    if set(groups) & excluded_groups:
        raise ValueError("few-shot bank uses an excluded group")
    return {"fold": fold, "vertical": vertical, "examples": examples}


def assert_isolation(rows, banks, frame_groups, excluded_groups):
    frame_groups = set(frame_groups)
    excluded_groups = set(excluded_groups)
    shots = set()
    for (fold, vertical), bank in banks.items():
        if bank["fold"] != fold or bank["vertical"] != vertical:
            raise ValueError("few-shot bank key differs from its contents")
        fit_groups = {row["group"] for row in outer_split(rows, fold)["fit"]}
        for example in bank["examples"]:
            group = example["group"]
            if group not in fit_groups:
                raise ValueError("few-shot example is outside the fit partition")
            if group in excluded_groups or group in frame_groups:
                raise ValueError("few-shot example group is not allowed")
            if example["vertical"] != vertical:
                raise ValueError("few-shot example vertical differs from its bank")
            shots.add(group)
    if shots & frame_groups:
        raise ValueError("few-shot banks overlap the evaluation frame")
    if shots & excluded_groups:
        raise ValueError("few-shot banks overlap the excluded groups")


def examples_for(row, banks):
    key = (fold_of(row), row["vertical"])
    if key not in banks:
        raise ValueError(f"few-shot bank is missing for {key}")
    return banks[key]["examples"]


def build_shotted_messages(row, examples):
    if len(examples) != SHOTS:
        raise ValueError("few-shot prompt requires the fixed shot count")
    base = build_messages(row)
    messages = [base[0]]
    for example in examples:
        messages.append(build_messages(example["row"])[1])
        messages.append({"role": "assistant", "content": example["gold_json"]})
    messages.append(base[1])
    return messages


def bank_manifest(banks):
    records = []
    for (fold, vertical), bank in sorted(banks.items()):
        for example in bank["examples"]:
            records.append({
                "fold": fold, "vertical": vertical, "class": example["class"],
                "chat_id": example["chat_id"], "group": example["group"],
                "gold": example["gold"],
            })
    encoded = json.dumps(records, ensure_ascii=False, sort_keys=True).encode()
    return {
        "salt": BANK_SALT, "shots": SHOTS, "positive": POSITIVE_SHOTS,
        "negative": NEGATIVE_SHOTS, "records": records,
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def load_plan_groups(paths):
    groups = set()
    chat_ids = set()
    for path in paths:
        plan = json.loads(Path(path).read_text(encoding="utf-8"))
        for item in plan["sample"]["sample"]:
            groups.add(item["group"])
            chat_ids.add(item["chat_id"])
    return {"groups": groups, "chat_ids": chat_ids}
