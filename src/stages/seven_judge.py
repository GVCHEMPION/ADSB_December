import argparse
import hashlib
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from candidates import extract_candidates
from llm_pilot import _authorization, endpoint
from round2 import digest
from sweep_trial import train_rows
from timeline_trial import exclusive_write
from v5_final import require


ALIAS = "adsb-qwen-ablation"
BASE_URL = "http://127.0.0.1:8087"
ROOT = Path("artifacts/seven_judge")
SCHEMA = {
    "type": "object",
    "properties": {"acceptable": {"type": "boolean"}},
    "required": ["acceptable"],
    "additionalProperties": False,
}
SYSTEM = (
    "Ты проверяешь разметку диалогов Авито. Покупатель иногда называет сумму, которую готов "
    "заплатить, а иногда только спрашивает про торг или говорит о цене продавца. "
    "Сумма считается ценой покупателя, если он сам назвал её как приемлемую для себя, "
    "как свой бюджет, потолок или встречное предложение, в том числе если продавец отказал. "
    "Сумма не считается ценой покупателя, если это только вопрос о возможности торга, "
    "цена продавца, скидка, доставка, доплата за обмен или чужая цена. "
    "Отвечай только JSON."
)


def dialogue(row, item):
    messages = row["messages"]
    lines = []
    for j in range(max(0, item.message - 2), min(len(messages), item.message + 3)):
        role = "ПРОДАВЕЦ" if messages[j]["side"] else "ПОКУПАТЕЛЬ"
        text = messages[j]["text"]
        if j == item.message:
            text = text[:item.start] + " [[СУММА]] " + text[item.end:]
        lines.append(f"{role}: {text[:400]}")
    return "\n".join(lines)


def prompt(row):
    candidates = extract_candidates(row["messages"])
    require(bool(candidates), "Judge needs candidates")
    item = max(candidates, key=lambda c: c.message)
    return ("Диалог:\n" + dialogue(row, item) +
            "\n\nВопрос: сумма [[СУММА]] — это цена, которую покупатель сам назвал приемлемой?")


def ask(text, timeout=180):
    payload = {
        "model": ALIAS,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": text}],
        "temperature": 0, "max_tokens": 24, "seed": 731, "stream": False,
        "response_format": {"type": "json_object", "schema": SCHEMA},
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_budget_tokens": 0, "reasoning_effort": "none",
    }
    request = urllib.request.Request(
        endpoint(BASE_URL, "/v1/chat/completions"),
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": _authorization()},
        method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read())
    value = json.loads(data["choices"][0]["message"]["content"])["acceptable"]
    require(type(value) is bool, "Judge did not return a boolean")
    return value


def main(limit, workers, timeout):
    require(os.environ.get("ADSB_LLM_API_KEY_FILE"), "API key file is required")
    ROOT.mkdir(exist_ok=True)
    rows = [r for r in train_rows() if r["vertical"] == "Services"
            and extract_candidates(r["messages"])]
    items = [dict(chat_id=r["chat_id"], prompt=prompt(r)) for r in rows]
    if limit:
        items = items[:limit]
    path = ROOT / f"judge_{len(items)}.json"
    require(not path.exists(), "Judge output already exists")
    started = time.monotonic()
    results = {}

    def work(item):
        return item["chat_id"], ask(item["prompt"], timeout)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for chat_id, value in pool.map(work, items):
            results[chat_id] = value
    require(len(results) == len(items), "Incomplete judgements")
    exclusive_write(path, {
        "model": ALIAS, "seed": 731, "rows": len(results),
        "judgements": results, "seconds": round(time.monotonic() - started, 1),
        "prompt_sha256": {item["chat_id"]: hashlib.sha256(item["prompt"].encode()).hexdigest()
                          for item in items},
        "positive": sum(results.values()),
        "source": digest("train.csv"),
    })
    print("done", len(results), round(time.monotonic() - started), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    main(args.limit, args.workers, args.timeout)
