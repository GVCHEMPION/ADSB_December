import argparse
import hashlib
import json
import os
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from urllib.parse import urlparse

from baseline import VERTICALS
from candidates import extract_candidates
from llm_extraction import (
    CANDIDATE_LIMIT, FIELDS, KINDS, CandidateLimitError, PROMPT_VERSION, ResponseError,
    build_messages, parse_response, validate_decision,
)
from round2 import metrics, paired_interval


OUTPUT = Path("artifacts/llm_pilot")
FUSION = Path("artifacts/fusion")
ENCODER = Path("artifacts/encoder")
ROUND2 = Path("artifacts/round2")
SAMPLE_PREFIX = "llm-sgr-pilot-v1:"
SAMPLE_PER_VERTICAL = 128
MAX_PROMPT_TOKENS = 4096
MAX_NEW_TOKENS = 96
SEED = 2841
BATCH_SIZE = 4
CONFIDENCE = 99
REPETITIONS = 5000
V2_MACRO_F1 = "0.8179066987"
BASE_URL = "http://127.0.0.1:8087"
MODEL_ALIAS = "adsb-extractor"
REQUEST_TIMEOUT = 120
IMAGE_PIN = {
    "digest": "sha256:f74f5805191a8030bff26e2a7890d737fc2b5d0931220c953d25e1b7d7613ef5",
    "revision": "d775b8967a46d8beb110d444aa3b8938179e0dd8",
}
MODEL_PIN = {
    "repo": "google/gemma-4-E2B-it-qat-q4_0-gguf",
    "revision": "675cff42a74c774d6cb76f76d8eacb49b48c9b93",
    "file": "gemma-4-E2B_q4_0-it.gguf",
    "bytes": 3349516256,
    "sha256": "fa401b55b07ee70a54c6dae3903c783a6e65064312529ea57175cb5f8dec6634",
    "alias": MODEL_ALIAS,
    "license": "Apache-2.0",
}
QWEN_MODEL_PIN = {
    "repo": "ggml-org/Qwen3.5-4B-GGUF",
    "revision": "8d43d974efc48399cb58957ad49c8b26bf5a109c",
    "file": "Qwen3.5-4B-Q4_K_M.gguf",
    "bytes": 3032091584,
    "sha256": "217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14",
    "alias": "adsb-qwen-extractor",
    "license": "Apache-2.0",
}
MODEL_PINS = {"gemma": MODEL_PIN, "qwen": QWEN_MODEL_PIN}
RUNTIME = {"backend": "llama.cpp-docker", "integration": "ready", "model": MODEL_PIN, "image": IMAGE_PIN}
DECLARED_SKIPS = ("no_candidates", "candidate_limit", "prompt_too_long")

SOURCE_FILES = (
    "llm_extraction.py", "llm_pilot.py", "test_llm_extraction.py", "test_llm_pilot.py",
    "baseline.py", "candidates.py", "boosting_trial.py", "fusion.py", "fusion_trial.py",
    "refusal.py", "round2.py", "structural_features.py",
)
DATA_FILES = ("train.csv", "val.csv")
REFERENCE_FILES = (
    "artifacts/fusion/outer_predictions.json",
    "artifacts/fusion/report.json",
    "artifacts/fusion/plan.json",
    "artifacts/fusion/fold_0/score_vectors.json",
    "artifacts/fusion/fold_1/score_vectors.json",
    "artifacts/fusion/fold_2/score_vectors.json",
    "artifacts/fusion/fold_3/score_vectors.json",
    "artifacts/fusion/fold_4/score_vectors.json",
    "artifacts/encoder/outer_predictions.json",
    "artifacts/encoder/report.json",
    "artifacts/encoder/plan.json",
    "artifacts/round2/outer_predictions.json",
    "artifacts/round2/screen_report.json",
    "artifacts/final_v1/answer.csv",
    "artifacts/submission_v2/answer.csv",
    "answer.csv",
)
OUTPUT_FILES = ("plan.json", "inference.jsonl", "predictions.json", "report.json")
METADATA_KEYS = ("chat_id", "group", "vertical", "target")


def select_model(name):
    if name not in MODEL_PINS:
        raise ValueError(f"unknown model: {name}")
    return MODEL_PINS[name]


def plan_runtime(model_pin):
    return dict(RUNTIME, model=model_pin)


def digest(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def source_hashes():
    return {name: digest(name) for name in SOURCE_FILES}


def data_hashes():
    return {name: digest(name) for name in DATA_FILES}


def reference_hashes():
    return {name: digest(name) for name in REFERENCE_FILES}


def stable_group_key(group):
    return hashlib.sha256((SAMPLE_PREFIX + group).encode()).hexdigest()


def map_chat_ids(rows):
    mapping = {}
    for index, row in enumerate(rows):
        chat_id = row["chat_id"]
        if chat_id in mapping:
            raise ValueError(f"ambiguous chat_id: {chat_id}")
        mapping[chat_id] = index
    return mapping


def representative_rows(rows):
    groups = {}
    for row in rows:
        group = row["group"]
        current = groups.get(group)
        if current is None or row["chat_id"] < current["chat_id"]:
            groups[group] = row
    return list(groups.values())


def select_sample(rows, per_vertical=SAMPLE_PER_VERTICAL):
    representatives = representative_rows(rows)
    sample = []
    for vertical in VERTICALS:
        pool = [row for row in representatives if row["vertical"] == vertical]
        pool.sort(key=lambda row: (stable_group_key(row["group"]), row["group"], row["chat_id"]))
        if len(pool) < per_vertical:
            raise ValueError(f"not enough groups for {vertical}: {len(pool)}")
        sample.extend(pool[:per_vertical])
    groups = [row["group"] for row in sample]
    chat_ids = [row["chat_id"] for row in sample]
    if len(set(groups)) != len(groups) or len(set(chat_ids)) != len(chat_ids):
        raise ValueError("sample groups or chat ids are not unique")
    counts = Counter(row["vertical"] for row in sample)
    if any(counts[vertical] != per_vertical for vertical in VERTICALS):
        raise ValueError("sample does not contain the declared per-vertical count")
    return sample


def _metadata(row):
    missing = [key for key in METADATA_KEYS if key not in row]
    if missing:
        raise ValueError(f"metadata is missing fields: {missing}")
    return {key: row[key] for key in METADATA_KEYS}


def _record_index(records, label):
    index = {}
    for position, record in enumerate(records):
        chat_id = record["chat_id"]
        if chat_id in index:
            raise ValueError(f"{label} duplicate chat_id: {chat_id}")
        index[chat_id] = (position, _metadata(record))
    return index


def verify_alignment(rows, fusion_records, encoder_records, round2_records):
    raw = {}
    for row in rows:
        chat_id = row["chat_id"]
        if chat_id in raw:
            raise ValueError(f"context duplicate chat_id: {chat_id}")
        raw[chat_id] = _metadata(row)
    references = {
        "fusion": _record_index(fusion_records, "fusion"),
        "encoder": _record_index(encoder_records, "encoder"),
        "round2": _record_index(round2_records, "round2"),
    }
    if not (len(fusion_records) == len(encoder_records) == len(round2_records)):
        raise ValueError("reference record counts differ")
    orders = [[record["chat_id"] for record in records]
              for records in (fusion_records, encoder_records, round2_records)]
    if not (orders[0] == orders[1] == orders[2]):
        raise ValueError("reference record order differs")
    if set(raw) != set(references["fusion"]):
        raise ValueError("context and reference chat_id sets differ")
    for chat_id, expected in raw.items():
        for label, index in references.items():
            if chat_id not in index:
                raise ValueError(f"{label} is missing chat_id: {chat_id}")
            if index[chat_id][1] != expected:
                raise ValueError(f"{label} metadata differs for chat_id: {chat_id}")
    return {chat_id: position for position, chat_id in enumerate(orders[0])}


def route_flags(rows, sparse, neural):
    if not (len(rows) == len(sparse) == len(neural)):
        raise ValueError("route input counts differ")
    return [
        row["vertical"] == "Services" or sparse[index] != neural[index]
        for index, row in enumerate(rows)
    ]


def compose(baseline, route, llm):
    if not (len(baseline) == len(route) == len(llm)):
        raise ValueError("composition input counts differ")
    primary = []
    diagnostic = []
    for index, fallback in enumerate(baseline):
        valid = bool(llm[index]["valid"])
        decision = llm[index]["text"] if valid else fallback
        primary.append(decision if route[index] and valid else fallback)
        diagnostic.append(decision)
    return primary, diagnostic


def prepare_requests(rows):
    entries = []
    for index, row in enumerate(rows):
        entry = {
            "index": index, "chat_id": row["chat_id"], "group": row["group"],
            "vertical": row["vertical"], "dialogue": row["messages"], "messages": None,
            "candidate_count": 0,
            "candidate_ids": [], "message_indices": [], "prompt_tokens": None,
            "prompt_token_ids": None, "error": None,
        }
        try:
            entry["messages"] = build_messages(row)
            candidates = extract_candidates(row["messages"])
            entry["candidate_count"] = len(candidates)
            entry["candidate_ids"] = [f"c{position}" for position in range(len(candidates))]
            entry["message_indices"] = sorted({candidate.message for candidate in candidates})
            if not candidates:
                entry["error"] = "no_candidates"
        except CandidateLimitError as error:
            entry["error"] = "candidate_limit"
            entry["detail"] = str(error)
        entries.append(entry)
    return entries


def apply_token_budget(entries, token_counts, max_tokens=MAX_PROMPT_TOKENS):
    result = []
    for entry in entries:
        item = dict(entry)
        if item["error"] is not None:
            result.append(item)
            continue
        chat_id = item["chat_id"]
        if chat_id not in token_counts:
            raise ValueError(f"missing prompt token count for {chat_id}")
        count = token_counts[chat_id]
        if type(count) is not int or count < 0:
            raise ValueError(f"invalid prompt token count for {chat_id}")
        item["prompt_tokens"] = count
        if count > max_tokens:
            item["error"] = "prompt_too_long"
        result.append(item)
    return result


def decision_schema(entry):
    candidate_ids = list(entry.get("candidate_ids") or [])
    message_indices = list(entry.get("message_indices") or [])
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(FIELDS),
        "properties": {
            "kind": {"type": "string", "enum": list(KINDS)},
            "candidate_id": {"type": "string", "enum": candidate_ids + ["NONE"]},
            "message": {"type": ["integer", "null"], "enum": message_indices + [None]},
        },
    }


def endpoint(base_url, path):
    parsed = urlparse(base_url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in ("127.0.0.1", "localhost")
        or parsed.port != 8087
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("llama.cpp base URL must be http://127.0.0.1:8087")
    return base_url.rstrip("/") + path


def _authorization():
    path = os.environ.get("ADSB_LLM_API_KEY_FILE")
    if not path:
        raise RuntimeError("ADSB_LLM_API_KEY_FILE is not set")
    try:
        value = Path(path).read_text(encoding="utf-8").strip()
    except OSError as error:
        raise RuntimeError("API key file cannot be read") from error
    if not value:
        raise RuntimeError("API key file is empty")
    return f"Bearer {value}"


def _post_json(url, payload, timeout=REQUEST_TIMEOUT):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url, data=body,
        headers={"Content-Type": "application/json", "Authorization": _authorization()},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise RuntimeError(f"llama.cpp transport failed for {url}") from error
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"llama.cpp returned invalid JSON for {url}") from error


def _get_json(url, timeout=REQUEST_TIMEOUT):
    request = urllib.request.Request(
        url, headers={"Authorization": _authorization()}, method="GET"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise RuntimeError(f"llama.cpp transport failed for {url}") from error
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"llama.cpp returned invalid JSON for {url}") from error


def verify_model_alias(base_url=BASE_URL, alias=MODEL_ALIAS, timeout=REQUEST_TIMEOUT):
    data = _get_json(endpoint(base_url, "/v1/models"), timeout)
    models = data.get("data") if isinstance(data, dict) else None
    if not isinstance(models, list):
        raise RuntimeError("llama.cpp model list is missing")
    identifiers = [item.get("id") for item in models if isinstance(item, dict)]
    if alias not in identifiers:
        raise RuntimeError("llama.cpp model alias is not loaded")
    return identifiers


def apply_template(messages, base_url=BASE_URL, timeout=REQUEST_TIMEOUT):
    data = _post_json(endpoint(base_url, "/apply-template"), {"messages": messages}, timeout)
    prompt = data.get("prompt") if isinstance(data, dict) else None
    if not isinstance(prompt, str):
        raise RuntimeError("llama.cpp apply-template response has no prompt")
    return prompt


def tokenize_prompt(prompt, base_url=BASE_URL, timeout=REQUEST_TIMEOUT):
    data = _post_json(
        endpoint(base_url, "/tokenize"),
        {"content": prompt, "add_special": True, "parse_special": True},
        timeout,
    )
    tokens = data.get("tokens") if isinstance(data, dict) else None
    if not isinstance(tokens, list) or any(type(token) is not int for token in tokens):
        raise RuntimeError("llama.cpp tokenize response has no integer token list")
    return tokens


def chat_completion(messages, schema, alias=MODEL_ALIAS, base_url=BASE_URL, timeout=REQUEST_TIMEOUT):
    payload = {
        "model": alias,
        "messages": messages,
        "temperature": 0,
        "max_tokens": MAX_NEW_TOKENS,
        "seed": SEED,
        "stream": False,
        "reasoning_effort": "none",
        "response_format": {"type": "json_object", "schema": schema},
    }
    data = _post_json(endpoint(base_url, "/v1/chat/completions"), payload, timeout)
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise RuntimeError("llama.cpp chat completion response has no content") from error
    if not isinstance(content, str):
        raise RuntimeError("llama.cpp chat completion content is not a string")
    usage = data.get("usage")
    if usage is not None and not isinstance(usage, dict):
        raise RuntimeError("llama.cpp usage is not an object")
    return {"content": content, "usage": usage}


def _run_window(entries, worker, on_result, workers):
    if workers < 1:
        raise ValueError("worker count must be positive")
    iterator = iter(entries)
    inflight = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        def fill():
            while len(inflight) < workers:
                try:
                    entry = next(iterator)
                except StopIteration:
                    return
                inflight[executor.submit(worker, entry)] = entry

        fill()
        try:
            while inflight:
                done, _ = wait(inflight, return_when=FIRST_COMPLETED)
                for future in done:
                    entry = inflight.pop(future)
                    on_result(entry, future.result())
                    fill()
        except Exception:
            for pending in inflight:
                pending.cancel()
            raise


def tokenize_entries(entries, base_url=BASE_URL, workers=BATCH_SIZE, timeout=REQUEST_TIMEOUT):
    def worker(entry):
        prompt = apply_template(entry["messages"], base_url, timeout)
        return tokenize_prompt(prompt, base_url, timeout)

    pending = [entry for entry in entries if entry["error"] is None]
    results = {}

    def on_result(entry, tokens):
        results[entry["chat_id"]] = tokens

    _run_window(pending, worker, on_result, workers)
    counts = {chat_id: len(tokens) for chat_id, tokens in results.items()}
    bounded = apply_token_budget(entries, counts)
    for entry in bounded:
        entry["prompt_token_ids"] = results.get(entry["chat_id"])
    return bounded


def collect_llm_records(entries, responses):
    records = []
    for entry in entries:
        record = {
            "index": entry["index"], "chat_id": entry["chat_id"], "group": entry["group"],
            "vertical": entry["vertical"], "candidate_count": entry["candidate_count"],
            "prompt_tokens": entry.get("prompt_tokens"),
            "prompt_token_ids": entry.get("prompt_token_ids"),
            "raw": None, "usage": None, "generated_tokens": None, "valid": False,
            "error": entry["error"], "error_type": (
                "declared_skip" if entry["error"] in DECLARED_SKIPS else
                "entry_error" if entry["error"] else None
            ), "kind": None, "candidate_id": None, "message": None, "text": None,
        }
        if entry["error"] is None:
            response = responses.get(entry["chat_id"])
            usage = None
            raw = response
            if isinstance(response, dict):
                raw = response.get("content")
                usage = response.get("usage")
            record["raw"] = raw
            record["usage"] = usage
            if isinstance(usage, dict) and type(usage.get("completion_tokens")) is int:
                record["generated_tokens"] = usage["completion_tokens"]
            if not isinstance(raw, str):
                record["error"] = "missing_response"
                record["error_type"] = "missing_response"
            else:
                try:
                    decision = parse_response(raw)
                except ResponseError as error:
                    record["error"] = str(error)
                    record["error_type"] = "json"
                else:
                    result = validate_decision(decision, entry["dialogue"])
                    if not result["valid"]:
                        record["error"] = result["error"]
                        record["error_type"] = "binding"
                    else:
                        record["valid"] = True
                        record["kind"] = decision["kind"]
                        record["candidate_id"] = decision["candidate_id"]
                        record["message"] = decision["message"]
                        record["text"] = result["text"]
        records.append(record)
    return records


def run_completions(
    entries, output=OUTPUT, alias=MODEL_ALIAS, base_url=BASE_URL,
    workers=BATCH_SIZE, timeout=REQUEST_TIMEOUT,
):
    path = Path(output) / "inference.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    def worker(entry):
        return chat_completion(entry["messages"], decision_schema(entry), alias, base_url, timeout)

    with open(path, "x", encoding="utf-8") as stream:
        def save(record):
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            records.append(record)

        pending = []
        for entry in entries:
            if entry["error"] is not None:
                save(collect_llm_records([entry], {})[0])
            else:
                pending.append(entry)

        def on_result(entry, result):
            save(collect_llm_records([entry], {entry["chat_id"]: result})[0])

        _run_window(pending, worker, on_result, workers)
    records.sort(key=lambda record: record["index"])
    return records


def outcome_counts(rows, baseline, candidate):
    if not (len(rows) == len(baseline) == len(candidate)):
        raise ValueError("outcome input counts differ")
    counts = Counter()
    for row, base, new in zip(rows, baseline, candidate):
        target = row["target"]
        base_ok = base == target
        new_ok = new == target
        if base != new:
            if new_ok and not base_ok:
                counts["corrected"] += 1
            elif base_ok and not new_ok:
                counts["broken"] += 1
        if base_ok and new_ok:
            counts["unchanged_correct"] += 1
        if not base_ok and not new_ok:
            counts["unchanged_wrong"] += 1
        if base == "NONE":
            counts["baseline_none"] += 1
        if new == "NONE":
            counts["candidate_none"] += 1
        if base == "NONE" and new == "NONE":
            counts["none_to_none"] += 1
    return dict(counts)


def coverage(entries, records):
    values = [entry.get("prompt_tokens") for entry in entries if entry.get("prompt_tokens") is not None]
    candidate_counts = [entry["candidate_count"] for entry in entries]
    rows = len(entries)
    declared_skips = sum(entry["error"] in DECLARED_SKIPS for entry in entries)
    attempted = rows - declared_skips
    generated = sum(record["raw"] is not None for record in records)
    json_invalid = sum(record.get("error_type") == "json" for record in records)
    binding_invalid = sum(record.get("error_type") == "binding" for record in records)
    missing_response = sum(record.get("error_type") == "missing_response" for record in records)
    invalid = json_invalid + binding_invalid + missing_response
    return {
        "rows": rows,
        "rows_with_candidates": sum(value > 0 for value in candidate_counts),
        "candidates": sum(candidate_counts),
        "max_candidates": max(candidate_counts) if candidate_counts else 0,
        "candidate_limit": CANDIDATE_LIMIT,
        "no_candidates": sum(entry["error"] == "no_candidates" for entry in entries),
        "candidate_limit_skips": sum(entry["error"] == "candidate_limit" for entry in entries),
        "prompt_budget_skips": sum(entry["error"] == "prompt_too_long" for entry in entries),
        "declared_skips": declared_skips,
        "attempted": attempted,
        "generated_count": generated,
        "skip_rate": declared_skips / rows if rows else 0.0,
        "invalid_responses": invalid,
        "invalid_rate": invalid / attempted if attempted else 0.0,
        "json_syntax_invalid": json_invalid,
        "json_syntax_invalid_rate": json_invalid / generated if generated else 0.0,
        "binding_invalid": binding_invalid,
        "source_invalid_rate": binding_invalid / generated if generated else 0.0,
        "missing_response": missing_response,
        "invalid_total": declared_skips + invalid,
        "prompt_tokens_min": min(values) if values else None,
        "prompt_tokens_max": max(values) if values else None,
    }


def summarize(rows, baseline, sparse, neural, entries, records):
    route = route_flags(rows, sparse, neural)
    ordered = [{"valid": False, "text": None} for _ in rows]
    for record in records:
        ordered[record["index"]] = {"valid": record["valid"], "text": record["text"]}
    primary, diagnostic = compose(baseline, route, ordered)
    baseline_scores = metrics(rows, baseline)
    primary_scores = metrics(rows, primary)
    diagnostic_scores = metrics(rows, diagnostic)
    primary_interval = paired_interval(rows, baseline, primary, CONFIDENCE, REPETITIONS)
    all_interval = paired_interval(rows, baseline, diagnostic, CONFIDENCE, REPETITIONS)
    kinds = Counter(record["kind"] for record in records if record["valid"])
    return {
        "baseline": baseline_scores,
        "primary": primary_scores,
        "all": diagnostic_scores,
        "primary_interval": primary_interval,
        "all_interval": all_interval,
        "primary_outcomes": outcome_counts(rows, baseline, primary),
        "all_outcomes": outcome_counts(rows, baseline, diagnostic),
        "route": {
            "rows": len(rows),
            "routed": sum(route),
            "services": sum(row["vertical"] == "Services" for row in rows),
            "disagreements": sum(
                sparse[index] != neural[index] for index in range(len(rows))
                if rows[index]["vertical"] != "Services"
            ),
            "primary_llm_decisions": sum(
                route[index] and ordered[index]["valid"] for index in range(len(rows))
            ),
            "all_llm_decisions": sum(record["valid"] for record in records),
        },
        "selected_kinds": dict(sorted(kinds.items())),
        "coverage": coverage(entries, records),
        "passed_screen": bool(
            primary_scores["macro_f1"] > baseline_scores["macro_f1"]
            and primary_interval["low"] > 0
        ),
        "scope": "screening pilot only; no validation, test, deployment or submission claim",
    }


def plan_sample(entries, route):
    sample = []
    for entry in entries:
        sample.append({
            "chat_id": entry["chat_id"], "group": entry["group"],
            "vertical": entry["vertical"], "candidate_count": entry["candidate_count"],
            "prompt_tokens": entry.get("prompt_tokens"), "error": entry["error"],
            "route": bool(route[entry["index"]]),
        })
    counts = Counter(entry["vertical"] for entry in entries)
    return {
        "sample": sample,
        "counts": {vertical: counts[vertical] for vertical in VERTICALS},
        "rows": len(entries),
        "groups": len({entry["group"] for entry in entries}),
        "chat_ids": len({entry["chat_id"] for entry in entries}),
    }


def build_plan(
    sample_plan, baseline_metrics, source, references, data,
    runtime=None, manifest=None, provenance=None,
):
    return {
        "version": PROMPT_VERSION,
        "runtime": dict(runtime or RUNTIME),
        "runtime_manifest": manifest,
        "runtime_provenance": provenance,
        "sample": sample_plan,
        "baseline": {"source": "artifacts/fusion/outer_predictions.json probability_all",
                     "metrics": baseline_metrics},
        "route_rule": "Services or sparse baseline differs from local neural output",
        "source_sha256": source,
        "reference_sha256": references,
        "data_sha256": data,
        "settings": {
            "max_prompt_tokens": MAX_PROMPT_TOKENS, "batch_size": BATCH_SIZE,
            "max_new_tokens": MAX_NEW_TOKENS, "candidate_limit": CANDIDATE_LIMIT,
            "sample_per_vertical": SAMPLE_PER_VERTICAL,
        },
    }


def guard_output(output=OUTPUT):
    output = Path(output)
    existing = [name for name in OUTPUT_FILES if (output / name).exists()]
    if existing:
        raise FileExistsError(f"pilot output already started: {existing}")


def create_plan(path, plan):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as stream:
        json.dump(plan, stream, ensure_ascii=False, indent=2)


def verify_runtime_unchanged(actual):
    manifest_path = Path(actual["runtime_manifest_path"])
    if digest(manifest_path) != actual["runtime_manifest_sha256"]:
        raise ValueError("runtime manifest changed")
    model_path = Path(actual["model_path"])
    if not model_path.is_file() or model_path.stat().st_size != actual["model_bytes"]:
        raise ValueError("runtime model file changed")
    if digest(model_path) != actual["model_sha256"]:
        raise ValueError("runtime model checksum changed")
    download_path = Path(actual["download_manifest_path"])
    if digest(download_path) != actual["download_manifest_sha256"]:
        raise ValueError("runtime download manifest changed")


def load_runtime_manifest(path, model_pin=MODEL_PIN,
                          allowed_reasoning=("off", False, "none")):
    path = Path(path)
    manifest = read_json(path)
    required = (
        "image_digest", "container_id", "model_path", "model_sha256", "endpoint",
        "model_alias", "ctx_size", "parallel", "reasoning", "download_manifest_path",
        "api_key_file",
    )
    missing = [key for key in required if key not in manifest]
    if missing:
        raise ValueError(f"runtime manifest is missing fields: {missing}")
    if manifest["image_digest"] != IMAGE_PIN["digest"]:
        raise ValueError("runtime image digest differs from the pinned image")
    if manifest["model_sha256"] != model_pin["sha256"]:
        raise ValueError("runtime model checksum differs from the pinned model")
    if not isinstance(manifest["model_path"], str):
        raise ValueError("runtime model path must be a string")
    model_path = Path(manifest["model_path"])
    if model_path.name != model_pin["file"]:
        raise ValueError("runtime model path does not point at the pinned GGUF file")
    if not model_path.is_file():
        raise ValueError("runtime model file is missing")
    if model_path.stat().st_size != model_pin["bytes"]:
        raise ValueError("runtime model file size differs from the pinned size")
    actual_model_sha256 = digest(model_path)
    if actual_model_sha256 != model_pin["sha256"]:
        raise ValueError("runtime model file checksum differs from the pinned model")
    if manifest["model_alias"] != model_pin["alias"]:
        raise ValueError("runtime model alias differs from the pinned alias")
    if not isinstance(manifest["container_id"], str) or not manifest["container_id"]:
        raise ValueError("runtime container id is missing")
    if type(manifest["ctx_size"]) is not int or type(manifest["parallel"]) is not int:
        raise ValueError("runtime context and parallel values must be integers")
    if manifest["parallel"] < 1 or manifest["ctx_size"] < 8192 * manifest["parallel"]:
        raise ValueError("runtime context does not provide an 8192 token slot")
    if manifest["reasoning"] not in allowed_reasoning:
        raise ValueError("runtime reasoning is not allowed")
    if not isinstance(manifest["api_key_file"], str):
        raise ValueError("runtime api key file must be a string")
    key_path = Path(manifest["api_key_file"])
    if not key_path.is_file() or key_path.stat().st_size == 0:
        raise ValueError("runtime api key file is missing or empty")
    endpoint(manifest["endpoint"], "/tokenize")
    if not isinstance(manifest["download_manifest_path"], str):
        raise ValueError("runtime download manifest path must be a string")
    download_path = Path(manifest["download_manifest_path"])
    if not download_path.is_file():
        raise ValueError("runtime download manifest is missing")
    download = read_json(download_path)
    if download.get("repo") != model_pin["repo"] or download.get("revision") != model_pin["revision"]:
        raise ValueError("runtime download manifest repository or revision differs")
    files = download.get("files")
    if not isinstance(files, list):
        raise ValueError("runtime download manifest has no file list")
    entry = next((item for item in files
                  if isinstance(item, dict) and item.get("name") == model_pin["file"]), None)
    if entry is None or entry.get("sha256") != model_pin["sha256"] or entry.get("size") != model_pin["bytes"]:
        raise ValueError("runtime download manifest model entry differs")
    manifest["actual"] = {
        "runtime_manifest_path": str(path),
        "runtime_manifest_sha256": digest(path),
        "model_path": str(model_path),
        "model_bytes": model_path.stat().st_size,
        "model_sha256": actual_model_sha256,
        "download_manifest_path": str(download_path),
        "download_manifest_sha256": digest(download_path),
    }
    return manifest


def load_references():
    fusion = read_json(FUSION / "outer_predictions.json")
    encoder = read_json(ENCODER / "outer_predictions.json")
    round2_outer = read_json(ROUND2 / "outer_predictions.json")
    return {
        "fusion_records": fusion["records"],
        "baseline": fusion["predictions"]["probability_all"],
        "encoder_records": encoder["records"],
        "neural": encoder["encoder_all"],
        "round2_records": round2_outer["records"],
        "sparse": round2_outer["predictions"]["baseline"],
    }


def build_predictions(rows, baseline, sparse, neural, route, records):
    ordered = [{"valid": False, "text": None} for _ in rows]
    for record in records:
        ordered[record["index"]] = {"valid": record["valid"], "text": record["text"]}
    primary, diagnostic = compose(baseline, route, ordered)
    result = []
    for index, row in enumerate(rows):
        record = records[index]
        result.append({
            "chat_id": row["chat_id"], "group": row["group"], "vertical": row["vertical"],
            "target": row["target"], "baseline": baseline[index], "sparse": sparse[index],
            "neural": neural[index], "route": route[index], "llm_raw": record["raw"],
            "llm_valid": record["valid"], "llm_error": record["error"],
            "llm_kind": record["kind"], "llm_candidate_id": record["candidate_id"],
            "llm_message": record["message"], "llm_text": record["text"],
            "primary": primary[index], "all": diagnostic[index],
            "prompt_tokens": record["prompt_tokens"],
            "generated_tokens": record["generated_tokens"], "usage": record["usage"],
        })
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(OUTPUT))
    parser.add_argument("--runtime-manifest", required=True)
    parser.add_argument("--model", choices=tuple(MODEL_PINS), default="gemma")
    parser.add_argument("--workers", type=int, default=BATCH_SIZE)
    parser.add_argument("--timeout", type=float, default=REQUEST_TIMEOUT)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    output = Path(args.output)
    guard_output(output)
    env_key = os.environ.get("ADSB_LLM_API_KEY_FILE")
    if not env_key:
        raise SystemExit("ADSB_LLM_API_KEY_FILE is required")
    chosen = select_model(args.model)
    manifest = load_runtime_manifest(args.runtime_manifest, chosen)
    if Path(env_key).resolve() != Path(manifest["api_key_file"]).resolve():
        raise ValueError("environment API key file differs from runtime manifest")
    base_url = manifest["endpoint"]
    alias = manifest["model_alias"]
    verify_model_alias(base_url, alias, args.timeout)
    from boosting_trial import historical_reproduction, load_context
    context = load_context()
    historical = historical_reproduction(context)
    if f"{historical['metrics']['macro_f1']:.10f}" != V2_MACRO_F1:
        raise ValueError("v2 historical reproduction differs")
    references = load_references()
    mapping = verify_alignment(
        context["rows"], references["fusion_records"],
        references["encoder_records"], references["round2_records"],
    )
    length = len(context["rows"])
    if not (
        len(references["baseline"]) == len(references["sparse"])
        == len(references["neural"]) == length
    ):
        raise ValueError("reference prediction counts differ")
    sample = select_sample(context["rows"])
    indexes = [mapping[row["chat_id"]] for row in sample]
    baseline = [references["baseline"][index] for index in indexes]
    sparse = [references["sparse"][index] for index in indexes]
    neural = [references["neural"][index] for index in indexes]
    route = route_flags(sample, sparse, neural)
    entries = prepare_requests(sample)
    entries = tokenize_entries(entries, base_url, args.workers, args.timeout)
    plan = build_plan(
        plan_sample(entries, route), metrics(sample, baseline), source_hashes(),
        reference_hashes(), data_hashes(), runtime=plan_runtime(chosen),
        manifest=manifest, provenance=manifest["actual"],
    )
    create_plan(output / "plan.json", plan)
    records = run_completions(
        entries, output, alias, base_url, args.workers, args.timeout
    )
    verify_runtime_unchanged(manifest["actual"])
    if source_hashes() != plan["source_sha256"]:
        raise ValueError("source changed during pilot inference")
    if reference_hashes() != plan["reference_sha256"]:
        raise ValueError("reference predictions changed during pilot inference")
    if data_hashes() != plan["data_sha256"]:
        raise ValueError("data changed during pilot inference")
    report = summarize(sample, baseline, sparse, neural, entries, records)
    write_json(output / "predictions.json", build_predictions(
        sample, baseline, sparse, neural, route, records
    ))
    write_json(output / "report.json", {"plan": plan, "result": report})
    print(json.dumps({
        "rows": len(sample), "passed_screen": report["passed_screen"],
        "primary": report["primary"], "baseline": report["baseline"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
