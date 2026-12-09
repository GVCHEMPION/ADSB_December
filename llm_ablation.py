import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from baseline import VERTICALS
from candidates import extract_candidates
from llm_extraction import (
    CANDIDATE_LIMIT, INSTRUCTION, PROMPT_VERSION, CandidateLimitError, ResponseError,
    build_messages, parse_response, validate_decision,
)
from llm_pilot import (
    DECLARED_SKIPS, QWEN_MODEL_PIN, V2_MACRO_F1, compose, coverage, decision_schema,
    digest, endpoint, load_runtime_manifest, outcome_counts, read_json, route_flags,
    write_json, _post_json, _run_window,
)
from round2 import metrics, paired_interval
import fewshot


OUTPUT = Path("artifacts/llm_ablation")
ALIAS = "adsb-qwen-ablation"
MODEL_PIN = dict(QWEN_MODEL_PIN, alias=ALIAS)
MAX_NEW_TOKENS = 1024
MAX_PROMPT_TOKENS = 6144
CONCURRENCY = 4
CTX_SLOT = 8192
REASONING_BUDGET = 768
SEED = 2841
CONFIDENCE = 99
REPETITIONS = 5000
PER_VERTICAL = 128
CONDITIONS = ("FS0R0", "FS1R0", "FS0R1", "FS1R1")
CONDITION_SETTINGS = {
    "FS0R0": {"fewshot": False, "reasoning": False},
    "FS1R0": {"fewshot": True, "reasoning": False},
    "FS0R1": {"fewshot": False, "reasoning": True},
    "FS1R1": {"fewshot": True, "reasoning": True},
}
PRIOR_PLANS = ("artifacts/llm_pilot/plan.json", "artifacts/llm_pilot_qwen/plan.json")
FRAME_PREFLIGHT = "artifacts/fewshot_setup/frame_preflight.json"
EXTRA_SOURCES = ("fewshot.py", "llm_ablation.py", "test_fewshot.py", "test_llm_ablation.py")
OUTPUT_FILES = ("plan.json", "predictions.json", "report.json")


def source_hashes():
    from llm_pilot import SOURCE_FILES
    return {name: digest(name) for name in tuple(SOURCE_FILES) + EXTRA_SOURCES}


def prior_hashes():
    return {name: digest(name) for name in PRIOR_PLANS}


def data_hashes():
    from llm_pilot import DATA_FILES
    return {name: digest(name) for name in DATA_FILES}


def reference_hashes():
    from llm_pilot import REFERENCE_FILES
    return {name: digest(name) for name in REFERENCE_FILES}


def condition_settings(condition):
    if condition not in CONDITION_SETTINGS:
        raise ValueError(f"unknown condition: {condition}")
    settings = CONDITION_SETTINGS[condition]
    return {
        "condition": condition, "fewshot": settings["fewshot"],
        "reasoning": settings["reasoning"], "max_new_tokens": MAX_NEW_TOKENS,
        "max_prompt_tokens": MAX_PROMPT_TOKENS, "concurrency": CONCURRENCY,
        "ctx_slot": CTX_SLOT,
        "reasoning_budget_tokens": REASONING_BUDGET if settings["reasoning"] else 0,
    }


def completion_payload(messages, schema, condition, alias=ALIAS):
    settings = condition_settings(condition)
    payload = {
        "model": alias, "messages": messages, "temperature": 0,
        "max_tokens": MAX_NEW_TOKENS, "seed": SEED, "stream": False,
        "response_format": {"type": "json_object", "schema": schema},
        "chat_template_kwargs": {"enable_thinking": settings["reasoning"]},
        "reasoning_budget_tokens": REASONING_BUDGET if settings["reasoning"] else 0,
    }
    if not settings["reasoning"]:
        payload["reasoning_effort"] = "none"
    return payload


def template_payload(messages, condition):
    settings = condition_settings(condition)
    payload = {
        "messages": messages,
        "chat_template_kwargs": {"enable_thinking": settings["reasoning"]},
    }
    if not settings["reasoning"]:
        payload["reasoning_effort"] = "none"
    return payload


def apply_template(messages, condition, base_url, timeout):
    data = _post_json(endpoint(base_url, "/apply-template"),
                      template_payload(messages, condition), timeout)
    prompt = data.get("prompt") if isinstance(data, dict) else None
    if not isinstance(prompt, str):
        raise RuntimeError("llama.cpp apply-template response has no prompt")
    return prompt


def tokenize_prompt(prompt, base_url, timeout):
    data = _post_json(
        endpoint(base_url, "/tokenize"),
        {"content": prompt, "add_special": True, "parse_special": True}, timeout,
    )
    tokens = data.get("tokens") if isinstance(data, dict) else None
    if not isinstance(tokens, list) or any(type(token) is not int for token in tokens):
        raise RuntimeError("llama.cpp tokenize response has no integer token list")
    return tokens


def select_frame(rows, excluded_groups, per_vertical=PER_VERTICAL):
    excluded_groups = set(excluded_groups)
    pool = [row for row in fewshot.representatives(rows) if row["group"] not in excluded_groups]
    sample = []
    for vertical in VERTICALS:
        items = [row for row in pool if row["vertical"] == vertical]
        items.sort(key=lambda row: (fewshot.stable_key(fewshot.FRAME_SALT, row["group"]),
                                    row["group"], row["chat_id"]))
        if len(items) < per_vertical:
            raise ValueError(f"not enough groups for {vertical}: {len(items)}")
        sample.extend(items[:per_vertical])
    groups = [row["group"] for row in sample]
    chat_ids = [row["chat_id"] for row in sample]
    if len(set(groups)) != len(groups) or len(set(chat_ids)) != len(chat_ids):
        raise ValueError("frame groups or chat ids are not unique")
    if set(groups) & excluded_groups:
        raise ValueError("frame overlaps the excluded groups")
    counts = Counter(row["vertical"] for row in sample)
    if any(counts[vertical] != per_vertical for vertical in VERTICALS):
        raise ValueError("frame does not contain the declared per-vertical count")
    return sample


def load_frozen_frame(path):
    payload = read_json(path)
    return [
        {"chat_id": item["chat_id"], "group": item["group"], "vertical": item["vertical"]}
        for item in payload["sample"]
    ]


def verify_frame(frame, frozen):
    mine = [
        {"chat_id": row["chat_id"], "group": row["group"], "vertical": row["vertical"]}
        for row in frame
    ]
    if mine != frozen:
        raise ValueError("frame differs from the frozen preflight")


def build_banks(rows, frame, excluded_groups):
    frame_groups = {row["group"] for row in frame}
    embargo = set(excluded_groups) | frame_groups
    banks = {}
    for fold in range(fewshot.FOLDS):
        for vertical in VERTICALS:
            banks[(fold, vertical)] = fewshot.build_bank(rows, fold, vertical, embargo)
    fewshot.assert_isolation(rows, banks, frame_groups, excluded_groups)
    return banks


def prepare_condition(frame, banks, condition):
    settings = condition_settings(condition)
    entries = []
    for index, row in enumerate(frame):
        entry = {
            "condition": condition, "key": f"{condition}:{index}", "index": index,
            "chat_id": row["chat_id"], "group": row["group"], "vertical": row["vertical"],
            "dialogue": row["messages"], "messages": None, "candidate_count": 0,
            "candidate_ids": [], "message_indices": [], "prompt_tokens": None,
            "prompt_sha256": None, "prompt_token_ids": None, "error": None,
        }
        try:
            candidates = extract_candidates(row["messages"])
            entry["candidate_count"] = len(candidates)
            entry["candidate_ids"] = [f"c{position}" for position in range(len(candidates))]
            entry["message_indices"] = sorted({candidate.message for candidate in candidates})
            if not candidates:
                entry["error"] = "no_candidates"
            elif len(candidates) > CANDIDATE_LIMIT:
                entry["error"] = "candidate_limit"
            elif settings["fewshot"]:
                entry["messages"] = fewshot.build_shotted_messages(
                    row, fewshot.examples_for(row, banks))
            else:
                entry["messages"] = build_messages(row)
        except CandidateLimitError as error:
            entry["error"] = "candidate_limit"
            entry["detail"] = str(error)
        entries.append(entry)
    return entries


def tokenize_condition(entries, condition, base_url, workers=CONCURRENCY,
                       timeout=120):
    pending = [entry for entry in entries if entry["error"] is None]
    results = {}

    def worker(entry):
        prompt = apply_template(entry["messages"], condition, base_url, timeout)
        return {"prompt": prompt, "tokens": tokenize_prompt(prompt, base_url, timeout)}

    def on_result(entry, result):
        results[entry["key"]] = result

    _run_window(pending, worker, on_result, workers)
    for entry in entries:
        if entry["error"] is not None:
            continue
        result = results[entry["key"]]
        entry["prompt_sha256"] = hashlib.sha256(result["prompt"].encode()).hexdigest()
        entry["prompt_token_ids"] = result["tokens"]
        entry["prompt_tokens"] = len(result["tokens"])
        if entry["prompt_tokens"] > MAX_PROMPT_TOKENS:
            entry["error"] = "prompt_too_long"
    return entries


def _reasoning_tokens(usage):
    if not isinstance(usage, dict):
        return None
    details = usage.get("completion_tokens_details")
    if isinstance(details, dict) and type(details.get("reasoning_tokens")) is int:
        return details["reasoning_tokens"]
    return None


def _reasoning_fields(response):
    text = response.get("reasoning")
    usage = response.get("usage")
    tokens = _reasoning_tokens(usage)
    fields = {"reasoning_char_count": 0, "reasoning_token_count": tokens,
              "reasoning_tokens_available": tokens is not None,
              "reasoning_sha256": None}
    if isinstance(text, str) and text:
        fields["reasoning_char_count"] = len(text)
        fields["reasoning_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    return fields


def _budget_hit(condition, response):
    if not condition_settings(condition)["reasoning"]:
        return False
    tokens = _reasoning_tokens(response.get("usage"))
    if tokens is None:
        return None
    return tokens >= REASONING_BUDGET


def chat_completion(messages, schema, condition, alias=ALIAS, base_url="http://127.0.0.1:8087",
                    timeout=120):
    payload = completion_payload(messages, schema, condition, alias)
    data = _post_json(endpoint(base_url, "/v1/chat/completions"), payload, timeout)
    try:
        choice = data["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError) as error:
        raise RuntimeError("llama.cpp chat completion has no choice message") from error
    content = message.get("content")
    reasoning = message.get("reasoning_content")
    if content is not None and not isinstance(content, str):
        raise RuntimeError("llama.cpp chat completion content is not a string")
    if reasoning is not None and not isinstance(reasoning, str):
        raise RuntimeError("llama.cpp reasoning content is not a string")
    usage = data.get("usage")
    if usage is not None and not isinstance(usage, dict):
        raise RuntimeError("llama.cpp usage is not an object")
    return {
        "content": content, "reasoning": reasoning,
        "finish_reason": choice.get("finish_reason"), "usage": usage,
    }


def collect_records(entries, responses, condition):
    records = []
    for entry in entries:
        record = {
            "variant": condition, "key": entry["key"], "index": entry["index"],
            "chat_id": entry["chat_id"], "group": entry["group"],
            "vertical": entry["vertical"], "candidate_count": entry["candidate_count"],
            "prompt_tokens": entry.get("prompt_tokens"),
            "prompt_sha256": entry.get("prompt_sha256"),
            "prompt_token_ids": entry.get("prompt_token_ids"),
            "raw": None, "usage": None, "finish_reason": None,
            "reasoning_char_count": 0, "reasoning_token_count": None,
            "reasoning_tokens_available": False, "reasoning_sha256": None,
            "reasoning_budget_hit": False,
            "truncated": False, "final_json": False, "json_syntax_valid": False,
            "generated_tokens": None,
            "valid": False, "error": entry["error"],
            "error_type": (
                "declared_skip" if entry["error"] in DECLARED_SKIPS else
                "entry_error" if entry["error"] else None
            ),
            "kind": None, "candidate_id": None, "message": None, "text": None,
        }
        if entry["error"] is None:
            response = responses.get(entry["key"])
            if not isinstance(response, dict):
                record["error"] = "missing_response"
                record["error_type"] = "missing_response"
            else:
                record["raw"] = response.get("content")
                record["usage"] = response.get("usage")
                record["finish_reason"] = response.get("finish_reason")
                record["truncated"] = response.get("finish_reason") == "length"
                record["reasoning_budget_hit"] = _budget_hit(condition, response)
                record.update(_reasoning_fields(response))
                usage = response.get("usage")
                if isinstance(usage, dict) and type(usage.get("completion_tokens")) is int:
                    record["generated_tokens"] = usage["completion_tokens"]
                raw = response.get("content")
                if not isinstance(raw, str) or not raw.strip():
                    record["error"] = "missing_response"
                    record["error_type"] = "missing_response"
                else:
                    try:
                        json.loads(raw)
                    except (ValueError, TypeError):
                        record["error"] = "invalid json"
                        record["error_type"] = "json"
                    else:
                        record["json_syntax_valid"] = True
                        try:
                            decision = parse_response(raw)
                        except ResponseError as error:
                            record["error"] = str(error)
                            record["error_type"] = "decision"
                        else:
                            record["final_json"] = True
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


def run_condition(entries, condition, output=OUTPUT, alias=ALIAS,
                  base_url="http://127.0.0.1:8087", workers=CONCURRENCY, timeout=120):
    path = Path(output) / condition / "inference.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    records = []

    def worker(entry):
        return chat_completion(entry["messages"], decision_schema(entry), condition,
                               alias, base_url, timeout)

    with open(path, "x", encoding="utf-8") as stream:
        def save(record):
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            records.append(record)

        pending = []
        for entry in entries:
            if entry["error"] is not None:
                save(collect_records([entry], {}, condition)[0])
            else:
                pending.append(entry)

        def on_result(entry, result):
            save(collect_records([entry], {entry["key"]: result}, condition)[0])

        _run_window(pending, worker, on_result, workers)
    records.sort(key=lambda record: record["index"])
    return records


def _ordered(frame, records):
    ordered = [{"valid": False, "text": None} for _ in frame]
    for record in records:
        ordered[record["index"]] = {"valid": record["valid"], "text": record["text"]}
    return ordered


def condition_coverage(entries, records):
    report = coverage(entries, records)
    attempted = report["attempted"]
    generated = report["generated_count"]
    syntax_invalid = sum(record["error_type"] == "json" for record in records)
    decision_invalid = sum(record["error_type"] == "decision" for record in records)
    all_model_invalid = sum(
        not record["valid"] and record["error_type"] not in ("declared_skip", "entry_error")
        for record in records
    )
    report.update({
        "invalid_responses": all_model_invalid,
        "invalid_rate": all_model_invalid / attempted if attempted else 0.0,
        "json_syntax_invalid": syntax_invalid,
        "json_syntax_invalid_rate": syntax_invalid / generated if generated else 0.0,
        "decision_invalid": decision_invalid,
        "decision_invalid_rate": decision_invalid / generated if generated else 0.0,
        "all_model_invalid": all_model_invalid,
        "all_model_invalid_rate": all_model_invalid / attempted if attempted else 0.0,
        "invalid_total": report["declared_skips"] + all_model_invalid,
    })
    return report


def diagnostics(condition, records):
    settings = condition_settings(condition)
    generated = [record for record in records if record["raw"] is not None]
    with_reasoning = [record for record in generated if record["reasoning_char_count"] > 0]
    unavailable = [
        record for record in generated if settings["reasoning"]
        and not record["reasoning_tokens_available"]
    ]
    unknown_hit = [
        record for record in generated if record["reasoning_budget_hit"] is None
    ]
    return {
        "reasoning": settings["reasoning"],
        "generated": len(generated),
        "generated_with_reasoning": len(with_reasoning),
        "reasoning_active": bool(settings["reasoning"] and with_reasoning),
        "reasoning_char_sum": sum(record["reasoning_char_count"] for record in generated),
        "generated_token_sum": sum(record["generated_tokens"] or 0 for record in generated),
        "reasoning_tokens_unavailable": len(unavailable),
        "reasoning_budget_hit_unknown": len(unknown_hit),
        "finish_length": sum(record["truncated"] for record in records),
    }


def score_condition(frame, baseline, sparse, neural, entries, records, condition):
    route = route_flags(frame, sparse, neural)
    ordered = _ordered(frame, records)
    primary, diagnostic = compose(baseline, route, ordered)
    primary_scores = metrics(frame, primary)
    baseline_scores = metrics(frame, baseline)
    interval = paired_interval(frame, baseline, primary, CONFIDENCE, REPETITIONS)
    kinds = Counter(record["kind"] for record in records if record["valid"])
    result = {
        "primary": primary_scores,
        "all": metrics(frame, diagnostic),
        "primary_interval": interval,
        "primary_outcomes": outcome_counts(frame, baseline, primary),
        "route": {
            "rows": len(frame),
            "routed": sum(route),
            "services": sum(row["vertical"] == "Services" for row in frame),
            "primary_llm_decisions": sum(
                route[index] and ordered[index]["valid"] for index in range(len(frame))
            ),
            "all_llm_decisions": sum(record["valid"] for record in records),
        },
        "selected_kinds": dict(sorted(kinds.items())),
        "coverage": condition_coverage(entries, records),
        "diagnostics": diagnostics(condition, records),
        "passed_screen": bool(
            primary_scores["macro_f1"] > baseline_scores["macro_f1"]
            and interval["low"] > 0
        ),
    }
    return result, primary


def build_report(frame, baseline, sparse, neural, entries, records):
    report = {
        "baseline": metrics(frame, baseline),
        "conditions": {},
        "effects": {},
        "scope": "screening ablation only; no validation, test, deployment or submission claim",
    }
    primaries = {}
    for condition in CONDITIONS:
        scored, primary = score_condition(
            frame, baseline, sparse, neural, entries[condition], records[condition], condition)
        report["conditions"][condition] = scored
        primaries[condition] = primary
    plain = primaries["FS0R0"]
    plain_scores = metrics(frame, plain)
    for condition in CONDITIONS:
        if condition == "FS0R0":
            continue
        scores = metrics(frame, primaries[condition])
        report["effects"][condition] = {
            "vs": "FS0R0",
            "fewshot": condition_settings(condition)["fewshot"],
            "reasoning": condition_settings(condition)["reasoning"],
            "delta_macro_f1": scores["macro_f1"] - plain_scores["macro_f1"],
            "macro_interval": paired_interval(
                frame, plain, primaries[condition], CONFIDENCE, REPETITIONS),
        }
    return report


def build_plan(frame, banks, baseline_metrics, prompts, source, references, data,
               prior, runtime, manifest, provenance, environment, route_summary):
    return {
        "version": "llm-sgr-ablation-v1",
        "prompt_version": PROMPT_VERSION,
        "instruction_sha256": hashlib.sha256(INSTRUCTION.encode()).hexdigest(),
        "condition_order": list(CONDITIONS),
        "settings": {condition: condition_settings(condition) for condition in CONDITIONS},
        "frame": {
            "salt": fewshot.FRAME_SALT, "per_vertical": PER_VERTICAL,
            "rows": len(frame), "groups": [row["group"] for row in frame],
            "chat_ids": [row["chat_id"] for row in frame],
        },
        "bank": fewshot.bank_manifest(banks),
        "prompts": prompts,
        "baseline": {
            "source": "artifacts/fusion/outer_predictions.json probability_all",
            "metrics": baseline_metrics,
        },
        "route": route_summary,
        "route_rule": "Services or sparse baseline differs from local neural output",
        "source_sha256": source,
        "reference_sha256": references,
        "data_sha256": data,
        "prior_plan_sha256": prior,
        "runtime": runtime,
        "runtime_manifest": manifest,
        "runtime_provenance": provenance,
        "environment": environment,
    }


def build_predictions(frame, baseline, sparse, neural, entries, records):
    result = {}
    for condition in CONDITIONS:
        route = route_flags(frame, sparse, neural)
        ordered = _ordered(frame, records[condition])
        primary, diagnostic = compose(baseline, route, ordered)
        rows = []
        for index, row in enumerate(frame):
            record = records[condition][index]
            rows.append({
                "chat_id": row["chat_id"], "group": row["group"],
                "vertical": row["vertical"], "target": row["target"],
                "route": route[index], "baseline": baseline[index],
                "llm_valid": record["valid"], "llm_error": record["error"],
                "llm_error_type": record["error_type"], "llm_text": record["text"],
                "primary": primary[index], "all": diagnostic[index],
                "prompt_tokens": record["prompt_tokens"],
                "generated_tokens": record["generated_tokens"],
                "finish_reason": record["finish_reason"],
                "reasoning_char_count": record["reasoning_char_count"],
                "reasoning_token_count": record["reasoning_token_count"],
                "reasoning_sha256": record["reasoning_sha256"],
            })
        result[condition] = rows
    return result


def prompt_manifest(entries):
    return {
        condition: {
            str(entry["index"]): {
                "prompt_sha256": entry.get("prompt_sha256"),
                "prompt_tokens": entry.get("prompt_tokens"),
                "error": entry["error"],
            }
            for entry in entries[condition]
        }
        for condition in CONDITIONS
    }


def guard_output(output=OUTPUT):
    output = Path(output)
    existing = [name for name in OUTPUT_FILES if (output / name).exists()]
    existing.extend(condition for condition in CONDITIONS
                    if (output / condition / "inference.jsonl").exists())
    if existing:
        raise FileExistsError(f"ablation output already started: {existing}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(OUTPUT))
    parser.add_argument("--runtime-manifest", required=True)
    parser.add_argument("--frame-preflight", default=FRAME_PREFLIGHT)
    parser.add_argument("--workers", type=int, default=CONCURRENCY)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    output = Path(args.output)
    guard_output(output)
    env_key = os.environ.get("ADSB_LLM_API_KEY_FILE")
    if not env_key:
        raise SystemExit("ADSB_LLM_API_KEY_FILE is required")
    manifest = load_runtime_manifest(args.runtime_manifest, MODEL_PIN,
                                     allowed_reasoning=("auto",))
    if Path(env_key).resolve() != Path(manifest["api_key_file"]).resolve():
        raise ValueError("environment API key file differs from runtime manifest")
    base_url = manifest["endpoint"]
    alias = manifest["model_alias"]
    from llm_pilot import verify_model_alias
    verify_model_alias(base_url, alias, args.timeout)
    from boosting_trial import environment_versions, historical_reproduction, load_context
    from llm_pilot import load_references, plan_runtime, verify_alignment
    context = load_context()
    historical = historical_reproduction(context)
    if f"{historical['metrics']['macro_f1']:.10f}" != V2_MACRO_F1:
        raise ValueError("v2 historical reproduction differs")
    references = load_references()
    mapping = verify_alignment(
        context["rows"], references["fusion_records"],
        references["encoder_records"], references["round2_records"],
    )
    old = fewshot.load_plan_groups(PRIOR_PLANS)
    frame = select_frame(context["rows"], old["groups"])
    verify_frame(frame, load_frozen_frame(args.frame_preflight))
    if set(old["chat_ids"]) & {row["chat_id"] for row in frame}:
        raise ValueError("frame reuses an old pilot chat id")
    banks = build_banks(context["rows"], frame, old["groups"])
    indexes = [mapping[row["chat_id"]] for row in frame]
    baseline = [references["baseline"][index] for index in indexes]
    sparse = [references["sparse"][index] for index in indexes]
    neural = [references["neural"][index] for index in indexes]
    entries = {}
    for condition in CONDITIONS:
        entries[condition] = prepare_condition(frame, banks, condition)
        tokenize_condition(entries[condition], condition, base_url,
                           args.workers, args.timeout)
    plan = build_plan(
        frame, banks, metrics(frame, baseline), prompt_manifest(entries),
        source_hashes(), reference_hashes(), data_hashes(), prior_hashes(),
        plan_runtime(MODEL_PIN), manifest, manifest["actual"], environment_versions(),
        {
            "rows": len(frame), "routed": sum(route_flags(frame, sparse, neural)),
            "services": sum(row["vertical"] == "Services" for row in frame),
        },
    )
    from llm_pilot import create_plan
    create_plan(output / "plan.json", plan)
    records = {}
    for condition in CONDITIONS:
        records[condition] = run_condition(
            entries[condition], condition, output, alias, base_url,
            args.workers, args.timeout,
        )
    from llm_pilot import verify_runtime_unchanged
    verify_runtime_unchanged(manifest["actual"])
    if source_hashes() != plan["source_sha256"]:
        raise ValueError("source changed during ablation inference")
    if reference_hashes() != plan["reference_sha256"]:
        raise ValueError("reference predictions changed during ablation inference")
    if data_hashes() != plan["data_sha256"]:
        raise ValueError("data changed during ablation inference")
    report = build_report(frame, baseline, sparse, neural, entries, records)
    write_json(output / "predictions.json",
               build_predictions(frame, baseline, sparse, neural, entries, records))
    write_json(output / "report.json", {"plan": plan, "result": report})
    print(json.dumps({
        condition: {
            "macro_f1": report["conditions"][condition]["primary"]["macro_f1"],
            "interval_low": report["conditions"][condition]["primary_interval"]["low"],
            "passed_screen": report["conditions"][condition]["passed_screen"],
        }
        for condition in CONDITIONS
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
