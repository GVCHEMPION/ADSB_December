import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from candidates import extract_candidates
from llm_rewriting import (
    AnnotationError, GENERATION_SOURCES, INSTRUCTION, LLMRewriteTokenized,
    _completion, build_messages, build_plan, build_report, check_generation_state,
    completion_record, decision_schema, load_annotations, prepare_entries,
    prepare_output, run_annotations, source_sha256, tokenize_entries, validate_items,
    validate_workers,
)
from test_timeline import FakeTokenizer, message, row


def raw_for(row_data, tags=None):
    candidates = extract_candidates(row_data["messages"])
    items = []
    for index, candidate in enumerate(candidates):
        items.append({
            "candidate_id": f"c{index}", "message": candidate.message,
            "start": candidate.start, "end": candidate.end,
            "tags": list((tags or {}).get(index, [])),
        })
    return json.dumps({"items": items}, ensure_ascii=False)


def response(row_data, tags=None, finish="stop", reasoning=None):
    return {
        "content": raw_for(row_data, tags), "reasoning": reasoning,
        "finish_reason": finish, "usage": {"completion_tokens": 7},
    }


def generation(folder, rows, tags=None, record_hook=None):
    folder = Path(folder)
    entries = prepare_entries(rows)
    for entry in entries:
        if entry["error"] is None:
            entry["prompt_sha256"] = hashlib.sha256(
                f"prompt-{entry['index']}".encode()).hexdigest()
            entry["prompt_tokens"] = 12
    state = {
        "source_sha256": __import__("llm_rewriting").source_hashes(),
        "data_sha256": __import__("llm_rewriting").data_hashes(),
        "runtime_manifest": {}, "runtime_manifest_sha256": "runtime",
    }
    plan = build_plan(entries, state, 1)
    plan_path = folder / "gen_plan.json"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    records = []
    for entry in entries:
        if entry["error"] is not None:
            records.append(__import__("llm_rewriting")._base_record(entry))
            continue
        item = {"content": raw_for(entry["row"], (tags or {}).get(entry["chat_id"])),
                "reasoning": None, "finish_reason": "stop",
                "usage": {"completion_tokens": 7}}
        if record_hook is not None:
            item = record_hook(entry, item)
        records.append(completion_record(entry, item))
    annotations_path = folder / "annotations.jsonl"
    with open(annotations_path, "w", encoding="utf-8") as stream:
        for record in reversed(records):
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = build_report(records)
    report.update({
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "annotations_sha256": hashlib.sha256(annotations_path.read_bytes()).hexdigest(),
    })
    (folder / "generation_report.json").write_text(
        json.dumps(report, ensure_ascii=False), encoding="utf-8")
    return entries, records


def refresh_hashes(folder):
    folder = Path(folder)
    plan_path = folder / "gen_plan.json"
    annotations_path = folder / "annotations.jsonl"
    report_path = folder / "generation_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["plan_sha256"] = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    report["annotations_sha256"] = hashlib.sha256(annotations_path.read_bytes()).hexdigest()
    report_path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")


class PromptTests(unittest.TestCase):
    def test_source_hash_and_prompt_ignore_target(self):
        first = row("a", [message(False, "Бюджет 50000, готов за 45000")])
        second = copy.deepcopy(first)
        second["target"] = "999999"
        self.assertEqual(source_sha256(first), source_sha256(second))
        prompt = json.dumps(build_messages(first), ensure_ascii=False)
        self.assertNotIn("999999", prompt)
        self.assertNotIn("target", prompt)
        self.assertIn("candidate_id", prompt)
        self.assertIn("недоверенные данные", prompt)

    def test_generation_sources_bind_helpers_and_own_tests(self):
        expected = {
            "encoder.py", "semantic_features.py", "boosting_trial.py", "fusion_trial.py",
            "test_llm_rewriting.py", "test_llm_rewriting_trial.py",
        }
        self.assertTrue(expected.issubset(set(GENERATION_SOURCES)))

    def test_instruction_avoids_russian_contrast_and_keeps_semantics(self):
        self.assertNotIn(" а не ", INSTRUCTION)
        self.assertIn("Итоговую цену не выбирай", INSTRUCTION)
        self.assertIn("контекстные гипотезы о значении суммы", INSTRUCTION)

    def test_schema_has_exact_candidate_enum_and_no_extra_fields(self):
        candidates = extract_candidates(
            [message(False, "Бюджет 50000, готов за 45000")])
        schema = decision_schema(candidates)
        items = schema["properties"]["items"]
        self.assertEqual(items["minItems"], len(candidates))
        self.assertEqual(items["maxItems"], len(candidates))
        self.assertEqual(items["items"]["properties"]["candidate_id"]["enum"],
                         ["c0", "c1"])
        tags = items["items"]["properties"]["tags"]
        self.assertEqual(tags["maxItems"], 11)
        self.assertNotIn("uniqueItems", tags)
        self.assertFalse(items["items"]["additionalProperties"])
        self.assertFalse(schema["additionalProperties"])

    def test_prepare_entries_freezes_skips_and_registry(self):
        rows = [
            row("zero", [message(False, "Сколько стоит?")]),
            row("one", [message(False, "Бюджет 50000")]),
            row("many", [message(False, ", ".join(str(1000 + i) for i in range(20)))]),
        ]
        entries = prepare_entries(rows)
        self.assertEqual([entry["error"] for entry in entries],
                         ["no_candidates", None, "candidate_limit"])
        self.assertEqual(entries[1]["candidate_ids"], ["c0"])
        self.assertEqual(entries[1]["source_sha256"], source_sha256(rows[1]))

    def test_tokenize_uses_fixed_off_condition_and_prompt_budget(self):
        rows = [row("a", [message(False, "Бюджет 50000")])]
        entries = prepare_entries(rows)
        calls = []

        def fake(url, payload, timeout=None):
            calls.append((url, payload))
            if url.endswith("/apply-template"):
                return {"prompt": "PROMPT"}
            return {"tokens": list(range(4))}

        with patch("llm_ablation._post_json", new=fake):
            tokenize_entries(entries, "http://127.0.0.1:8087", 1, 5)
        template = next(payload for url, payload in calls if url.endswith("/apply-template"))
        self.assertEqual(template["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(template["reasoning_effort"], "none")
        self.assertEqual(entries[0]["prompt_tokens"], 4)
        self.assertEqual(entries[0]["prompt_sha256"],
                         hashlib.sha256(b"PROMPT").hexdigest())

    def test_prompt_budget_marks_whole_row_skip(self):
        rows = [row("a", [message(False, "Бюджет 50000")])]
        entries = prepare_entries(rows)

        def fake(url, payload, timeout=None):
            if url.endswith("/apply-template"):
                return {"prompt": "PROMPT"}
            return {"tokens": list(range(6145))}

        with patch("llm_ablation._post_json", new=fake):
            tokenize_entries(entries, "http://127.0.0.1:8087", 1, 5)
        self.assertEqual(entries[0]["error"], "prompt_too_long")


class WorkerTests(unittest.TestCase):
    def test_workers_are_integer_bounded_by_protocol_and_manifest(self):
        self.assertEqual(validate_workers(None, {"parallel": 4}), 4)
        self.assertEqual(validate_workers(4, {"parallel": 4}), 4)
        self.assertEqual(validate_workers(None, {"parallel": 1}), 1)
        for value in (True, False, 0, -1, 5, "4", 4.0):
            with self.assertRaises(ValueError):
                validate_workers(value, {"parallel": 4})
        with self.assertRaises(ValueError):
            validate_workers(4, {"parallel": 2})
        with self.assertRaises(ValueError):
            validate_workers(None, {"parallel": 0})
        with self.assertRaises(ValueError):
            validate_workers(None, {"parallel": True})


class CompletionErrorTests(unittest.TestCase):
    def setUp(self):
        self.entry = prepare_entries(
            [row("a", [message(False, "Бюджет 50000")])])[0]

    def test_runtime_error_keeps_safe_diagnostics_without_secret_text(self):
        class FakeHTTPError(Exception):
            code = 401

        def fail(*args, **kwargs):
            try:
                raise FakeHTTPError("SECRET BODY")
            except FakeHTTPError as cause:
                raise RuntimeError("SECRET TRANSPORT") from cause

        with patch("llm_ablation.chat_completion", new=fail):
            result = _completion(self.entry, "alias", "http://127.0.0.1:8087", 5)
        self.assertEqual(result["error"], "request_error")
        self.assertEqual(result["error_class"], "RuntimeError")
        self.assertEqual(result["cause_class"], "FakeHTTPError")
        self.assertEqual(result["http_status"], 401)
        record = completion_record(self.entry, result)
        blob = json.dumps(record, ensure_ascii=False)
        self.assertNotIn("SECRET", blob)
        self.assertEqual(record["http_status"], 401)
        self.assertEqual(record["status"], "skip")

    def test_unexpected_programmer_error_propagates(self):
        def fail(*args, **kwargs):
            raise ValueError("programmer fault")

        with patch("llm_ablation.chat_completion", new=fail):
            with self.assertRaises(ValueError):
                _completion(self.entry, "alias", "http://127.0.0.1:8087", 5)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.rows = [row("a", [message(False, "Бюджет 50000, готов за 45000")])]
        self.candidates = extract_candidates(self.rows[0]["messages"])

    def test_valid_items_echo_source_coordinates(self):
        raw = raw_for(self.rows[0], {0: ["budget"], 1: ["bid"]})
        items = validate_items(raw, self.rows[0], self.candidates)
        self.assertEqual([item["candidate_id"] for item in items], ["c0", "c1"])
        self.assertEqual(items[0]["tags"], ["budget"])
        self.assertEqual(items[1]["end"], self.candidates[1].end)

    def test_missing_duplicate_unknown_and_wrong_coordinates_fail(self):
        raw = json.loads(raw_for(self.rows[0], {0: ["budget"]}))
        raw["items"].pop()
        with self.assertRaises(AnnotationError) as missing:
            validate_items(json.dumps(raw), self.rows[0], self.candidates)
        self.assertEqual(missing.exception.reason, "schema")
        raw = json.loads(raw_for(self.rows[0]))
        raw["items"][1]["candidate_id"] = "c0"
        with self.assertRaises(AnnotationError) as duplicate:
            validate_items(json.dumps(raw), self.rows[0], self.candidates)
        self.assertEqual(duplicate.exception.reason, "schema")
        raw = json.loads(raw_for(self.rows[0]))
        raw["items"][0]["tags"] = ["unknown"]
        with self.assertRaises(AnnotationError) as unknown:
            validate_items(json.dumps(raw), self.rows[0], self.candidates)
        self.assertEqual(unknown.exception.reason, "schema")
        raw = json.loads(raw_for(self.rows[0]))
        raw["items"][0]["start"] += 1
        with self.assertRaises(AnnotationError) as binding:
            validate_items(json.dumps(raw), self.rows[0], self.candidates)
        self.assertEqual(binding.exception.reason, "binding")

    def test_bool_as_int_and_unknown_fields_fail(self):
        raw = json.loads(raw_for(self.rows[0]))
        raw["items"][0]["message"] = True
        with self.assertRaises(AnnotationError):
            validate_items(json.dumps(raw), self.rows[0], self.candidates)
        raw = json.loads(raw_for(self.rows[0]))
        raw["items"][0]["extra"] = 1
        with self.assertRaises(AnnotationError):
            validate_items(json.dumps(raw), self.rows[0], self.candidates)

    def test_duplicate_tags_are_rejected_by_client_validator(self):
        raw = json.loads(raw_for(self.rows[0]))
        raw["items"][0]["tags"] = ["budget", "budget"]
        with self.assertRaises(AnnotationError) as duplicate:
            validate_items(json.dumps(raw), self.rows[0], self.candidates)
        self.assertEqual(duplicate.exception.reason, "schema")

    def test_completion_keeps_reasoning_out_of_record(self):
        record = completion_record(
            prepare_entries(self.rows)[0],
            response(self.rows[0], reasoning="SECRET-THOUGHT"))
        self.assertEqual(record["status"], "skip")
        self.assertEqual(record["skip_reason"], "unexpected_reasoning")
        self.assertIsNone(record["raw"])
        self.assertNotIn("SECRET-THOUGHT", json.dumps(record))
        self.assertIsNotNone(record["reasoning_sha256"])

    def test_raw_is_stored_only_for_valid_output(self):
        entry = prepare_entries(self.rows)[0]
        good = completion_record(entry, response(self.rows[0]))
        self.assertEqual(good["status"], "ok")
        self.assertIsInstance(good["raw"], str)
        bad = completion_record(entry, {
            "content": "not json", "reasoning": None, "finish_reason": "stop",
            "usage": None,
        })
        self.assertEqual(bad["status"], "skip")
        self.assertIsNone(bad["raw"])
        self.assertIsNotNone(bad["content_sha256"])


class OutputTests(unittest.TestCase):
    def test_prepare_output_is_exclusive(self):
        with tempfile.TemporaryDirectory() as folder:
            prepare_output(folder)
            (Path(folder) / "gen_plan.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                prepare_output(folder)

    def test_run_annotations_writes_all_rows_and_flushes(self):
        rows = [
            row("a", [message(False, "Бюджет 50000")]),
            row("b", [message(False, "Сколько стоит?")]),
        ]
        entries = prepare_entries(rows)
        for entry in entries:
            if entry["error"] is None:
                entry["prompt_sha256"] = "p"
                entry["prompt_tokens"] = 1

        def fake(*args, **kwargs):
            return response(rows[0])

        with tempfile.TemporaryDirectory() as folder:
            prepare_output(folder)
            with patch("llm_rewriting._completion", new=fake):
                records = run_annotations(
                    entries, folder, "alias", "http://127.0.0.1:8087", 1, 5)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[1]["skip_reason"], "no_candidates")

    def test_report_and_generation_state_guard(self):
        rows = [row("a", [message(False, "Бюджет 50000")])]

        def fake(*args, **kwargs):
            return response(rows[0])

        with tempfile.TemporaryDirectory() as folder:
            prepare_output(folder)
            entries = prepare_entries(rows)
            entry = entries[0]
            entry["prompt_sha256"] = "p"
            entry["prompt_tokens"] = 1
            with patch("llm_rewriting._completion", new=fake):
                records = run_annotations(
                    entries, folder, "alias", "http://127.0.0.1:8087", 1, 5)
            report = build_report(records)
        self.assertEqual(report["annotated"], 1)
        self.assertEqual(report["skipped"], 0)
        state = {"source_sha256": {}, "data_sha256": {},
                 "runtime_manifest": {"actual": {}}, "runtime_manifest_sha256": "x"}
        with patch("llm_rewriting.verify_runtime_unchanged"):
            with patch("llm_rewriting.source_hashes", return_value={}):
                with patch("llm_rewriting.data_hashes", return_value={}):
                    check_generation_state(state)


class LoadAnnotationsTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            row("a", [message(False, "Бюджет 50000, готов за 45000")]),
            row("b", [message(False, "Сколько стоит?")]),
            row("c", [message(False, "Предлагаю 70000")]),
            row("d", [message(False, ", ".join(str(1000 + i) for i in range(20)))]),
        ]
        self.data = patch(
            "llm_rewriting.data_hashes", return_value={"train.csv": "x", "val.csv": "y"})
        self.data.start()
        self.addCleanup(self.data.stop)
        self.folder = tempfile.TemporaryDirectory()
        generation(self.folder.name, self.rows, tags={
            "a": {0: ["budget"], 1: ["bid"]}, "c": {0: []},
        })

    def tearDown(self):
        self.folder.cleanup()

    def test_loads_all_rows_and_distinguishes_neutral_from_skip(self):
        annotations = load_annotations(self.folder.name, self.rows)
        self.assertEqual(set(annotations), {"a", "c"})
        self.assertEqual(annotations["a"]["tags"]["c0"], ("budget",))
        self.assertEqual(annotations["a"]["tags"]["c1"], ("bid",))
        self.assertEqual(annotations["c"]["tags"]["c0"], ())
        self.assertNotIn("b", annotations)

    def test_order_is_flexible_and_coverage_is_exact(self):
        annotations = load_annotations(self.folder.name, self.rows)
        self.assertEqual(len(annotations), 2)
        with self.assertRaises(ValueError):
            load_annotations(self.folder.name, self.rows[:-1])

    def test_tampered_raw_or_items_are_rejected(self):
        path = Path(self.folder.name) / "annotations.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines]
        for record in records:
            if record["status"] == "ok":
                record["items"][0]["tags"] = ["refusal"]
                break
        with open(path, "w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        report_path = Path(self.folder.name) / "generation_report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["annotations_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        report_path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_annotations(self.folder.name, self.rows)

    def test_missing_or_tampered_report_hash_is_rejected(self):
        report_path = Path(self.folder.name) / "generation_report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["plan_sha256"] = "0" * 64
        report_path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_annotations(self.folder.name, self.rows)

    def test_successful_truncated_annotation_is_rejected(self):
        path = Path(self.folder.name) / "annotations.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for record in records:
            if record["status"] == "ok":
                record["finish_reason"] = "length"
                break
        with open(path, "w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        refresh_hashes(self.folder.name)
        with self.assertRaises(ValueError):
            load_annotations(self.folder.name, self.rows)

    def test_successful_prompt_over_budget_is_rejected(self):
        path = Path(self.folder.name) / "annotations.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for record in records:
            if record["status"] == "ok":
                record["prompt_tokens"] = 6145
                break
        with open(path, "w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        refresh_hashes(self.folder.name)
        with self.assertRaises(ValueError):
            load_annotations(self.folder.name, self.rows)

    def test_plan_missing_integer_count_is_rejected(self):
        plan_path = Path(self.folder.name) / "gen_plan.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        for plan_row in plan["rows"]:
            if plan_row["status"] == "pending":
                plan_row["candidate_count"] = None
                break
        plan_path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
        refresh_hashes(self.folder.name)
        with self.assertRaises(ValueError):
            load_annotations(self.folder.name, self.rows)


class LLMRewriteTokenizedTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = FakeTokenizer()

    def annotations(self, row_data, tags):
        return {row_data["chat_id"]: {
            "source_sha256": source_sha256(row_data),
            "tags": {f"c{index}": tuple(value) for index, value in tags.items()},
        }}

    def test_valid_neutral_matches_deterministic_no_cue_suffix(self):
        rows = [row("a", [message(False, "12345")])]
        annotations = self.annotations(rows[0], {0: []})
        data = LLMRewriteTokenized(rows, self.tokenizer, annotations)
        metadata = data.rewrite_metadata[0]
        self.assertEqual(metadata["annotation_source"], "llm")
        self.assertIsNone(metadata["reason"])
        self.assertEqual(metadata["cues"], [])
        self.assertIn("нет признаков", metadata["suffix"])
        self.assertIsNone(metadata["fallback"])

    def test_valid_tags_drive_same_ordered_suffix(self):
        rows = [row("a", [message(False, "Бюджет 50000, сколько?")])]
        annotations = self.annotations(rows[0], {0: ["question", "budget"]})
        data = LLMRewriteTokenized(rows, self.tokenizer, annotations)
        metadata = data.rewrite_metadata[0]
        self.assertEqual(metadata["cues"], ["budget", "question"])
        self.assertEqual(metadata["visible_cues"], ["budget", "question"])
        self.assertEqual(metadata["visible_labels"], ["бюджет", "вопрос"])
        self.assertEqual(metadata["llm_tags"], ["question", "budget"])

    def test_missing_annotation_uses_legacy_without_synthetic_suffix(self):
        rows = [row("a", [message(False, "Бюджет 50000")])]
        data = LLMRewriteTokenized(rows, self.tokenizer, {})
        metadata = data.rewrite_metadata[0]
        self.assertEqual(metadata["annotation_source"], "legacy")
        self.assertEqual(metadata["reason"], "llm_skip")
        self.assertEqual(metadata["suffix"], "")
        self.assertEqual(metadata["visible_cues"], [])
        self.assertEqual(metadata["omitted_cues"], [])
        self.assertNotIn("нет признаков", metadata["suffix"])
        self.assertEqual(metadata["candidate_id"], "c0")
        self.assertEqual(metadata["source"], "50000")

    def test_wrong_source_hash_is_invalid(self):
        rows = [row("a", [message(False, "Бюджет 50000")])]
        annotations = self.annotations(rows[0], {0: ["budget"]})
        annotations["a"]["source_sha256"] = "0" * 64
        data = LLMRewriteTokenized(rows, self.tokenizer, annotations)
        metadata = data.rewrite_metadata[0]
        self.assertEqual(metadata["reason"], "llm_invalid")
        self.assertEqual(metadata["suffix"], "")

    def test_markers_survive_both_paths(self):
        rows = [
            row("a", [message(False, "Бюджет 50000")]),
            row("b", [message(False, "Предлагаю 70000")]),
        ]
        annotations = self.annotations(rows[0], {0: ["budget"]})
        data = LLMRewriteTokenized(rows, self.tokenizer, annotations)
        for feature in data.features:
            self.assertEqual(feature["input_ids"].count(data._open_id), 1)
            self.assertEqual(feature["input_ids"].count(data._close_id), 1)


if __name__ == "__main__":
    unittest.main()
