import copy
import hashlib
import io
import json
import os
import tempfile
from contextlib import redirect_stderr
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlparse

import llm_pilot as pilot


def message(text, side=False):
    return {"side": side, "text": text}


def row(chat_id, group, vertical="Goods", target="NONE", text="За 10 тысяч"):
    return {
        "chat_id": chat_id, "group": group, "vertical": vertical, "target": target,
        "messages": [message(text)],
    }


def records(rows):
    return [
        {"chat_id": item["chat_id"], "group": item["group"],
         "vertical": item["vertical"], "target": item["target"]}
        for item in rows
    ]


class SelectionTests(unittest.TestCase):
    def make_rows(self, per_vertical=130):
        result = []
        for vertical in pilot.VERTICALS:
            for index in range(per_vertical):
                result.append(row(f"{vertical}-{index}", f"{vertical}-group-{index}", vertical))
        return result

    def test_deterministic_target_independent_and_balanced(self):
        rows = self.make_rows()
        first = pilot.select_sample(rows)
        changed = copy.deepcopy(rows)
        for item in changed:
            item["target"] = "999999"
        second = pilot.select_sample(changed)
        self.assertEqual([item["chat_id"] for item in first],
                         [item["chat_id"] for item in second])
        counts = {vertical: sum(item["vertical"] == vertical for item in first)
                  for vertical in pilot.VERTICALS}
        self.assertEqual(counts, {vertical: 128 for vertical in pilot.VERTICALS})
        self.assertEqual(len({item["group"] for item in first}), 512)
        self.assertEqual(len({item["chat_id"] for item in first}), 512)

    def test_representative_group_uses_lowest_chat_id(self):
        rows = [row("b", "same"), row("a", "same"), row("c", "other")]
        chosen = {item["group"]: item for item in pilot.representative_rows(rows)}
        self.assertEqual(chosen["same"]["chat_id"], "a")

    def test_insufficient_category_rejected(self):
        rows = [row(f"{vertical}-0", f"{vertical}-g", vertical) for vertical in pilot.VERTICALS]
        with self.assertRaises(ValueError):
            pilot.select_sample(rows)


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.raw = [
            row("b", "gb", "Services", "NONE"), row("a", "ga", "Goods", "10"),
        ]
        self.oof = records([self.raw[1], self.raw[0]])

    def test_raw_order_can_differ_and_mapping_uses_oof_order(self):
        mapping = pilot.verify_alignment(self.raw, self.oof, self.oof, self.oof)
        self.assertEqual(mapping, {"a": 0, "b": 1})
        baseline = ["base-a", "base-b"]
        indexes = [mapping[item["chat_id"]] for item in self.raw]
        self.assertEqual([baseline[index] for index in indexes], ["base-b", "base-a"])

    def test_reference_order_must_be_shared(self):
        encoder = records([self.raw[0], self.raw[1]])
        with self.assertRaises(ValueError):
            pilot.verify_alignment(self.raw, self.oof, encoder, self.oof)

    def test_metadata_mismatch_fails_before_inference(self):
        bad = records(self.raw)
        bad[1]["target"] = "10"
        with self.assertRaises(ValueError):
            pilot.verify_alignment(self.raw, self.oof, bad, self.oof)

    def test_duplicate_or_missing_chat_id_rejected(self):
        duplicate = records(self.raw) + records(self.raw[:1])
        with self.assertRaises(ValueError):
            pilot.verify_alignment(self.raw, duplicate, duplicate, duplicate)
        missing = records(self.raw)[:1]
        with self.assertRaises(ValueError):
            pilot.verify_alignment(self.raw, missing, missing, missing)
        with self.assertRaises(ValueError):
            pilot.verify_alignment(self.raw + self.raw[:1], self.oof, self.oof, self.oof)


class RoutingTests(unittest.TestCase):
    def test_services_and_disagreement(self):
        rows = [
            row("a", "ga", "Services"), row("b", "gb", "Goods"), row("c", "gc", "Transport"),
        ]
        sparse = ["10", "10", "10"]
        neural = ["10", "10", "20"]
        self.assertEqual(pilot.route_flags(rows, sparse, neural), [True, False, True])

    def test_composition_uses_baseline_off_route_or_invalid(self):
        baseline = ["NONE", "10", "20"]
        route = [True, True, False]
        llm = [
            {"valid": True, "text": "12"},
            {"valid": False, "text": None},
            {"valid": True, "text": "30"},
        ]
        primary, diagnostic = pilot.compose(baseline, route, llm)
        self.assertEqual(primary, ["12", "10", "20"])
        self.assertEqual(diagnostic, ["12", "10", "30"])

    def test_outcome_counts_exact_text_and_none(self):
        rows = [row(str(i), f"g{i}", "Goods", target)
                for i, target in enumerate(("10", "NONE", "20", "30", "NONE"))]
        baseline = ["10", "10", "NONE", "30", "NONE"]
        candidate = ["11", "10", "20", "30", "NONE"]
        counts = pilot.outcome_counts(rows, baseline, candidate)
        self.assertEqual(counts["corrected"], 1)
        self.assertEqual(counts["broken"], 1)
        self.assertEqual(counts["unchanged_correct"], 2)
        self.assertEqual(counts["unchanged_wrong"], 1)
        self.assertEqual(counts["none_to_none"], 1)
        self.assertEqual(counts["baseline_none"], 2)
        self.assertEqual(counts["candidate_none"], 1)


class RequestTests(unittest.TestCase):
    def test_candidate_limit_is_skipped_not_truncated(self):
        many = [message(f"{10 + index}") for index in range(pilot.CANDIDATE_LIMIT + 1)]
        rows = [row("a", "ga"), {"chat_id": "b", "group": "gb", "vertical": "Goods",
                                 "target": "NONE", "messages": many}]
        entries = pilot.prepare_requests(rows)
        self.assertIsNone(entries[0]["error"])
        self.assertEqual(entries[0]["candidate_count"], 3)
        self.assertEqual(entries[1]["error"], "candidate_limit")
        self.assertNotIn("target", entries[0])
        self.assertNotIn("target", entries[1])

    def test_prompt_budget_skips_without_mutating_messages(self):
        rows = [row("a", "ga"), row("b", "gb")]
        entries = pilot.prepare_requests(rows)
        before = copy.deepcopy(entries)
        bounded = pilot.apply_token_budget(entries, {"a": 4096, "b": 4097})
        self.assertIsNone(bounded[0]["error"])
        self.assertEqual(bounded[0]["prompt_tokens"], 4096)
        self.assertEqual(bounded[1]["error"], "prompt_too_long")
        self.assertEqual(entries, before)
        self.assertEqual(bounded[0]["messages"], before[0]["messages"])

    def test_collect_parses_and_validates_raw_responses(self):
        rows = [row("a", "ga", text="За 10 тысяч"), row("b", "gb")]
        entries = pilot.apply_token_budget(
            pilot.prepare_requests(rows), {"a": 20, "b": 20}
        )
        responses = {
            "a": '{"kind":"offer","candidate_id":"c1","message":0}',
            "b": '{"kind":"none","candidate_id":"NONE","message":null}',
        }
        collected = pilot.collect_llm_records(entries, responses)
        self.assertTrue(collected[0]["valid"])
        self.assertEqual(collected[0]["text"], "10 тысяч")
        self.assertEqual(collected[0]["kind"], "offer")
        self.assertTrue(collected[1]["valid"])
        self.assertEqual(collected[1]["text"], "NONE")

    def test_no_candidate_dialogue_is_declared_skip(self):
        rows = [row("a", "ga", text="Сколько стоит?")]
        entries = pilot.prepare_requests(rows)
        self.assertEqual(entries[0]["candidate_count"], 0)
        self.assertEqual(entries[0]["error"], "no_candidates")
        self.assertEqual(pilot.decision_schema(entries[0])["properties"]["candidate_id"]["enum"],
                         ["NONE"])
        bounded = pilot.apply_token_budget(entries, {"a": 10})
        self.assertEqual(bounded[0]["error"], "no_candidates")
        collected = pilot.collect_llm_records(
            bounded, {"a": '{"kind":"none","candidate_id":"NONE","message":null}'}
        )
        self.assertFalse(collected[0]["valid"])
        self.assertEqual(collected[0]["error"], "no_candidates")
        coverage = pilot.coverage(bounded, collected)
        self.assertEqual(coverage["no_candidates"], 1)
        self.assertEqual(coverage["skip_rate"], 1.0)

    def test_invalid_or_missing_response_falls_back_to_baseline(self):
        rows = [row("a", "ga"), row("b", "gb")]
        entries = pilot.apply_token_budget(
            pilot.prepare_requests(rows), {"a": 20, "b": 20}
        )
        collected = pilot.collect_llm_records(entries, {"a": "not json"})
        self.assertFalse(collected[0]["valid"])
        self.assertEqual(collected[0]["error"], "invalid json")
        self.assertFalse(collected[1]["valid"])
        self.assertEqual(collected[1]["error"], "missing_response")
        primary, diagnostic = pilot.compose(
            ["base-a", "base-b"], [True, True],
            [{"valid": item["valid"], "text": item["text"]} for item in collected],
        )
        self.assertEqual(primary, ["base-a", "base-b"])
        self.assertEqual(diagnostic, ["base-a", "base-b"])


class CoverageTests(unittest.TestCase):
    def test_declared_skips_are_separate_from_model_invalid(self):
        skipped = [row(f"skip-{index}", f"sg-{index}", text="Сколько стоит?")
                   for index in range(201)]
        attempted = [row(f"ok-{index}", f"og-{index}", text="За 10 тысяч")
                     for index in range(311)]
        entries = pilot.prepare_requests(skipped + attempted)
        counts = {f"ok-{index}": 10 for index in range(311)}
        bounded = pilot.apply_token_budget(entries, counts)
        responses = {
            f"ok-{index}": (
                '{"kind":"offer","candidate_id":"c9","message":0}' if index < 19 else
                '{"kind":"offer","candidate_id":"c1","message":0}'
            )
            for index in range(311)
        }
        records = pilot.collect_llm_records(bounded, responses)
        result = pilot.coverage(bounded, records)
        self.assertEqual(result["rows"], 512)
        self.assertEqual(result["declared_skips"], 201)
        self.assertEqual(result["attempted"], 311)
        self.assertEqual(result["generated_count"], 311)
        self.assertEqual(result["invalid_responses"], 19)
        self.assertAlmostEqual(result["invalid_rate"], 19 / 311)
        self.assertAlmostEqual(result["source_invalid_rate"], 19 / 311)
        self.assertEqual(result["binding_invalid"], 19)
        self.assertEqual(result["json_syntax_invalid"], 0)
        self.assertEqual(result["invalid_total"], 220)
        self.assertAlmostEqual(result["skip_rate"], 201 / 512)


class PlanTests(unittest.TestCase):
    def test_plan_has_no_target_or_label_fields(self):
        rows = [row("a", "ga", target="98765"), row("b", "gb", "Services", target="NONE")]
        entries = pilot.prepare_requests(rows)
        sample = pilot.plan_sample(entries, [True, False])
        plan = pilot.build_plan(sample, {"macro_f1": 0.1}, {"x": "y"}, {"r": "s"}, {"d": "h"})
        text = json.dumps(plan, ensure_ascii=False)
        self.assertNotIn("98765", text)
        self.assertNotIn('"target"', text)
        self.assertEqual(plan["sample"]["rows"], 2)
        self.assertEqual(plan["runtime"]["model"]["repo"],
                         "google/gemma-4-E2B-it-qat-q4_0-gguf")
        self.assertEqual(plan["runtime"]["backend"], "llama.cpp-docker")

    def test_exclusive_plan_and_started_output_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            pilot.guard_output(output)
            pilot.create_plan(output / "plan.json", {"version": "x"})
            with self.assertRaises(FileExistsError):
                pilot.create_plan(output / "plan.json", {"version": "y"})
            with self.assertRaises(FileExistsError):
                pilot.guard_output(output)
            (output / "inference.jsonl").write_text("", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                pilot.guard_output(output)

    def test_runtime_manifest_is_required(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                pilot.main([])

    def test_runtime_manifest_checks_actual_gguf_and_download_manifest(self):
        data = b"tiny-gguf"
        sha = hashlib.sha256(data).hexdigest()
        tiny = {
            "repo": "test/repo", "revision": "rev", "file": "tiny.gguf",
            "bytes": len(data), "sha256": sha, "alias": "adsb-extractor",
            "license": "test",
        }
        image = {"digest": "sha256:" + "1" * 64, "revision": "rev"}
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder, "tiny.gguf")
            model.write_bytes(data)
            download = Path(folder, "download_manifest.json")
            download.write_text(json.dumps({
                "repo": tiny["repo"], "revision": tiny["revision"],
                "files": [{"name": tiny["file"], "size": len(data), "sha256": sha}],
            }), encoding="utf-8")
            key = Path(folder, "server_api_key.txt")
            key.write_text("test-key", encoding="utf-8")
            manifest = {
                "image_digest": image["digest"], "container_id": "abc",
                "model_path": str(model), "model_sha256": sha,
                "endpoint": "http://127.0.0.1:8087", "model_alias": "adsb-extractor",
                "ctx_size": 32768, "parallel": 4, "reasoning": "off",
                "download_manifest_path": str(download), "api_key_file": str(key),
            }
            path = Path(folder, "runtime_manifest.json")
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with patch.dict(pilot.IMAGE_PIN, image, clear=True):
                loaded = pilot.load_runtime_manifest(path, tiny)
                actual = loaded["actual"]
                self.assertEqual(actual["model_sha256"], sha)
                self.assertEqual(actual["model_bytes"], len(data))
                self.assertIn("runtime_manifest_sha256", actual)
                self.assertIn("download_manifest_sha256", actual)
                qwen_tiny = dict(tiny)
                qwen_tiny["alias"] = "adsb-qwen-extractor"
                qwen_manifest = dict(manifest)
                qwen_manifest["model_alias"] = "adsb-qwen-extractor"
                path.write_text(json.dumps(qwen_manifest), encoding="utf-8")
                self.assertEqual(
                    pilot.load_runtime_manifest(path, qwen_tiny)["model_alias"],
                    "adsb-qwen-extractor",
                )
                with self.assertRaises(ValueError):
                    pilot.load_runtime_manifest(path, tiny)
                path.write_text(json.dumps(manifest), encoding="utf-8")
                pilot.verify_runtime_unchanged(actual)
                wrong = dict(tiny)
                wrong["file"] = "other.gguf"
                with self.assertRaises(ValueError):
                    pilot.load_runtime_manifest(path, wrong)
                model.write_bytes(b"tiny-gguF")
                with self.assertRaises(ValueError):
                    pilot.verify_runtime_unchanged(actual)

    def test_runtime_manifest_rejects_recorded_or_manifest_mismatch(self):
        data = b"tiny-gguf"
        sha = hashlib.sha256(data).hexdigest()
        tiny = {
            "repo": "test/repo", "revision": "rev", "file": "tiny.gguf",
            "bytes": len(data), "sha256": sha, "alias": "adsb-extractor",
            "license": "test",
        }
        image = {"digest": "sha256:" + "1" * 64, "revision": "rev"}
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder, "tiny.gguf")
            model.write_bytes(data)
            download = Path(folder, "download_manifest.json")
            download.write_text(json.dumps({
                "repo": tiny["repo"], "revision": tiny["revision"],
                "files": [{"name": tiny["file"], "size": len(data), "sha256": sha}],
            }), encoding="utf-8")
            key = Path(folder, "server_api_key.txt")
            key.write_text("test-key", encoding="utf-8")
            manifest = {
                "image_digest": image["digest"], "container_id": "abc",
                "model_path": str(model), "model_sha256": sha,
                "endpoint": "http://127.0.0.1:8087", "model_alias": "adsb-extractor",
                "ctx_size": 32768, "parallel": 4, "reasoning": "off",
                "download_manifest_path": str(download), "api_key_file": str(key),
            }
            path = Path(folder, "runtime_manifest.json")
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with patch.dict(pilot.IMAGE_PIN, image, clear=True):
                for key, value in (
                    ("endpoint", "http://example.com:8087"),
                    ("model_sha256", "0" * 64),
                    ("ctx_size", 16384),
                    ("reasoning", "on"),
                ):
                    broken = dict(manifest)
                    broken[key] = value
                    path.write_text(json.dumps(broken), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        pilot.load_runtime_manifest(path, tiny)
                path.write_text(json.dumps(manifest), encoding="utf-8")
                download.write_text(json.dumps({
                    "repo": "other/repo", "revision": tiny["revision"],
                    "files": [{"name": tiny["file"], "size": len(data), "sha256": sha}],
                }), encoding="utf-8")
                with self.assertRaises(ValueError):
                    pilot.load_runtime_manifest(path, tiny)


class ModelChoiceTests(unittest.TestCase):
    def test_fixed_pins_and_choice_names(self):
        self.assertIs(pilot.select_model("gemma"), pilot.MODEL_PIN)
        self.assertIs(pilot.select_model("qwen"), pilot.QWEN_MODEL_PIN)
        self.assertEqual(pilot.QWEN_MODEL_PIN["repo"], "ggml-org/Qwen3.5-4B-GGUF")
        self.assertEqual(pilot.QWEN_MODEL_PIN["revision"],
                         "8d43d974efc48399cb58957ad49c8b26bf5a109c")
        self.assertEqual(pilot.QWEN_MODEL_PIN["file"], "Qwen3.5-4B-Q4_K_M.gguf")
        self.assertEqual(pilot.QWEN_MODEL_PIN["bytes"], 3032091584)
        self.assertEqual(pilot.QWEN_MODEL_PIN["sha256"],
                         "217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14")
        self.assertEqual(pilot.MODEL_PIN["alias"], "adsb-extractor")
        self.assertEqual(pilot.QWEN_MODEL_PIN["alias"], "adsb-qwen-extractor")
        self.assertNotEqual(pilot.MODEL_PIN["alias"], pilot.QWEN_MODEL_PIN["alias"])
        with self.assertRaises(ValueError):
            pilot.select_model("other")

    def test_plan_runtime_uses_chosen_model_without_mutating_default(self):
        qwen = pilot.select_model("qwen")
        runtime = pilot.plan_runtime(qwen)
        self.assertEqual(runtime["model"], qwen)
        self.assertEqual(runtime["image"], pilot.IMAGE_PIN)
        self.assertEqual(runtime["backend"], "llama.cpp-docker")
        self.assertEqual(pilot.RUNTIME["model"], pilot.MODEL_PIN)
        plan = pilot.build_plan(
            {"sample": [], "rows": 0}, {"macro_f1": 0.0}, {}, {}, {}, runtime=runtime
        )
        self.assertEqual(plan["runtime"]["model"]["repo"], qwen["repo"])


class RuntimeTests(unittest.TestCase):
    def test_base_url_must_be_local_http_8087(self):
        for value in (
            "http://example.com:8087", "https://127.0.0.1:8087",
            "http://127.0.0.1:9999", "http://10.0.0.1:8087",
            "http://127.0.0.1:8087/api",
        ):
            with self.assertRaises(ValueError):
                pilot.endpoint(value, "/tokenize")
        self.assertEqual(pilot.endpoint("http://127.0.0.1:8087", "/tokenize"),
                         "http://127.0.0.1:8087/tokenize")
        self.assertEqual(pilot.endpoint("http://localhost:8087/", "/tokenize"),
                         "http://localhost:8087/tokenize")

    def test_dynamic_schema_pool(self):
        entries = pilot.prepare_requests([row("a", "ga", text="За 10 тысяч и 12 тысяч")])
        schema = pilot.decision_schema(entries[0])
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(schema["required"], ["kind", "candidate_id", "message"])
        self.assertEqual(schema["properties"]["kind"]["enum"],
                         ["offer", "budget", "accepted", "none"])
        self.assertEqual(schema["properties"]["candidate_id"]["enum"],
                         ["c0", "c1", "c2", "c3", "c4", "c5", "NONE"])
        self.assertEqual(schema["properties"]["message"]["enum"], [0, None])

    def test_apply_template_tokenize_completion_payload_and_records(self):
        calls = []

        def fake(url, payload, timeout=None):
            calls.append((url, payload))
            path = urlparse(url).path
            if path == "/apply-template":
                return {"prompt": "PROMPT"}
            if path == "/tokenize":
                return {"tokens": [1, 2, 3]}
            if path == "/v1/chat/completions":
                return {
                    "choices": [{"message": {"content":
                                             '{"kind":"offer","candidate_id":"c1","message":0}'}}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 5},
                }
            raise AssertionError(path)

        entries = pilot.prepare_requests([row("a", "ga", text="За 10 тысяч")])
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(pilot, "_post_json", new=fake):
                bounded = pilot.tokenize_entries(entries)
                records = pilot.run_completions(bounded, output=folder)
            self.assertEqual(bounded[0]["prompt_tokens"], 3)
            self.assertEqual(bounded[0]["prompt_token_ids"], [1, 2, 3])
            self.assertTrue(records[0]["valid"])
            self.assertEqual(records[0]["text"], "10 тысяч")
            self.assertEqual(records[0]["generated_tokens"], 5)
            self.assertEqual(records[0]["usage"]["prompt_tokens"], 3)
            self.assertEqual(Path(folder, "inference.jsonl").read_text(encoding="utf-8").count("\n"), 1)
        by_path = {urlparse(url).path: payload for url, payload in calls}
        self.assertEqual(by_path["/apply-template"]["messages"], entries[0]["messages"])
        self.assertEqual(by_path["/tokenize"],
                         {"content": "PROMPT", "add_special": True, "parse_special": True})
        completion = by_path["/v1/chat/completions"]
        self.assertEqual(completion["model"], "adsb-extractor")
        self.assertEqual(completion["messages"], entries[0]["messages"])
        self.assertEqual(completion["temperature"], 0)
        self.assertEqual(completion["max_tokens"], 96)
        self.assertEqual(completion["seed"], 2841)
        self.assertFalse(completion["stream"])
        self.assertEqual(completion["reasoning_effort"], "none")
        self.assertEqual(completion["response_format"]["type"], "json_object")
        self.assertEqual(completion["response_format"]["schema"],
                         pilot.decision_schema(entries[0]))

    def test_oversize_prompt_skips_completion(self):
        calls = []

        def fake(url, payload, timeout=None):
            path = urlparse(url).path
            calls.append(path)
            if path == "/apply-template":
                return {"prompt": "PROMPT"}
            if path == "/tokenize":
                return {"tokens": list(range(pilot.MAX_PROMPT_TOKENS + 1))}
            raise AssertionError(path)

        entries = pilot.prepare_requests([row("a", "ga")])
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(pilot, "_post_json", new=fake):
                bounded = pilot.tokenize_entries(entries)
                records = pilot.run_completions(bounded, output=folder)
        self.assertEqual(bounded[0]["error"], "prompt_too_long")
        self.assertFalse(records[0]["valid"])
        self.assertNotIn("/v1/chat/completions", calls)

    def test_transport_error_aborts(self):
        def failing(url, payload, timeout=None):
            raise RuntimeError("transport down")

        entries = pilot.prepare_requests([row("a", "ga")])
        with patch.object(pilot, "_post_json", new=failing):
            with self.assertRaises(RuntimeError):
                pilot.tokenize_entries(entries)
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(pilot, "_post_json", new=failing):
                with self.assertRaises(RuntimeError):
                    pilot.run_completions(entries, output=folder)

    def test_transport_error_stops_queue_at_window(self):
        entries = pilot.prepare_requests([
            row(f"row-{index}", f"group-{index}") for index in range(20)
        ])
        token_calls = []

        def failing(url, payload, timeout=None):
            token_calls.append(url)
            raise RuntimeError("transport down")

        with patch.object(pilot, "_post_json", new=failing):
            with self.assertRaises(RuntimeError):
                pilot.tokenize_entries(entries, workers=4)
        self.assertLessEqual(len(token_calls), 4)

        completion_calls = []

        def failing_completion(*args, **kwargs):
            completion_calls.append(1)
            raise RuntimeError("transport down")

        with tempfile.TemporaryDirectory() as folder:
            with patch.object(pilot, "chat_completion", new=failing_completion):
                with self.assertRaises(RuntimeError):
                    pilot.run_completions(entries, output=folder, workers=4)
        self.assertLessEqual(len(completion_calls), 4)

    def test_model_alias_handshake(self):
        seen = []

        def fake(url, timeout=None):
            seen.append(url)
            return {"data": [{"id": "adsb-extractor"}]}

        with patch.object(pilot, "_get_json", new=fake):
            self.assertEqual(pilot.verify_model_alias(), ["adsb-extractor"])
        self.assertEqual(seen, ["http://127.0.0.1:8087/v1/models"])
        with patch.object(pilot, "_get_json", new=lambda url, timeout=None: {"data": []}):
            with self.assertRaises(RuntimeError):
                pilot.verify_model_alias()
        with patch.object(pilot, "_get_json", new=lambda url, timeout=None: {
            "data": [{"id": "adsb-extractor"}]
        }):
            with self.assertRaises(RuntimeError):
                pilot.verify_model_alias(alias="adsb-qwen-extractor")
        with patch.object(pilot, "_get_json", new=lambda url, timeout=None: {
            "data": [{"id": "adsb-qwen-extractor"}]
        }):
            self.assertEqual(pilot.verify_model_alias(alias="adsb-qwen-extractor"),
                             ["adsb-qwen-extractor"])

    def test_all_http_requests_use_bearer_key_from_env_file(self):
        captured = []

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b"{}"

        def fake_urlopen(request, timeout=None):
            captured.append(dict(request.headers))
            return Response()

        with tempfile.TemporaryDirectory() as folder:
            key = Path(folder, "server_api_key.txt")
            key.write_text("secret-key", encoding="utf-8")
            with patch.dict(os.environ, {"ADSB_LLM_API_KEY_FILE": str(key)}):
                with patch.object(pilot.urllib.request, "urlopen", new=fake_urlopen):
                    pilot._post_json("http://127.0.0.1:8087/tokenize", {"x": 1})
                    pilot._get_json("http://127.0.0.1:8087/v1/models")
        self.assertEqual(len(captured), 2)
        self.assertEqual(captured[0]["Authorization"], "Bearer secret-key")
        self.assertEqual(captured[1]["Authorization"], "Bearer secret-key")
        self.assertNotIn("secret-key", json.dumps(captured[0]).replace("Bearer secret-key", ""))

    def test_missing_or_empty_key_file_aborts_before_http(self):
        with patch.dict(os.environ, {"ADSB_LLM_API_KEY_FILE": ""}):
            with self.assertRaises(RuntimeError):
                pilot._post_json("http://127.0.0.1:8087/tokenize", {"x": 1})
        with tempfile.TemporaryDirectory() as folder:
            key = Path(folder, "empty.txt")
            key.write_text("", encoding="utf-8")
            with patch.dict(os.environ, {"ADSB_LLM_API_KEY_FILE": str(key)}):
                with self.assertRaises(RuntimeError):
                    pilot._post_json("http://127.0.0.1:8087/tokenize", {"x": 1})


if __name__ == "__main__":
    unittest.main()
