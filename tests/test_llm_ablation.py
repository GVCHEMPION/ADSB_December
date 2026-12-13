import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlparse

from baseline import VERTICALS

import llm_ablation as ablation
import llm_pilot as pilot
import fewshot


def message(text, side=False):
    return {"side": side, "text": text}


def row(chat_id, group, vertical="Goods", target="NONE", text="Сколько стоит 5000?"):
    return {
        "chat_id": chat_id, "group": group, "vertical": vertical,
        "target": target, "messages": [message(text)],
    }


def positive(chat_id, group, vertical="Goods"):
    return row(chat_id, group, vertical, "10 тысяч", "За 10 тысяч")


def negative(chat_id, group, vertical="Goods"):
    return row(chat_id, group, vertical, "NONE", "Сколько стоит 5000?")


def universe(per_vertical=240):
    rows = []
    for vertical in VERTICALS:
        for index in range(per_vertical):
            if index % 2 == 0:
                rows.append(positive(f"{vertical}-pos-{index}", f"{vertical}-g-{index}", vertical))
            else:
                rows.append(negative(f"{vertical}-neg-{index}", f"{vertical}-g-{index}", vertical))
    return rows


class Fixture:
    rows = None
    frame = None
    banks = None
    excluded = None


def fixture():
    if Fixture.rows is None:
        Fixture.rows = universe()
        Fixture.excluded = {item["group"] for item in Fixture.rows[::11]}
        Fixture.frame = ablation.select_frame(Fixture.rows, Fixture.excluded)
        Fixture.banks = ablation.build_banks(Fixture.rows, Fixture.frame, Fixture.excluded)
    return Fixture


class FrameTests(unittest.TestCase):
    def test_frame_excludes_old_groups_and_ignores_targets(self):
        data = fixture()
        self.assertEqual(len(data.frame), 512)
        self.assertEqual(len({item["group"] for item in data.frame}), 512)
        self.assertFalse({item["group"] for item in data.frame} & data.excluded)
        counts = {vertical: sum(item["vertical"] == vertical for item in data.frame)
                  for vertical in VERTICALS}
        self.assertEqual(counts, {vertical: 128 for vertical in VERTICALS})
        changed = copy.deepcopy(data.rows)
        for item in changed:
            item["target"] = "424242"
        again = ablation.select_frame(changed, data.excluded)
        self.assertEqual([item["chat_id"] for item in again],
                         [item["chat_id"] for item in data.frame])

    def test_frozen_frame_must_match_exactly(self):
        data = fixture()
        frozen = [{"chat_id": item["chat_id"], "group": item["group"],
                   "vertical": item["vertical"]} for item in data.frame]
        ablation.verify_frame(data.frame, frozen)
        with self.assertRaises(ValueError):
            ablation.verify_frame(data.frame, frozen[:-1])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "frame.json")
            path.write_text(json.dumps({"sample": frozen}), encoding="utf-8")
            self.assertEqual(ablation.load_frozen_frame(path), frozen)


class BankIsolationTests(unittest.TestCase):
    def test_twenty_banks_and_eighty_isolated_slots(self):
        data = fixture()
        self.assertEqual(len(data.banks), fewshot.FOLDS * len(VERTICALS))
        slots = sum(len(bank["examples"]) for bank in data.banks.values())
        self.assertEqual(slots, 80)
        frame_groups = {item["group"] for item in data.frame}
        shots = set()
        for (fold, vertical), bank in data.banks.items():
            fit = {item["group"] for item in ablation.fewshot.outer_split(data.rows, fold)["fit"]}
            for example in bank["examples"]:
                shots.add(example["group"])
                self.assertIn(example["group"], fit)
                self.assertNotIn(example["group"], data.excluded)
                self.assertNotIn(example["group"], frame_groups)
        self.assertFalse(shots & frame_groups)
        ablation.fewshot.assert_isolation(data.rows, data.banks, frame_groups, data.excluded)


class SettingsTests(unittest.TestCase):
    def test_conditions_switch_independently(self):
        first = ablation.condition_settings("FS1R0")
        first["fewshot"] = "mutated"
        self.assertIs(ablation.condition_settings("FS1R0")["fewshot"], True)
        self.assertIs(ablation.condition_settings("FS0R1")["fewshot"], False)
        self.assertIs(ablation.condition_settings("FS0R1")["reasoning"], True)
        presets = {ablation.condition_settings(name)["max_new_tokens"] for name in ablation.CONDITIONS}
        self.assertEqual(presets, {1024})
        self.assertEqual(ablation.condition_settings("FS0R0")["reasoning_budget_tokens"], 0)
        self.assertEqual(ablation.condition_settings("FS1R1")["reasoning_budget_tokens"], 768)
        self.assertEqual(ablation.condition_settings("FS1R1")["max_prompt_tokens"], 6144)

    def test_reasoning_payload_omits_effort_on_and_pins_budget(self):
        on = ablation.completion_payload([], {}, "FS0R1")
        self.assertEqual(on["max_tokens"], 1024)
        self.assertEqual(on["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(on["reasoning_budget_tokens"], 768)
        self.assertNotIn("reasoning_effort", on)
        self.assertNotIn("reasoning_format", on)
        off = ablation.completion_payload([], {}, "FS0R0")
        self.assertEqual(off["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(off["reasoning_budget_tokens"], 0)
        self.assertEqual(off["reasoning_effort"], "none")
        self.assertNotIn("reasoning_format", off)
        self.assertEqual(ablation.template_payload([], "FS0R1"),
                         {"messages": [], "chat_template_kwargs": {"enable_thinking": True}})
        self.assertEqual(ablation.template_payload([], "FS0R0"),
                         {"messages": [], "chat_template_kwargs": {"enable_thinking": False},
                          "reasoning_effort": "none"})


class PreparationTests(unittest.TestCase):
    def test_fewshot_adds_demos_and_plain_matches_existing(self):
        data = fixture()
        current = row("current", "current-group", "Goods", "777777", "За 10 тысяч")
        plain = ablation.prepare_condition([current], data.banks, "FS0R0")[0]
        shotted = ablation.prepare_condition([current], data.banks, "FS1R0")[0]
        from llm_extraction import build_messages
        self.assertEqual(plain["messages"], build_messages(current))
        self.assertEqual(len(shotted["messages"]), 10)
        self.assertNotIn("777777", json.dumps(shotted["messages"], ensure_ascii=False))
        self.assertEqual(shotted["key"], "FS1R0:0")

    def test_prompt_budget_skips_without_truncating(self):
        data = fixture()
        current = data.frame[0]
        entries = ablation.prepare_condition([current], data.banks, "FS1R1")
        before = copy.deepcopy(entries[0]["messages"])
        calls = []

        def fake(url, payload, timeout=None):
            path = urlparse(url).path
            calls.append((path, payload))
            if path == "/apply-template":
                return {"prompt": "PROMPT"}
            if path == "/tokenize":
                return {"tokens": list(range(ablation.MAX_PROMPT_TOKENS + 1))}
            raise AssertionError(path)

        with patch.object(ablation, "_post_json", new=fake):
            ablation.tokenize_condition(entries, "FS1R1", "http://127.0.0.1:8087", 1)
        self.assertEqual(entries[0]["error"], "prompt_too_long")
        self.assertEqual(entries[0]["messages"], before)
        self.assertEqual(len(entries[0]["messages"]), 10)
        template = next(payload for path, payload in calls if path == "/apply-template")
        self.assertTrue(template["chat_template_kwargs"]["enable_thinking"])
        self.assertNotIn("reasoning_effort", template)

    def test_schema_pool_matches_current_candidates(self):
        data = fixture()
        entry = ablation.prepare_condition([data.frame[0]], data.banks, "FS0R0")[0]
        schema = ablation.decision_schema(entry)
        self.assertEqual(schema["properties"]["candidate_id"]["enum"],
                         entry["candidate_ids"] + ["NONE"])


class RecordTests(unittest.TestCase):
    def test_records_align_by_condition_and_index(self):
        data = fixture()
        frame = data.frame[:3]
        entries = ablation.prepare_condition(frame, data.banks, "FS0R0")
        calls = []

        def fake(url, payload, timeout=None):
            calls.append(payload)
            return {"choices": [{"message": {
                "content": '{"kind":"none","candidate_id":"NONE","message":null}'
            }}]}

        with tempfile.TemporaryDirectory() as folder:
            with patch.object(ablation, "_post_json", new=fake):
                records = ablation.run_condition(entries, "FS0R0", folder, workers=2)
        self.assertEqual(len(calls), 3)
        self.assertEqual([record["index"] for record in records], [0, 1, 2])
        self.assertEqual([record["key"] for record in records],
                         ["FS0R0:0", "FS0R0:1", "FS0R0:2"])
        self.assertEqual([record["chat_id"] for record in records],
                         [item["chat_id"] for item in frame])
        self.assertTrue(all(record["valid"] for record in records))

    def test_invalid_response_falls_back_to_baseline(self):
        data = fixture()
        frame = data.frame[:4]
        entries = ablation.prepare_condition(frame, data.banks, "FS0R0")
        baseline = [item["target"] for item in frame]
        records = [
            {"index": index, "valid": False, "text": None, "kind": None,
             "raw": None, "error_type": "json", "reasoning_char_count": 0,
             "reasoning_tokens_available": False, "reasoning_budget_hit": False,
             "generated_tokens": None, "truncated": False, "variant": "FS0R0"}
            for index in range(len(frame))
        ]
        scored, primary = ablation.score_condition(
            frame, baseline, baseline, baseline, entries, records, "FS0R0")
        self.assertEqual(primary, baseline)
        self.assertEqual(scored["coverage"]["invalid_responses"], 4)
        self.assertFalse(scored["passed_screen"])

    def test_semantic_rejection_is_decision_not_json_syntax(self):
        data = fixture()
        frame = data.frame[:2]
        entries = ablation.prepare_condition(frame, data.banks, "FS0R0")
        responses = {
            entries[0]["key"]: {
                "content": '{"kind":"offer","candidate_id":"NONE","message":null}',
                "finish_reason": "stop", "usage": {},
            },
            entries[1]["key"]: {
                "content": "{not json", "finish_reason": "stop", "usage": {},
            },
        }
        records = ablation.collect_records(entries, responses, "FS0R0")
        self.assertTrue(records[0]["json_syntax_valid"])
        self.assertEqual(records[0]["error_type"], "decision")
        self.assertFalse(records[0]["valid"])
        self.assertFalse(records[1]["json_syntax_valid"])
        self.assertEqual(records[1]["error_type"], "json")
        report = ablation.condition_coverage(entries, records)
        self.assertEqual(report["decision_invalid"], 1)
        self.assertEqual(report["json_syntax_invalid"], 1)
        self.assertEqual(report["all_model_invalid"], 2)
        self.assertEqual(report["invalid_responses"], 2)
        self.assertEqual(report["json_syntax_invalid_rate"], 1.0 / 2.0)
        self.assertEqual(report["all_model_invalid_rate"], 1.0)

    def test_source_binding_rejection_still_falls_back(self):
        data = fixture()
        frame = data.frame[:1]
        entries = ablation.prepare_condition(frame, data.banks, "FS0R0")
        response = {
            "content": '{"kind":"offer","candidate_id":"c0","message":1}',
            "finish_reason": "stop", "usage": {},
        }
        records = ablation.collect_records(entries, {entries[0]["key"]: response}, "FS0R0")
        self.assertTrue(records[0]["json_syntax_valid"])
        self.assertEqual(records[0]["error_type"], "binding")
        baseline = [item["target"] for item in frame]
        scored, primary = ablation.score_condition(
            frame, baseline, baseline, baseline, entries, records, "FS0R0")
        self.assertEqual(primary, baseline)
        self.assertEqual(scored["coverage"]["all_model_invalid"], 1)


class ReasoningTests(unittest.TestCase):
    def entry(self, condition="FS0R1"):
        data = fixture()
        current = negative("reason-row", "reason-group", "Goods")
        return ablation.prepare_condition([current], data.banks, condition)[0]

    def test_reasoning_is_separated_hashed_and_not_persisted(self):
        entry = self.entry()
        calls = []

        def fake(url, payload, timeout=None):
            calls.append(payload)
            return {
                "choices": [{
                    "message": {
                        "content": '{"kind":"none","candidate_id":"NONE","message":null}',
                        "reasoning_content": "SECRET-THOUGHT",
                    },
                    "finish_reason": "length",
                }],
                "usage": {"completion_tokens": 800,
                          "completion_tokens_details": {"reasoning_tokens": 800}},
            }

        with patch.object(ablation, "_post_json", new=fake):
            response = ablation.chat_completion(entry["messages"], {}, "FS0R1")
        self.assertEqual(len(calls), 1)
        self.assertEqual(response["reasoning"], "SECRET-THOUGHT")
        record = ablation.collect_records([entry], {entry["key"]: response}, "FS0R1")[0]
        self.assertTrue(record["valid"])
        self.assertTrue(record["final_json"])
        self.assertTrue(record["truncated"])
        self.assertTrue(record["reasoning_budget_hit"])
        self.assertEqual(record["reasoning_char_count"], len("SECRET-THOUGHT"))
        self.assertEqual(record["reasoning_token_count"], 800)
        self.assertTrue(record["reasoning_tokens_available"])
        self.assertEqual(record["reasoning_sha256"],
                         hashlib.sha256(b"SECRET-THOUGHT").hexdigest())
        self.assertNotIn("SECRET-THOUGHT", json.dumps(record, ensure_ascii=False))

    def test_content_is_not_salvaged_from_reasoning(self):
        entry = self.entry()
        response = {
            "content": None, "reasoning": '{"kind":"none","candidate_id":"NONE","message":null}',
            "finish_reason": "length", "usage": {"completion_tokens": 100},
        }
        record = ablation.collect_records([entry], {entry["key"]: response}, "FS0R1")[0]
        self.assertFalse(record["valid"])
        self.assertFalse(record["final_json"])
        self.assertEqual(record["error_type"], "missing_response")
        self.assertFalse(record["reasoning_tokens_available"])

    def test_reasoning_tokens_absent_is_explicit(self):
        entry = self.entry()
        response = {
            "content": '{"kind":"none","candidate_id":"NONE","message":null}',
            "reasoning": "short", "finish_reason": "stop", "usage": {"completion_tokens": 9},
        }
        record = ablation.collect_records([entry], {entry["key"]: response}, "FS0R1")[0]
        self.assertIsNone(record["reasoning_token_count"])
        self.assertFalse(record["reasoning_tokens_available"])
        self.assertEqual(record["reasoning_char_count"], 5)
        self.assertIsNone(record["reasoning_budget_hit"])

    def test_total_completion_tokens_do_not_imply_budget_hit(self):
        entry = self.entry()
        response = {
            "content": '{"kind":"none","candidate_id":"NONE","message":null}',
            "reasoning": "x" * 10, "finish_reason": "stop",
            "usage": {"prompt_tokens": 10, "completion_tokens": 800,
                      "total_tokens": 810},
        }
        record = ablation.collect_records([entry], {entry["key"]: response}, "FS0R1")[0]
        self.assertTrue(record["valid"])
        self.assertIsNone(record["reasoning_token_count"])
        self.assertFalse(record["reasoning_tokens_available"])
        self.assertIsNone(record["reasoning_budget_hit"])

    def test_off_mode_never_reports_budget_hit(self):
        entry = self.entry("FS0R0")
        response = {
            "content": '{"kind":"none","candidate_id":"NONE","message":null}',
            "reasoning": None, "finish_reason": "stop",
            "usage": {"completion_tokens": 800},
        }
        record = ablation.collect_records([entry], {entry["key"]: response}, "FS0R0")[0]
        self.assertIs(record["reasoning_budget_hit"], False)

    def test_diagnostics_expose_activity_and_unknowns(self):
        data = fixture()
        current = negative("diag-row", "diag-group", "Goods")
        frame = [current]
        entries = ablation.prepare_condition(frame, data.banks, "FS0R1")
        response = {
            "content": '{"kind":"none","candidate_id":"NONE","message":null}',
            "reasoning": "z" * 7, "finish_reason": "length",
            "usage": {"completion_tokens": 300},
        }
        records = ablation.collect_records(entries, {entries[0]["key"]: response}, "FS0R1")
        baseline = [current["target"]]
        scored, _ = ablation.score_condition(
            frame, baseline, baseline, baseline, entries, records, "FS0R1")
        summary = scored["diagnostics"]
        self.assertTrue(summary["reasoning"])
        self.assertEqual(summary["generated_with_reasoning"], 1)
        self.assertTrue(summary["reasoning_active"])
        self.assertEqual(summary["reasoning_char_sum"], 7)
        self.assertEqual(summary["generated_token_sum"], 300)
        self.assertEqual(summary["reasoning_tokens_unavailable"], 1)
        self.assertEqual(summary["reasoning_budget_hit_unknown"], 1)
        self.assertEqual(summary["finish_length"], 1)


class OutputTests(unittest.TestCase):
    def test_output_is_exclusive(self):
        data = fixture()
        entries = ablation.prepare_condition([data.frame[0]], data.banks, "FS0R0")

        def fake(url, payload, timeout=None):
            return {"choices": [{"message": {
                "content": '{"kind":"none","candidate_id":"NONE","message":null}'
            }}]}

        with tempfile.TemporaryDirectory() as folder:
            ablation.guard_output(folder)
            with patch.object(ablation, "_post_json", new=fake):
                ablation.run_condition(entries, "FS0R0", folder, workers=1)
                with self.assertRaises(FileExistsError):
                    ablation.run_condition(entries, "FS0R0", folder, workers=1)
            with self.assertRaises(FileExistsError):
                ablation.guard_output(folder)
            Path(folder, "plan.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                ablation.guard_output(folder)


class ManifestTests(unittest.TestCase):
    def test_allowed_reasoning_is_opt_in_and_default_stays_off(self):
        data = b"tiny-gguf"
        sha = hashlib.sha256(data).hexdigest()
        tiny = {
            "repo": "test/repo", "revision": "rev", "file": "tiny.gguf",
            "bytes": len(data), "sha256": sha, "alias": ablation.ALIAS, "license": "test",
        }
        image = {"digest": "sha256:" + "1" * 64, "revision": "rev"}
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder, "tiny.gguf")
            model.write_bytes(data)
            download = Path(folder, "download.json")
            download.write_text(json.dumps({
                "repo": tiny["repo"], "revision": tiny["revision"],
                "files": [{"name": tiny["file"], "size": len(data), "sha256": sha}],
            }), encoding="utf-8")
            key = Path(folder, "key.txt")
            key.write_text("secret", encoding="utf-8")
            manifest = {
                "image_digest": image["digest"], "container_id": "abc",
                "model_path": str(model), "model_sha256": sha,
                "endpoint": "http://127.0.0.1:8087", "model_alias": ablation.ALIAS,
                "ctx_size": 32768, "parallel": 4, "reasoning": "auto",
                "download_manifest_path": str(download), "api_key_file": str(key),
            }
            path = Path(folder, "runtime.json")
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with patch.object(pilot, "IMAGE_PIN", image):
                with self.assertRaises(ValueError):
                    ablation.load_runtime_manifest(path, tiny)
                loaded = ablation.load_runtime_manifest(
                    path, tiny, allowed_reasoning=("auto",))
            self.assertEqual(loaded["model_alias"], ablation.ALIAS)
            self.assertEqual(loaded["actual"]["model_sha256"], sha)


if __name__ == "__main__":
    unittest.main()
