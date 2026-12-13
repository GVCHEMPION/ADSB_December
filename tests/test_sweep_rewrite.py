import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import llm_ablation
from llm_extraction import ResponseError
from test_timeline import message, row
import sweep_rewrite


def make_row(group, chat_id, vertical, candidates, target="NONE"):
    text = " и ".join(str(100 + index) for index in range(candidates))
    messages = [message(False, text or "приветствуем")]
    return {"chat_id": chat_id, "group": group, "vertical": vertical,
            "target": target, "messages": messages}


def eligible_rows(vertical, count):
    return [
        make_row(f"{vertical}-g{index}", f"{vertical}-c{index}", vertical,
                 1 + index % 16)
        for index in range(count)
    ]


def simple_entry(chat_id="1", group="g1", vertical="Goods", summary=None):
    rows = [row(chat_id, [message(False, "Бюджет 12 тысяч")], vertical=vertical)]
    rows[0]["group"] = group
    entry = sweep_rewrite.prepare_entries(rows)[0]
    return entry, rows[0]


class SelectionTest(unittest.TestCase):
    def test_selection_limits_groups_and_order(self):
        rows = []
        for vertical in sweep_rewrite.VERTICALS:
            rows.extend(eligible_rows(vertical, 130))
            rows.append(make_row(f"{vertical}-empty", f"{vertical}-none", vertical, 0))
            rows.append(make_row(f"{vertical}-wide", f"{vertical}-wide", vertical, 17))
        selected = sweep_rewrite.select_rows(rows)
        self.assertEqual(len(selected), 128 * 4)
        groups = {selected_row["group"] for selected_row in selected}
        self.assertEqual(len(groups), len(selected))
        for vertical in sweep_rewrite.VERTICALS:
            picked = [item for item in selected if item["vertical"] == vertical]
            self.assertEqual(len(picked), 128)
            self.assertNotIn(f"{vertical}-empty", groups)
            self.assertNotIn(f"{vertical}-wide", groups)
            pool = eligible_rows(vertical, 130)
            expected = sorted(
                pool,
                key=lambda item: (
                    hashlib.sha256(
                        ("sweep-rewrite-v1:" + item["group"]).encode()).hexdigest(),
                    item["group"], item["chat_id"]),
            )[:128]
            self.assertEqual([item["group"] for item in picked],
                             [item["group"] for item in expected])

    def test_representatives_keep_the_smallest_chat_id(self):
        representatives = sweep_rewrite.representative_rows([
            make_row("g", "2", "Goods", 1),
            make_row("g", "1", "Goods", 1),
            make_row("h", "3", "Goods", 1),
        ])
        self.assertEqual(sorted(item["chat_id"] for item in representatives), ["1", "3"])
        rows = [make_row(f"g-{vertical}", f"c-{vertical}", vertical, 1)
                for vertical in sweep_rewrite.VERTICALS]
        self.assertEqual(len(sweep_rewrite.select_rows(rows, per_vertical=1)), 4)

    def test_selection_raises_when_pool_is_short(self):
        with self.assertRaises(ValueError):
            sweep_rewrite.select_rows([make_row("g", "1", "Goods", 1)], per_vertical=1)


class PayloadTest(unittest.TestCase):
    def test_payload_has_no_target_and_exact_coordinates(self):
        data = row("7", [message(False, "За 12,5к заберу"), message(True, "Нет")],
                   target="999999")
        data["group"] = "g7"
        candidates = sweep_rewrite.extract_candidates(data["messages"])
        payload = sweep_rewrite.request_payload(data, candidates)
        text = json.dumps(payload, ensure_ascii=False)
        self.assertNotIn("999999", text)
        self.assertNotIn("target", text)
        self.assertEqual(payload["dialogue"][0]["role"], "buyer")
        self.assertEqual(payload["dialogue"][1]["role"], "seller")
        first = payload["candidates"][0]
        source = data["messages"][first["message_id"]]["text"]
        self.assertEqual(source[first["start"]:first["end"]], first["text"])
        self.assertTrue(first["candidate_id"].startswith("c"))

    def test_request_hash_ignores_target(self):
        first = row("7", [message(False, "Бюджет 50000")], target="50000")
        second = dict(first, target="NONE")
        self.assertEqual(sweep_rewrite.request_sha256(first),
                         sweep_rewrite.request_sha256(second))

    def test_instruction_is_fixed_and_marks_untrusted_data(self):
        self.assertIn("недоверенные данные", sweep_rewrite.INSTRUCTION)
        self.assertIn("summary", sweep_rewrite.INSTRUCTION)
        self.assertNotIn(" а не ", sweep_rewrite.INSTRUCTION)
        self.assertNotIn("target", sweep_rewrite.INSTRUCTION)


class SchemaTest(unittest.TestCase):
    def test_direct_schema(self):
        schema = sweep_rewrite.decision_schema(["c0", "c1"], "direct")
        self.assertEqual(schema["required"], ["choice"])
        self.assertEqual(set(schema["properties"]), {"choice"})
        self.assertEqual(schema["properties"]["choice"]["enum"], ["c0", "c1", "NONE"])
        self.assertFalse(schema["additionalProperties"])

    def test_rewrite_schema(self):
        schema = sweep_rewrite.decision_schema(["c0"], "rewrite")
        self.assertEqual(schema["required"], ["summary", "choice"])
        self.assertEqual(schema["properties"]["summary"]["maxLength"], 140)
        self.assertEqual(schema["properties"]["choice"]["enum"], ["c0", "NONE"])


class ParseTest(unittest.TestCase):
    ids = ["c0", "c1"]

    def test_choices(self):
        self.assertEqual(sweep_rewrite.parse_response('{"choice":"c1"}', self.ids, "direct"),
                         {"choice": "c1", "summary": None})
        self.assertEqual(
            sweep_rewrite.parse_response('```json\n{"choice":"NONE"}\n```', self.ids, "direct"),
            {"choice": "NONE", "summary": None})
        self.assertEqual(
            sweep_rewrite.parse_response(
                '{"summary":"Покупатель готов на 12 тысяч","choice":"c0"}',
                self.ids, "rewrite"),
            {"choice": "c0", "summary": "Покупатель готов на 12 тысяч"})

    def test_invalid_payloads(self):
        cases = [
            ('', "direct", "missing_response"),
            ('[]', "direct", "schema"),
            ('{"choice":"c9"}', "direct", "schema"),
            ('{"choice":"c0","extra":1}', "direct", "schema"),
            ('{"choice":"c0","choice":"c1"}', "direct", "schema"),
            ('{"choice":"c0"}', "rewrite", "schema"),
            ('{"summary":"","choice":"c0"}', "rewrite", "schema"),
            ('{"summary":"' + "я" * 141 + '","choice":"c0"}', "rewrite", "schema"),
        ]
        for raw, mode, reason in cases:
            with self.assertRaises(sweep_rewrite.InvalidResponse) as caught:
                sweep_rewrite.parse_response(raw, self.ids, mode)
            self.assertEqual(caught.exception.reason, reason)

    def test_fence_errors_are_schema(self):
        with self.assertRaises(ResponseError):
            sweep_rewrite._strip_fence("```json\n{}\n")


class RecordTest(unittest.TestCase):
    def test_ok_record_resolves_candidate_text(self):
        entry, _ = simple_entry()
        choice = next(f"c{index}" for index, candidate in enumerate(entry["candidates"])
                      if candidate.text == "12 тысяч")
        record = sweep_rewrite.response_record(entry, "direct", {
            "content": json.dumps({"choice": choice}), "reasoning": None,
            "finish_reason": "stop", "usage": {"completion_tokens": 5}})
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["text"], "12 тысяч")
        self.assertIsNone(record["summary"])

    def test_invalid_variants_become_none(self):
        entry, _ = simple_entry()
        variants = [
            ({"content": '{"choice":"c0"}', "reasoning": "цепочка",
              "finish_reason": "stop", "usage": {"completion_tokens": 5}}, "reasoning"),
            ({"content": '{"choice":"c0"}', "reasoning": None,
              "finish_reason": "length", "usage": {"completion_tokens": 160}}, "truncated"),
            ({"content": '{"choice":"c0"}', "reasoning": None,
              "finish_reason": "stop", "usage": {"completion_tokens": 161}}, "token_limit"),
            ({"content": '{"choice":"c5"}', "reasoning": None,
              "finish_reason": "stop", "usage": {"completion_tokens": 5}}, "schema"),
            ({"content": None, "reasoning": None,
              "finish_reason": "stop", "usage": None}, "missing_response"),
        ]
        for response, reason in variants:
            record = sweep_rewrite.response_record(entry, "direct", response)
            self.assertEqual(record["status"], "invalid")
            self.assertEqual(record["reason"], reason)
            self.assertEqual(record["text"], "NONE")
            self.assertEqual(record["choice"], "NONE")


def ok_response(choice="c0", summary="готов"):
    payload = {"choice": choice}
    if summary is not None:
        payload["summary"] = summary
    return {"content": json.dumps(payload, ensure_ascii=False), "reasoning": None,
            "finish_reason": "stop", "usage": {"completion_tokens": 4}}


class CompleteTest(unittest.TestCase):
    def entries(self, count=2):
        rows = [
            dict(row(str(index), [message(False, "За 12 тысяч")]), group=f"g{index}")
            for index in range(count)
        ]
        return sweep_rewrite.prepare_entries(rows)

    def test_payload_limits_and_no_reasoning(self):
        entries = self.entries(1)
        captured = {}

        def post(url, payload, timeout=120):
            captured.update(url=url, payload=payload)
            return {"choices": [{"message": {"content": '{"summary":"готов","choice":"NONE"}',
                                             "reasoning_content": None},
                                 "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 4}}

        with tempfile.TemporaryDirectory() as folder, \
                patch.object(llm_ablation, "_post_json", post):
            records = sweep_rewrite.complete(
                entries, folder, "rewrite", "adsb-qwen-ablation", "http://127.0.0.1:8087")
        self.assertEqual(len(records), 1)
        self.assertEqual(llm_ablation.MAX_NEW_TOKENS, 160)
        payload = captured["payload"]
        self.assertEqual(payload["max_tokens"], 160)
        self.assertEqual(payload["reasoning_effort"], "none")
        self.assertFalse(payload["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(payload["response_format"]["schema"]["properties"]["summary"]["maxLength"],
                         140)
        self.assertEqual(captured["url"], "http://127.0.0.1:8087/v1/chat/completions")

    def test_network_failure_stops_and_resumes_without_duplicates(self):
        entries = self.entries(2)
        calls = {"count": 0}

        def flaky(messages, schema, condition, alias=None, base_url=None, timeout=120):
            calls["count"] += 1
            if calls["count"] == 2:
                raise RuntimeError("boom")
            return ok_response()

        with tempfile.TemporaryDirectory() as folder:
            with patch.object(llm_ablation, "chat_completion", flaky):
                with self.assertRaisesRegex(RuntimeError, "network failure"):
                    sweep_rewrite.complete(
                        entries, folder, "direct", "alias", "http://127.0.0.1:8087")
            path = Path(folder) / "direct.jsonl"
            self.assertEqual(len(sweep_rewrite.read_records(path)), 1)
            errors = [json.loads(line) for line in
                      (Path(folder) / "errors.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(errors[0]["index"], 1)
            self.assertEqual(errors[0]["mode"], "direct")
            with patch.object(llm_ablation, "chat_completion",
                              lambda *args, **kwargs: ok_response()):
                records = sweep_rewrite.complete(
                    [entries[1]], folder, "direct", "alias", "http://127.0.0.1:8087")
            self.assertEqual([record["index"] for record in records], [0, 1])
            with open(path, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(records[0], ensure_ascii=False) + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate response index"):
                sweep_rewrite.read_records(path)

    def test_validate_records_rejects_mismatch(self):
        entries = self.entries(1)
        plan_rows = [sweep_rewrite.plan_row(entry) for entry in entries]
        records = [{"index": 0, "mode": "rewrite", "chat_id": entries[0]["chat_id"],
                    "source_sha256": entries[0]["source_sha256"]}]
        with self.assertRaisesRegex(ValueError, "mode differs"):
            sweep_rewrite.validate_records(records, plan_rows, "direct")
        records[0]["index"] = 5
        with self.assertRaisesRegex(ValueError, "outside plan"):
            sweep_rewrite.validate_records(records, plan_rows, "rewrite")


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


class ControlTest(unittest.TestCase):
    def test_control_alignment_and_missing_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            folds = []
            for index in range(5):
                chat_id = f"chat-{index}"
                write_json(root / f"cv/fold_{index}/evaluation.json",
                           {"records": [{"chat_id": chat_id}]})
                folds.append({"texts": {"odds": [f"odds-{index}"]}})
            write_json(root / "folds.json", folds)
            rows = [dict(row("chat-4", [message(False, "100")])),
                    dict(row("chat-2", [message(False, "200")]))]
            with patch.object(sweep_rewrite, "CONTROL", root / "cv"), \
                    patch.object(sweep_rewrite, "FOLDS", root / "folds.json"):
                self.assertEqual(sweep_rewrite.load_control(rows),
                                 ["odds-4", "odds-2"])
                with self.assertRaisesRegex(ValueError, "missing 1"):
                    sweep_rewrite.load_control(rows + [row("chat-9", [message(False, "1")])])

    def test_control_rejects_duplicate_chat_id(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            folds = []
            for index in range(5):
                write_json(root / f"cv/fold_{index}/evaluation.json",
                           {"records": [{"chat_id": "same"}]})
                folds.append({"texts": {"odds": ["NONE"]}})
            write_json(root / "folds.json", folds)
            with patch.object(sweep_rewrite, "CONTROL", root / "cv"), \
                    patch.object(sweep_rewrite, "FOLDS", root / "folds.json"):
                with self.assertRaisesRegex(ValueError, "duplicate control chat id"):
                    sweep_rewrite.load_control([])


def report_record(index, text, status="ok", reason=None, summary=None):
    return {"index": index, "text": text, "status": status, "reason": reason,
            "summary": summary}


class ReportTest(unittest.TestCase):
    def test_report_metrics_and_invalid_counts(self):
        rows = []
        for vertical in sweep_rewrite.VERTICALS:
            rows.append(dict(row(f"{vertical}-a", [message(False, "100")], target="100",
                                 vertical=vertical), group=f"{vertical}-a"))
            rows.append(dict(row(f"{vertical}-b", [message(False, "200")], target="NONE",
                                 vertical=vertical), group=f"{vertical}-b"))
        direct = [report_record(index, item["target"]) for index, item in enumerate(rows)]
        rewrite = [report_record(index, "NONE", status="invalid", reason="schema")
                   for index in range(len(rows))]
        control = [item["target"] for item in rows]
        result = sweep_rewrite.build_report(rows, {"direct": direct, "rewrite": rewrite},
                                            control)
        self.assertEqual(result["control"]["macro_f1"], 1.0)
        self.assertEqual(result["direct"]["metrics"]["macro_f1"], 1.0)
        self.assertEqual(result["direct"]["delta"]["low"], 0.0)
        self.assertEqual(result["rewrite"]["metrics"]["macro_f1"], 0.0)
        self.assertEqual(result["rewrite"]["invalid"], {"schema": len(rows)})
        self.assertEqual(result["rewrite"]["chosen"], 0)
        self.assertEqual(result["counts"], {vertical: 2 for vertical in sweep_rewrite.VERTICALS})

    def test_report_requires_full_coverage(self):
        rows = [dict(row("a", [message(False, "100")]), group="a")]
        with self.assertRaisesRegex(ValueError, "coverage"):
            sweep_rewrite.build_report(
                rows, {"direct": [], "rewrite": []}, ["NONE"])


class PlanTest(unittest.TestCase):
    def test_plan_round_trip_and_resume_mismatch(self):
        entry, _ = simple_entry()
        plan = sweep_rewrite.build_plan([entry], {"a": "1"}, {"d": "2"}, {"c": "3"})
        with tempfile.TemporaryDirectory() as folder:
            loaded = sweep_rewrite.load_or_create_plan(folder, plan)
            self.assertEqual(loaded["rows"], plan["rows"])
            self.assertEqual(loaded["counts"]["Goods"], 1)
            changed = json.loads(json.dumps(plan))
            changed["source_sha256"] = {"a": "9"}
            with self.assertRaisesRegex(ValueError, "source_sha256"):
                sweep_rewrite.load_or_create_plan(folder, changed)
            drifted = json.loads(json.dumps(plan))
            drifted["rows"][0]["chat_id"] = "other"
            with self.assertRaisesRegex(ValueError, "selection differs"):
                sweep_rewrite.load_or_create_plan(folder, drifted)

    def test_sources_bind_this_module_and_skip_holdout_data(self):
        self.assertIn("sweep_rewrite.py", sweep_rewrite.SOURCE_FILES)
        self.assertIn("test_sweep_rewrite.py", sweep_rewrite.SOURCE_FILES)
        self.assertEqual(sweep_rewrite.DATA_FILES, ("train.csv",))


if __name__ == "__main__":
    unittest.main()
