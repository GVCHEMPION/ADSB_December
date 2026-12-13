import copy
import json
import unittest

from candidates import Candidate
from llm_extraction import (
    CANDIDATE_LIMIT, CandidateLimitError, INSTRUCTION, ResponseError, build_messages,
    parse_response, render_selection, validate_candidate, validate_decision,
)


def message(side, text):
    return {"side": side, "text": text}


def row(messages, vertical="Goods", target="NONE", chat_id="chat-1"):
    return {"chat_id": chat_id, "vertical": vertical, "target": target, "messages": messages}


def decision(kind, candidate_id, value):
    return {"kind": kind, "candidate_id": candidate_id, "message": value}


class BuildMessagesTests(unittest.TestCase):
    def test_target_independent_and_input_immutable(self):
        original = row([message(False, "За 12,5к заберу")], target="NONE")
        before = copy.deepcopy(original)
        changed = copy.deepcopy(original)
        changed["target"] = "98765"
        self.assertEqual(build_messages(original), build_messages(changed))
        self.assertEqual(original, before)

    def test_prompt_excludes_target_value(self):
        sample = row([message(False, "За 12,5к заберу")], target="98765",
                     chat_id="secret-chat")
        sample["group"] = "secret-group"
        content = build_messages(sample)[1]["content"]
        self.assertNotIn("98765", content)
        self.assertNotIn("secret-chat", content)
        self.assertNotIn("secret-group", content)
        self.assertIn("Goods", content)
        self.assertIn("12,5к", content)

    def test_candidate_ids_follow_extraction_order(self):
        sample = row([
            message(False, "За 12,5к заберу"),
            message(True, "За 14 отдам"),
            message(False, "Ну максимум 13 тысяч"),
        ])
        prompt = build_messages(sample)
        payload = json.loads(prompt[1]["content"].split("\n", 1)[1])
        self.assertEqual([item["id"] for item in payload["candidates"]],
                         ["c0", "c1", "c2", "c3", "c4"])
        self.assertEqual(payload["candidates"][1]["message"], 0)
        self.assertEqual(payload["candidates"][1]["text"], "12,5к")
        self.assertEqual(payload["candidates"][3]["message"], 2)
        self.assertEqual(payload["candidates"][3]["text"], "13 тысяч")

    def test_prompt_allows_one_json_contract_without_private_cot(self):
        self.assertIn('{"kind":"offer|budget|accepted|none"', INSTRUCTION)
        self.assertIn("не добавляй рассуждения", INSTRUCTION.lower())
        self.assertIn("не вызывай инструменты", INSTRUCTION.lower())

    def test_candidate_limit_is_declared_error(self):
        messages = [message(False, f"{10 + index}") for index in range(CANDIDATE_LIMIT + 1)]
        with self.assertRaises(CandidateLimitError):
            build_messages(row(messages))


class ParserTests(unittest.TestCase):
    def test_valid_positive(self):
        parsed = parse_response('{"kind":"offer","candidate_id":"c12","message":7}')
        self.assertEqual(parsed, decision("offer", "c12", 7))

    def test_valid_none(self):
        parsed = parse_response('{"kind":"none","candidate_id":"NONE","message":null}')
        self.assertEqual(parsed, decision("none", "NONE", None))

    def test_one_markdown_fence_allowed(self):
        for opening in ("```json", "```"):
            text = f'{opening}\n{{"kind":"budget","candidate_id":"c0","message":0}}\n```'
            self.assertEqual(parse_response(text)["kind"], "budget")

    def test_two_fences_rejected(self):
        text = '```json\n{"kind":"budget","candidate_id":"c0","message":0}\n```\n```'
        with self.assertRaises(ResponseError):
            parse_response(text)

    def test_embedded_json_rejected(self):
        for text in (
            'result: {"kind":"budget","candidate_id":"c0","message":0}',
            '{"kind":"budget","candidate_id":"c0","message":0} trailing',
            '{"kind":"budget","candidate_id":"c0","message":0}{"kind":"none","candidate_id":"NONE","message":null}',
        ):
            with self.assertRaises(ResponseError):
                parse_response(text)

    def test_duplicate_keys_rejected(self):
        with self.assertRaises(ResponseError):
            parse_response('{"kind":"offer","kind":"offer","candidate_id":"c0","message":0}')

    def test_unknown_and_missing_fields_rejected(self):
        for text in (
            '{"kind":"offer","candidate_id":"c0","message":0,"reason":"x"}',
            '{"kind":"offer","candidate_id":"c0"}',
        ):
            with self.assertRaises(ResponseError):
                parse_response(text)

    def test_message_requires_plain_integer(self):
        for value in ("true", "false", "1.0", '"1"', "-1", "null"):
            text = f'{{"kind":"offer","candidate_id":"c0","message":{value}}}'
            with self.assertRaises(ResponseError):
                parse_response(text)

    def test_candidate_id_format(self):
        for value in ("c00", "c-1", "c", "C1", "1", "NONE"):
            text = f'{{"kind":"offer","candidate_id":"{value}","message":0}}'
            with self.assertRaises(ResponseError):
                parse_response(text)

    def test_none_contradictions_rejected(self):
        for text in (
            '{"kind":"none","candidate_id":"c0","message":null}',
            '{"kind":"none","candidate_id":"NONE","message":0}',
            '{"kind":"offer","candidate_id":"NONE","message":null}',
            '{"kind":"accepted","candidate_id":"c1","message":null}',
        ):
            with self.assertRaises(ResponseError):
                parse_response(text)

    def test_non_object_rejected(self):
        for text in ("[]", "null", '"x"', "1"):
            with self.assertRaises(ResponseError):
                parse_response(text)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.messages = [
            message(False, "За 12,5к заберу"),
            message(True, "За 14 отдам"),
            message(False, "Ну максимум 13 тысяч"),
        ]

    def test_render_returns_original_source_exactly(self):
        self.assertEqual(render_selection(self.messages, decision("offer", "c1", 0)), "12,5к")
        self.assertEqual(render_selection(self.messages, decision("budget", "c3", 2)), "13 тысяч")

    def test_none_renders_none(self):
        self.assertEqual(render_selection(self.messages, decision("none", "NONE", None)), "NONE")

    def test_seller_message_is_not_a_candidate(self):
        seller = Candidate(1, 0, 2, "За", None)
        with self.assertRaises(ResponseError):
            validate_candidate(seller, self.messages)

    def test_candidate_text_must_match_source(self):
        broken = Candidate(0, 0, 5, "12,5k", None)
        with self.assertRaises(ResponseError):
            validate_candidate(broken, self.messages)

    def test_span_must_be_inside_source(self):
        broken = Candidate(0, 100, 105, "12,5к", None)
        with self.assertRaises(ResponseError):
            validate_candidate(broken, self.messages)

    def test_message_must_match_candidate_message(self):
        result = validate_decision(decision("offer", "c0", 2), self.messages)
        self.assertFalse(result["valid"])
        self.assertIn("message differs", result["error"])

    def test_unknown_candidate_id_rejected(self):
        result = validate_decision(decision("offer", "c9", 0), self.messages)
        self.assertFalse(result["valid"])
        self.assertIn("outside", result["error"])

    def test_manual_none_contradiction_rejected(self):
        result = validate_decision(decision("none", "c0", None), self.messages)
        self.assertFalse(result["valid"])


if __name__ == "__main__":
    unittest.main()
