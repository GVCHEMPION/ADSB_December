import copy
import json
import unittest

from baseline import VERTICALS
from llm_extraction import INSTRUCTION, build_messages, validate_decision
from round2 import outer_split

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


def universe(per_vertical=200):
    rows = []
    for vertical in VERTICALS:
        for index in range(per_vertical):
            if index % 2 == 0:
                rows.append(positive(f"{vertical}-pos-{index}", f"{vertical}-g-{index}", vertical))
            else:
                rows.append(negative(f"{vertical}-neg-{index}", f"{vertical}-g-{index}", vertical))
    return rows


class ClassificationTests(unittest.TestCase):
    def test_positive_needs_one_exact_buyer_candidate(self):
        good = positive("a", "ga")
        label, decision = fewshot.classify(good)
        self.assertEqual(label, "positive")
        self.assertEqual(decision, {"kind": "offer", "candidate_id": "c1", "message": 0})
        self.assertEqual(validate_decision(decision, good["messages"])["text"], "10 тысяч")

    def test_duplicate_or_missing_target_is_not_a_gold_example(self):
        duplicate = row("b", "gb", target="10 тысяч", text="10 тысяч и 10 тысяч")
        self.assertEqual(fewshot.classify(duplicate), (None, None))
        absent = row("c", "gc", target="11 тысяч", text="За 10 тысяч")
        self.assertEqual(fewshot.classify(absent), (None, None))

    def test_negative_requires_a_candidate_and_renders_none(self):
        label, decision = fewshot.classify(negative("d", "gd"))
        self.assertEqual(label, "none")
        self.assertIsNone(decision)
        self.assertTrue(fewshot.is_negative(negative("e", "ge")))
        empty = row("f", "gf", text="Сколько стоит?")
        self.assertEqual(fewshot.classify(empty), (None, None))

    def test_budget_keyword_sets_kind(self):
        budget = row("g", "gg", target="5000", text="Мой бюджет 5000")
        self.assertEqual(fewshot.gold_decision(budget)["kind"], "budget")
        self.assertEqual(fewshot.gold_decision(positive("h", "gh"))["kind"], "offer")

    def test_rows_must_stay_compact(self):
        long_text = "За 10 тысяч " + "x" * 700
        self.assertFalse(fewshot.compact(row("i", "gi", target="10 тысяч", text=long_text)))
        many = {"chat_id": "j", "group": "gj", "vertical": "Goods", "target": "NONE",
                "messages": [message("5000"), message("x", True), message("6000"),
                             message("x", True), message("7000")]}
        self.assertFalse(fewshot.compact(many))


class BankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = universe()
        cls.excluded = {row["group"] for row in cls.rows[::7]}
        cls.fit = {row["group"] for row in outer_split(cls.rows, 0)["fit"]}
        cls.bank = fewshot.build_bank(cls.rows, 0, "Goods", cls.excluded)

    def test_bank_has_balanced_unique_fit_slots(self):
        examples = self.bank["examples"]
        self.assertEqual(len(examples), fewshot.SHOTS)
        self.assertEqual([example["class"] for example in examples],
                         ["positive", "positive", "none", "none"])
        groups = [example["group"] for example in examples]
        self.assertEqual(len(set(groups)), fewshot.SHOTS)
        for example in examples:
            self.assertIn(example["group"], self.fit)
            self.assertNotIn(example["group"], self.excluded)
            self.assertEqual(example["vertical"], "Goods")

    def test_bank_is_deterministic_and_order_independent(self):
        shuffled = list(reversed(copy.deepcopy(self.rows)))
        again = fewshot.build_bank(shuffled, 0, "Goods", self.excluded)
        self.assertEqual([item["chat_id"] for item in again["examples"]],
                         [item["chat_id"] for item in self.bank["examples"]])

    def test_manifest_records_ids_classes_and_gold(self):
        manifest = fewshot.bank_manifest({(0, "Goods"): self.bank})
        self.assertEqual(len(manifest["records"]), fewshot.SHOTS)
        self.assertEqual(manifest["records"][0]["gold"]["kind"], "offer")
        self.assertEqual(manifest["records"][2]["gold"]["candidate_id"], "NONE")
        self.assertEqual(len(manifest["sha256"]), 64)

    def test_incomplete_bank_fails(self):
        tiny = [positive(f"t{i}", f"tg{i}") for i in range(2)]
        with self.assertRaises(ValueError):
            fewshot.build_bank(tiny, 0, "Goods", set())


class PromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = universe()
        cls.excluded = {row["group"] for row in cls.rows[::7]}
        cls.bank = fewshot.build_bank(cls.rows, 0, "Goods", cls.excluded)
        cls.current = row("current", "current-group", "Goods", "777777", "За 10 тысяч")

    def test_single_system_instruction_and_four_demonstrations(self):
        messages = fewshot.build_shotted_messages(self.current, self.bank["examples"])
        self.assertEqual(len(messages), 1 + 2 * fewshot.SHOTS + 1)
        self.assertEqual(messages[0], {"role": "system", "content": INSTRUCTION})
        assistants = [item for item in messages if item["role"] == "assistant"]
        self.assertEqual(len(assistants), fewshot.SHOTS)
        for assistant, example in zip(assistants, self.bank["examples"]):
            self.assertEqual(assistant["content"], example["gold_json"])
            self.assertEqual(assistant["content"], json.dumps(example["gold"], ensure_ascii=False))

    def test_current_payload_is_unchanged_and_target_is_absent(self):
        messages = fewshot.build_shotted_messages(self.current, self.bank["examples"])
        self.assertEqual(messages[-1], build_messages(self.current)[1])
        self.assertEqual(messages[1], build_messages(self.bank["examples"][0]["row"])[1])
        self.assertTrue(messages[1]["content"].count('"id": "c0"') >= 1)
        self.assertNotIn("777777", json.dumps(messages, ensure_ascii=False))

    def test_requires_the_fixed_shot_count(self):
        with self.assertRaises(ValueError):
            fewshot.build_shotted_messages(self.current, self.bank["examples"][:3])


class PlanGroupTests(unittest.TestCase):
    def test_old_plan_groups_are_collected_from_metadata(self):
        import tempfile
        from pathlib import Path
        plan = {"sample": {"sample": [
            {"chat_id": "a", "group": "ga"}, {"chat_id": "b", "group": "gb"},
        ]}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "plan.json")
            path.write_text(json.dumps(plan), encoding="utf-8")
            loaded = fewshot.load_plan_groups([path])
        self.assertEqual(loaded["groups"], {"ga", "gb"})
        self.assertEqual(loaded["chat_ids"], {"a", "b"})


if __name__ == "__main__":
    unittest.main()
