import copy
import unittest

from candidates import Candidate, extract_candidates
from rewriting import CUE_LABELS, RewriteTokenized
from test_timeline import FakeTokenizer, message, row


def cues(names):
    return [name for name, _ in CUE_LABELS if name in names]


class RewriteTokenizedTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = FakeTokenizer()

    def assert_markers(self, data):
        for feature in data.features:
            self.assertLessEqual(len(feature["input_ids"]), data.max_length)
            self.assertEqual(feature["input_ids"].count(data._open_id), 1)
            self.assertEqual(feature["input_ids"].count(data._close_id), 1)

    def test_default_length_and_ordered_cues(self):
        rows = [row("a", [message(False, "Бюджет 100 тысяч доставка сколько?")])]
        data = RewriteTokenized(rows, self.tokenizer)
        self.assertEqual(data.max_length, 256)
        metadata = data.rewrite_metadata[0]
        self.assertEqual(metadata["role"], "buyer")
        self.assertEqual(metadata["candidate_id"], "c0")
        self.assertEqual(metadata["cues"], cues(metadata["cues"]))
        self.assertIn("бюджет", metadata["visible_labels"])
        self.assertIn("вопрос", metadata["visible_labels"])
        self.assertTrue(metadata["suffix"].startswith(" | Покупатель; признаки: "))
        self.assertLessEqual(metadata["suffix_tokens"], 48)
        self.assert_markers(data)

    def test_no_cues_uses_placeholder(self):
        rows = [row("a", [message(False, "12345")])]
        data = RewriteTokenized(rows, self.tokenizer)
        metadata = data.rewrite_metadata[0]
        self.assertEqual(metadata["cues"], [])
        self.assertEqual(metadata["visible_labels"], [])
        self.assertIn("нет признаков", metadata["suffix"])
        self.assertEqual(data.rewrite_summary["with_cues"], 0)
        self.assert_markers(data)

    def test_fee_and_offer_are_both_visible(self):
        rows = [row("a", [message(False, "Предлагаю 12 тысяч плюс сбор")])]
        data = RewriteTokenized(rows, self.tokenizer)
        metadata = data.rewrite_metadata[0]
        self.assertEqual(metadata["cues"], cues({"bid", "fee"}))
        self.assertEqual(metadata["visible_labels"], ["предложение", "сбор"])
        self.assertEqual(metadata["omitted_labels"], [])

    def test_all_cues_fit_forty_eight_budget(self):
        text = ("бюджет 100 тысяч предлагаю согласен рынок раньше дороже "
                "дорого сколько сбор продаю ищу")
        rows = [row("a", [message(False, text)])]
        data = RewriteTokenized(rows, self.tokenizer)
        metadata = max(data.rewrite_metadata, key=lambda item: item["end"] - item["start"])
        expected = [name for name, _ in CUE_LABELS]
        self.assertEqual(metadata["cues"], expected)
        self.assertEqual(metadata["visible_cues"], expected)
        self.assertEqual(metadata["omitted_cues"], [])
        self.assertLessEqual(metadata["suffix_tokens"], 48)
        self.assertEqual(data.rewrite_summary["omitted_labels"], 0)

    def test_budget_metadata_is_honest(self):
        text = ("бюджет 100 тысяч предлагаю согласен рынок раньше дороже "
                "дорого сколько сбор продаю ищу")
        rows = [row("a", [message(False, text)])]
        data = RewriteTokenized(rows, self.tokenizer, suffix_budget=12)
        metadata = max(data.rewrite_metadata, key=lambda item: item["end"] - item["start"])
        self.assertEqual(set(metadata["visible_cues"]) | set(metadata["omitted_cues"]),
                         set(metadata["cues"]))
        self.assertEqual(len(metadata["visible_cues"]) + len(metadata["omitted_cues"]),
                         len(metadata["cues"]))
        self.assertEqual(metadata["visible_cues"],
                         [name for name in metadata["cues"] if name in metadata["visible_cues"]])
        self.assertEqual(metadata["omitted_cues"],
                         [name for name in metadata["cues"] if name in metadata["omitted_cues"]])
        self.assertLessEqual(metadata["suffix_tokens"], 12)
        self.assertGreater(len(metadata["omitted_cues"]), 0)

    def test_zero_and_tiny_budgets_keep_suffix_within_budget(self):
        all_cues = ("бюджет 100 тысяч предлагаю согласен рынок раньше дороже "
                    "дорого сколько сбор продаю ищу")
        for budget in (0, 3):
            with self.subTest(budget=budget, cues=False):
                data = RewriteTokenized(
                    [row("a", [message(False, "12345")])], self.tokenizer,
                    suffix_budget=budget)
                metadata = data.rewrite_metadata[0]
                self.assertEqual(metadata["suffix"], "")
                self.assertEqual(metadata["suffix_tokens"], 0)
                self.assertEqual(metadata["visible_cues"], [])
                self.assertEqual(metadata["omitted_cues"], [])
                self.assertLessEqual(metadata["suffix_tokens"], budget)
            with self.subTest(budget=budget, cues=True):
                data = RewriteTokenized(
                    [row("a", [message(False, all_cues)])], self.tokenizer,
                    suffix_budget=budget)
                metadata = max(data.rewrite_metadata,
                               key=lambda item: item["end"] - item["start"])
                self.assertEqual(metadata["suffix"], "")
                self.assertEqual(metadata["suffix_tokens"], 0)
                self.assertEqual(metadata["visible_cues"], [])
                self.assertEqual(metadata["omitted_cues"], cues(metadata["cues"]))
                self.assertEqual(metadata["cues"], cues(metadata["cues"]))
                self.assertLessEqual(metadata["suffix_tokens"], budget)

    def test_equal_amounts_and_distinct_spans(self):
        rows = [row("a", [message(False, "40 или 40")], target="40")]
        data = RewriteTokenized(rows, self.tokenizer)
        self.assertEqual(len(data.candidates), 2)
        left, right = data.candidates
        self.assertEqual(left.text, right.text)
        self.assertEqual(left.amount, right.amount)
        self.assertNotEqual((left.start, left.end), (right.start, right.end))
        self.assertEqual([m["candidate_id"] for m in data.rewrite_metadata], ["c0", "c1"])

    def test_candidate_order_matches_extraction(self):
        rows = [row("a", [
            message(False, "За 100 тысяч возьму"), message(True, "Нет"),
            message(False, "Ну давай 120 тысяч"),
        ])]
        data = RewriteTokenized(rows, self.tokenizer)
        self.assertEqual(data.candidates, extract_candidates(rows[0]["messages"]))
        self.assertEqual(data.row_ranges, [(0, len(data.candidates))])
        self.assertEqual([m["candidate_id"] for m in data.rewrite_metadata],
                         [f"c{index}" for index in range(len(data.candidates))])
        indexes = [(candidate.message, candidate.start, candidate.end) for candidate in data.candidates]
        self.assertEqual(indexes, sorted(indexes))

    def test_target_does_not_change_features_or_rows(self):
        base = row("a", [message(False, "Бюджет 100 тысяч доставка")], target="NONE")
        positive = copy.deepcopy(base)
        positive["target"] = "100 тысяч"
        before = copy.deepcopy(base)
        first = RewriteTokenized([base], self.tokenizer)
        second = RewriteTokenized([positive], self.tokenizer)
        self.assertEqual(base, before)
        self.assertEqual(first.features, second.features)
        keys = ("candidate_id", "cues", "visible_cues", "omitted_cues", "visible_labels",
                "omitted_labels", "suffix", "suffix_tokens")
        self.assertEqual(
            [tuple(m[key] for key in keys) for m in first.rewrite_metadata],
            [tuple(m[key] for key in keys) for m in second.rewrite_metadata])

    def test_source_slice_is_validated(self):
        rows = [row("a", [message(False, "За 12 тысяч")])]
        data = RewriteTokenized(rows, self.tokenizer)
        candidate = data.candidates[0]
        bad = Candidate(candidate.message, candidate.start, candidate.end, "999", None)
        with self.assertRaises(ValueError):
            data._encode(rows[0], bad, 200, True)
        out_of_range = Candidate(candidate.message, -1, candidate.end, candidate.text, None)
        with self.assertRaises(ValueError):
            data._encode(rows[0], out_of_range, 200, True)

    def test_long_query_and_candidate_fall_back_to_legacy(self):
        prefix = "бюджет "
        text = prefix + " ".join(["100"] * 123)
        long_row = row("long", [message(False, text)])
        candidate = Candidate(0, len(prefix), len(text), text[len(prefix):], None)
        data = RewriteTokenized([row("a", [message(False, "За 12 тысяч")])], self.tokenizer)
        primary = data._encode(long_row, candidate, 200, True)
        self.assertNotIn(data._close_id, primary["input_ids"])
        fallback = data._encode(long_row, candidate, 60, False)
        self.assertEqual(fallback["input_ids"].count(data._open_id), 1)
        self.assertEqual(fallback["input_ids"].count(data._close_id), 1)
        self.assertLessEqual(len(fallback["input_ids"]), data.max_length)
        metadata = data._audit[data._key(long_row, candidate)]
        self.assertEqual(metadata["fallback"], "legacy_after_markers")
        self.assertEqual(metadata["suffix"], "")
        self.assertEqual(metadata["suffix_tokens"], 0)
        self.assertEqual(metadata["visible_cues"], [])
        self.assertEqual(metadata["omitted_cues"], cues(metadata["cues"]))
        self.assertGreater(len(metadata["omitted_cues"]), 0)
        self.assertEqual(metadata["used_tokens"], len(fallback["input_ids"]))
        self.assertGreater(len(long_row["messages"][0]["text"]), 48)

    def test_long_query_suffix_caused_overbudget_uses_legacy(self):
        prefix = ("бюджет предлагаю согласен рынок раньше дороже дорого "
                  "сколько сбор продаю ищу")
        text = prefix + " " + " ".join(["100"] * 225)
        start = len(prefix) + 1
        long_row = row("long", [message(False, text)])
        candidate = Candidate(0, start, len(text), text[start:], None)
        data = RewriteTokenized([row("a", [message(False, "За 12 тысяч")])], self.tokenizer)
        encoded = data._encode(long_row, candidate, 200, True)
        metadata = data._audit[data._key(long_row, candidate)]
        self.assertEqual(metadata["fallback"], "legacy_suffix_exceeds")
        self.assertEqual(metadata["suffix"], "")
        self.assertEqual(metadata["suffix_tokens"], 0)
        self.assertEqual(metadata["visible_cues"], [])
        self.assertEqual(metadata["omitted_cues"], cues(metadata["cues"]))
        self.assertEqual(metadata["cues"], cues(metadata["cues"]))
        self.assertEqual(metadata["used_tokens"], len(encoded["input_ids"]))
        self.assertLessEqual(len(encoded["input_ids"]), data.max_length)

    def test_suffix_overbudget_prefers_marker_safe_legacy(self):
        prefix = ("бюджет предлагаю согласен рынок раньше дороже дорого "
                  "сколько сбор продаю ищу")
        text = prefix + " 100"
        start = len(prefix) + 1
        long_row = row("long", [message(False, text)])
        candidate = Candidate(0, start, len(text), text[start:], None)
        data = RewriteTokenized([row("a", [message(False, "За 100")])], self.tokenizer,
                                max_length=30)
        encoded = data._encode(long_row, candidate, 200, True)
        self.assertEqual(encoded["input_ids"].count(data._open_id), 1)
        self.assertEqual(encoded["input_ids"].count(data._close_id), 1)
        metadata = data._audit[data._key(long_row, candidate)]
        self.assertEqual(metadata["fallback"], "legacy_suffix_exceeds")
        self.assertEqual(metadata["suffix"], "")
        self.assertEqual(metadata["suffix_tokens"], 0)
        self.assertEqual(metadata["visible_cues"], [])
        self.assertEqual(metadata["omitted_cues"], cues(metadata["cues"]))
        self.assertEqual(metadata["used_tokens"], len(encoded["input_ids"]))
        self.assertLessEqual(len(encoded["input_ids"]), data.max_length)

    def test_features_are_deterministic(self):
        rows = [row("a", [message(False, "Бюджет 100 тысяч доставка вопрос")])]
        first = RewriteTokenized(copy.deepcopy(rows), self.tokenizer)
        second = RewriteTokenized(copy.deepcopy(rows), self.tokenizer)
        self.assertEqual(first.features, second.features)
        self.assertEqual(first.rewrite_summary, second.rewrite_summary)
        self.assertEqual(first.rewrite_metadata, second.rewrite_metadata)


if __name__ == "__main__":
    unittest.main()
