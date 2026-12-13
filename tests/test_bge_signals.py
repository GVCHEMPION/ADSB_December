import math
import unittest

from bge_signals import signals
from candidates import Candidate


def row(messages, with_target=False):
    result = {"chat_id": "1", "vertical": "Goods", "messages": messages}
    if with_target:
        result["target"] = "100"
    return result


def cand(message, start, text, amount):
    return Candidate(message, start, start + len(text), text, amount)


class SignalTests(unittest.TestCase):
    def test_first_max_body_and_bge_by_exact_text(self):
        messages = [{"side": False, "text": "10 20 10"}]
        candidates = [cand(0, 0, "10", 10.0), cand(0, 3, "20", 20.0), cand(0, 6, "10", 10.0)]
        result = signals(row(messages), candidates, [0.9, 0.9, 0.2], [0.4, 0.9, 0.6])
        self.assertAlmostEqual(result["confidence"][0], 0.6)
        self.assertAlmostEqual(result["confidence"][1], -0.3)
        self.assertEqual(result["second"], "20")
        self.assertEqual(result["origin"], [0, 0, 0])
        self.assertEqual(set(result), {"confidence", "origin", "second"})

    def test_second_tie_takes_first_text(self):
        candidates = [cand(0, 0, "10", 10.0), cand(0, 3, "20", 20.0), cand(0, 6, "30", 30.0)]
        result = signals(row([{"side": False, "text": "10 20 30"}]), candidates,
                         [0.9, 0.8, 0.8], [0.5, 0.5, 0.5])
        self.assertEqual(result["second"], "20")

    def test_second_uses_max_body_per_text(self):
        candidates = [cand(0, 0, "10", 10.0), cand(0, 3, "20", 20.0),
                      cand(0, 6, "20", 20.0), cand(0, 9, "30", 30.0)]
        result = signals(row([{"side": False, "text": "10 20 20 30"}]), candidates,
                         [0.9, 0.7, 0.85, 0.8], [0.5, 0.5, 0.5, 0.5])
        self.assertEqual(result["second"], "20")

    def test_empty_candidates(self):
        result = signals(row([{"side": False, "text": "100"}]), [], [], [])
        self.assertEqual(result, {"confidence": [0.0, 0.0], "origin": [0, 0, 0], "second": "NONE"})

    def test_single_text_second_is_none(self):
        result = signals(row([{"side": False, "text": "100"}]), [cand(0, 0, "100", 100.0)],
                         [0.7], [0.3])
        self.assertEqual(result["confidence"], [0.3, 0.3])
        self.assertEqual(result["second"], "NONE")

    def test_seller_before_after_and_buyer_repeat(self):
        messages = [
            {"side": False, "text": "готов за 100 р"},
            {"side": True, "text": "100 норм"},
            {"side": False, "text": "беру 100"},
            {"side": True, "text": "100 окей"},
        ]
        candidates = [cand(0, 9, "100 р", 100.0), cand(2, 5, "100", 100.0)]
        result = signals(row(messages), candidates, [0.2, 0.9], [0.1, 0.9])
        self.assertAlmostEqual(result["confidence"][0], 0.9)
        self.assertAlmostEqual(result["confidence"][1], 0.8)
        self.assertEqual(result["origin"], [1, 1, 1])
        self.assertEqual(result["second"], "100 р")

    def test_same_message_repeat_is_not_counted(self):
        messages = [{"side": False, "text": "600 100"}]
        candidates = [cand(0, 0, "600", 600.0), cand(0, 4, "100", 100.0)]
        result = signals(row(messages), candidates, [0.9, 0.1], [0.5, 0.5])
        self.assertEqual(result["origin"][2], 0)

    def test_seller_other_amount_ignored(self):
        messages = [
            {"side": True, "text": "взял 200"},
            {"side": False, "text": "беру 100"},
            {"side": True, "text": "100 окей"},
        ]
        candidates = [cand(1, 5, "100", 100.0)]
        result = signals(row(messages), candidates, [0.9], [0.5])
        self.assertEqual(result["origin"], [0, 1, 0])

    def test_amount_none_gives_zero_origin(self):
        messages = [
            {"side": True, "text": "100"},
            {"side": False, "text": "дорого"},
            {"side": True, "text": "100"},
        ]
        candidates = [cand(1, 0, "дорого", None)]
        result = signals(row(messages), candidates, [0.9], [0.5])
        self.assertEqual(result["origin"], [0, 0, 0])
        self.assertEqual(result["second"], "NONE")

    def test_works_without_target(self):
        messages = [{"side": False, "text": "100"}, {"side": True, "text": "100"}]
        result = signals(row(messages), [cand(0, 0, "100", 100.0)], [0.9], [0.4])
        self.assertEqual(result["confidence"], [0.4, 0.4])
        self.assertEqual(result["origin"], [0, 1, 0])

    def test_length_mismatch_rejected(self):
        messages = [{"side": False, "text": "100"}]
        candidates = [cand(0, 0, "100", 100.0)]
        with self.assertRaises(ValueError):
            signals(row(messages), candidates, [0.5], [])
        with self.assertRaises(ValueError):
            signals(row(messages), candidates, [], [0.5])
        with self.assertRaises(ValueError):
            signals(row(messages), [], [0.5], [])

    def test_non_finite_and_out_of_range_rejected(self):
        messages = [{"side": False, "text": "100"}]
        candidates = [cand(0, 0, "100", 100.0)]
        for bad in (math.nan, math.inf, -0.1, 1.1):
            with self.assertRaises(ValueError):
                signals(row(messages), candidates, [bad], [0.5])
            with self.assertRaises(ValueError):
                signals(row(messages), candidates, [0.5], [bad])


if __name__ == "__main__":
    unittest.main()
