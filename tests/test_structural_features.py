import copy
import math
import unittest
from types import SimpleNamespace

import numpy as np

from baseline import Encoded
from candidates import Candidate
from structural_features import (
    NUMERIC_KEYS, SEMANTIC_DIM, STACK_KEYS, STRUCTURAL_DIM, candidate_values, matrix,
)


def sample_row(target="120 тысяч"):
    return {
        "chat_id": "a", "vertical": "Goods", "target": target, "group": "g",
        "messages": [
            {"side": False, "text": "Продаю за 100 тысяч рублей"},
            {"side": True, "text": "Готов за 90 тысяч"},
            {"side": False, "text": "Тогда 120 тысяч и 120 тысяч"},
        ],
    }


class StructuralFeatureTests(unittest.TestCase):
    def test_matrix_alignment_and_finite(self):
        data = Encoded([sample_row()])
        values = matrix(data)
        self.assertEqual(values.shape, (len(data.candidates), STRUCTURAL_DIM))
        self.assertEqual(values.dtype, np.float32)
        self.assertTrue(np.isfinite(values).all())

    def test_target_does_not_change_features(self):
        left = matrix(Encoded([sample_row("100 тысяч")]))
        right = matrix(Encoded([sample_row("NONE")]))
        np.testing.assert_array_equal(left, right)

    def test_input_rows_are_not_mutated(self):
        rows = [sample_row()]
        original = copy.deepcopy(rows)
        matrix(Encoded(rows))
        self.assertEqual(rows, original)

    def test_seller_messages_never_become_candidates(self):
        data = Encoded([sample_row()])
        for row, (start, end) in zip(data.rows, data.row_ranges):
            for candidate in data.candidates[start:end]:
                self.assertIs(row["messages"][candidate.message]["side"], False)

    def test_vertical_one_hot_has_one_active_column(self):
        values = matrix(Encoded([sample_row()]))
        offset = len(NUMERIC_KEYS)
        block = values[:, offset:offset + 4]
        np.testing.assert_array_equal(block.sum(axis=1), np.ones(len(values)))

    def test_missing_amount_has_explicit_finite_indicator(self):
        row = {"vertical": "Goods", "messages": [{"side": False, "text": "много"}]}
        candidate = Candidate(0, 0, 5, "много", None)
        values = candidate_values(row, candidate, [candidate])
        self.assertEqual(values["amount_present"], 0.0)
        self.assertTrue(all(math.isfinite(value) for value in values.values()))

    def test_stack_margin_skips_same_exact_text(self):
        row = {"vertical": "Goods", "messages": [{"side": False, "text": "100 и 200 и 100"}]}
        candidates = [
            Candidate(0, 0, 3, "100", 100.0), Candidate(0, 6, 9, "200", 200.0),
            Candidate(0, 12, 15, "100", 100.0),
        ]
        data = SimpleNamespace(rows=[row], candidates=candidates, row_ranges=[(0, 3)])
        values = matrix(data, [0.9, 0.8, 0.7], [0.1, 0.2, 0.3], stacked=True)
        self.assertEqual(values.shape[1], STRUCTURAL_DIM + len(STACK_KEYS))
        self.assertTrue(np.isfinite(values).all())
        margin = STRUCTURAL_DIM + STACK_KEYS.index("margin_baseline")
        self.assertAlmostEqual(float(values[0, margin]), 0.1, places=6)
        self.assertAlmostEqual(float(values[2, margin]), -0.1, places=6)

    def test_stack_margin_is_zero_when_all_texts_match(self):
        row = {"vertical": "Goods", "messages": [{"side": False, "text": "100 и 100"}]}
        candidates = [Candidate(0, 0, 3, "100", 100.0), Candidate(0, 6, 9, "100", 100.0)]
        data = SimpleNamespace(rows=[row], candidates=candidates, row_ranges=[(0, 2)])
        values = matrix(data, [0.9, 0.8], [0.1, 0.2], stacked=True)
        margins = [STRUCTURAL_DIM + STACK_KEYS.index(name)
                   for name in ("margin_baseline", "margin_encoder", "margin_mean")]
        for column in margins:
            self.assertEqual(float(values[0, column]), 0.0)
            self.assertEqual(float(values[1, column]), 0.0)


if __name__ == "__main__":
    unittest.main()
