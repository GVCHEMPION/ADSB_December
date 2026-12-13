import unittest
from unittest.mock import patch

import numpy as np

from sixth_check import VERTICALS, checks, gate


class FinalTests(unittest.TestCase):
    def test_strict_gate(self):
        baseline = {v: {"f1": 0.8} for v in VERTICALS}
        baseline["macro_f1"] = 0.8
        self.assertFalse(gate(baseline, baseline))
        current = dict(baseline, macro_f1=0.81, Services={"f1": 0.78})
        self.assertTrue(gate(current, baseline))
        current["Services"]["f1"] = 0.779
        self.assertFalse(gate(current, baseline))

    def test_missing_and_duplicate_verifiers(self):
        def part(i):
            scores = np.full(4, np.nan)
            if i is not None:
                scores[i] = 0
            return scores, scores

        for order in ((0, 1, 2, None), (0, 0, 2, 3)):
            with patch("sixth_check.predict", side_effect=[part(i) for i in order]):
                with self.assertRaises(ValueError):
                    checks(None, None, range(4), range(4), None)
