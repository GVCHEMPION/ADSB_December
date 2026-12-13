import unittest
from types import SimpleNamespace

from seven_eval import VERTICALS, agreement, eligible
from seven_gpu import Resampled, mining
from seven_robust import cutoff
from seven_gray import gray


class SeventhTests(unittest.TestCase):
    def test_lower_prevalence_penalizes_false_prices(self):
        rows = [dict(vertical="Services", target=t, text="100") for t in ("100", "NONE", "100", "NONE")]
        scores = [0.9, 0.5, 0.5, 0.1]
        self.assertEqual(cutoff(rows, scores, (0.1,)), 0.9)
        self.assertEqual(cutoff(rows, scores, (0.5,)), 0.5)

    def test_gray_keeps_confident_and_other_rows(self):
        data = SimpleNamespace(rows=[dict(vertical=v) for v in ("Services", "Services", "Goods")],
                               row_ranges=[(0, 1), (1, 2), (2, 3)])
        self.assertEqual(gray(data, [1] * 3, [0.1, 0.73, 0.2], [0.5] * 3), [0.3, 0.73, 0.2])

    def test_equal_mining_quota_and_stable_tie(self):
        extra = mining([0, 1, 0, 1, 0], [0.4, 0.1, 0.8, 0.2, 0.4])
        self.assertEqual(extra, [1, 3, 2, 0])
        source = SimpleNamespace(candidates=range(5), batch=lambda ids, device: ids)
        self.assertEqual(Resampled(source, extra).batch([0, 6, 8], "cpu"), [0, 3, 0])

    def test_agreement_requires_same_text_not_same_number(self):
        data = SimpleNamespace(rows=[dict(vertical="Services")] * 2, row_ranges=[(0, 2), (2, 4)],
                               candidates=[SimpleNamespace(text=t) for t in ("1000", "1 000", "500", "500")])
        out = agreement(data, [1, 0, 1, 0], [0.25, 0.25], [0, 1, 0, 1], [1, 1], True)
        self.assertEqual(out, [0.25, 0.5])

    def test_gate_requires_services_and_positive_lower_bound(self):
        ref = {v: {"f1": 0.8} for v in VERTICALS}
        ref["macro_f1"] = 0.8
        m = dict(ref, macro_f1=0.81)
        self.assertTrue(eligible(m, ref, 0.001, 3))
        self.assertFalse(eligible(m, ref, 0, 4))
        self.assertFalse(eligible(dict(m, Services={"f1": 0.799}), ref, 0.001, 4))
