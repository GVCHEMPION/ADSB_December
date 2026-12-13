import unittest
from types import SimpleNamespace

from seven_eval import VERTICALS, agreement, eligible
from seven_gpu import Resampled, mining


class SeventhTests(unittest.TestCase):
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
