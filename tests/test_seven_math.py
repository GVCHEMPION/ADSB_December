import unittest
from types import SimpleNamespace

from seven_final import passed
from seven_joint import distribute
from seven_math import smooth
from seven_union import union


class SevenMathTests(unittest.TestCase):
    def test_repeated_text_gets_one_share_of_remaining_mass(self):
        shares = distribute(["10", "20", "20", "30"], [0.9, 0.6, 0.3, 0.2], 0.8)
        self.assertAlmostEqual(sum(shares.values()), 1)
        self.assertAlmostEqual(shares["20"], 0.15)
        self.assertAlmostEqual(shares["30"], 0.05)

    def test_smoothing_separates_two_clusters(self):
        items = [(0.8, True)] * 10 + [(0.2, False)] * 10
        self.assertAlmostEqual(smooth(items, 10), 0.5, places=2)

    def test_union_retains_rejected_price_and_prefers_accepted_average(self):
        data = SimpleNamespace(rows=[{"vertical": "Services"}] * 4,
                               row_ranges=[(0, 2), (2, 4), (4, 6), (6, 6)])
        a = dict(body=[0.7, 0.3] * 3, head=[0.5, 0.6, 0.1, 0.9], thresholds={"Services": 0.5})
        b = dict(body=[0.4, 0.6] * 3, head=[0.1, 0.3, 0.4, 0.8])
        scores, accepted = union(data, a, b, "body", "head", {"Services": 0.3}, False)
        self.assertEqual(scores, [0.7, 0.3, 0.4, 0.6, 0.4, 0.6])
        self.assertEqual(accepted, [1, 1, 1, 0])

    def test_services_regression_blocks_macro_gain(self):
        ref = dict.fromkeys(("Goods", "Realty", "Services", "Transport"), {"f1": 0.8})
        ref["macro_f1"] = 0.8
        new = dict(ref, Goods={"f1": 0.85}, Services={"f1": 0.799}, macro_f1=0.81225)
        self.assertFalse(passed(new, ref))


if __name__ == "__main__":
    unittest.main()
