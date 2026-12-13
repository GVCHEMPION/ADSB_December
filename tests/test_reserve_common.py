import unittest
from unittest.mock import patch

import reserve_common as rc


class ReserveCommonTests(unittest.TestCase):
    def test_metric_line_includes_all_four_categories(self):
        result = {"macro_f1": 0.8, **{
            name: {"f1": index / 10}
            for index, name in enumerate(rc.VERTICALS)
        }}
        self.assertEqual(list(rc.metric_line(result)), ["macro_f1", *rc.VERTICALS])

    def test_summary_compares_against_supplied_chain_control(self):
        reference = {"macro_f1": 0.85, **{
            name: {"f1": 0.85} for name in rc.VERTICALS
        }}
        result = {"macro_f1": 0.84, **{
            name: {"f1": 0.84} for name in rc.VERTICALS
        }}
        control = {
            "metrics": reference, "macro_f1": 0.85,
            "records": [], "texts": [],
        }
        folds = [{
            "metrics": result, "control": {"fold_metric": reference},
        } for _ in range(5)]
        with patch("cb_crossfit_trial.metrics", return_value=result), patch(
                "cb_crossfit_trial.paired_interval",
                return_value={"low": 0.001, "high": 0.02}):
            report = rc.summarize([], [], control, folds, "new_candidate")
        self.assertFalse(report["passed"])
        self.assertIsNone(report["winner"])
        self.assertIn("frozen v4 chain", report["gates"]["primary_macro_interval"]["criterion"])
        self.assertAlmostEqual(report["gates"]["primary_macro_interval"]["macro_delta"], -0.01)


if __name__ == "__main__":
    unittest.main()
