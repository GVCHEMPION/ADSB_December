import unittest
from unittest.mock import patch

from baseline import Encoded
from v5_pool import odds, pooled, select
import v5_odds_release


class EnsembleTest(unittest.TestCase):
    def test_test_data_blocked_without_verified_pass(self):
        with patch.object(v5_odds_release, "verified", return_value={}), \
                patch.object(v5_odds_release, "read_json", return_value={"val_report_sha256": "a"}), \
                patch.object(v5_odds_release, "checked", return_value={"passed": False}), \
                patch.object(v5_odds_release, "prior", return_value={"metrics": {}}), \
                patch.object(v5_odds_release.llm_final_annotations, "load_external_annotations") as loader:
            with self.assertRaisesRegex(ValueError, "No audited"):
                v5_odds_release.main()
            loader.assert_not_called()

    def test_vote(self):
        data = Encoded([dict(chat_id="0", vertical="Goods",
                             messages=[dict(side=False, text="500 или 900")])])
        rows = pooled(data, [0.8, 0.2], [0.2, 0.8])
        self.assertEqual(rows[0]["text"], "500")
        self.assertEqual(odds(rows, [0.4], [0.7], {"Goods": 0.4}, {"Goods": 0.7}), ["500"])
        self.assertEqual(odds(rows, [0.3], [0.7], {"Goods": 0.4}, {"Goods": 0.7}), ["NONE"])
        self.assertEqual(odds(rows, [1.0], [1.0], {"Goods": 1.1}, {"Goods": 0.7}), ["NONE"])
        with self.assertRaises(ValueError):
            pooled(data, [0.8], [0.2, 0.8])

    def test_selection(self):
        report = {k: dict(passed=True, leave_out=[0.1] * 5, interval=dict(low=0.01))
                  for k in ("odds", "joint")}
        self.assertEqual(select(report), "odds")
        report["joint"]["interval"]["low"] = 0.02
        self.assertEqual(select(report), "joint")
        report["joint"]["leave_out"][2] = 0
        report["odds"]["passed"] = False
        self.assertIsNone(select(report))
