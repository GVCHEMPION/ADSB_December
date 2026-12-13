import unittest
from unittest.mock import patch

from baseline import Encoded, VERTICALS
from v5_final import apply, require_pass


class FinalPairTests(unittest.TestCase):
    def test_strict_gate(self):
        prior = {v: {"f1": 0.8} for v in VERTICALS}
        metrics = dict(prior, macro_f1=0.86)
        audit = dict(phase="val", verified=True, passed=True)
        report = dict(metrics=metrics, passed=True)
        require_pass(report, audit, prior)
        for change in (dict(phase="fit"), dict(verified=False), dict(passed=False)):
            with self.assertRaises(ValueError):
                require_pass(report, {**audit, **change}, prior)
        for change in (dict(macro_f1=0.8452558064824605), dict(Services={"f1": 0.77})):
            with self.assertRaises(ValueError):
                require_pass(dict(report, metrics={**metrics, **change}), audit, prior)

    def test_only_switch_accepted_pairs(self):
        data = Encoded([dict(chat_id=str(i), vertical="Goods",
                             messages=[dict(side=False, text=t)])
                        for i, t in enumerate(["500 или 900"] * 3 + ["за 700"])])
        body = [0.8, 0.2] * 3 + [0.6]
        original = ["500", "500", "NONE", "700"]
        with patch("v5_final.pair_probabilities", return_value=[0.49, 0.5]):
            self.assertEqual(apply(None, data, body, body, original), ["900", "500", "NONE", "700"])
        with self.assertRaises(ValueError):
            apply(None, data, body, body, ["900", *original[1:]])

    def test_refuse_second_val(self):
        with patch("v5_final.load_head"), patch("v5_final.prior"), patch("v5_final.checked"), \
                patch("v5_final.digest", return_value="19d424038a373db9539ddcbbd61371c309a034bc66d46dbd2610403ff60823e6"), \
                patch("v5_final.CSV") as candidate, patch("v5_final.exclusive_write", side_effect=FileExistsError), \
                patch("v5_final.llm_final_annotations.load_external_rows") as loader:
            from v5_final import val
            candidate.exists.return_value = False
            with self.assertRaises(FileExistsError):
                val()
            loader.assert_not_called()
