import unittest

from baseline import Encoded
from bge_signal_trial import VARIANTS, enrich, predict
from refusal import fit_rejector, reject_scores


class SignalTrialTest(unittest.TestCase):
    def test_control_and_target_blind_scoring(self):
        rows = [
            {"chat_id": str(i), "vertical": "Services", "target": target,
             "messages": [{"text": text, "side": False}]}
            for i, (text, target) in enumerate([
                ("за 500", "500"), ("за 600", "NONE"), ("привет", "NONE")
            ])
        ]
        data = Encoded(rows)
        records = enrich(data, [0.8, 0.4], [0.9, 0.3])
        blind = [{k: v for k, v in r.items() if k != "target"} for r in records]
        self.assertEqual(predict(records, blind, "baseline"),
                         reject_scores(fit_rejector(records), records))
        for key in VARIANTS:
            scores = predict(records, blind, key)
            self.assertEqual(scores, predict(records, records, key))
            self.assertEqual(scores[-1], 0.0)
            self.assertTrue(all(0 <= p <= 1 for p in scores))
