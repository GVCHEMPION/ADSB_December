import unittest

from baseline import Encoded
from refusal import make_records
from v5_screen import offer_records, offer_scores


class OfferTest(unittest.TestCase):
    def setUp(self):
        data = Encoded([
            dict(chat_id=str(i), vertical="Services", target=target,
                 messages=[dict(side=False, text=text)])
            for i, (text, target) in enumerate([
                ("за 500 или 900", "900"), ("за 600", "NONE"), ("привет", "NONE")
            ])
        ])
        self.body = make_records(data, [0.8, 0.1, 0.3])
        self.encoder = make_records(data, [0.1, 0.9, 0.2])

    def test_wrong_price_still_has_offer(self):
        rows = offer_records(self.body, self.encoder)
        self.assertEqual(rows[0]["text"], "500")
        self.assertAlmostEqual(rows[0]["offer"][2], 0.8)
        blind = [{k: v for k, v in r.items() if k != "target"} for r in rows]
        scores = offer_scores(rows, blind)
        self.assertGreater(scores[0], scores[1])
        self.assertEqual(scores[2], 0.0)
        self.assertEqual(scores, offer_scores(rows, rows))
        with self.assertRaises(ValueError):
            offer_scores([dict(r, target="NONE") for r in rows], blind)

    def test_reject_misalignment(self):
        with self.assertRaises(ValueError):
            offer_records(self.body, self.encoder[::-1])
        with self.assertRaises(ValueError):
            offer_records(self.body, self.encoder[:-1])
