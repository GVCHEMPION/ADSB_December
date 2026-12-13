import unittest

from candidates import extract_candidates
from seven_bargain import relation
from seven_raise import choose


class RaiseTests(unittest.TestCase):
    def test_scale_and_keep_literal(self):
        msgs = [dict(side=False, text="15 тысяч"), dict(side=False, text="16")]
        items = [c for c in extract_candidates(msgs) if c.text in ("15 тысяч", "16")]
        self.assertEqual(choose(items, [0.8, 0.6], "15 тысяч", "scaled"), "16")
        self.assertEqual(choose(items, [0.8, 0.4], "15 тысяч", "scaled"), "15 тысяч")
        self.assertEqual(choose(items, [0.8, 0.6], "NONE", "scaled"), "NONE")

    def test_lower_followup_does_not_replace_offer(self):
        items = extract_candidates([dict(side=False, text="16000"), dict(side=False, text="15000")])
        self.assertEqual(choose(items, [0.9, 0.8], "16000", "scaled"), "16000")

    def test_seller_after_offer_is_not_the_source(self):
        row = dict(messages=[dict(side=True, text="15000"), dict(side=False, text="12000"),
                             dict(side=True, text="12000")])
        item = extract_candidates(row["messages"])[0]
        self.assertEqual(relation(row, item), "discount")
        row["messages"][0]["text"] = "12000"
        self.assertEqual(relation(row, item), "echo")


if __name__ == "__main__":
    unittest.main()
