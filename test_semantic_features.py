import copy
import unittest

from candidates import extract_candidates
from semantic_features import semantic_features


def build(messages, vertical="Goods", target="NONE", chat_id="test"):
    row = {"chat_id": chat_id, "target": target, "vertical": vertical, "messages": messages}
    candidates = extract_candidates(messages)
    features = [semantic_features(row, candidate, candidates) for candidate in candidates]
    return row, candidates, features


def all_features(features):
    return set().union(*features) if features else set()


class SemanticFeatureTests(unittest.TestCase):
    def test_prefixed_and_stable(self):
        messages = [{"side": False, "text": "За 12,5к заберу"}]
        _, _, first = build(messages)
        _, _, second = build(messages)
        self.assertEqual(first, second)
        self.assertTrue(all(value.startswith("sem:") for value in all_features(first)))

    def test_client_selling_service(self):
        messages = [{"side": False, "text": "Здравствуйте, выкуп авто, оцените 500000"}]
        _, candidates, features = build(messages, vertical="Services")
        target = [f for c, f in zip(candidates, features) if c.text == "500000"][0]
        self.assertIn("sem:cue=sell_client", target)
        self.assertIn("sem:client_sell|Services", target)
        self.assertIn("sem:intent=sell_client", target)
        self.assertIn("sem:source=buyer", target)

    def test_buy_service(self):
        messages = [{"side": False, "text": "Ищу мастера, ремонт 5000"}]
        _, candidates, features = build(messages, vertical="Services")
        target = [f for c, f in zip(candidates, features) if c.text == "5000"][0]
        self.assertIn("sem:cue=buy_service", target)
        self.assertIn("sem:buy_service|Services", target)
        self.assertIn("sem:intent=buy_service", target)

    def test_historical_vs_direct_bid(self):
        messages = [
            {"side": False, "text": "Было 5 млн"},
            {"side": False, "text": "Готов 4500"},
        ]
        _, candidates, features = build(messages)
        pairs = {c.text: f for c, f in zip(candidates, features)}
        self.assertIn("sem:intent=historical", pairs["5 млн"])
        self.assertIn("sem:cue=historical", pairs["5 млн"])
        self.assertIn("sem:intent=bid", pairs["4500"])
        self.assertNotIn("sem:intent=historical", pairs["4500"])

    def test_comparison_vs_direct_bid(self):
        cases = (("В магазине дешевле 5000", "comparison"), ("Готов 4500", "bid"))
        for text, expected in cases:
            _, candidates, features = build([{"side": False, "text": text}])
            target = [f for c, f in zip(candidates, features) if c.text in text][0]
            self.assertIn(f"sem:intent={expected}", target)

    def test_negation_and_acceptance_near_amount(self):
        _, _, features = build([{"side": False, "text": "Не за 100000"}])
        self.assertIn("sem:neg=before", features[0])
        _, _, features = build([{"side": False, "text": "120000 да"}])
        self.assertIn("sem:accept=after", features[0])

    def test_decimal_amount_not_split(self):
        messages = [{"side": False, "text": "За 12,5к заберу"}]
        _, candidates, features = build(messages)
        pairs = {c.text: f for c, f in zip(candidates, features)}
        self.assertIn("sem:cue=bid", pairs["12,5к"])
        self.assertIn("sem:intent=bid", pairs["12,5к"])
        self.assertIn("sem:neg=none", pairs["12,5к"])

    def test_no_target_or_chat_id_leakage(self):
        messages = [{"side": False, "text": "Готов 4500"}]
        _, _, first = build(messages, target="4500", chat_id="a")
        _, _, second = build(messages, target="NONE", chat_id="b")
        self.assertEqual(first, second)

    def test_side_false_semantics(self):
        messages = [
            {"side": True, "text": "За 14000 отдам"},
            {"side": False, "text": "Готов 12000"},
        ]
        _, candidates, features = build(messages)
        self.assertEqual({c.text for c in candidates}, {"12000"})
        self.assertIn("sem:source=buyer", features[0])
        self.assertIn("sem:seller_price=yes", features[0])

    def test_previous_next_buyer_position(self):
        messages = [
            {"side": False, "text": "Готов 30"},
            {"side": False, "text": "27 возьму"},
        ]
        _, candidates, features = build(messages)
        pairs = {c.text: f for c, f in zip(candidates, features)}
        self.assertIn("sem:pos=first", pairs["30"])
        self.assertIn("sem:pos=last", pairs["27"])
        self.assertIn("sem:bargain=next", pairs["30"])
        self.assertIn("sem:bargain=prev", pairs["27"])

    def test_overlapping_money_mentions_share_position(self):
        messages = [{"side": False, "text": "За 30 тысяч ... затем 40"}]
        _, candidates, features = build(messages)
        pairs = {c.text: f for c, f in zip(candidates, features)}
        self.assertIn("sem:pos=first", pairs["30"])
        self.assertIn("sem:pos=first", pairs["30 тысяч"])
        self.assertIn("sem:offers=2", pairs["30"])
        self.assertIn("sem:offers=2", pairs["30 тысяч"])

    def test_reference_seller_category(self):
        messages = [
            {"side": True, "text": "Продана за 60000"},
            {"side": False, "text": "Было 5 млн"},
        ]
        _, candidates, features = build(messages)
        pairs = {c.text: f for c, f in zip(candidates, features)}
        self.assertIn("sem:ref|Goods|seller", pairs["5 млн"])

    def test_inputs_not_mutated(self):
        messages = [{"side": False, "text": "За 12,5к заберу"}]
        row, candidates, _ = build(messages)
        snapshot = copy.deepcopy(messages)
        semantic_features(row, candidates[0], candidates)
        self.assertEqual(row["messages"], snapshot)
        self.assertEqual(messages, snapshot)

    def test_feature_budget(self):
        messages = [{"side": False, "text": "Готов 4500"}]
        _, _, features = build(messages)
        for values in features:
            self.assertLessEqual(len(values), 70)


if __name__ == "__main__":
    unittest.main()
