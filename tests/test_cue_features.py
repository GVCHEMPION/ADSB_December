import hashlib
import unittest

import numpy as np

import cue_features as cue
import semantic_features as legacy
from candidates import Candidate, extract_candidates


def dialogue(buyer_texts, seller_texts=()):
    messages = [{"side": False, "text": text} for text in buyer_texts]
    messages.extend({"side": True, "text": text} for text in seller_texts)
    return messages, extract_candidates(messages)


def row_for(messages, target="5000", vertical="Goods", chat_id="c"):
    return {
        "chat_id": chat_id, "group": chat_id, "vertical": vertical,
        "target": target, "messages": messages,
    }


class ReadyWordTests(unittest.TestCase):
    def test_ready_whole_words_stay_bid_and_accept(self):
        for word in ("готов", "готова", "готовы", "готово"):
            self.assertTrue(cue._new_bid(word), word)
            self.assertTrue(cue._new_accept(word), word)
            self.assertIn("bid", cue._new_present(word))
            self.assertIn("accept", cue._new_present(word))

    def test_ready_prefix_words_never_match(self):
        for word in ("готовить", "готовлю", "готовим", "готовила", "приготовить"):
            self.assertFalse(cue._new_bid(word), word)
            self.assertFalse(cue._new_accept(word), word)
            self.assertNotIn("bid", cue._new_present(word))
            self.assertNotIn("accept", cue._new_present(word))

    def test_negated_ready_word_is_refusal_not_ready(self):
        self.assertFalse(cue._new_bid("неготов"))
        self.assertFalse(cue._new_accept("неготов"))
        self.assertIn("refusal", cue._new_present("неготов"))


class OfferTests(unittest.TestCase):
    def test_first_person_offers_and_explicit_own_past_are_bid(self):
        for text in (
            "предлагаю", "предлагаем", "предложу", "предложим",
            "я предлагал", "я предлагала", "я предложил", "я предложила",
            "мы предлагали", "мы предложили",
        ):
            self.assertTrue(cue._new_bid(text), text)
            self.assertIn("bid", cue._new_present(text), text)

    def test_bare_third_party_offers_are_not_bid(self):
        for text in (
            "предлагали", "предложили", "предлагал", "предложил", "предлагают",
            "предложит", "предложение", "предлагает",
        ):
            self.assertFalse(cue._new_bid(text), text)
            self.assertNotIn("bid", cue._new_present(text), text)


class RefusalTests(unittest.TestCase):
    def test_new_refusal_stems_present(self):
        for text in ("лишний", "лишнее", "перебор", "дороговато", "дороговат"):
            self.assertIn("refusal", cue._new_present(text), text)
            self.assertEqual(cue._new_intent(text), "refusal", text)

    def test_old_refusal_still_present(self):
        self.assertIn("refusal", cue._new_present("дорого"))
        self.assertIn("refusal", cue._new_present("неподходит"))


class WantTests(unittest.TestCase):
    def test_want_whole_word_is_bid(self):
        self.assertTrue(cue._new_bid("хочу"))
        self.assertIn("bid", cue._new_present("хочу"))
        self.assertFalse(cue._new_bid("хочуха"))
        self.assertNotIn("bid", cue._new_present("хочуха"))

    def test_negation_keeps_cue_and_sets_neg_feature(self):
        messages, candidates = dialogue(["не хочу 5000"])
        row = row_for(messages)
        features = cue.semantic_features(row, candidates[0], candidates)
        self.assertIn("sem:cue=bid", features)
        self.assertIn("sem:neg=before", features)
        self.assertTrue(cue._new_bid("не хочу"))


class LegacyIsolationTests(unittest.TestCase):
    def test_old_module_and_global_functions_are_untouched(self):
        self.assertEqual(legacy.BID[0:3], ("предлаг", "предлож", "дам"))
        self.assertIn("готов", legacy.BID)
        self.assertIn("готов", legacy.ACCEPT)
        self.assertEqual(legacy._present.__module__, "semantic_features")
        self.assertIsNot(cue._new_present, legacy._present)
        self.assertIn("bid", legacy._present("готовить"))
        self.assertIn("bid", legacy._present("предлагали"))
        self.assertNotIn("refusal", legacy._present("лишний"))

    def test_neutral_text_keeps_every_old_feature(self):
        messages, candidates = dialogue(["беру 5000 рублей", "беру 6000"])
        row = row_for(messages)
        for candidate in candidates:
            self.assertEqual(
                cue.semantic_features(row, candidate, candidates),
                legacy.semantic_features(row, candidate, candidates))

    def test_only_corrected_cues_change_features(self):
        counterexamples = ("готовить 5000", "предлагали 5000")
        positives = ("лишний 5000", "хочу 5000")
        for text in counterexamples:
            messages, candidates = dialogue([text])
            row = row_for(messages)
            old = legacy.semantic_features(row, candidates[0], candidates)
            new = cue.semantic_features(row, candidates[0], candidates)
            self.assertIn("sem:cue=bid", old, text)
            self.assertNotIn("sem:cue=bid", new, text)
            self.assertNotIn("sem:cue=accept", new, text)
        for text in positives:
            messages, candidates = dialogue([text])
            row = row_for(messages)
            old = legacy.semantic_features(row, candidates[0], candidates)
            new = cue.semantic_features(row, candidates[0], candidates)
            self.assertNotIn("sem:cue=refusal", old, text)
            self.assertNotIn("sem:cue=bid", old, text)
            self.assertTrue({"sem:cue=bid", "sem:cue=refusal"} & new, text)


class FeaturePreservationTests(unittest.TestCase):
    def test_roles_position_reference_and_bargain_are_preserved(self):
        messages, buyer_candidates = dialogue(
            ["5000", "хочу 6000"], ["продам 7000"])
        seller_text = messages[2]["text"]
        start = seller_text.index("7000")
        seller = Candidate(2, start, start + 4, "7000", 7000.0)
        candidates = buyer_candidates + [seller]
        row = row_for(messages)
        first = cue.semantic_features(row, buyer_candidates[0], candidates)
        last = cue.semantic_features(row, buyer_candidates[1], candidates)
        seller_features = cue.semantic_features(row, seller, candidates)
        self.assertIn("sem:pos=first", first)
        self.assertIn("sem:pos=middle", last)
        self.assertIn("sem:source=buyer", first)
        self.assertIn("sem:source=seller", seller_features)
        self.assertIn("sem:seller_price=yes", first)
        self.assertIn("sem:cue=bid", last)
        self.assertIn("sem:bargain=next", first)

    def test_reference_features_are_preserved(self):
        messages, candidates = dialogue(["5000", "видел 6000"])
        row = row_for(messages)
        features = cue.semantic_features(row, candidates[1], candidates)
        self.assertIn("sem:reference|Goods", features)
        self.assertIn("sem:ref|Goods|noseller", features)

    def test_no_fixed_none_filter_on_missing_target(self):
        messages, candidates = dialogue(["хочу 5000"])
        row = row_for(messages, target="NONE")
        features = cue.semantic_features(row, candidates[0], candidates)
        self.assertIn("sem:intent=bid", features)
        self.assertIn("sem:cue=bid", features)
        self.assertTrue(features)


class HashTests(unittest.TestCase):
    def test_semantic_hash_uses_first_four_bytes_big_endian(self):
        feature = None
        for name in ("sem:intent=bid", "sem:cue=bid", "sem:pos=first",
                     "sem:source=buyer", "sem:cat|Goods|bid"):
            digest = hashlib.sha256(name.encode("utf-8")).digest()
            big = int.from_bytes(digest[:4], "big") % cue.SEMANTIC_DIM
            little = int.from_bytes(digest[:4], "little") % cue.SEMANTIC_DIM
            if big != little:
                feature, expected = name, big
                self.assertNotEqual(little, big)
                break
        self.assertIsNotNone(feature)
        self.assertEqual(cue._slot(feature), expected)

    def test_semantic_vector_counts_distinct_features_once(self):
        messages, candidates = dialogue(["хочу 5000"])
        row = row_for(messages)
        features = cue.semantic_features(row, candidates[0], candidates)
        vector = cue.semantic_vector(row, candidates[0], candidates)
        self.assertEqual(len(vector), cue.SEMANTIC_DIM)
        self.assertEqual(sum(vector), len(features))
        self.assertTrue(np.isfinite(np.asarray(vector)).all())

    def test_semantic_block_is_empty_without_candidates(self):
        from types import SimpleNamespace

        messages, _ = dialogue(["без чисел"])
        data = SimpleNamespace(rows=[row_for(messages)], candidates=[],
                               row_ranges=[(0, 0)])
        block = cue.semantic_block(data)
        self.assertEqual(block.shape, (0, cue.SEMANTIC_DIM))
        self.assertEqual(block.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
