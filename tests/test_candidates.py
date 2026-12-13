import unittest

from candidates import Candidate, extract_candidates, parse_amount


def texts(messages):
    return [c.text for c in extract_candidates(messages)]


class CandidateTests(unittest.TestCase):
    def test_only_buyer_role(self):
        messages = [
            {"side": True, "text": "За 14000 отдам"},
            {"side": False, "text": "За 12 тысяч"},
        ]
        result = extract_candidates(messages)
        self.assertTrue(result)
        self.assertEqual({c.message for c in result}, {1})
        self.assertNotIn("14000", [c.text for c in result])

    def test_seller_only_gives_nothing(self):
        messages = [{"side": True, "text": "За 14000 отдам"}]
        self.assertEqual(extract_candidates(messages), [])

    def test_message_without_price(self):
        self.assertEqual(texts([{"side": False, "text": "Дорого, спасибо"}]), [])

    def test_decimal_k(self):
        text = "За 12,5к заберу"
        result = extract_candidates([{"side": False, "text": text}])
        target = [c for c in result if c.text == "12,5к"]
        self.assertEqual(len(target), 1)
        c = target[0]
        self.assertEqual((c.start, c.end, c.amount), (text.index("12,5к"), text.index("12,5к") + 5, 12500.0))
        self.assertIn("12,5", [x.text for x in result])

    def test_thousands_word(self):
        text = "Ну максимум 13 тысяч"
        result = extract_candidates([{"side": False, "text": text}])
        target = [c for c in result if c.text == "13 тысяч"]
        self.assertEqual(len(target), 1)
        self.assertEqual(target[0].amount, 13000.0)
        self.assertEqual(target[0].start, text.index("13 тысяч"))

    def test_rubles_with_spaces_and_dot(self):
        text = "За 12 500 руб. отдадите?"
        result = extract_candidates([{"side": False, "text": text}])
        found = {c.text: c for c in result}
        self.assertIn("12 500 руб.", found)
        self.assertIn("12 500 руб", found)
        self.assertIn("12 500", found)
        self.assertEqual(found["12 500 руб."].amount, 12500.0)

    def test_nbsp(self):
        text = "Могу предложить 5\u00a0000\u00a0₽"
        result = extract_candidates([{"side": False, "text": text}])
        found = {c.text: c for c in result}
        self.assertIn("5\u00a0000\u00a0₽", found)
        self.assertEqual(found["5\u00a0000\u00a0₽"].amount, 5000.0)
        self.assertIn("150\u00a0000\u00a0₽", texts([{"side": False, "text": "150\u00a0000\u00a0₽"}]))

    def test_dot_grouped_thousands(self):
        result = extract_candidates([{"side": False, "text": "200.000"}])
        self.assertEqual(result[0].text, "200.000")
        self.assertEqual(result[0].amount, 200000.0)

    def test_plain_decimals(self):
        self.assertEqual(parse_amount("4.4"), 4.4)
        self.assertEqual(parse_amount("1.1"), 1.1)
        self.assertEqual(parse_amount("9,8"), 9.8)
        self.assertEqual(parse_amount("200.000"), 200000.0)

    def test_range_full_and_upper_bound(self):
        text = "Рассмотрите 60-80 к"
        result = extract_candidates([{"side": False, "text": text}])
        found = {c.text: c for c in result}
        self.assertIn("60-80 к", found)
        self.assertIn("80 к", found)
        self.assertEqual(found["80 к"].amount, 80000.0)

    def test_word_numbers_and_slang(self):
        for text, expected in [
            ("пятьсот тысяч", "пятьсот тысяч"),
            ("миллион двести", "миллион двести"),
            ("сотку", "сотку"),
            ("лям 150", "лям 150"),
        ]:
            self.assertIn(expected, texts([{"side": False, "text": text}]))

    def test_masks_are_ignored(self):
        text = "5 <MASK>100</MASK> 300"
        result = extract_candidates([{"side": False, "text": text}])
        self.assertFalse(any("100" in c.text or "MASK" in c.text for c in result))
        self.assertIn("300", [c.text for c in result])

    def test_real_placeholders_hide_digits(self):
        text = "<ADDRESS_HOUSE-#1> <PHONE-#0> 500"
        result = extract_candidates([{"side": False, "text": text}])
        self.assertIn("500", [c.text for c in result])
        self.assertFalse(any("ADDRESS" in c.text or "PHONE" in c.text or "#" in c.text for c in result))
        self.assertFalse(any(c.text in {"1", "0", "#1", "#0"} for c in result))

    def test_literal_unicode_escape_ignored(self):
        text = r"цена \u0031\u0032 500"
        result = extract_candidates([{"side": False, "text": text}])
        self.assertIn("500", [c.text for c in result])
        self.assertFalse(any(c.text in {"1", "2", "12", "0031", "0032"} for c in result))

    def test_exact_bounds_and_no_outer_spaces(self):
        text = "  За 500 руб.  "
        result = extract_candidates([{"side": False, "text": text}])
        self.assertTrue(result)
        for c in result:
            self.assertEqual(c.text, text[c.start:c.end])
            self.assertEqual(c.text, c.text.strip())
        self.assertIn(("500 руб.", text.index("500"), text.index("500") + len("500 руб.")),
                      {(c.text, c.start, c.end) for c in result})

    def test_unique_keys_and_stable_order(self):
        text = "500 и 12,5к и 500"
        result = extract_candidates([{"side": False, "text": text}])
        keys = [(c.message, c.start, c.end) for c in result]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(keys, sorted(keys))

    def test_unit_variants(self):
        result = extract_candidates([{"side": False, "text": "50т.р."}])
        found = {c.text: c for c in result}
        self.assertIn("50т.р.", found)
        self.assertIn("50т.р", found)
        self.assertIn("50", found)
        self.assertEqual(found["50т.р."].amount, 50000.0)

    def test_cc_scale(self):
        self.assertEqual(parse_amount("1кк"), 1000000.0)
        self.assertEqual(parse_amount("2.5кк"), 2500000.0)
        self.assertEqual(parse_amount("2,2 млн.руб"), 2200000.0)
        self.assertEqual(parse_amount("24 тысяч рублей"), 24000.0)

    def test_colon_grouped_amount(self):
        self.assertEqual(parse_amount("10:000 тр"), 10000000.0)
        self.assertEqual(parse_amount("500:000₽"), 500000.0)

    def test_candidate_is_frozen(self):
        c = Candidate(0, 0, 3, "500", 500.0)
        with self.assertRaises(Exception):
            c.text = "600"


if __name__ == "__main__":
    unittest.main()
