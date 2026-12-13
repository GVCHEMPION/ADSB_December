import unittest
from types import SimpleNamespace

import torch

from candidates import Candidate, extract_candidates
from encoder import PriceModel, Tokenized, make_text_pair, predict_scores, train_model


def make_row(text="За 12,5к заберу", vertical="Goods", target="NONE", messages=None):
    messages = messages or [{"side": False, "text": text}]
    return {"chat_id": "x", "target": target, "vertical": vertical, "messages": messages}


def pick(row, text):
    return next(c for c in extract_candidates(row["messages"]) if c.text == text)


class StubTokenizer:
    def __init__(self, drop_markers=False, truncate_tail=False):
        self.vocab = {"[PRICE]": 990, "[/PRICE]": 991}
        self.drop_markers = drop_markers
        self.truncate_tail = truncate_tail
        self.pad_token_id = 0

    def convert_tokens_to_ids(self, token):
        return self.vocab[token]

    def _encode(self, text):
        ids = []
        index = 0
        while index < len(text):
            token = next((t for t in ("[/PRICE]", "[PRICE]") if text.startswith(t, index)), None)
            if token:
                if not self.drop_markers:
                    ids.append(self.vocab[token])
                index += len(token)
            else:
                ids.append(100 + ord(text[index]) % 90)
                index += 1
        return ids

    def __call__(self, query, context, truncation=None, padding=False, max_length=None, return_attention_mask=True):
        left = [2] + self._encode(query) + [3]
        right = [2] + self._encode(context) + [3]
        if truncation == "only_second" and max_length is not None:
            limit = max(0, max_length - len(left))
            if len(right) > limit:
                right = right[-limit:] if limit and self.truncate_tail else right[:limit]
        ids = left + right
        return {
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
            "token_type_ids": [0] * len(left) + [1] * len(right),
        }

    def pad(self, features, padding=True, return_tensors="pt"):
        width = max(len(feature["input_ids"]) for feature in features)
        ids, mask, types = [], [], []
        for feature in features:
            gap = width - len(feature["input_ids"])
            ids.append(feature["input_ids"] + [self.pad_token_id] * gap)
            mask.append(feature["attention_mask"] + [0] * gap)
            types.append(feature["token_type_ids"] + [0] * gap)
        return {
            "input_ids": torch.tensor(ids),
            "attention_mask": torch.tensor(mask),
            "token_type_ids": torch.tensor(types),
        }


class FakeEncoder(torch.nn.Module):
    def __init__(self, hidden=8):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden)
        self.embedding = torch.nn.Embedding(1024, hidden)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


class EncoderTests(unittest.TestCase):
    def test_query_contains_category_and_price(self):
        row = make_row(vertical="Transport", text="За 12,5к заберу")
        query, _ = make_text_pair(row, pick(row, "12,5к"))
        self.assertIn("Транспорт", query)
        self.assertIn("12,5к", query)

    def test_context_marks_exact_amount(self):
        row = make_row(text="За 12,5к заберу")
        _, context = make_text_pair(row, pick(row, "12,5к"))
        self.assertIn("[PRICE]12,5к[/PRICE]", context)

    def test_context_uses_roles_and_time_tags(self):
        messages = [
            {"side": False, "text": "Есть скидка"},
            {"side": True, "text": "Дорого"},
            {"side": False, "text": "За 500 возьму"},
            {"side": True, "text": "Хорошо"},
            {"side": False, "text": "Договорились"},
        ]
        row = make_row(messages=messages)
        _, context = make_text_pair(row, pick(row, "500"))
        for label in ("Ранее Покупатель", "Ранее Продавец", "Затем Продавец", "Затем Покупатель"):
            self.assertIn(label, context)

    def test_does_not_read_forbidden_fields(self):
        class Guard(dict):
            def __getitem__(self, key):
                if key in {"target", "chat_id", "id", "group"}:
                    raise AssertionError(key)
                return super().__getitem__(key)

            def get(self, key, default=None):
                if key in {"target", "chat_id", "id", "group"}:
                    raise AssertionError(key)
                return super().get(key, default)

        row = Guard(make_row(text="За 500 возьму"))
        query, context = make_text_pair(row, pick(row, "500"))
        self.assertIn("500", query)
        self.assertIn("[PRICE]500[/PRICE]", context)

    def test_removes_masks_and_unicode_escapes(self):
        text = r"За <MASK-1> 500 \u0031\u0032 руб"
        row = make_row(text=text)
        candidate = pick(row, "500")
        query, context = make_text_pair(row, candidate)
        self.assertEqual(candidate.text, "500")
        for fragment in (query, context):
            self.assertNotIn("<", fragment)
            self.assertNotIn("\\u0031", fragment)

    def test_neutralizes_marker_injection(self):
        messages = [{"side": False, "text": "За [PRICE] 500 [/PRICE] возьму"}]
        row = make_row(messages=messages)
        _, context = make_text_pair(row, pick(row, "500"))
        self.assertEqual(context.count("[PRICE]"), 1)
        self.assertEqual(context.count("[/PRICE]"), 1)
        self.assertIn("[PRICE]500[/PRICE]", context)

    def test_rejects_seller_candidate(self):
        row = make_row(messages=[{"side": True, "text": "500"}])
        with self.assertRaises(ValueError):
            make_text_pair(row, Candidate(0, 0, 3, "500", 500.0))
        with self.assertRaises(ValueError):
            make_text_pair(row, SimpleNamespace(message=0, start=0, end=3, text="500", side=True))

    def test_preserves_candidate_text(self):
        messages = [{"side": False, "text": "За <MASK> 500 и 12,5к возьму"}]
        row = make_row(messages=messages)
        data = Tokenized([row], StubTokenizer())
        self.assertEqual([c.text for c in data.candidates], [c.text for c in extract_candidates(messages)])

    def test_tokenized_ranges_labels_and_batch(self):
        rows = [make_row(text="За 500 возьму", target="500"),
                make_row(text="За 700 возьму", target="NONE")]
        data = Tokenized(rows, StubTokenizer(), max_length=64)
        self.assertEqual(data.row_ranges, [(0, 1), (1, 2)])
        self.assertEqual(data.labels.tolist(), [1.0, 0.0])
        self.assertEqual(len(data.features), 2)
        batch, labels = data.batch([0, 1], "cpu")
        self.assertEqual(batch["input_ids"].shape[0], 2)
        self.assertEqual(batch["input_ids"].shape, batch["attention_mask"].shape)
        self.assertEqual(labels.tolist(), [1.0, 0.0])
        empty, empty_labels = data.batch([], "cpu")
        self.assertEqual(empty, {})
        self.assertEqual(empty_labels.numel(), 0)

    def test_tokenized_marker_fallback(self):
        messages = [
            {"side": False, "text": "Первый " + "а" * 100},
            {"side": True, "text": "Продавец " + "б" * 100},
            {"side": False, "text": "500"},
            {"side": True, "text": "Ответ " + "в" * 100},
            {"side": False, "text": "Ещё " + "г" * 100},
        ]
        row = make_row(messages=messages)
        data = Tokenized([row], StubTokenizer(truncate_tail=True), max_length=52)
        self.assertEqual(data.marker_fallbacks, 1)
        ids = data.features[0]["input_ids"]
        self.assertEqual(ids.count(990), 1)
        self.assertEqual(ids.count(991), 1)

    def test_tokenized_raises_when_markers_always_lost(self):
        with self.assertRaises(ValueError):
            Tokenized([make_row(text="За 500 возьму")], StubTokenizer(drop_markers=True), max_length=64)

    def test_price_model_shape_and_gradient(self):
        data = Tokenized([make_row(text="За 500 возьму", target="500")], StubTokenizer(), max_length=64)
        model = PriceModel(FakeEncoder(), 990)
        self.assertIs(model.encoder.config.hidden_size, 8)
        self.assertEqual(model.head.in_features, 16)
        batch, labels = data.batch([0], "cpu")
        logits = model(**batch)
        self.assertEqual(logits.shape, (1,))
        torch.nn.functional.binary_cross_entropy_with_logits(logits, labels).backward()
        self.assertIsNotNone(model.encoder.embedding.weight.grad)
        self.assertIsNotNone(model.head.weight.grad)
        self.assertTrue(bool(torch.isfinite(model.encoder.embedding.weight.grad).all()))

    def test_price_model_rejects_marker_errors(self):
        model = PriceModel(FakeEncoder(), 990)
        with self.assertRaises(ValueError):
            model(input_ids=torch.tensor([[2, 990, 3, 990, 4]]))
        with self.assertRaises(ValueError):
            model(input_ids=torch.tensor([[2, 3, 4]]))
        with self.assertRaises(ValueError):
            model(input_ids=torch.tensor([2, 990, 3]))

    def test_train_model_single_epoch(self):
        rows = [make_row(text="За 500 возьму", target="500"),
                make_row(text="За 600 возьму", target="NONE"),
                make_row(text="За 700 возьму", target="700")]
        data = Tokenized(rows, StubTokenizer(), max_length=64)
        model = PriceModel(FakeEncoder(), 990)
        before = [parameter.detach().clone() for parameter in model.head.parameters()]
        history = train_model(model, data, "cpu", epochs=1, batch_size=2, seed=2841)
        self.assertEqual([entry["epoch"] for entry in history], [1])
        self.assertTrue(0.0 <= history[0]["loss"] < float("inf"))
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, model.head.parameters())))

    def test_train_model_validation(self):
        data = Tokenized([make_row(text="За 500 возьму")], StubTokenizer(), max_length=64)
        model = PriceModel(FakeEncoder(), 990)
        with self.assertRaises(ValueError):
            train_model(model, data, "cpu", epochs=0)
        with self.assertRaises(ValueError):
            train_model(model, data, "cpu", batch_size=0)
        with self.assertRaises(ValueError):
            train_model(model, Tokenized([], StubTokenizer()), "cpu")
        poisoned = PriceModel(FakeEncoder(), 990)
        with torch.no_grad():
            poisoned.head.weight.fill_(float("nan"))
        with self.assertRaises(ValueError):
            train_model(poisoned, data, "cpu", epochs=1)

    def test_predict_scores_order_empty_and_finite(self):
        rows = [make_row(text="За 500 возьму"), make_row(text="За 600 возьму"), make_row(text="За 700 возьму")]
        data = Tokenized(rows, StubTokenizer(), max_length=64)
        model = PriceModel(FakeEncoder(), 990)
        scores = predict_scores(model, data, "cpu", batch_size=2)
        self.assertEqual(len(scores), len(data.candidates))
        self.assertTrue(all(0.0 <= score <= 1.0 for score in scores))
        self.assertEqual(scores, predict_scores(model, data, "cpu", batch_size=2))
        self.assertEqual(predict_scores(model, Tokenized([], StubTokenizer()), "cpu"), [])
        poisoned = PriceModel(FakeEncoder(), 990)
        with torch.no_grad():
            poisoned.head.weight.fill_(float("nan"))
        with self.assertRaises(ValueError):
            predict_scores(poisoned, data, "cpu")


if __name__ == "__main__":
    unittest.main()
