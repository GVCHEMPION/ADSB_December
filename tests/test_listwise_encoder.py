import random
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from encoder import PriceModel
from listwise_encoder import (
    MAX_SINGLE_GROUP, ListwiseTokenized, batch_loss, group_batches, listwise_counts,
    predict_logits, row_groups, row_listwise_loss, row_softmax,
)


def fake_data(specs):
    rows = []
    candidates = []
    ranges = []
    for index, (target, texts) in enumerate(specs):
        start = len(candidates)
        for offset, text in enumerate(texts):
            candidates.append(SimpleNamespace(
                text=text, message=0, start=offset, end=offset + len(text), amount=0.0))
        ranges.append((start, len(candidates)))
        rows.append({
            "chat_id": f"c{index}", "group": f"g{index}", "vertical": "Goods",
            "target": target, "messages": [{"side": False, "text": " ".join(texts)}],
        })
    return SimpleNamespace(rows=rows, candidates=candidates, row_ranges=ranges)


class LossTests(unittest.TestCase):
    def test_logsumexp_supports_large_logits_with_finite_gradients(self):
        logits = torch.tensor([1e4, -1e4, 3.0], dtype=torch.float32, requires_grad=True)
        loss = row_listwise_loss(logits, [0, 2])
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(bool(torch.all(torch.isfinite(logits.grad))))

    def test_none_numerator_uses_the_virtual_zero_logit(self):
        logits = torch.tensor([0.3, -0.2, 1.0])
        expected = torch.logsumexp(torch.tensor([0.3, -0.2, 1.0, 0.0]), dim=0)
        self.assertAlmostEqual(
            float(row_listwise_loss(logits, None)), float(expected), places=6)

    def test_every_multi_gold_mention_is_positive(self):
        logits = torch.tensor([0.3, -0.2, 1.0])
        expected = (
            torch.logsumexp(torch.tensor([0.3, -0.2, 1.0, 0.0]), dim=0)
            - torch.logsumexp(torch.tensor([0.3, 1.0]), dim=0)
        )
        self.assertAlmostEqual(
            float(row_listwise_loss(logits, [0, 2])), float(expected), places=6)

    def test_missing_gold_rows_are_excluded_from_the_fit_loss(self):
        logits = torch.tensor([10.0, 10.0, 0.1, 0.2])
        groups = [
            {"start": 0, "end": 2, "positives": [], "none_gold": False,
             "missing_gold": True},
            {"start": 2, "end": 4, "positives": [1], "none_gold": False,
             "missing_gold": False},
        ]
        loss = batch_loss(logits, groups)
        expected = row_listwise_loss(logits[2:4], [1])
        self.assertAlmostEqual(float(loss), float(expected), places=6)
        only_missing = [groups[0]]
        self.assertIsNone(batch_loss(logits[:2], only_missing))

    def test_none_row_and_gold_row_are_averaged_per_dialogue(self):
        logits = torch.tensor([0.5, -0.5, 2.0])
        groups = [
            {"start": 0, "end": 2, "positives": [], "none_gold": True,
             "missing_gold": False},
            {"start": 2, "end": 3, "positives": [0], "none_gold": False,
             "missing_gold": False},
        ]
        expected = torch.stack([
            row_listwise_loss(logits[0:2], None), row_listwise_loss(logits[2:3], [0]),
        ]).mean()
        self.assertAlmostEqual(float(batch_loss(logits, groups)), float(expected), places=6)


class GroupTests(unittest.TestCase):
    def test_row_groups_flag_none_missing_and_duplicate_gold(self):
        data = fake_data([("5", ["5", "5", "7"]), ("NONE", ["7"]), ("9", ["8"]), ("NONE", [])])
        groups = row_groups(data)
        self.assertEqual(groups[0]["positives"], [0, 1])
        self.assertFalse(groups[0]["none_gold"])
        self.assertTrue(groups[1]["none_gold"])
        self.assertTrue(groups[2]["missing_gold"])
        self.assertEqual(groups[3]["start"], groups[3]["end"])
        counts = listwise_counts(data)
        self.assertEqual(counts["positive_mentions"], 2)
        self.assertEqual(counts["multi_positive_rows"], 1)
        self.assertEqual(counts["missing_gold_rows"], 1)
        self.assertEqual(counts["empty_rows"], 1)

    def test_batches_keep_dialogues_whole_and_respect_budget(self):
        sizes = [20, 20, 5, 40, 2]
        data = fake_data([("NONE", [str(index)] * size) for index, size in enumerate(sizes)])
        batches = group_batches(data, budget=32, max_single=62)
        seen = sorted(index for batch in batches for index in batch)
        self.assertEqual(seen, list(range(len(sizes))))
        for batch in batches:
            total = sum(data.row_ranges[index][1] - data.row_ranges[index][0]
                        for index in batch)
            if len(batch) > 1:
                self.assertLessEqual(total, 32)
            else:
                self.assertLessEqual(total, 62)
        big = [batch for batch in batches if batch == [3]]
        self.assertEqual(big, [[3]])
        with self.assertRaises(ValueError):
            group_batches(fake_data([("NONE", ["1"] * (MAX_SINGLE_GROUP + 1))]),
                          budget=32, max_single=MAX_SINGLE_GROUP)

    def test_seed_shuffles_row_order_deterministically(self):
        data = fake_data([("NONE", [str(index)]) for index in range(8)])
        first = group_batches(data, budget=1, rng=random.Random(7))
        second = group_batches(data, budget=1, rng=random.Random(7))
        other = group_batches(data, budget=1, rng=random.Random(8))
        self.assertEqual(first, second)
        self.assertNotEqual(first, other)
        self.assertEqual(sorted(index for batch in first for index in batch), list(range(8)))


class ModelAndInferenceTests(unittest.TestCase):
    def test_price_model_state_keys_are_unchanged(self):
        class TinyEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=4)
                self.proj = nn.Linear(1, 4)

        model = PriceModel(TinyEncoder(), marker_id=1)
        self.assertEqual(
            list(model.state_dict()), ["encoder.proj.weight", "encoder.proj.bias",
                                       "head.weight", "head.bias"])
        self.assertEqual(PriceModel.__mro__[1], nn.Module)

    def test_listwise_tokenized_extends_llm_rewrite_tokenized(self):
        from llm_rewriting import LLMRewriteTokenized
        self.assertTrue(issubclass(ListwiseTokenized, LLMRewriteTokenized))

    def test_predict_logits_and_softmax_diagnostic(self):
        class Constant(nn.Module):
            def forward(self, **batch):
                return torch.tensor([2.0, 0.0, 0.0])

        data = fake_data([("5", ["5", "7"]), ("NONE", []), ("9", ["9"])])
        data.batch = lambda indices, device: ({}, torch.zeros(len(indices)))
        logits = predict_logits(Constant(), data, "cpu")
        self.assertEqual(logits, [2.0, 0.0, 0.0])
        rows = row_softmax(data, logits)
        self.assertAlmostEqual(
            rows[0]["max_probability"],
            float(torch.softmax(torch.tensor([2.0, 0.0]), 0)[0]))
        self.assertEqual(rows[0]["argmax_text"], "5")
        self.assertEqual(rows[1]["max_probability"], 0.0)
        self.assertIsNone(rows[1]["argmax_text"])
