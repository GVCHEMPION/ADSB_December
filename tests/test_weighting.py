import inspect
import math
import unittest
from types import SimpleNamespace

import torch

from baseline import candidate_loss, dialog_weights, fit_model


def fake_data(row_ranges, labels):
    return SimpleNamespace(candidates=[object()] * len(labels), row_ranges=list(row_ranges),
                           labels=torch.tensor(labels, dtype=torch.float32))


class NoLeak:
    def __init__(self, row_ranges, total):
        self.row_ranges = row_ranges
        self.candidates = [None] * total

    def __getattr__(self, name):
        raise AssertionError(f"unexpected attribute access: {name}")


class FakeBatchData:
    def __init__(self, labels, row_ranges):
        self.candidates = list(range(len(labels)))
        self.row_ranges = row_ranges
        self.rows = []
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def batch(self, start, end, device):
        n = end - start
        return (torch.zeros(n, dtype=torch.long),
                torch.arange(n, dtype=torch.long),
                self.labels[start:end].to(device))


class DialogWeightsTest(unittest.TestCase):
    def test_row_sums_equal_across_chat_sizes(self):
        data = fake_data([(0, 1), (1, 4), (4, 12)], [0.0] * 12)
        weights = dialog_weights(data)
        sums = [float(weights[a:b].sum()) for a, b in data.row_ranges]
        self.assertTrue(torch.allclose(torch.tensor(sums), torch.full((3,), sums[0])))
        self.assertAlmostEqual(sums[0], 12 / 3, places=6)

    def test_mean_weight_is_one(self):
        weights = dialog_weights(fake_data([(0, 3), (3, 11)], [0.0] * 11))
        self.assertAlmostEqual(float(weights.mean()), 1.0, places=6)
        self.assertEqual(weights.dtype, torch.float32)

    def test_empty_rows_contribute_nothing(self):
        data = fake_data([(0, 0), (0, 3), (3, 3), (3, 8)], [0.0] * 8)
        weights = dialog_weights(data)
        self.assertEqual(len(weights), 8)
        self.assertAlmostEqual(float(weights.sum()), 8.0, places=4)
        self.assertAlmostEqual(float(weights[0:3].sum()), float(weights[3:8].sum()), places=6)

    def test_all_empty_returns_empty_tensor(self):
        weights = dialog_weights(fake_data([(0, 0), (0, 0)], []))
        self.assertEqual(weights.numel(), 0)
        self.assertEqual(weights.dtype, torch.float32)

    def test_uses_only_ranges_and_candidate_count(self):
        weights = dialog_weights(NoLeak([(0, 2), (2, 5)], 5))
        self.assertEqual(len(weights), 5)

    def test_invalid_ranges_raise(self):
        with self.assertRaises(ValueError):
            dialog_weights(fake_data([(0, 2), (3, 5)], [0.0] * 5))
        with self.assertRaises(ValueError):
            dialog_weights(fake_data([(0, 2)], [0.0] * 3))

    def test_unit_weights_match_legacy_mean(self):
        logits = torch.tensor([0.3, -1.2, 2.0, 0.0])
        labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
        legacy = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
        self.assertAlmostEqual(float(candidate_loss(logits, labels)), float(legacy), places=7)
        self.assertAlmostEqual(float(candidate_loss(logits, labels, torch.ones_like(logits))),
                               float(legacy), places=7)

    def test_hand_computed_weighted_bce(self):
        logits = torch.zeros(2)
        labels = torch.tensor([1.0, 0.0])
        weights = torch.tensor([2.0, 0.0])
        self.assertAlmostEqual(float(candidate_loss(logits, labels, weights)), math.log(2), places=6)

    def test_weighted_loss_has_finite_gradients(self):
        logits = torch.zeros(3, requires_grad=True)
        loss = candidate_loss(logits, torch.tensor([1.0, 0.0, 1.0]), torch.tensor([1.0, 2.0, 0.5]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_weights_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            candidate_loss(torch.zeros(3), torch.zeros(3), torch.ones(2))

    def test_default_signature_unchanged(self):
        parameters = list(inspect.signature(fit_model).parameters.values())
        self.assertEqual(parameters[-1].name, "dialog_weighting")
        self.assertIs(parameters[-1].default, False)

    def test_fit_model_dialog_weighting_runs(self):
        fit = FakeBatchData([1.0, 0.0, 0.0, 1.0], [(0, 2), (2, 4)])
        tune = FakeBatchData([], [])
        checkpoint, history = fit_model(fit, tune, 1, torch.device("cpu"), False, 0.01,
                                        dialog_weighting=True)
        self.assertIsNotNone(checkpoint)
        self.assertEqual(len(history), 1)
        self.assertTrue(math.isfinite(history[0]["loss"]))


if __name__ == "__main__":
    unittest.main()
