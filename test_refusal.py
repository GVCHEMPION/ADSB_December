import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from candidates import Candidate
from refusal import (RejectionModel, _features, fit_rejector, make_records, reject_scores,
                     stable_thresholds)


def row(chat_id="1", target="NONE", vertical="Goods", group=None, size=1):
    result = {"chat_id": chat_id, "vertical": vertical,
              "messages": [{"side": False, "text": "x"} for _ in range(size)]}
    if target != "__MISSING__":
        result["target"] = target
    if group is not None:
        result["group"] = group
    return result


def entry(text, target, score, chat_id="1", vertical="Goods"):
    return ({"chat_id": chat_id, "vertical": vertical, "target": target}, score, text)


def dataset(rows, texts):
    candidates = [Candidate(0, index, index + 1, text, None) for index, text in enumerate(texts)]
    return SimpleNamespace(rows=rows, candidates=candidates, row_ranges=[(0, len(texts))])


def record(text="10", target="10", vertical="Goods", score=0.9, second=0.1, n_unique=2,
           n_candidates=3, best_occurrences=1, n_messages=2, has_unit=False):
    result = {"text": text, "vertical": vertical, "score": score,
              "second_score": second, "n_unique": n_unique, "n_candidates": n_candidates,
              "best_occurrences": best_occurrences, "n_messages": n_messages, "has_unit": has_unit}
    if target != "__MISSING__":
        result["target"] = target
    return result


class StableThresholdTests(unittest.TestCase):
    def test_disconnected_near_optimal_segments(self):
        best = [entry("a", "a", 0.9), entry("b", "NONE", 0.8),
                entry("c", "NONE", 0.7), entry("d", "d", 0.6)]
        thresholds = stable_thresholds(best, tolerance=0.2)
        self.assertEqual(thresholds["Goods"], 0.9)
        self.assertEqual(thresholds["Transport"], 1.1)

    def test_zero_tolerance_returns_exact_maximum(self):
        best = [entry("a", "a", 0.9), entry("b", "b", 0.8), entry("c", "NONE", 0.7)]
        self.assertEqual(stable_thresholds(best, tolerance=0.0)["Goods"], 0.8)

    def test_ties_share_cutoff(self):
        best = [entry("a", "a", 0.8), entry("b", "NONE", 0.8), entry("c", "c", 0.7)]
        self.assertEqual(stable_thresholds(best, tolerance=0)["Goods"], 0.7)

    def test_zero_positives(self):
        best = [entry("a", "NONE", 0.9), entry("b", "NONE", 0.8)]
        self.assertEqual(stable_thresholds(best)["Goods"], 1.1)

    def test_no_correct_prediction(self):
        best = [entry("a", "z", 0.9), entry("b", "z", 0.8)]
        self.assertEqual(stable_thresholds(best)["Goods"], 1.1)

    def test_empty_input(self):
        self.assertEqual(set(stable_thresholds([])), {"Goods", "Transport", "Realty", "Services"})
        self.assertTrue(all(value == 1.1 for value in stable_thresholds([]).values()))

    def test_invalid_tolerance_and_score(self):
        with self.assertRaises(ValueError):
            stable_thresholds([], tolerance=-0.1)
        with self.assertRaises(ValueError):
            stable_thresholds([], tolerance=math.nan)
        with self.assertRaises(ValueError):
            stable_thresholds([entry("a", "a", 1.5)])
        with self.assertRaises(ValueError):
            stable_thresholds([entry("a", "a", math.inf)])


class MakeRecordsTests(unittest.TestCase):
    def test_unique_text_margin_ignores_duplicate(self):
        data = dataset([row(target="12,5к")], ["12,5к", "100", "12,5к"])
        result = make_records(data, [0.9, 0.7, 0.8])
        self.assertEqual(result[0]["text"], "12,5к")
        self.assertEqual(result[0]["score"], 0.9)
        self.assertEqual(result[0]["second_score"], 0.7)
        self.assertEqual(result[0]["n_unique"], 2)
        self.assertEqual(result[0]["n_candidates"], 3)
        self.assertEqual(result[0]["best_occurrences"], 2)
        self.assertTrue(result[0]["has_unit"])

    def test_best_tie_keeps_first_candidate(self):
        data = dataset([row(target="20")], ["10", "20"])
        result = make_records(data, [0.5, 0.5])
        self.assertEqual(result[0]["text"], "10")
        self.assertEqual(result[0]["second_score"], 0.5)

    def test_empty_candidates(self):
        data = dataset([row(size=3)], [])
        result = make_records(data, [])
        self.assertEqual(result[0]["text"], "NONE")
        self.assertEqual(result[0]["score"], 0.0)
        self.assertEqual(result[0]["second_score"], 0.0)
        self.assertEqual(result[0]["n_unique"], 0)
        self.assertEqual(result[0]["n_candidates"], 0)
        self.assertEqual(result[0]["best_occurrences"], 0)
        self.assertEqual(result[0]["n_messages"], 3)
        self.assertFalse(result[0]["has_unit"])

    def test_score_count_mismatch(self):
        data = dataset([row()], ["10"])
        with self.assertRaises(ValueError):
            make_records(data, [])

    def test_invalid_scores_are_rejected(self):
        data = dataset([row()], ["10"])
        for score in (math.nan, math.inf, -0.1, 1.5):
            with self.assertRaises(ValueError):
                make_records(data, [score])

    def test_missing_target_is_allowed_for_inference(self):
        result = make_records(dataset([row(target="__MISSING__")], ["10"]), [0.9])
        self.assertNotIn("target", result[0])
        self.assertEqual(result[0]["text"], "10")

    def test_target_does_not_change_features(self):
        first = make_records(dataset([row(target="10")], ["10"]), [0.9])[0]
        second = make_records(dataset([row(target="20")], ["10"]), [0.9])[0]
        first.pop("target")
        second.pop("target")
        self.assertEqual(first, second)

    def test_group_defaults_to_chat_id(self):
        result = make_records(dataset([row(chat_id="abc")], ["10"]), [0.9])
        self.assertEqual(result[0]["group"], "abc")
        result = make_records(dataset([row(chat_id="abc", group="g")], ["10"]), [0.9])
        self.assertEqual(result[0]["group"], "g")


class RejectionTests(unittest.TestCase):
    def test_fit_requires_train_records_and_both_classes(self):
        with self.assertRaises(ValueError):
            fit_rejector([record(text="NONE", target="NONE")])
        with self.assertRaises(ValueError):
            fit_rejector([record(target="10"), record(text="20", target="20")])

    def test_fit_rejects_missing_target(self):
        with self.assertRaises(ValueError):
            fit_rejector([record(target="10"), record(target="__MISSING__")])

    def test_constant_columns_use_unit_scale(self):
        train = [record(target="10", has_unit=True),
                 record(text="10", target="NONE", has_unit=True)]
        model = fit_rejector(train)
        self.assertTrue(torch.all(model.std == 1.0))
        sparse = record(vertical="Unknown", target="10", has_unit=True)
        features = torch.tensor([_features(sparse)], dtype=torch.float32)
        with torch.no_grad():
            logits = model(features)
        self.assertTrue(torch.isfinite(logits).all())
        self.assertLess(float(logits.abs().max()), 100)
        self.assertTrue(math.isfinite(reject_scores(model, [sparse])[0]))

    def test_fit_and_scores_are_finite(self):
        model = fit_rejector([record(target="10"), record(target="NONE", score=0.2, second=0.05)])
        scores = reject_scores(model, [record(target="10"), record(text="NONE", target="NONE")])
        self.assertEqual(scores[1], 0.0)
        self.assertTrue(all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in scores))

    def test_target_is_not_read(self):
        first = record(target="10")
        second = record(target="20")
        self.assertEqual(_features(first), _features(second))
        torch.manual_seed(3)
        model = RejectionModel()
        self.assertEqual(reject_scores(model, [first]), reject_scores(model, [second]))

    def test_normalization_uses_training_only(self):
        model = fit_rejector([record(target="10"), record(target="NONE", score=0.2, second=0.05)])
        mean, std = model.mean.clone(), model.std.clone()
        reject_scores(model, [record(target="10", score=0.999, second=0.001, n_candidates=50,
                                     n_unique=50, n_messages=100)])
        self.assertTrue(torch.equal(model.mean, mean))
        self.assertTrue(torch.equal(model.std, std))
        self.assertTrue(torch.all(std > 0))

    def test_serialization_roundtrip_with_weights_only(self):
        train = [record(target="10"), record(text="20", target="NONE", score=0.1, second=0.0)]
        model = fit_rejector(train)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rejector.pt"
            torch.save(model.state_dict(), path)
            restored = RejectionModel()
            restored.load_state_dict(torch.load(path, weights_only=True))
        for value, expected in zip(reject_scores(restored, train), reject_scores(model, train)):
            self.assertAlmostEqual(value, expected, places=6)

    def test_sparse_category_is_finite(self):
        train = [record(target="10"), record(text="20", target="NONE", score=0.1, second=0.0)]
        model = fit_rejector(train)
        scores = reject_scores(model, [record(vertical="Unknown", target="10")])
        self.assertTrue(math.isfinite(scores[0]))

    def test_feature_dimension_is_bounded(self):
        model = RejectionModel()
        self.assertLessEqual(model.linear.in_features, 24)
        self.assertEqual(model.linear.in_features, len(_features(record())))
        self.assertEqual(model.linear.in_features, len(_features(record(vertical="Unknown"))))


if __name__ == "__main__":
    unittest.main()
