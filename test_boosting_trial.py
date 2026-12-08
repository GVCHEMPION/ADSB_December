import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from boosting_trial import (
    CONFIGS, check_scores, fit_config, fit_predict, main, split_calibration,
)
from candidates import Candidate
from refusal import make_records


class FakeEstimator:
    def __init__(self):
        self.fit_rows = []

    def fit(self, features, labels):
        self.fit_rows = [float(value) for value in features[:, 0]]
        return self

    def predict_proba(self, features):
        probability = np.clip(features[:, 0], 0.0, 1.0)
        return np.column_stack([1.0 - probability, probability])


def mini_data(target):
    row = {
        "chat_id": "x", "group": "g", "vertical": "Goods", "target": target,
        "messages": [{"side": False, "text": "100"}],
    }
    candidate = Candidate(0, 0, 3, "100", 100.0)
    return SimpleNamespace(rows=[row], candidates=[candidate], row_ranges=[(0, 1)])


def multi_data():
    rows = [
        {
            "chat_id": "a", "group": "ga", "vertical": "Goods", "target": "200",
            "messages": [{"side": False, "text": "100 и 200"}],
        },
        {
            "chat_id": "b", "group": "gb", "vertical": "Goods", "target": "NONE",
            "messages": [{"side": False, "text": "400 и 500"}],
        },
    ]
    candidates = [
        Candidate(0, 0, 3, "100", 100.0), Candidate(0, 6, 9, "200", 200.0),
        Candidate(0, 0, 3, "400", 400.0), Candidate(0, 6, 9, "500", 500.0),
    ]
    return SimpleNamespace(rows=rows, candidates=candidates, row_ranges=[(0, 2), (2, 4)])


class BoostingTrialTests(unittest.TestCase):
    def test_six_predeclared_configs(self):
        expected = {
            f"{model}_{features}" for model in ("catboost", "lightgbm", "xgboost")
            for features in ("structural", "stacked")
        }
        self.assertEqual(set(CONFIGS), expected)
        self.assertEqual(len(CONFIGS), 6)

    def test_group_split_is_deterministic_and_disjoint(self):
        rows = [{"group": f"group-{index}"} for index in range(20)]
        fit, tune = split_calibration(rows)
        self.assertEqual((fit, tune), split_calibration(rows))
        self.assertFalse({rows[index]["group"] for index in fit}
                         & {rows[index]["group"] for index in tune})
        self.assertEqual(sorted(fit + tune), list(range(len(rows))))

    def test_empty_group_split_fails(self):
        with self.assertRaisesRegex(ValueError, "Empty calibration booster split"):
            split_calibration([])

    def test_score_length_and_range_are_checked(self):
        with self.assertRaisesRegex(ValueError, "count does not match"):
            check_scores([0.5], 2, "test")
        with self.assertRaisesRegex(ValueError, "within"):
            check_scores([1.1], 1, "test")
        with self.assertRaisesRegex(ValueError, "not numeric"):
            check_scores(["x"], 1, "test")

    def test_one_class_fit_uses_constant_classifier(self):
        features = np.ones((3, 2), dtype=np.float32)
        estimator, scores = fit_predict("catboost", features, np.ones(3, dtype=np.int8),
                                        np.ones((2, 2), dtype=np.float32))
        self.assertEqual(scores, [1.0, 1.0])
        self.assertTrue(hasattr(estimator, "predict_proba"))

    def test_empty_fit_fails(self):
        with self.assertRaisesRegex(ValueError, "Empty training"):
            fit_predict("catboost", np.empty((0, 2), dtype=np.float32), np.empty(0, dtype=np.int8),
                        np.ones((1, 2), dtype=np.float32))

    def test_thresholds_ignore_evaluation_targets(self):
        tune = mini_data("100")
        positive = mini_data("100")
        negative = mini_data("NONE")
        fit_matrix = np.asarray([[0.2, 0.0], [0.8, 0.0]], dtype=np.float32)
        labels = np.asarray([0, 1], dtype=np.int8)
        tune_matrix = np.asarray([[0.8, 0.0]], dtype=np.float32)
        evaluation_matrix = np.asarray([[0.8, 0.0]], dtype=np.float32)
        with patch("boosting_trial.make_estimator", return_value=FakeEstimator()):
            _, first_threshold, first_scores, _, _ = fit_config(
                "xgboost", fit_matrix, labels, tune_matrix, tune, evaluation_matrix, positive)
            _, second_threshold, second_scores, _, _ = fit_config(
                "xgboost", fit_matrix, labels, tune_matrix, tune, evaluation_matrix, negative)
        self.assertEqual(first_threshold, second_threshold)
        self.assertEqual(first_scores, second_scores)

    def test_fit_config_uses_per_chat_argmax_and_threshold(self):
        tune = mini_data("100")
        evaluation = multi_data()
        fit_matrix = np.asarray([[0.2, 0.0], [0.8, 0.0]], dtype=np.float32)
        labels = np.asarray([0, 1], dtype=np.int8)
        tune_matrix = np.asarray([[0.6, 0.0]], dtype=np.float32)
        evaluation_matrix = np.asarray(
            [[0.4, 0.0], [0.9, 0.0], [0.1, 0.0], [0.55, 0.0]], dtype=np.float32)
        with patch("boosting_trial.make_estimator", return_value=FakeEstimator()):
            _, threshold, scores, records, texts = fit_config(
                "xgboost", fit_matrix, labels, tune_matrix, tune, evaluation_matrix, evaluation)
        self.assertAlmostEqual(threshold["Goods"], 0.6, places=6)
        self.assertEqual(len(scores), 4)
        self.assertEqual(len(records), 2)
        self.assertEqual([record["text"] for record in records], ["200", "500"])
        self.assertEqual(texts, ["200", "NONE"])

    def test_legacy_tie_keeps_first_candidate(self):
        row = {
            "chat_id": "x", "group": "g", "vertical": "Goods", "target": "200",
            "messages": [{"side": False, "text": "100 и 200"}],
        }
        candidates = [Candidate(0, 0, 3, "100", 100.0), Candidate(0, 6, 9, "200", 200.0)]
        data = SimpleNamespace(rows=[row], candidates=candidates, row_ranges=[(0, 2)])
        records = make_records(data, [0.5, 0.5])
        self.assertEqual(records[0]["text"], "100")

    def test_historical_mismatch_blocks_before_training(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "boosting"
            with patch("boosting_trial.load_context", return_value={}), \
                    patch("boosting_trial.historical_reproduction",
                          side_effect=ValueError("Historical predictions differ")), \
                    patch("boosting_trial.train_fold") as train:
                with self.assertRaisesRegex(ValueError, "Historical predictions differ"):
                    main(output)
                train.assert_not_called()
            self.assertFalse((output / "plan.json").exists())

    def test_completed_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output / "report.json").write_text("{}", encoding="utf-8")
            with patch("boosting_trial.load_context") as loader:
                with self.assertRaisesRegex(ValueError, "already completed"):
                    main(output)
                loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
