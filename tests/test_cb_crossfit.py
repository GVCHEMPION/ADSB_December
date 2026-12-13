import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import cb_crossfit as crossfit


def data(rows):
    candidates = [SimpleNamespace(text=row["target"]) for row in rows]
    return SimpleNamespace(
        rows=rows, candidates=candidates,
        row_ranges=[(index, index + 1) for index in range(len(rows))],
    )


def row(chat_id, group=None, target="100", vertical="Goods"):
    return {
        "chat_id": chat_id, "group": group or chat_id, "vertical": vertical,
        "target": target, "messages": [],
    }


class RowFoldTests(unittest.TestCase):
    def test_fixed_parameters(self):
        self.assertEqual(crossfit.K, 3)
        self.assertEqual(crossfit.SALT, "cb-cal-crossfit-v1:")

    def test_groups_are_disjoint_and_covered(self):
        rows = [row(f"r{index}", f"g{index % 30}") for index in range(90)]
        folds = crossfit.row_folds(rows)
        self.assertEqual(len(folds), 3)
        self.assertTrue(all(folds))
        flattened = sorted(index for fold in folds for index in fold)
        self.assertEqual(flattened, list(range(len(rows))))
        group_sets = [{rows[index]["group"] for index in fold} for fold in folds]
        self.assertFalse(group_sets[0] & group_sets[1])
        self.assertFalse(group_sets[0] & group_sets[2])
        self.assertFalse(group_sets[1] & group_sets[2])
        self.assertEqual(group_sets[0] | group_sets[1] | group_sets[2],
                         {entry["group"] for entry in rows})

    def test_split_is_deterministic(self):
        rows = [row(f"r{index}", f"g{index}") for index in range(40)]
        self.assertEqual(crossfit.row_folds(rows), crossfit.row_folds(rows))


class OOFTests(unittest.TestCase):
    def setUp(self):
        self.rows = [row(f"r{index}", f"g{index}", target=f"t{index}") for index in range(12)]
        self.data = data(self.rows)
        self.features = np.asarray([[index] for index in range(len(self.rows))], dtype=float)
        self.labels = np.asarray([index % 2 for index in range(len(self.rows))], dtype=np.int8)

    def fitter(self, calls, scores_for):
        def call(model, fit_features, fit_labels, predict_features):
            fit_ids = [int(value[0]) for value in fit_features]
            predict_ids = [int(value[0]) for value in predict_features]
            calls.append((fit_ids, predict_ids))
            return object(), [scores_for(index) for index in predict_ids]
        return call

    def test_every_holdout_is_scattered_once(self):
        calls = []
        folds = crossfit.row_folds(self.rows)
        oof, models = crossfit.crossfit_oof(
            self.features, self.labels, self.data, folds,
            fitter=self.fitter(calls, lambda index: 0.1 + 0.01 * index))
        self.assertEqual(len(oof), len(self.rows))
        self.assertEqual(len(models), 3)
        self.assertEqual(len(calls), 3)
        predicted = sorted(index for _, holdout in calls for index in holdout)
        self.assertEqual(predicted, list(range(len(self.rows))))
        for fit_ids, holdout in calls:
            self.assertFalse(set(fit_ids) & set(holdout))
        self.assertTrue(all(value is not None for value in oof))
        for index, value in enumerate(oof):
            self.assertAlmostEqual(value, 0.1 + 0.01 * index)

    def test_duplicate_candidate_assignment_is_rejected(self):
        folds = crossfit.row_folds(self.rows)
        folds[0].append(folds[1][0])
        with self.assertRaisesRegex(ValueError, "multiple holdouts"):
            crossfit.crossfit_oof(
                self.features, self.labels, self.data, folds,
                fitter=self.fitter([], lambda index: 0.5))

    def test_missing_candidate_assignment_is_rejected(self):
        folds = crossfit.row_folds(self.rows)
        folds[0].pop()
        with self.assertRaisesRegex(ValueError, "cover all candidates"):
            crossfit.crossfit_oof(
                self.features, self.labels, self.data, folds,
                fitter=self.fitter([], lambda index: 0.5))

    def test_non_finite_score_is_rejected(self):
        folds = crossfit.row_folds(self.rows)
        with self.assertRaisesRegex(ValueError, "finite"):
            crossfit.crossfit_oof(
                self.features, self.labels, self.data, folds,
                fitter=self.fitter([], lambda index: float("nan")))

    def test_label_alignment_is_checked(self):
        with self.assertRaisesRegex(ValueError, "counts differ"):
            crossfit.crossfit_oof(
                self.features, self.labels[:-1], self.data,
                crossfit.row_folds(self.rows),
                fitter=self.fitter([], lambda index: 0.5))


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.rows = [row(f"r{index}", f"g{index}", target=f"t{index}") for index in range(9)]
        self.data = data(self.rows)
        self.features = np.asarray([[index] for index in range(len(self.rows))], dtype=float)
        self.labels = np.asarray([index % 2 for index in range(len(self.rows))], dtype=np.int8)
        self.evaluation_rows = [row("e0", "eg0", target="t0"), row("e1", "eg1", target="t1")]
        self.evaluation = data(self.evaluation_rows)
        self.evaluation_features = np.asarray([[100], [101]], dtype=float)
        self.total = len(self.rows)

    def estimator(self):
        total = self.total

        class Estimator:
            def predict_proba(self, features):
                value = 0.9 if len(features) == total else 0.2
                return np.column_stack([
                    np.full(len(features), 1.0 - value), np.full(len(features), value),
                ])
        return Estimator()

    def fitter(self, total):
        calls = []

        def call(model, fit_features, fit_labels, predict_features):
            ids = [int(value[0]) for value in predict_features]
            calls.append((len(fit_features), len(predict_features)))
            if len(fit_features) == total and len(predict_features) == total:
                return self.estimator(), [0.9] * total
            if len(fit_features) == total:
                return self.estimator(), [0.2] * len(predict_features)
            return self.estimator(), [0.1 + 0.01 * index for index in ids]
        return call, calls

    def test_threshold_uses_oof_not_in_sample(self):
        total = len(self.rows)
        fitter, calls = self.fitter(total)
        captured = {}

        def tune(best):
            captured["scores"] = [score for _, score, _ in best]
            return {"Goods": 0.5}

        with patch.object(crossfit, "tune_thresholds", side_effect=tune):
            result = crossfit.crossfit_calibration(
                self.features, self.labels, self.data,
                self.evaluation_features, self.evaluation, fitter=fitter)
        self.assertEqual(result["thresholds"], {"Goods": 0.5})
        self.assertEqual(captured["scores"], result["oof_scores"])
        self.assertNotIn(0.9, captured["scores"])
        self.assertTrue(all(value == 0.9 for value in result["in_sample_scores"]))
        self.assertTrue(all(value == 0.2 for value in result["evaluation_scores"]))
        self.assertAlmostEqual(result["diagnostic"]["in_sample_mean"], 0.9)
        self.assertGreater(result["diagnostic"]["mean_shift"], 0)
        self.assertEqual(len(result["models"]), 3)
        self.assertEqual(len(calls), 4)

    def test_shift_rejects_empty_scores(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            crossfit.shift_diagnostic([], [0.1])


class ModelGuardTests(unittest.TestCase):
    def test_saved_model_hash_detects_tamper(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pkl"
            value = crossfit.save_model(path, {"value": 1})
            crossfit.check_model_hash(path, value)
            path.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "changed"):
                crossfit.check_model_hash(path, value)


if __name__ == "__main__":
    unittest.main()
