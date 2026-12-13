import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import chain_crossfit as chain
import nested_trial as trial
import reserve_common
from baseline import VERTICALS


def make_row(index, texts, target=None, group=None):
    return {
        "chat_id": f"c{index}", "group": group or f"g{index}", "vertical": "Goods",
        "target": target if target is not None else (texts[0] if texts else "NONE"),
        "messages": [{"side": False, "text": texts[0] if texts else ""}],
    }


def make_data(rows):
    candidates = []
    ranges = []
    for row in rows:
        start = len(candidates)
        for text in row.get("candidate_texts", [row["messages"][0]["text"]]):
            candidates.append(SimpleNamespace(text=text))
        ranges.append((start, len(candidates)))
    return SimpleNamespace(rows=rows, candidates=candidates, row_ranges=ranges)


def category_metrics(macro, value=0.8):
    result = {vertical: {"f1": value, "T": 1, "P": 1, "C": 1} for vertical in VERTICALS}
    result["macro_f1"] = macro
    return result


class ConstantTests(unittest.TestCase):
    def test_protocol_and_salts(self):
        self.assertEqual(trial.OUTER_K, 3)
        self.assertEqual(trial.OUTER_SALT, "cb-cal-crossfit-v1:")
        self.assertEqual(chain.K, 2)
        self.assertEqual(chain.SALT, "chain-cb-inner-v1:")
        self.assertEqual(trial.NESTED_K, 2)
        self.assertEqual(trial.NESTED_SALT, "nested-base-v1:")
        self.assertEqual(trial.WINNER, "catboost")
        self.assertEqual(trial.PROTOCOL, "nested-base-cv-v1")
        self.assertEqual(trial.VARIANT, "catboost_chain_crossfit_nested")
        self.assertEqual(trial.SEED, 731)

    def test_outer_and_nested_folds_use_their_own_salts(self):
        rows = [make_row(index, [str(index)]) for index in range(12)]
        outer = chain.row_folds(rows, k=3, salt=trial.OUTER_SALT)
        nested = chain.row_folds(rows, k=2, salt=trial.NESTED_SALT)
        self.assertEqual([len(fold) for fold in outer], [4, 4, 4])
        self.assertEqual(len(nested), 2)
        self.assertNotEqual(outer, nested)

    def test_dependency_bindings_include_imported_chain_final(self):
        self.assertIn("chain_final.py", trial.NESTED_SOURCES)
        self.assertIn("test_chain_final.py", trial.NESTED_SOURCES)
        self.assertIn("reserve_common.py", trial.NESTED_SOURCES)

    def test_plan_schema_and_fixed_settings(self):
        control = {
            "name": "frozen_v4_chain", "macro_f1": 0.84,
            "fold_metrics": [category_metrics(0.8) for _ in range(5)],
            "report_sha256": "sha",
        }
        with patch.object(trial, "a_reference_hashes", return_value={"a": "1"}):
            plan = trial.build_plan(
                {"cleaning": {"rows": 1}}, control, {"state": 1}, 10,
                (None, None, {"models_verified": 20}))
        self.assertEqual(tuple(plan), trial.PLAN_KEYS)
        self.assertEqual(plan["nested_k"], 2)
        self.assertEqual(plan["nested_salt"], "nested-base-v1:")
        self.assertEqual(plan["base"]["sparse"], {"epochs": 10, "learning_rate": 0.003})
        self.assertEqual(plan["base"]["encoder"]["epochs"], 3)
        self.assertEqual(plan["base"]["encoder"]["batch_size"], 32)
        self.assertEqual(plan["base"]["encoder"]["max_length"], 256)
        self.assertEqual(plan["anchors"]["new_base_models"], 30)
        self.assertEqual(plan["anchors"]["new_inner_cb_models"], 30)
        self.assertEqual(plan["anchors"]["new_cb_models"], 50)
        self.assertEqual(plan["anchors"]["new_head_models"], 20)

    def test_report_metrics_include_macro_and_four_categories(self):
        control = {
            "name": "frozen_v4_chain", "macro_f1": 0.84,
            "metrics": category_metrics(0.84), "fold_metrics": [category_metrics(0.84)],
        }
        summary = {
            "passed": False, "winner": None, "gates": {},
            "metrics": category_metrics(0.85),
            "interval": {"low": 0.0, "high": 0.1}, "fold_improvements": 0,
            "category_deltas": {vertical: 0.0 for vertical in VERTICALS},
        }
        report = trial.build_report(0.0, [], summary, control, {"a": 1})
        self.assertEqual(tuple(report), trial.REPORT_KEYS)
        self.assertEqual(list(report["metrics"]), ["macro_f1", *reserve_common.VERTICALS])
        self.assertEqual(list(report["control"]["metrics"]),
                         ["macro_f1", *reserve_common.VERTICALS])

    def test_new_chain_summary_uses_frozen_control(self):
        reference = category_metrics(0.85)
        result = category_metrics(0.86)
        control = {"metrics": reference, "macro_f1": 0.85, "records": [], "texts": []}
        folds = [{"metrics": result, "control": {"fold_metric": reference}} for _ in range(5)]
        with patch("cb_crossfit_trial.metrics", return_value=result), patch(
                "cb_crossfit_trial.paired_interval",
                return_value={"low": 0.001, "high": 0.02}):
            summary = reserve_common.summarize([], [], control, folds, "nested")
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["winner"], "nested")
        self.assertIn("frozen v4 chain",
                      summary["gates"]["primary_macro_interval"]["criterion"])


class GuardTests(unittest.TestCase):
    def test_extra_and_outer_groups_must_be_disjoint(self):
        parts = {
            "fit": [{"group": "g1"}],
            "calibration": [{"group": "g1"}],
            "evaluation": [{"group": "g3"}],
        }
        with self.assertRaisesRegex(ValueError, "groups overlap"):
            trial.check_extra_disjoint(parts)
        parts["calibration"] = [{"group": "g2"}]
        trial.check_extra_disjoint(parts)

    def test_extra_block_alignment(self):
        with self.assertRaisesRegex(ValueError, "not aligned"):
            trial.check_extra_alignment(np.zeros((2, 3)), np.zeros(1))
        with self.assertRaisesRegex(ValueError, "empty"):
            trial.check_extra_alignment(np.zeros((0, 3)), np.zeros(0))

    def test_state_change_is_detected(self):
        with patch.object(trial, "core_cv_state", side_effect=lambda *args: {"core": 1}), patch.object(
                trial, "source_hashes", return_value={"nested_base.py": "a"}), patch.object(
                trial, "control_hashes", return_value={"control": "b"}), patch.object(
                trial, "base_reference_hashes", return_value={"cache": "c"}), patch.object(
                trial, "environment_versions", return_value={"python": "3"}):
            state = trial.cv_state(None, None)
            trial.check_cv_state(state, None, None)
            with patch.object(trial, "base_reference_hashes",
                              return_value={"cache": "tampered"}):
                with self.assertRaisesRegex(ValueError, "state changed"):
                    trial.check_cv_state(state, None, None)


class PrependTests(unittest.TestCase):
    def test_feature_and_label_prefix_is_added_in_order(self):
        calls = []

        def fitter(name, fit_features, fit_labels, predict_features):
            calls.append((np.asarray(fit_features), np.asarray(fit_labels),
                          np.asarray(predict_features)))
            return SimpleNamespace(), [0.5] * len(predict_features)

        wrapped = trial.prepend_fitter(
            np.asarray([[9.0], [8.0]]), np.asarray([1, 0]), fitter=fitter)
        wrapped("catboost", np.asarray([[2.0], [3.0]]), np.asarray([0, 1]),
                np.asarray([[7.0]]))
        features, labels, predict = calls[0]
        self.assertEqual(features.tolist(), [[9.0], [8.0], [2.0], [3.0]])
        self.assertEqual(labels.tolist(), [1, 0, 0, 1])
        self.assertEqual(predict.tolist(), [[7.0]])

    def test_width_or_count_mismatch_is_rejected(self):
        wrapped = trial.prepend_fitter(np.zeros((2, 3)), np.zeros(2), fitter=lambda *args: None)
        with self.assertRaisesRegex(ValueError, "widths differ"):
            wrapped("catboost", np.zeros((1, 4)), np.zeros(1), np.zeros((1, 4)))
        with self.assertRaisesRegex(ValueError, "counts differ"):
            wrapped("catboost", np.zeros((1, 3)), np.zeros(2), np.zeros((1, 3)))


class ChainTests(unittest.TestCase):
    def setUp(self):
        self.rows = [make_row(index, [str(index)]) for index in range(12)]
        self.calibration = make_data(self.rows)
        self.holdouts = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
        self.features = np.asarray([[index + 1] for index in range(12)], dtype=float)
        self.extra = np.asarray([[1000.0], [2000.0], [3000.0]])
        self.labels = np.asarray([1, 0, 1])
        self.calls = []
        self.heads = []
        self.execute()

    def execute(self):
        def fitter(name, fit_features, fit_labels, predict_features):
            fit_ids = [int(value[0]) for value in fit_features]
            predict_ids = [int(value[0]) for value in predict_features]
            self.calls.append((fit_ids, np.asarray(fit_labels).tolist(), predict_ids))
            return SimpleNamespace(), [0.1] * len(predict_features)

        def head_fitter(records, seed=0):
            self.heads.append(records)
            return SimpleNamespace()

        self.result = trial.run_chain(
            self.calibration, self.features, self.extra, self.labels, self.holdouts,
            fitter=fitter, head_fitter=head_fitter,
            scorer=lambda model, records: [0.5] * len(records))

    def test_fit_always_prefixes_extra_f_and_never_contains_head_holdout(self):
        self.assertEqual(len(self.calls), 9)
        for index, (fit_ids, labels, predict_ids) in enumerate(self.calls):
            self.assertEqual(fit_ids[:3], [1000, 2000, 3000])
            self.assertEqual(labels[:3], [1, 0, 1])
        for number, holdout in enumerate(self.holdouts):
            holdout_ids = {index + 1 for index in holdout}
            body = self.calls[number]
            self.assertEqual(body[2], [index + 1 for index in holdout])
            self.assertFalse(holdout_ids & set(body[0][3:]))
            for inner in self.calls[3 + number * 2:5 + number * 2]:
                self.assertFalse(holdout_ids & set(inner[0][3:]))
                self.assertFalse(holdout_ids & set(inner[2]))

    def test_body_and_inner_fits_keep_training_row_order(self):
        for number in range(3):
            training = [
                index for other, holdout in enumerate(self.holdouts) if other != number
                for index in holdout
            ]
            self.assertEqual(self.calls[number][0][3:], [index + 1 for index in training])
            for inner, held in zip(
                    self.calls[3 + number * 2:5 + number * 2],
                    self.result["result"]["details"][number]["folds"]):
                expected = [
                    training[index] + 1 for index in held
                ]
                self.assertEqual(inner[2], expected)

    def test_heads_and_threshold_frame_never_use_extra_f(self):
        self.assertEqual(len(self.heads), 4)
        for number, records in enumerate(self.heads[:3]):
            holdout = {f"c{index}" for index in self.holdouts[number]}
            ids = {record["chat_id"] for record in records}
            self.assertFalse(holdout & ids)
            self.assertFalse(any(identifier.startswith("f") for identifier in ids))
        full = {record["chat_id"] for record in self.heads[3]}
        self.assertEqual(full, {f"c{index}" for index in range(12)})
        frame = {record["chat_id"] for record in self.result["result"]["frame"]}
        self.assertEqual(frame, full)
        self.assertFalse(any(identifier.startswith("f") for identifier in frame))


if __name__ == "__main__":
    unittest.main()
