import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cb_crossfit_trial as trial


VERTICALS = ("Goods", "Transport", "Realty", "Services")


def category_metrics(macro, value=0.8):
    result = {vertical: {"f1": value} for vertical in VERTICALS}
    result["macro_f1"] = macro
    return result


def control_documents(macro=None):
    report_macro = trial.V3_CV_MACRO if macro is None else macro
    report_metrics = category_metrics(report_macro)
    records = [
        {"chat_id": "a", "group": "ga", "vertical": "Goods", "target": "100"},
        {"chat_id": "b", "group": "gb", "vertical": "Goods", "target": "NONE"},
    ]
    report = {
        "winner": "catboost", "eligible": ["catboost"],
        "results": {"catboost": {"metrics": report_metrics}},
        "folds": [
            {"metrics": {"catboost": category_metrics(report_macro)},
             "thresholds": {"catboost": dict.fromkeys(VERTICALS, 0.5)}}
            for _ in range(5)
        ],
    }
    audit = {
        "report_sha256": "abc", "winner": "catboost", "eligible": ["catboost"],
        "sources_data_caches_annotations_environment_unchanged": True,
    }
    outer = {
        "order": ["a", "b"], "records": {"catboost": records},
        "texts": {"catboost": ["100", "NONE"]},
    }
    return report, audit, outer, ["a", "b"]


def fold_entry(macro, control_macro=0.8):
    return {
        "metrics": {"macro_f1": macro},
        "control": {"fold_metric": {"macro_f1": control_macro}},
    }


def summary(records, texts, control, folds):
    return trial.summarize(records, texts, control, folds)


class ConstantTests(unittest.TestCase):
    def test_protocol_pins(self):
        self.assertEqual(trial.K, 3)
        self.assertEqual(trial.SALT, "cb-cal-crossfit-v1:")
        self.assertEqual(trial.V3_CV_MACRO, 0.8363727972656375)
        self.assertEqual(trial.V3_VAL_MACRO, 0.8408875805844838)
        self.assertEqual(trial.MAX_CATEGORY_DROP, 0.02)
        self.assertEqual(trial.MIN_FOLD_IMPROVEMENTS, 3)
        self.assertEqual(trial.WINNER, "catboost")

    def test_plan_and_report_schema_are_frozen(self):
        context = {"cleaning": {"duplicate_rows_removed": 1}}
        control = {
            "name": "v3", "macro_f1": trial.V3_CV_MACRO,
            "fold_metrics": [category_metrics(0.8) for _ in range(5)],
            "report_sha256": "abc",
        }
        plan = trial.build_plan(context, control, {"state": 1}, 10)
        self.assertEqual(tuple(plan), trial.PLAN_KEYS)
        self.assertEqual(plan["k"], 3)
        self.assertEqual(plan["salt"], trial.SALT)
        self.assertEqual(plan["model"], "catboost")
        self.assertEqual(plan["gate"]["fold_improvements"],
                         "at least 3 of 5 outer fold macro-F1 deltas > 0")
        self.assertFalse(plan["gate"]["familywise_99_guarantee"])
        report = trial.build_report(0.0, [], {
            "passed": False, "winner": None, "gates": {}, "metrics": {},
            "interval": {}, "fold_improvements": 0, "category_deltas": {},
        }, control, {"state": 1})
        self.assertEqual(tuple(report), trial.REPORT_KEYS)
        self.assertTrue(report["complete"])
        self.assertEqual(report["limitations"], list(trial.LIMITATIONS))


class ControlTests(unittest.TestCase):
    def test_valid_control_is_reconstructed(self):
        report, audit, outer, order = control_documents()
        expected = report["results"]["catboost"]["metrics"]
        with patch.object(trial, "metrics", return_value=expected):
            result = trial.check_v3_control(report, audit, outer, order, "abc", "audit")
        self.assertEqual(result["texts"], ["100", "NONE"])
        self.assertEqual(result["macro_f1"], expected["macro_f1"])
        self.assertEqual(len(result["fold_metrics"]), 5)

    def test_audit_hash_mismatch_is_rejected(self):
        report, audit, outer, order = control_documents()
        with self.assertRaisesRegex(ValueError, "audit report hash"):
            trial.check_v3_control(report, audit, outer, order, "different", "audit")

    def test_winner_mismatch_is_rejected(self):
        report, audit, outer, order = control_documents()
        audit["winner"] = "lightgbm"
        with self.assertRaisesRegex(ValueError, "audit winner"):
            trial.check_v3_control(report, audit, outer, order, "abc", "audit")

    def test_prediction_order_mismatch_is_rejected(self):
        report, audit, outer, order = control_documents()
        outer["order"] = ["b", "a"]
        with self.assertRaisesRegex(ValueError, "prediction order"):
            trial.check_v3_control(report, audit, outer, order, "abc", "audit")

    def test_metric_mismatch_is_rejected(self):
        report, audit, outer, order = control_documents()
        with patch.object(trial, "metrics", return_value=category_metrics(0.1)):
            with self.assertRaisesRegex(ValueError, "reconstructed metrics"):
                trial.check_v3_control(report, audit, outer, order, "abc", "audit")

    def test_control_macro_is_pinned(self):
        report, audit, outer, order = control_documents(macro=0.9)
        with self.assertRaisesRegex(ValueError, "macro-F1 differs"):
            trial.check_v3_control(report, audit, outer, order, "abc", "audit")


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            {"chat_id": "a", "group": "ga", "vertical": "Goods", "target": "100"},
            {"chat_id": "b", "group": "gb", "vertical": "Goods", "target": "NONE"},
        ]
        self.texts = ["100", "NONE"]
        self.control = {
            "texts": ["100", "NONE"], "macro_f1": 0.8, "metrics": category_metrics(0.8),
            "records": [
                {"chat_id": "a", "group": "ga", "vertical": "Goods", "target": "100"},
                {"chat_id": "b", "group": "gb", "vertical": "Goods", "target": "NONE"},
            ],
        }
        self.folds = [fold_entry(0.81) for _ in range(3)] + [
            fold_entry(0.79) for _ in range(2)]

    def run_summary(self, result_metrics, low, folds=None):
        with patch.object(trial, "metrics", return_value=result_metrics):
            with patch.object(trial, "paired_interval", return_value={"low": low, "high": 0.1}):
                return summary(self.records, self.texts, self.control, folds or self.folds)

    def test_three_fold_improvements_pass(self):
        result = self.run_summary(category_metrics(0.85), 0.01)
        self.assertTrue(result["passed"])
        self.assertEqual(result["winner"], "catboost_crossfit")
        self.assertEqual(result["gates"]["fold_improvements"]["improved"], 3)
        self.assertTrue(result["gates"]["primary_macro_interval"]["passed"])
        self.assertTrue(result["gates"]["category_drop"]["passed"])

    def test_two_fold_improvements_fail(self):
        folds = [fold_entry(0.81), fold_entry(0.81)] + [fold_entry(0.79) for _ in range(3)]
        result = self.run_summary(category_metrics(0.85), 0.01, folds=folds)
        self.assertFalse(result["passed"])
        self.assertIsNone(result["winner"])
        self.assertFalse(result["gates"]["fold_improvements"]["passed"])

    def test_category_drop_over_limit_fails(self):
        metrics = category_metrics(0.85)
        metrics["Goods"]["f1"] = 0.77
        result = self.run_summary(metrics, 0.01)
        self.assertFalse(result["passed"])
        self.assertFalse(result["gates"]["category_drop"]["passed"])
        self.assertAlmostEqual(result["category_deltas"]["Goods"], -0.03)

    def test_interval_low_zero_fails(self):
        result = self.run_summary(category_metrics(0.85), 0.0)
        self.assertFalse(result["passed"])
        self.assertFalse(result["gates"]["primary_macro_interval"]["passed"])

    def test_macro_delta_must_be_positive(self):
        result = self.run_summary(category_metrics(0.8), 0.01)
        self.assertFalse(result["passed"])
        self.assertFalse(result["gates"]["primary_macro_interval"]["passed"])

    def assert_alignment_rejects(self, pattern):
        with self.assertRaisesRegex(ValueError, pattern):
            trial.summarize(self.records, self.texts, self.control, self.folds)

    def test_permuted_chat_ids_are_rejected(self):
        self.records[0]["chat_id"] = "b"
        self.records[1]["chat_id"] = "a"
        self.assert_alignment_rejects("chat_id differs")

    def test_group_mismatch_is_rejected(self):
        self.records[0]["group"] = "other"
        self.assert_alignment_rejects("group differs")

    def test_target_mismatch_is_rejected(self):
        self.records[1]["target"] = "100"
        self.assert_alignment_rejects("target differs")

    def test_missing_text_is_rejected(self):
        self.texts.pop()
        self.assert_alignment_rejects("not aligned")

    def test_control_length_mismatch_is_rejected(self):
        self.control["records"].pop()
        self.assert_alignment_rejects("not aligned")


class StateTests(unittest.TestCase):
    def test_frozen_state_tamper_is_rejected(self):
        state = {"source_sha256": {"a": "1"}}
        with patch.object(trial, "cv_state", return_value=state):
            trial.check_cv_state(state, SimpleNamespace(), {"state": 1})
        with patch.object(trial, "cv_state", return_value={"source_sha256": {"a": "2"}}):
            with self.assertRaisesRegex(ValueError, "state changed"):
                trial.check_cv_state(state, SimpleNamespace(), {"state": 1})

    def test_cv_output_is_exclusive(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "cv"
            trial.prepare_cv(root)
            (root / "plan.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "already started"):
                trial.prepare_cv(root)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "cv"
            trial.prepare_cv(root)
            (root / "report.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "already completed"):
                trial.prepare_cv(root)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "cv"
            trial.prepare_cv(root)
            (root / "fold_0").mkdir()
            with self.assertRaisesRegex(ValueError, "folds already exist"):
                trial.prepare_cv(root)


if __name__ == "__main__":
    unittest.main()
