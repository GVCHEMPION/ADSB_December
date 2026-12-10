import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from candidates import extract_candidates
import llm_stack_trial as trial
from boosting_trial import check_scores


def record(chat_id, target="100", group=None, vertical="Goods"):
    return {
        "chat_id": chat_id, "group": group or chat_id, "vertical": vertical,
        "target": target,
    }


def pooled(historical):
    return {config: list(historical["records"]) for config in trial.CONFIGS}


def summary_inputs(historical, macros, lows):
    records = pooled(historical)
    texts = {config: [row["target"] for row in historical["records"]] for config in trial.CONFIGS}
    metrics_values = iter([{"macro_f1": macros[config]} for config in trial.CONFIGS])
    interval_values = iter([
        {"low": lows[config]} for config in trial.CONFIGS for _ in range(2)
    ])
    return records, texts, metrics_values, interval_values


class ConfigTests(unittest.TestCase):
    def test_six_configs_are_pinned(self):
        self.assertEqual(trial.ALPHAS, (0.25, 0.5, 0.75))
        self.assertEqual(
            trial.CONFIGS,
            ("alpha025", "alpha050", "alpha075", "catboost", "lightgbm", "xgboost"))
        self.assertEqual(set(trial.ALPHA_CONFIGS.values()), {"alpha025", "alpha050", "alpha075"})

    def test_scope_is_explicit(self):
        booster = trial.config_scope("catboost")
        self.assertEqual(booster["fit"], "outer calibration fit split only")
        self.assertEqual(booster["threshold"], "outer calibration tune split only")
        mix = trial.config_scope("alpha050")
        self.assertEqual(mix["alpha"], 0.5)
        self.assertEqual(mix["threshold"], "full outer calibration")


class OutputTests(unittest.TestCase):
    def test_output_is_exclusive(self):
        with tempfile.TemporaryDirectory() as folder:
            trial.prepare_output(folder)
            (Path(folder) / "plan.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "already started"):
                trial.prepare_output(folder)
        with tempfile.TemporaryDirectory() as folder:
            trial.prepare_output(folder)
            (Path(folder) / "report.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "already completed"):
                trial.prepare_output(folder)
        with tempfile.TemporaryDirectory() as folder:
            trial.prepare_output(folder)
            (Path(folder) / "outer_predictions.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "predictions already exist"):
                trial.prepare_output(folder)


class GateTests(unittest.TestCase):
    def test_gate_uses_low_positive_and_v2_macro(self):
        historical = {
            "records": [record("a"), record("b", "NONE")],
            "metrics": {"macro_f1": 0.8}, "predictions": ["100", "NONE"],
        }
        macros = {
            "alpha025": 0.81, "alpha050": 0.82, "alpha075": 0.79,
            "catboost": 0.83, "lightgbm": 0.78, "xgboost": 0.80,
        }
        lows = {
            "alpha025": 0.01, "alpha050": -0.01, "alpha075": 0.5,
            "catboost": 0.02, "lightgbm": 0.0, "xgboost": 0.01,
        }
        records, texts, metrics_values, interval_values = summary_inputs(
            historical, macros, lows)
        reference = {"metrics": {"macro_f1": trial.LLM_REFERENCE_MACRO_F1},
                     "predictions": ["100", "NONE"]}
        with patch.object(trial, "metrics", side_effect=lambda r, t: next(metrics_values)):
            with patch.object(trial, "paired_interval", side_effect=lambda *a: next(interval_values)):
                result = trial.summarize(historical, records, texts, reference)
        self.assertEqual(result["eligible"], ["alpha025", "catboost"])
        self.assertEqual(result["winner"], "catboost")
        self.assertTrue(result["results"]["alpha025"]["eligible"])
        self.assertFalse(result["results"]["alpha050"]["eligible"])
        self.assertFalse(result["results"]["alpha075"]["eligible"])
        self.assertTrue(result["results"]["catboost"]["selected"])

    def test_tie_uses_config_order(self):
        historical = {
            "records": [record("a"), record("b", "NONE")],
            "metrics": {"macro_f1": 0.8}, "predictions": ["100", "NONE"],
        }
        macros = {config: 0.7 for config in trial.CONFIGS}
        macros["alpha025"] = 0.81
        macros["alpha050"] = 0.81
        lows = {config: 0.0 for config in trial.CONFIGS}
        lows["alpha025"] = 0.1
        lows["alpha050"] = 0.1
        records, texts, metrics_values, interval_values = summary_inputs(
            historical, macros, lows)
        reference = {"metrics": {"macro_f1": trial.LLM_REFERENCE_MACRO_F1},
                     "predictions": ["100", "NONE"]}
        with patch.object(trial, "metrics", side_effect=lambda r, t: next(metrics_values)):
            with patch.object(trial, "paired_interval", side_effect=lambda *a: next(interval_values)):
                result = trial.summarize(historical, records, texts, reference)
        self.assertEqual(result["winner"], "alpha025")

    def test_oof_order_mismatch_is_rejected(self):
        historical = {
            "records": [record("a"), record("b", "NONE")],
            "metrics": {"macro_f1": 0.8}, "predictions": ["100", "NONE"],
        }
        records = pooled(historical)
        records["alpha025"] = list(reversed(records["alpha025"]))
        texts = {config: ["100", "NONE"] for config in trial.CONFIGS}
        reference = {"metrics": {"macro_f1": trial.LLM_REFERENCE_MACRO_F1},
                     "predictions": ["100", "NONE"]}
        with patch.object(trial, "metrics", return_value={"macro_f1": 0.81}):
            with patch.object(trial, "paired_interval", return_value={"low": 0.1}):
                with self.assertRaisesRegex(ValueError, "order differs"):
                    trial.summarize(historical, records, texts, reference)

    def test_llm_reference_macro_is_exact(self):
        trial.require_llm_reference({"macro_f1": trial.LLM_REFERENCE_MACRO_F1})
        with self.assertRaisesRegex(ValueError, "reference"):
            trial.require_llm_reference({"macro_f1": 0.8})


class SplitTests(unittest.TestCase):
    def rows(self, names):
        return [{"group": name} for name in names]

    def parts(self):
        return {
            "fit": self.rows(["f1", "f2"]),
            "calibration": self.rows(["t1", "t2"]),
            "evaluation": self.rows(["e1", "e2"]),
        }

    def test_disjoint_cover_passes(self):
        parts = self.parts()
        trial.check_split_groups(
            parts, SimpleNamespace(rows=self.rows(["t1"])),
            SimpleNamespace(rows=self.rows(["t2"])))

    def test_overlap_is_rejected(self):
        parts = self.parts()
        with self.assertRaisesRegex(ValueError, "overlap"):
            trial.check_split_groups(
                parts, SimpleNamespace(rows=self.rows(["t1"])),
                SimpleNamespace(rows=self.rows(["t1"])))
        with self.assertRaisesRegex(ValueError, "evaluation"):
            trial.check_split_groups(
                parts, SimpleNamespace(rows=self.rows(["e1"])),
                SimpleNamespace(rows=self.rows(["t2"])))

    def test_cover_is_required(self):
        parts = self.parts()
        with self.assertRaisesRegex(ValueError, "cover"):
            trial.check_split_groups(
                parts, SimpleNamespace(rows=self.rows(["t1"])),
                SimpleNamespace(rows=self.rows(["t2", "extra"])))


class CacheTests(unittest.TestCase):
    def data(self, count):
        return SimpleNamespace(candidates=[object() for _ in range(count)])

    def payload(self):
        return {
            "calibration_base": [0.1, 0.2],
            "calibration_encoder": [0.3, 0.4],
            "calibration_primary": [0.2, 0.3],
            "evaluation_base": [0.1, 0.2, 0.3],
            "evaluation_encoder": [0.4, 0.5, 0.6],
            "evaluation_primary": [0.25, 0.35, 0.45],
        }

    def cached(self):
        return {
            "calibration_base": [0.1, 0.2], "calibration_encoder": [0.3, 0.4],
            "evaluation_base": [0.1, 0.2, 0.3], "evaluation_encoder": [0.4, 0.5, 0.6],
        }

    def test_alignment_and_base_equality(self):
        result = trial.checked_scores(
            0, self.data(2), self.data(3), self.cached(), self.payload())
        self.assertEqual(result["calibration_base"], [0.1, 0.2])
        self.assertEqual(result["evaluation_llm"], [0.4, 0.5, 0.6])

    def test_count_mismatch_is_rejected(self):
        payload = self.payload()
        payload["evaluation_encoder"] = [0.4, 0.5]
        with self.assertRaisesRegex(ValueError, "count does not match"):
            trial.checked_scores(0, self.data(2), self.data(3), self.cached(), payload)

    def test_base_mismatch_is_rejected(self):
        payload = self.payload()
        payload["calibration_base"] = [0.9, 0.9]
        with self.assertRaisesRegex(ValueError, "differ from fusion cache"):
            trial.checked_scores(0, self.data(2), self.data(3), self.cached(), payload)

    def test_scores_are_finite_and_bounded(self):
        with self.assertRaisesRegex(ValueError, "within"):
            check_scores([1.5], 1, "test")


class ThresholdTests(unittest.TestCase):
    def data(self, target):
        row = {
            "chat_id": "a", "group": "g", "vertical": "Goods", "target": target,
            "messages": [{"side": False, "text": "100"}],
        }
        candidates = extract_candidates(row["messages"])
        return SimpleNamespace(rows=[row], candidates=candidates, row_ranges=[(0, len(candidates))])

    def scores(self):
        return {
            "calibration_base": [0.9], "calibration_legacy": [0.8], "calibration_llm": [0.7],
            "evaluation_base": [0.6], "evaluation_legacy": [0.5], "evaluation_llm": [0.4],
        }

    def test_thresholds_use_calibration_only(self):
        scores = self.scores()
        first = trial.mix_results(self.data("100"), self.data("100"), scores, 0.5)
        second = trial.mix_results(self.data("100"), self.data("NONE"), scores, 0.5)
        self.assertEqual(first[2], second[2])
        self.assertEqual(first[4], second[4])


if __name__ == "__main__":
    unittest.main()
