import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import llm_rewriting_trial as trial
from test_timeline import FakeTokenizer, message, row


class SettingsTests(unittest.TestCase):
    def test_controlled_runner_settings_are_pinned(self):
        self.assertEqual(trial.LLM_REWRITE_SETTINGS["epochs"], 3)
        self.assertEqual(trial.LLM_REWRITE_SETTINGS["batch_size"], 32)
        self.assertEqual(trial.LLM_REWRITE_SETTINGS["max_length"], 256)
        self.assertEqual(trial.LLM_REWRITE_SETTINGS["confidence"], 99)
        self.assertEqual(trial.LLM_REWRITE_SETTINGS["bootstrap_samples"], 5000)
        self.assertEqual(trial.LLM_REWRITE_SETTINGS["primary"]["weight"], 0.5)
        self.assertEqual(trial.PLAN["folds"], 5)

    def test_historical_gate_is_exact(self):
        trial.require_historical({"metrics": {"macro_f1": float(trial.HISTORICAL_CV)}})
        with self.assertRaises(ValueError):
            trial.require_historical({"metrics": {"macro_f1": 0.8}})


class StateTests(unittest.TestCase):
    def test_state_binds_new_sources_generation_and_checkpoints(self):
        with patch.object(trial, "freeze_state", return_value={"reference_sha256": {}}):
            with patch.object(trial, "digest", return_value="hash"):
                state = trial.llm_rewrite_state({})
        self.assertIn("llm_rewriting_trial.py", state["llm_rewrite_source_sha256"])
        self.assertIn("llm_rewriting.py", state["llm_rewrite_source_sha256"])
        self.assertEqual(set(state["generation_sha256"]),
                         {"gen_plan.json", "annotations.jsonl", "generation_report.json"})
        self.assertIn("artifacts/encoder/report.json", state["reference_sha256"])
        self.assertIn("artifacts/rewriting/report.json", state["reference_sha256"])
        self.assertIn("checkpoint_sha256", state)

    def test_changed_state_is_rejected(self):
        with patch.object(trial, "llm_rewrite_state", return_value={"a": 1}):
            with self.assertRaises(ValueError):
                trial.check_llm_rewrite_state({"a": 2}, {})

    def test_output_is_exclusive(self):
        with tempfile.TemporaryDirectory() as folder:
            trial.prepare_output(folder)
            (Path(folder) / "plan.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                trial.prepare_output(folder)


class TrainingTests(unittest.TestCase):
    def test_annotations_reach_the_tokenizer(self):
        rows = [row("a", [message(False, "Бюджет 50000")])]
        annotations = {"a": {"source_sha256": "x", "tags": {"c0": ("budget",)}}}
        captured = {}

        def factory(rows_arg, tokenizer, annotations_arg, max_length, suffix_budget):
            captured["annotations"] = annotations_arg
            captured["max_length"] = max_length
            return SimpleNamespace(candidates=[], labels=SimpleNamespace(sum=lambda: 0))

        with patch.object(trial.torch, "manual_seed") as seed:
            with patch.object(trial, "load_components", return_value=(FakeTokenizer(), object())):
                with patch.object(trial, "LLMRewriteTokenized", side_effect=factory):
                    with patch.object(trial, "train_model", return_value=[{"epoch": 1}]):
                        result = trial.train_llm_rewriting(rows, annotations, 2841, "cpu")
        self.assertEqual(seed.call_args.args, (2841,))
        self.assertIs(captured["annotations"], annotations)
        self.assertEqual(captured["max_length"], 256)
        self.assertEqual(result[3], [{"epoch": 1}])


class GuardTests(unittest.TestCase):
    def test_cv_refuses_existing_completed_output(self):
        with tempfile.TemporaryDirectory() as folder:
            trial.prepare_output(folder)
            (Path(folder) / "report.json").write_text(json.dumps({}), encoding="utf-8")
            with self.assertRaises(ValueError):
                trial.cv(folder)


if __name__ == "__main__":
    unittest.main()
