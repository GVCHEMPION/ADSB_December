import tempfile
import unittest
from pathlib import Path

from baseline import VERTICALS
from rewriting_trial import (
    HISTORICAL_CV, REWRITE_SETTINGS, REWRITE_SOURCES, exclusive_write, prepare_output,
    require_historical, summarize,
)


def record(chat_id, vertical, target, text):
    return {"chat_id": chat_id, "group": chat_id, "vertical": vertical,
            "target": target, "text": text, "score": 0.9}


def fold(records, texts, encoder_texts, local_texts):
    return {
        "records": records, "texts": texts,
        "probabilities": [0.9] * len(records),
        "encoder_records": records, "encoder_texts": encoder_texts,
        "local_records": records, "local_texts": local_texts,
    }


class RewritingTrialTests(unittest.TestCase):
    def test_frozen_experiment_settings(self):
        self.assertEqual(REWRITE_SETTINGS["epochs"], 3)
        self.assertEqual(REWRITE_SETTINGS["batch_size"], 32)
        self.assertEqual(REWRITE_SETTINGS["max_length"], 256)
        self.assertEqual(REWRITE_SETTINGS["suffix_budget"], 48)
        self.assertEqual(REWRITE_SETTINGS["seed"], 2841)
        self.assertEqual(REWRITE_SETTINGS["confidence"], 99)
        self.assertEqual(REWRITE_SETTINGS["bootstrap_samples"], 5000)
        self.assertEqual(REWRITE_SETTINGS["primary_weight"], 0.5)
        self.assertEqual(HISTORICAL_CV, "0.8179066987")

    def test_source_hash_binds_runner_dependencies(self):
        self.assertIn("timeline_trial.py", REWRITE_SOURCES)
        self.assertIn("semantic_features.py", REWRITE_SOURCES)

    def test_historical_mismatch_blocks(self):
        require_historical({"metrics": {"macro_f1": 0.8179066986694556}})
        with self.assertRaises(ValueError):
            require_historical({"metrics": {"macro_f1": 0.81}})

    def test_output_is_exclusive(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            prepare_output(output)
            exclusive_write(output / "plan.json", {"protocol": "rewriting"})
            with self.assertRaises(ValueError):
                prepare_output(output)
            with self.assertRaises(FileExistsError):
                exclusive_write(output / "plan.json", {"protocol": "rewriting"})

    def test_summary_preserves_order_and_gates_primary(self):
        rows = [record(f"c{index}", vertical, "10", "10")
                for index, vertical in enumerate(VERTICALS)]
        historical = {
            "records": [{"chat_id": row["chat_id"]} for row in rows],
            "predictions": ["NONE"] * len(rows),
            "metrics": {"macro_f1": 0.5},
        }
        summary = summarize(historical, [fold(rows, ["10"] * 4, ["10"] * 4, ["NONE"] * 4)],
                            confidence=99, repetitions=10)
        self.assertEqual(summary["results"]["primary"]["metrics"]["macro_f1"], 1.0)
        self.assertTrue(summary["results"]["primary"]["interval"]["low"] > 0)
        self.assertEqual(summary["winner"], "primary")
        self.assertTrue(summary["internal_passed"])
        self.assertEqual(summary["results"]["encoder_only"]["eligible"], False)
        self.assertEqual(summary["results"]["local_nn"]["eligible"], False)
        self.assertEqual([row["chat_id"] for row in summary["records"]],
                         [row["chat_id"] for row in historical["records"]])

    def test_summary_rejects_reordered_oof(self):
        rows = [record(f"c{index}", vertical, "10", "10")
                for index, vertical in enumerate(VERTICALS)]
        historical = {
            "records": [{"chat_id": row["chat_id"]} for row in reversed(rows)],
            "predictions": ["NONE"] * len(rows),
            "metrics": {"macro_f1": 0.5},
        }
        with self.assertRaises(ValueError):
            summarize(historical, [fold(rows, ["10"] * 4, ["10"] * 4, ["NONE"] * 4)],
                      confidence=99, repetitions=10)


if __name__ == "__main__":
    unittest.main()
