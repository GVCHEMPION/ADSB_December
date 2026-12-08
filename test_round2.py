import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from baseline import VERTICALS
from round2 import PLAN, as_best, bucket, finalize, metrics, outer_split, paired_interval, predictions, screen


class RoundTwoTests(unittest.TestCase):
    def test_outer_group_isolation_and_coverage(self):
        rows = [{"chat_id": str(i), "group": f"group-{i // 2}"} for i in range(300)]
        evaluated = []
        for fold in range(PLAN["folds"]):
            parts = outer_split(rows, fold)
            groups = {k: {r["group"] for r in v} for k, v in parts.items()}
            self.assertFalse(groups["fit"] & groups["calibration"])
            self.assertFalse(groups["fit"] & groups["evaluation"])
            self.assertFalse(groups["calibration"] & groups["evaluation"])
            evaluated.extend(r["chat_id"] for r in parts["evaluation"])
        self.assertEqual(sorted(evaluated), sorted(r["chat_id"] for r in rows))

    def test_buckets_are_deterministic(self):
        self.assertEqual(bucket("group", "round2-v1:", 5), bucket("group", "round2-v1:", 5))

    def test_none_cannot_be_accepted(self):
        record = {"vertical": "Goods", "text": "NONE", "score": 0.9}
        self.assertEqual(predictions([record], [0.9], {"Goods": 0.1}), ["NONE"])

    def test_count_mismatches_rejected(self):
        with self.assertRaises(ValueError):
            as_best([{}], [])
        with self.assertRaises(ValueError):
            predictions([{}], [], {})
        with self.assertRaises(ValueError):
            metrics([{}], [])
        with self.assertRaises(ValueError):
            paired_interval([{}], [], [])

    def test_bootstrap_preserves_whole_groups(self):
        rows = [{"group": str(group), "vertical": vertical, "target": "100"}
                for group in range(10) for vertical in VERTICALS]
        base = ["NONE"] * len(rows)
        improved = ["100"] * len(rows)
        interval = paired_interval(rows, base, improved, repetitions=100)
        self.assertEqual(interval["groups"], 10)
        self.assertEqual(interval["low"], 1.0)
        self.assertEqual(interval["high"], 1.0)

    def test_bootstrap_identical_predictions(self):
        rows = [{"group": str(i), "vertical": vertical, "target": "100"}
                for i, vertical in enumerate(VERTICALS)]
        texts = ["100", "NONE", "20", "100"]
        interval = paired_interval(rows, texts, texts, repetitions=100)
        self.assertEqual(interval["low"], 0)
        self.assertEqual(interval["high"], 0)

    def test_metrics_exact_match(self):
        rows = [{"vertical": vertical, "target": "12,5к"} for vertical in VERTICALS]
        result = metrics(rows, ["12,5к", "12500", "NONE", "12,5к"])
        self.assertEqual(result["macro_f1"], 0.5)

    def test_failed_gate_prevents_validation_access(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "screen_report.json").write_text(json.dumps({"winner": None}), encoding="utf-8")
            with patch("round2.ROOT", root), patch("round2.load_rows") as loader:
                with self.assertRaisesRegex(ValueError, "internal gate"):
                    finalize()
                loader.assert_not_called()
            self.assertFalse((root / "final").exists())

    def test_source_change_prevents_validation_access(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "screen_report.json").write_text(json.dumps({
                "winner": "stable", "plan": {"source_sha256": {"code": "old"}}}), encoding="utf-8")
            with patch("round2.ROOT", root), patch("round2.source_hashes", return_value={"code": "new"}), \
                    patch("round2.load_rows") as loader:
                with self.assertRaisesRegex(ValueError, "Source changed"):
                    finalize()
                loader.assert_not_called()

    def test_screen_refuses_adaptive_rerun(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "screen_report.json").write_text("{}", encoding="utf-8")
            with patch("round2.ROOT", root), patch("round2.load_rows") as loader:
                with self.assertRaisesRegex(ValueError, "adaptive rerun"):
                    screen()
                loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
