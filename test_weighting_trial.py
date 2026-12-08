import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from baseline import VERTICALS
from round2 import metrics
from weighting_trial import deploy, main


class WeightingTrialTests(unittest.TestCase):
    def test_completed_trial_cannot_repeat(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output / "report.json").write_text("{}", encoding="utf-8")
            with patch("weighting_trial.OUTPUT", output), patch("weighting_trial.load_rows") as loader:
                with self.assertRaisesRegex(ValueError, "already completed"):
                    main()
                loader.assert_not_called()

    def test_changed_source_prevents_deployment(self):
        with patch("weighting_trial.hashes", return_value={"code": "new"}), \
                patch("weighting_trial.load_rows") as loader:
            with self.assertRaisesRegex(ValueError, "Source changed"):
                deploy([], {"source_sha256": {"code": "old"}})
            loader.assert_not_called()

    def test_failed_internal_gate_skips_deployment(self):
        folds = [[{"chat_id": f"{fold}-{v}", "group": f"group-{fold}", "vertical": v,
                   "target": "100", "text": "100", "score": 0.9} for v in VERTICALS] for fold in range(5)]
        all_rows = [r for fold in folds for r in fold]
        thresholds = dict.fromkeys(VERTICALS, 0.5)
        prior = {
            "winner": None,
            "plan": {"data_sha256": {"train.csv": "fixed", "val.csv": "fixed"},
                     "first_submission_sha256": "fixed"},
            "folds": [{"variants": {"baseline": {"thresholds": thresholds}}} for _ in folds],
            "results": {"baseline": {"metrics": metrics(all_rows, ["100"] * len(all_rows))}},
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "old"
            root.mkdir()
            (root / "screen_report.json").write_text(json.dumps(prior), encoding="utf-8")
            for fold, records in enumerate(folds):
                old = root / f"fold_{fold}" / "base"
                old.mkdir(parents=True)
                (old / "evaluation.json").write_text(json.dumps(records), encoding="utf-8")
            output = Path(folder) / "new"
            with patch("weighting_trial.ROOT", root), patch("weighting_trial.OUTPUT", output), \
                    patch("weighting_trial.hashes", return_value={}), \
                    patch("weighting_trial.digest", return_value="fixed"), \
                    patch("weighting_trial.load_rows", return_value=[]), \
                    patch("weighting_trial.clean_train", return_value=(all_rows, {})), \
                    patch("weighting_trial.assert_legacy_features", return_value={}), \
                    patch("weighting_trial.outer_split", side_effect=lambda rows, fold: {
                        "fit": [], "calibration": [], "evaluation": folds[fold]}), \
                    patch("weighting_trial.Encoded", side_effect=lambda rows: SimpleNamespace(rows=rows)), \
                    patch("weighting_trial.weighted_ranker", return_value=(None, dict.fromkeys(VERTICALS, 1.1), "cpu")), \
                    patch("weighting_trial.candidate_scores", return_value=[]), \
                    patch("weighting_trial.make_records", side_effect=lambda data, scores: data.rows), \
                    patch("weighting_trial.deploy") as deployment:
                main()
                deployment.assert_not_called()
            result = json.loads((output / "report.json").read_text(encoding="utf-8"))
            self.assertFalse(result["internal_passed"])
            self.assertFalse((output / "submission").exists())


if __name__ == "__main__":
    unittest.main()
