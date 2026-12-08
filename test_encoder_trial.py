import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from encoder_trial import cached_predictions, check_model, check_sources, choose_services, main


class EncoderTrialTests(unittest.TestCase):
    def test_services_hybrid_preserves_other_answers(self):
        rows = [{"vertical": v} for v in ("Goods", "Transport", "Realty", "Services")]
        self.assertEqual(choose_services(rows, ["n1", "n2", "n3", "n4"], ["b1", "b2", "b3", "b4"]),
                         ["b1", "b2", "b3", "n4"])
        with self.assertRaises(ValueError):
            choose_services(rows, [], [])

    def test_cached_predictions_preserve_ids_and_text(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "answer.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["chat_id", "target_price"])
                writer.writerows([["007", "12,5к"], ["008", "NONE"]])
            self.assertEqual(cached_predictions(path, [{"chat_id": "008"}, {"chat_id": "007"}]),
                             ["NONE", "12,5к"])
            with self.assertRaises(ValueError):
                cached_predictions(path, [{"chat_id": "009"}])

    def test_model_revision_change_blocks_use(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder)
            (model / "download_manifest.json").write_text(json.dumps({"revision": "wrong"}), encoding="utf-8")
            with patch("encoder_trial.MODEL", model):
                with self.assertRaisesRegex(ValueError, "pinned revision"):
                    check_model()

    def test_changed_source_blocks_use(self):
        with patch("encoder_trial.hashes", return_value={"code": "new"}):
            with self.assertRaisesRegex(ValueError, "Source changed"):
                check_sources({"source_sha256": {"code": "old"}})

    def test_changed_backup_blocks_use(self):
        manifest = {"source_sha256": {}, "first_submission_sha256": "original"}
        with patch("encoder_trial.hashes", return_value={}), \
                patch("encoder_trial.digest", side_effect=lambda path: "original" if path == "answer.csv" else "changed"):
            with self.assertRaisesRegex(ValueError, "backup changed"):
                check_sources(manifest)

    def test_completed_experiment_cannot_repeat(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output / "report.json").write_text("{}", encoding="utf-8")
            with patch("encoder_trial.OUTPUT", output), patch("encoder_trial.load_rows") as loader, \
                    patch("encoder_trial.check_model") as checker:
                with self.assertRaisesRegex(ValueError, "already completed"):
                    main()
                loader.assert_not_called()
                checker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
