import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from candidates import Candidate
from fusion_trial import check_alignment, check_sources, main


class FusionTrialTests(unittest.TestCase):
    def data(self, text="100"):
        return SimpleNamespace(
            rows=[{"chat_id": "007", "messages": [{"text": "За 100", "side": False}]}],
            candidates=[Candidate(0, 3, 6, text, 100)], row_ranges=[(0, 1)])

    def test_alignment_uses_full_candidate(self):
        check_alignment(self.data(), self.data())
        with self.assertRaisesRegex(ValueError, "positions or strings"):
            check_alignment(self.data(), self.data("200"))

    def test_alignment_checks_original_slice(self):
        bad = self.data("200")
        with self.assertRaisesRegex(ValueError, "source slice"):
            check_alignment(bad, bad)

    def test_alignment_checks_row_order(self):
        changed = self.data()
        changed.rows[0]["chat_id"] = "008"
        with self.assertRaisesRegex(ValueError, "row order"):
            check_alignment(self.data(), changed)

    def test_source_change_blocks_use(self):
        with patch("fusion_trial.hashes", return_value={"code": "new"}):
            with self.assertRaisesRegex(ValueError, "Source changed"):
                check_sources({"source_sha256": {"code": "old"}})

    def test_completed_experiment_cannot_repeat(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "report.json").write_text(json.dumps({}), encoding="utf-8")
            with patch("fusion_trial.OUTPUT", root), patch("fusion_trial.load_rows") as loader, \
                    patch("fusion_trial.check_model") as checker:
                with self.assertRaisesRegex(ValueError, "already completed"):
                    main()
                loader.assert_not_called()
                checker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
