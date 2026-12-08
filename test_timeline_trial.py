import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import timeline_trial
from baseline import VERTICALS
from candidates import Candidate
from refusal import make_records
from round2 import PLAN, metrics
from timeline_trial import (
    V2_FLOOR, apply_scores, exclusive_write, guarded_test, prepare_output,
    require_historical, validation_passed,
)


def category(f1):
    return {"T": 1, "P": 1, "C": 1, "f1": f1}


def result(macro, values=None):
    values = values or dict.fromkeys(VERTICALS, macro)
    return {**{vertical: category(values[vertical]) for vertical in VERTICALS},
            "macro_f1": macro}


class TrialGuardTests(unittest.TestCase):
    def test_historical_mismatch_blocks(self):
        require_historical({"metrics": {"macro_f1": 0.8179066986694556}})
        with self.assertRaises(ValueError):
            require_historical({"metrics": {"macro_f1": 0.81}})

    def test_validation_gate_rejects_floor_and_category_drop(self):
        prior = result(0.9)
        self.assertFalse(validation_passed(result(V2_FLOOR), prior))
        dropped = dict.fromkeys(VERTICALS, 0.9)
        dropped["Services"] = 0.9 - PLAN["validation_category_max_drop"] - 0.001
        self.assertFalse(validation_passed(result(0.95, dropped), prior))
        self.assertTrue(validation_passed(result(0.95, dropped | {"Services": 0.881}), prior))

    def test_transport_drop_uses_v2_prior_not_v1(self):
        v1 = result(0.9)
        v1["Transport"] = category(0.8825622775800712)
        v2 = result(0.9)
        v2["Transport"] = category(0.911340206185567)
        new = result(0.95)
        new["Transport"] = category(0.884)
        self.assertTrue(validation_passed(new, v1))
        self.assertFalse(validation_passed(new, v2))

    def test_v2_prior_reads_v2_report_and_checks_floor(self):
        with mock.patch.object(timeline_trial, "read_json",
                               return_value={"val": result(V2_FLOOR)}) as reader:
            prior = timeline_trial.v2_prior()
            reader.assert_called_once_with(timeline_trial.V2_REPORT)
        self.assertEqual(prior["macro_f1"], V2_FLOOR)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text(json.dumps({"val": result(V2_FLOOR - 0.01)}), encoding="utf-8")
            with self.assertRaises(ValueError):
                timeline_trial.v2_prior(path)

    def test_failed_validation_never_reads_test(self):
        def explode():
            raise AssertionError("test data was read")
        self.assertIsNone(guarded_test(False, explode))
        self.assertEqual(guarded_test(True, lambda: 7), 7)

    def test_output_is_exclusive(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            prepare_output(output)
            exclusive_write(output / "plan.json", {"protocol": "timeline"})
            with self.assertRaises(ValueError):
                prepare_output(output)
            with self.assertRaises(FileExistsError):
                exclusive_write(output / "plan.json", {"protocol": "timeline"})

    def test_multicandidate_chat_uses_one_thresholded_record(self):
        row = {"chat_id": "a", "group": "a", "vertical": "Goods", "target": "90",
               "messages": [{"side": False, "text": "40 или 90"}]}
        data = SimpleNamespace(
            rows=[row], row_ranges=[(0, 2)],
            candidates=[Candidate(0, 0, 2, "40", 40.0), Candidate(0, 7, 9, "90", 90.0)],
        )
        scores = [0.4, 0.9]
        thresholds = dict.fromkeys(VERTICALS, 1.1)
        thresholds["Goods"] = 0.8
        texts, probabilities = apply_scores(data, scores, thresholds)
        records = make_records(data, scores)
        self.assertEqual(len(texts), 1)
        self.assertEqual(texts, ["90"])
        self.assertEqual(len(probabilities), 1)
        counts = metrics(records, texts)
        self.assertEqual(counts["Goods"]["P"], 1)
        self.assertEqual(counts["Goods"]["T"], 1)
        self.assertEqual(counts["Goods"]["C"], 1)

    def test_best_candidate_below_threshold_is_none(self):
        row = {"chat_id": "a", "group": "a", "vertical": "Goods", "target": "90",
               "messages": [{"side": False, "text": "40 или 90"}]}
        data = SimpleNamespace(
            rows=[row], row_ranges=[(0, 2)],
            candidates=[Candidate(0, 0, 2, "40", 40.0), Candidate(0, 7, 9, "90", 90.0)],
        )
        thresholds = dict.fromkeys(VERTICALS, 1.1)
        thresholds["Goods"] = 0.95
        texts, _ = apply_scores(data, [0.2, 0.9], thresholds)
        self.assertEqual(texts, ["NONE"])


if __name__ == "__main__":
    unittest.main()
