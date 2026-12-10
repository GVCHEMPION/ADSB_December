import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import llm_final as final
import llm_final_annotations as annotations
from baseline import VERTICALS
from llm_pilot import digest


def category(f1):
    return {"T": 1, "P": 1, "C": 1, "f1": f1}


def result(macro, values=None):
    values = values or dict.fromkeys(VERTICALS, macro)
    return {**{vertical: category(values[vertical]) for vertical in VERTICALS},
            "macro_f1": macro}


def fit_artifacts(folder):
    output = Path(folder)
    (output / "plan.json").write_text("{}", encoding="utf-8")
    (output / "ranker.pt").write_bytes(b"ranker")
    (output / "catboost.pkl").write_bytes(b"catboost")
    fit_report = {
        "protocol": "llm-final-fit-v1", "phase": "fit_complete", "selected": "catboost",
        "settings": final.training_settings(), "state": {"source_sha256": {"llm_final.py": "s"}},
        "thresholds": dict.fromkeys(VERTICALS, 0.5),
    }
    return output, fit_report


def write_fit_report(output, fit_report):
    fit_report["model_sha256"] = {
        "ranker.pt": digest(output / "ranker.pt"),
        "catboost.pkl": digest(output / "catboost.pkl"),
    }
    fit_report["plan_sha256"] = digest(output / "plan.json")
    (output / "fit_report.json").write_text(json.dumps(fit_report), encoding="utf-8")
    return fit_report


class SettingsTests(unittest.TestCase):
    def test_final_settings_and_winner_are_pinned(self):
        self.assertEqual(final.WINNER, "catboost")
        self.assertEqual(final.V2_FLOOR, 0.8063737379376091)
        self.assertEqual(final.MAX_DROP, 0.02)
        self.assertEqual(final.training_settings(), {
            "epochs": 3, "batch_size": 32, "max_length": 256,
            "suffix_budget": 48, "seed": 2841,
        })

    def test_only_fit_and_control_rows_train_the_encoder(self):
        splits = {"fit": [1], "control": [2], "tune": [3]}
        self.assertEqual(final.final_training_rows(splits), [1, 2])


class CvGuardTests(unittest.TestCase):
    def report(self, winner="catboost"):
        return {
            "winner": winner, "eligible": ["catboost", "lightgbm"],
            "results": {"catboost": {"selected": True, "eligible": True}},
        }

    def audit(self, **changes):
        payload = {
            "winner": "catboost", "eligible": ["catboost"], "report_sha256": "h",
            "val_evaluated": False, "test_evaluated": False, "new_submission_created": False,
        }
        payload.update(changes)
        return payload

    def test_selected_catboost_is_locked(self):
        with patch.object(final, "digest", return_value="h"):
            selected = final.check_cv_winner(self.report(), self.audit())
            self.assertEqual(selected["winner"], "catboost")
            with self.assertRaisesRegex(ValueError, "winner"):
                final.check_cv_winner(self.report("lightgbm"), self.audit())
            with self.assertRaisesRegex(ValueError, "later stage"):
                final.check_cv_winner(self.report(), self.audit(val_evaluated=True))
            with self.assertRaisesRegex(ValueError, "report hash"):
                final.check_cv_winner(self.report(), self.audit(report_sha256="x"))


class SplitTests(unittest.TestCase):
    def test_final_booster_split_is_disjoint_from_training(self):
        tune_rows = [{"group": "t1"}, {"group": "t2"}]
        splits = {"fit": [{"group": "f"}], "control": [{"group": "c"}], "tune": tune_rows}
        final.check_final_split(splits, tune_rows, [0], [1])
        with self.assertRaisesRegex(ValueError, "overlap"):
            final.check_final_split(splits, tune_rows, [0, 1], [1])
        with self.assertRaisesRegex(ValueError, "encoder training"):
            final.check_final_split(
                {"fit": [{"group": "t1"}], "control": [{"group": "c"}], "tune": tune_rows},
                tune_rows, [0], [1])
        with self.assertRaisesRegex(ValueError, "cover"):
            final.check_final_split(splits, tune_rows + [{"group": "t3"}], [0], [1])


class CatboostFitTests(unittest.TestCase):
    def test_labels_and_thresholds_use_disjoint_splits(self):
        rows = [
            {"chat_id": "fit", "group": "f", "vertical": "Goods", "target": "10",
             "messages": [{"side": False, "text": "10"}]},
            {"chat_id": "tune", "group": "t", "vertical": "Goods", "target": "20",
             "messages": [{"side": False, "text": "20"}]},
        ]
        data = SimpleNamespace(
            rows=rows,
            candidates=[SimpleNamespace(text="10", amount=10.0, message=0),
                        SimpleNamespace(text="20", amount=20.0, message=0)],
            row_ranges=[(0, 1), (1, 2)],
        )
        captured = {}

        def fit_predict(name, fit_features, labels, tune_features):
            captured["name"] = name
            captured["labels"] = list(labels)
            captured["fit_rows"] = len(fit_features)
            return object(), [0.7]

        def thresholds(best):
            captured.setdefault("threshold_calls", []).append(best)
            return {"Goods": 0.5}

        with patch.object(final, "fit_predict", side_effect=fit_predict):
            with patch.object(final, "tune_thresholds", side_effect=thresholds):
                with patch.object(final, "score_estimator", return_value=[0.7]):
                    final.fit_final_catboost(
                        np.zeros((2, 3)), data, [0], [1])
        self.assertEqual(captured["name"], "catboost")
        self.assertEqual(captured["labels"], [1])
        self.assertEqual(captured["fit_rows"], 1)
        self.assertEqual(
            {item[0][0]["chat_id"] for item in captured["threshold_calls"]}, {"tune"})


class ReportGuardTests(unittest.TestCase):
    def test_fit_report_model_hashes_are_immutable(self):
        with tempfile.TemporaryDirectory() as folder:
            output, fit_report = fit_artifacts(folder)
            write_fit_report(output, fit_report)
            final.require_fit_report(output)
            (output / "ranker.pt").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                final.require_fit_report(output)

    def test_passed_report_requires_all_hashes_and_current_annotations(self):
        with tempfile.TemporaryDirectory() as folder:
            output, fit_report = fit_artifacts(folder)
            source = output / "source.py"
            source.write_text("source", encoding="utf-8")
            fit_report["state"]["source_sha256"] = {str(source): digest(source)}
            write_fit_report(output, fit_report)
            annotations_dir = Path(folder) / "annotations" / "val"
            annotations_dir.mkdir(parents=True)
            annotation_hashes = {}
            for name in annotations.OUTPUT_FILES:
                (annotations_dir / name).write_text(name, encoding="utf-8")
                annotation_hashes[name] = digest(annotations_dir / name)
            (output / "val_started.json").write_text("{}", encoding="utf-8")
            (output / "val_predictions.json").write_text("{}", encoding="utf-8")
            report = {
                "phase": "val_evaluated", "selected": "catboost", "passed": True,
                "fit_plan_sha256": digest(output / "plan.json"),
                "fit_report_sha256": digest(output / "fit_report.json"),
                "model_sha256": fit_report["model_sha256"],
                "source_sha256": fit_report["state"]["source_sha256"],
                "annotation_sha256": annotation_hashes,
                "val_started_sha256": digest(output / "val_started.json"),
                "predictions_sha256": digest(output / "val_predictions.json"),
            }
            (output / "val_report.json").write_text(json.dumps(report), encoding="utf-8")
            with patch.object(final, "ANNOTATIONS", Path(folder) / "annotations"):
                final.require_passed(output)
                (annotations_dir / "annotations.jsonl").write_text("changed", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "annotation changed"):
                    final.require_passed(output)
            report["passed"] = False
            (output / "val_report.json").write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "did not pass"):
                final.require_passed(output)


class ValGateTests(unittest.TestCase):
    def test_validation_gate_rejects_equality_and_category_drop(self):
        prior = result(0.9)
        self.assertFalse(final.validation_passed(result(final.V2_FLOOR), prior))
        dropped = dict.fromkeys(VERTICALS, 0.9)
        dropped["Services"] = 0.9 - final.MAX_DROP - 0.001
        self.assertFalse(final.validation_passed(result(0.95, dropped), prior))
        self.assertTrue(final.validation_passed(result(0.95, dropped | {"Services": 0.881}), prior))


class OutputGuardTests(unittest.TestCase):
    def test_one_validation_evaluation_only(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            final.prepare_val(output)
            (output / "val_started.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "already started"):
                final.prepare_val(output)

    def test_fit_cannot_start_after_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            final.prepare_fit(folder)
            (Path(folder) / "val_report.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "validation already started"):
                final.prepare_fit(folder)

    def test_submission_gate_runs_before_test_io(self):
        with patch.object(final, "require_passed",
                          side_effect=ValueError("validation blocked")):
            with patch.object(final.llm_final_annotations, "load_external_annotations",
                              side_effect=AssertionError("test rows were read")):
                with self.assertRaisesRegex(ValueError, "validation blocked"):
                    final.submission()

    def test_candidate_answer_paths_are_separate(self):
        answer = final.CANDIDATE / "answer.csv"
        self.assertEqual(answer, Path("artifacts/submission_v3_candidate/answer.csv"))
        self.assertNotEqual(answer, Path("answer.csv"))
        self.assertNotEqual(answer, Path("artifacts/submission_v2/answer.csv"))


if __name__ == "__main__":
    unittest.main()
