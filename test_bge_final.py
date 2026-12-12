import csv
import io
import json
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from torch import nn

import bge_final as trial
from llm_stack import LLM_DIM
from reserve_common import VERTICALS
from round2 import digest


def row(chat_id, group, vertical, target, texts):
    return {
        "chat_id": chat_id, "group": group, "vertical": vertical, "target": target,
        "messages": [{"side": False, "text": " ".join(texts)}], "_texts": list(texts),
    }


def fake_encoded(rows):
    rows = list(rows)
    candidates = []
    ranges = []
    for item in rows:
        start = len(candidates)
        for offset, text in enumerate(item["_texts"]):
            candidates.append(SimpleNamespace(
                text=text, message=0, start=offset, end=offset + len(text), amount=0.0))
        ranges.append((start, len(candidates)))
    return SimpleNamespace(
        rows=rows, candidates=candidates, row_ranges=ranges, marker_fallbacks=0)


def sample_rows():
    return [
        row("e0", "eg0", "Goods", "5", ["5", "5"]),
        row("eNONE", "eg1", "Transport", "NONE", ["7"]),
    ]


def prior_metrics():
    return {
        "macro_f1": trial.V4_FLOOR,
        "Goods": {"f1": 0.9}, "Realty": {"f1": 0.88},
        "Services": {"f1": 0.75}, "Transport": {"f1": 0.93},
    }


def metric_result():
    return {
        "macro_f1": 0.86,
        "Goods": {"f1": 0.91}, "Realty": {"f1": 0.88},
        "Services": {"f1": 0.76}, "Transport": {"f1": 0.93},
    }


def fit_report_payload():
    return {
        "state": {"s": 1},
        "thresholds": {"Goods": 0.5, "Realty": 0.5, "Services": 0.5, "Transport": 0.5},
        "model_sha256": {name: f"model-{name}" for name in trial.MODEL_FILES},
        "encoder_sha256": {name: f"encoder-{name}" for name in trial.ENCODER_FILES},
    }


def val_report_payload(fit_report, output, protected, passed=True):
    return {
        "protocol": trial.PROTOCOL,
        "phase": "val_evaluated", "complete": True, "selected": trial.WINNER,
        "passed": passed, "thresholds": fit_report["thresholds"],
        "model_sha256": fit_report["model_sha256"],
        "encoder_sha256": fit_report["encoder_sha256"],
        "state_sha256": trial.chain_final.digest_map(fit_report["state"]),
        "fit_report_sha256": trial.digest(output / "fit_report.json"),
        "fit_audit_sha256": trial.digest(output / "fit_audit.json"),
        "val_started_sha256": trial.digest(output / "val_started.json"),
        "predictions_sha256": trial.digest(output / "val_predictions.json"),
        "val_input_sha256": trial.digest("val.csv"),
        "annotation_sha256": {"a": "b"},
        "protected_answer_sha256": protected,
    }


def fake_digest(path):
    return "sha:" + Path(path).as_posix()


class CliTests(unittest.TestCase):
    def test_fit_delegates_to_lazy_fitter(self):
        fake = SimpleNamespace(fit=MagicMock(return_value={"phase": "fit_complete"}))
        with patch.object(trial, "fitter", return_value=fake):
            self.assertEqual(trial.main(["fit", "--output", "tmp"]), 0)
        fake.fit.assert_called_once_with(Path("tmp"))

    def test_cli_has_no_candidate_path_option(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            trial.main(["submission", "--candidate", "x"])

    def test_val_and_submission_cli_dispatch(self):
        with patch.object(trial, "val") as run_val:
            self.assertEqual(trial.main(["val", "--output", "tmp"]), 0)
        run_val.assert_called_once_with("tmp")
        with patch.object(trial, "submission") as run_submission:
            self.assertEqual(trial.main(["submission", "--output", "tmp"]), 0)
        run_submission.assert_called_once_with("tmp")


class FitAuditTests(unittest.TestCase):
    def test_cv_report_must_have_passed_and_audit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            report = {"complete": True, "passed": True, "winner": trial.bge_trial.VARIANT}
            (root / "report.json").write_text(json.dumps(report), encoding="utf-8")
            (root / "audit.json").write_text("{}", encoding="utf-8")
            with patch.object(trial, "BGE_CV", root):
                result = trial.require_cv_passed()
                self.assertEqual(set(result), {"report_sha256", "audit_sha256"})
                for key, value in (("complete", False), ("passed", False), ("winner", "x")):
                    broken = dict(report)
                    broken[key] = value
                    (root / "report.json").write_text(
                        json.dumps(broken), encoding="utf-8")
                    with self.subTest(key=key), self.assertRaises(ValueError):
                        trial.require_cv_passed()

    def test_fit_audit_must_be_current_and_clean(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output / "fit_report.json").write_text("{}", encoding="utf-8")
            audit = {
                "verified": True,
                "fit_report_sha256": digest(output / "fit_report.json"),
                "models_checked": 15,
                "encoder_max_abs": 1e-7,
                "val_evaluated": False,
                "test_predictions_generated": False,
            }
            (output / "fit_audit.json").write_text(
                json.dumps(audit), encoding="utf-8")
            self.assertEqual(trial.require_fit_audit(output, {}), audit)
            for key, value in (
                    ("fit_report_sha256", "other"), ("models_checked", 14),
                    ("encoder_max_abs", 1e-5), ("encoder_max_abs", -1.0),
                    ("val_evaluated", True),
                    ("test_predictions_generated", True), ("verified", False)):
                broken = dict(audit)
                broken[key] = value
                (output / "fit_audit.json").write_text(
                    json.dumps(broken), encoding="utf-8")
                with self.subTest(key=key), self.assertRaises(ValueError):
                    trial.require_fit_audit(output, {})

    def test_negative_encoder_deviation_blocks_before_marker_or_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output / "fit_report.json").write_text("{}", encoding="utf-8")
            audit = {
                "verified": True,
                "fit_report_sha256": digest(output / "fit_report.json"),
                "models_checked": 15,
                "encoder_max_abs": -1.0,
                "val_evaluated": False,
                "test_predictions_generated": False,
            }
            (output / "fit_audit.json").write_text(
                json.dumps(audit), encoding="utf-8")
            context = MagicMock()
            ranker = MagicMock()
            with patch.object(trial, "require_fit_report",
                              return_value=(fit_report_payload(), {})), patch.object(
                    trial, "require_cv_passed"), patch.object(
                    trial, "check_fit_bindings"), patch.object(
                    trial, "load_context", context), patch.object(
                    trial, "load_ranker", ranker):
                with self.assertRaises(ValueError):
                    trial.val(output)
            self.assertFalse((output / "val_started.json").exists())
            context.assert_not_called()
            ranker.assert_not_called()

    def test_missing_audit_blocks_before_marker_context_or_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            context = MagicMock()
            ranker = MagicMock()
            with patch.object(trial, "require_fit_report",
                              return_value=(fit_report_payload(), {})), patch.object(
                    trial, "require_cv_passed"), patch.object(
                    trial, "check_fit_bindings"), patch.object(
                    trial, "require_fit_audit", side_effect=ValueError("audit")), patch.object(
                    trial, "load_context", context), patch.object(
                    trial, "load_ranker", ranker):
                with self.assertRaises(ValueError):
                    trial.val(output)
            self.assertFalse((output / "val_started.json").exists())
            context.assert_not_called()
            ranker.assert_not_called()


class MarkerTests(unittest.TestCase):
    def patches(self, stack, output):
        stack.enter_context(patch.object(
            trial, "require_fit_report", return_value=(fit_report_payload(), {})))
        stack.enter_context(patch.object(trial, "require_cv_passed"))
        stack.enter_context(patch.object(trial, "check_fit_bindings"))
        stack.enter_context(patch.object(trial, "require_fit_audit", return_value={}))
        stack.enter_context(patch.object(trial, "digest", side_effect=fake_digest))
        stack.enter_context(patch.object(
            trial.llm_final, "annotation_hashes", return_value={"a": "b"}))
        stack.enter_context(patch.object(
            trial, "protected_answer_hashes", return_value={"p": "s"}))

    def test_marker_is_written_before_context_gold_and_inference(self):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            output = Path(folder)
            self.patches(stack, output)
            marker_seen = []

            def load_context():
                marker_seen.append((output / "val_started.json").exists())
                raise RuntimeError("stop before gold")

            stack.enter_context(patch.object(trial, "load_context", side_effect=load_context))
            ranker = MagicMock()
            stack.enter_context(patch.object(trial, "load_ranker", ranker))
            with self.assertRaises(RuntimeError):
                trial.val(output)
            self.assertTrue((output / "val_started.json").exists())
            self.assertEqual(marker_seen, [True])
            ranker.assert_not_called()

    def test_existing_marker_blocks_second_invocation_before_fit_read(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output / "val_started.json").write_text("{}", encoding="utf-8")
            guard = MagicMock(side_effect=AssertionError("must not read fit"))
            with patch.object(trial, "require_fit_report", guard):
                with self.assertRaises(ValueError):
                    trial.val(output)
            guard.assert_not_called()


class ValGateTests(unittest.TestCase):
    def test_gate_uses_v4_floor_strictly_and_category_drop(self):
        prior = prior_metrics()
        exact = dict(metric_result())
        exact["macro_f1"] = trial.V4_FLOOR
        self.assertFalse(trial.val_gate(exact, prior))
        passed = dict(metric_result())
        passed["Services"] = {"f1": prior["Services"]["f1"] - trial.MAX_CATEGORY_DROP}
        self.assertTrue(trial.val_gate(passed, prior))
        dropped = dict(metric_result())
        dropped["Services"] = {"f1": prior["Services"]["f1"] - 0.020001}
        self.assertFalse(trial.val_gate(dropped, prior))


class ProtectedPathTests(unittest.TestCase):
    def test_protected_hashes_cover_old_folders_and_root_answer(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            answer = root / "answer.csv"
            answer.write_text("chat_id,target_price\na,1\n", encoding="utf-8")
            old = root / "old_v4"
            old.mkdir()
            old_answer = old / "answer.csv"
            old_answer.write_text("chat_id,target_price\na,1\n", encoding="utf-8")
            with patch.object(trial, "ROOT_ANSWER", answer), patch.object(
                    trial, "OLD_ANSWER_DIRS", (old,)):
                hashes = trial.protected_answer_hashes()
                self.assertEqual(
                    set(hashes), {answer.as_posix(), old_answer.as_posix()})
                old_answer.write_text("chat_id,target_price\na,2\n", encoding="utf-8")
                self.assertNotEqual(trial.protected_answer_hashes(), hashes)

    def test_old_v4_candidate_and_other_paths_are_forbidden(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old = root / "artifacts" / "submission_v4_candidate"
            old.mkdir(parents=True)
            new = root / "artifacts" / "submission_v4_bge_candidate"
            with patch.object(trial, "CANDIDATE", new), patch.object(
                    trial, "OLD_ANSWER_DIRS", (old,)):
                with self.assertRaises(ValueError):
                    trial.prepare_submission(old)
                with self.assertRaises(ValueError):
                    trial.prepare_submission(old / "child")
                with self.assertRaises(ValueError):
                    trial.prepare_submission(root / "fresh")
                trial.prepare_submission(new)
                (new / "answer.csv").write_text("x", encoding="utf-8")
                with self.assertRaises(ValueError):
                    trial.prepare_submission(new)


class DriftTests(unittest.TestCase):
    def test_model_and_encoder_drift_blocks(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            report = {"model_sha256": {}, "encoder_sha256": {}}
            for name in trial.MODEL_FILES:
                path = output / name
                path.write_text(name, encoding="utf-8")
                report["model_sha256"][name] = digest(path)
            for name in trial.ENCODER_FILES:
                path = output / name
                path.write_text(name, encoding="utf-8")
                report["encoder_sha256"][name] = trial.sha256_file(path)
            trial.check_fit_bindings(output, report)
            (output / trial.MODEL_FILES[0]).write_text("changed", encoding="utf-8")
            with self.assertRaises(ValueError):
                trial.check_fit_bindings(output, report)
            (output / trial.MODEL_FILES[0]).write_text(
                trial.MODEL_FILES[0], encoding="utf-8")
            (output / "ranker.pt").write_text("changed", encoding="utf-8")
            with self.assertRaises(ValueError):
                trial.check_fit_bindings(output, report)

    def test_validation_report_protocol_threshold_and_model_drift_blocks(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            fit_report = fit_report_payload()
            protected = {"p": "s"}
            for name in ("fit_report.json", "fit_audit.json", "val_started.json",
                         "val_predictions.json"):
                (output / name).write_text("{}", encoding="utf-8")
            with patch.object(trial, "digest", side_effect=fake_digest), patch.object(
                    trial.llm_final, "annotation_hashes", return_value={"a": "b"}), patch.object(
                    trial, "protected_answer_hashes", return_value=protected):
                report = val_report_payload(fit_report, output, protected)
                (output / "val_report.json").write_text(
                    json.dumps(report), encoding="utf-8")
                self.assertEqual(
                    trial.require_val_passed(output, fit_report), report)
                wrong = dict(report)
                wrong["protocol"] = "other-stage"
                (output / "val_report.json").write_text(
                    json.dumps(wrong), encoding="utf-8")
                with self.assertRaises(ValueError):
                    trial.require_val_passed(output, fit_report)
                (output / "val_report.json").write_text(
                    json.dumps(report), encoding="utf-8")
                drifted = dict(fit_report)
                drifted["thresholds"] = {"Goods": 0.4}
                with self.assertRaises(ValueError):
                    trial.require_val_passed(output, drifted)
                drifted = dict(fit_report)
                drifted["model_sha256"] = {"body_full.pkl": "other"}
                with self.assertRaises(ValueError):
                    trial.require_val_passed(output, drifted)


class AnswerTests(unittest.TestCase):
    def test_answer_diff_counts_changes_and_none_transitions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old = root / "old.csv"
            new = root / "new.csv"
            old.write_text(
                "chat_id,target_price\na,1\nb,NONE\nc,3\n", encoding="utf-8")
            new.write_text(
                "chat_id,target_price\na,2\nb,4\nc,NONE\n", encoding="utf-8")
            self.assertEqual(trial.answer_diff(old, new), {
                "rows": 3, "changed": 3, "to_none": 1, "from_none": 1})


class ValPipelineTests(unittest.TestCase):
    def base_patches(self, stack, output, result, seen, protected=None):
        fit_report = fit_report_payload()
        prior = prior_metrics()
        rows = sample_rows()
        gold = [dict(item) for item in rows]
        stack.enter_context(patch.object(
            trial, "require_fit_report", return_value=(fit_report, {})))
        stack.enter_context(patch.object(trial, "require_cv_passed"))
        stack.enter_context(patch.object(trial, "check_fit_bindings"))
        stack.enter_context(patch.object(trial, "require_fit_audit", return_value={}))
        stack.enter_context(patch.object(trial, "digest", side_effect=fake_digest))
        stack.enter_context(patch.object(
            trial, "protected_answer_hashes",
            return_value={"p": "s"} if protected is None else protected))
        stack.enter_context(patch.object(
            trial.llm_final, "annotation_hashes", return_value={"a": "b"}))
        stack.enter_context(patch.object(trial, "load_context", return_value={}))
        stack.enter_context(patch.object(trial, "check_fit_state"))
        stack.enter_context(patch.object(
            trial.llm_final_annotations, "load_external_annotations",
            side_effect=lambda split: (seen.append(split) or (rows, {}))))
        stack.enter_context(patch.object(trial, "load_rows", side_effect=lambda path: (
            seen.append(("gold", (output / "val_predictions.json").exists())) or gold)))
        stack.enter_context(patch.object(trial.llm_final, "check_join"))
        stack.enter_context(patch.object(trial, "Encoded", side_effect=fake_encoded))
        stack.enter_context(patch.object(trial, "check_alignment"))
        stack.enter_context(patch.object(
            trial.chain_final, "require_v3", return_value=(None, None, {})))
        stack.enter_context(patch.object(
            trial, "frozen_val_vectors", return_value={
                "base": [0.1] * 3, "legacy": [0.2] * 3}))
        stack.enter_context(patch.object(
            trial.chain_final, "verify_val_scores", return_value={
                "base": [0.1] * 3, "legacy": [0.2] * 3, "llm": [0.3] * 3}))
        stack.enter_context(patch.object(
            trial, "load_ranker", return_value=(object(), nn.Linear(2, 1))))
        stack.enter_context(patch.object(
            trial.bge_trial, "encode_split", side_effect=lambda rows, tokenizer,
            annotations: fake_encoded(rows)))
        stack.enter_context(patch.object(
            trial.bge_trial, "encoder_predict",
            side_effect=lambda model, data, device: [0.4] * len(data.candidates)))
        stack.enter_context(patch.object(
            trial.chain_final, "llm_matrix",
            side_effect=lambda data, base, legacy, llm, annotations:
            np.zeros((len(data.candidates), LLM_DIM))))
        stack.enter_context(patch.object(
            trial.chain_final, "load_models",
            return_value={"body_full.pkl": object(), "head_full.pt": object()}))
        stack.enter_context(patch.object(
            trial, "score_estimator",
            side_effect=lambda model, features: [0.5] * len(features)))
        stack.enter_context(patch.object(
            trial, "reject_scores",
            side_effect=lambda model, records: [0.5] * len(records)))
        stack.enter_context(patch.object(
            trial, "decision_texts", return_value=["5", "NONE"]))
        stack.enter_context(patch.object(trial, "source_sha256",
                                         side_effect=lambda item: "src:" + item["chat_id"]))
        stack.enter_context(patch.object(
            trial, "read_json", return_value={
                "metrics": prior, "thresholds": fit_report["thresholds"]}))

        def counted_metrics(records, texts):
            seen.append(("metrics", (output / "val_predictions.json").exists()))
            return result

        stack.enter_context(patch.object(trial, "metrics", side_effect=counted_metrics))
        stack.enter_context(patch.object(trial, "VAL_ROWS", len(rows)))
        stack.enter_context(patch.object(trial, "VAL_CANDIDATES", 3))
        return fit_report

    def test_val_persists_predictions_before_metrics_and_reports_all_categories(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            seen = []
            with ExitStack() as stack:
                self.base_patches(stack, output, metric_result(), seen)
                report = trial.val(output)
            predictions = json.loads(
                (output / "val_predictions.json").read_text(encoding="utf-8"))
            self.assertNotIn("metrics", predictions)
            self.assertEqual(predictions["llm"], [0.4] * 3)
            self.assertEqual(predictions["order"], ["e0", "eNONE"])
            self.assertIn(("gold", True), seen)
            self.assertIn(("metrics", True), seen)
            self.assertEqual(seen[0], "val")
            self.assertTrue(report["passed"])
            self.assertEqual(set(report["metrics"]), {"macro_f1", *VERTICALS})
            self.assertEqual(report["prior_metrics"], prior_metrics())
            self.assertTrue((output / "val_report.json").exists())
            self.assertTrue((output / "val_started.json").exists())

    def test_failed_gate_blocks_test_and_submission(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            seen = []
            failed = dict(metric_result())
            failed["macro_f1"] = trial.V4_FLOOR
            candidate = Path(folder) / "candidate"
            with ExitStack() as stack:
                fit_report = self.base_patches(stack, output, failed, seen)
                stack.enter_context(patch.object(trial, "CANDIDATE", candidate))
                report = trial.val(output)
            self.assertFalse(report["passed"])
            self.assertTrue(report["complete"])
            self.assertEqual(seen, ["val", ("gold", True), ("metrics", True)])
            self.assertFalse(candidate.exists())
            with patch.object(trial, "protected_answer_hashes",
                              return_value={"p": "s"}):
                with self.assertRaises(ValueError):
                    trial.require_val_passed(output, fit_report)
            self.assertEqual(seen, ["val", ("gold", True), ("metrics", True)])

    def test_wrong_matrix_width_stops_before_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            seen = []
            with ExitStack() as stack:
                self.base_patches(stack, output, metric_result(), seen)
                stack.enter_context(patch.object(
                    trial.chain_final, "llm_matrix",
                    side_effect=lambda data, base, legacy, llm, annotations:
                    np.zeros((len(data.candidates), LLM_DIM - 1))))
                with self.assertRaises(ValueError):
                    trial.val(output)
            self.assertFalse((output / "val_predictions.json").exists())


class SubmissionPipelineTests(unittest.TestCase):
    def test_submission_preserves_spans_and_never_uploads(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "fit"
            output.mkdir()
            old = root / "artifacts" / "submission_v4_candidate"
            old.mkdir(parents=True)
            old_answer = old / "answer.csv"
            old_answer.write_text(
                "chat_id,target_price\ne0,5\neNONE,NONE\n", encoding="utf-8")
            candidate = root / "artifacts" / "submission_v4_bge_candidate"
            rows = sample_rows()
            fit_report = fit_report_payload()
            protected = {"p": "s"}
            state_calls = []
            protected_calls = []
            with ExitStack() as stack:
                stack.enter_context(patch.object(trial, "CANDIDATE", candidate))
                stack.enter_context(patch.object(trial, "V4_CANDIDATE", old))
                stack.enter_context(patch.object(trial, "OLD_ANSWER_DIRS", (old,)))
                stack.enter_context(patch.object(
                    trial, "require_fit_report", return_value=(fit_report, {})))
                stack.enter_context(patch.object(trial, "require_cv_passed"))
                stack.enter_context(patch.object(trial, "check_fit_bindings"))
                stack.enter_context(patch.object(trial, "require_fit_audit", return_value={}))
                stack.enter_context(patch.object(
                    trial, "require_val_passed",
                    return_value={"protected_answer_sha256": protected}))
                stack.enter_context(patch.object(
                    trial, "protected_answer_hashes",
                    side_effect=lambda: protected_calls.append(1) or protected))
                stack.enter_context(patch.object(trial, "load_context", return_value={}))
                stack.enter_context(patch.object(
                    trial, "check_fit_state",
                    side_effect=lambda state, context: state_calls.append(1)))
                stack.enter_context(patch.object(
                    trial.llm_final_annotations, "load_external_annotations",
                    return_value=(rows, {})))
                stack.enter_context(patch.object(
                    trial, "Encoded", side_effect=fake_encoded))
                stack.enter_context(patch.object(trial, "check_alignment"))
                stack.enter_context(patch.object(
                    trial.chain_final, "verify_test_scores", return_value={
                        "base": [0.1] * 3, "legacy": [0.2] * 3, "llm": [0.3] * 3}))
                stack.enter_context(patch.object(
                    trial, "load_ranker", return_value=(object(), nn.Linear(2, 1))))
                stack.enter_context(patch.object(
                    trial.bge_trial, "encode_split",
                    side_effect=lambda rows, tokenizer, annotations: fake_encoded(rows)))
                stack.enter_context(patch.object(
                    trial.bge_trial, "encoder_predict",
                    side_effect=lambda model, data, device: [0.4] * len(data.candidates)))
                stack.enter_context(patch.object(
                    trial.chain_final, "llm_matrix",
                    side_effect=lambda data, base, legacy, llm, annotations:
                    np.zeros((len(data.candidates), LLM_DIM))))
                stack.enter_context(patch.object(
                    trial.chain_final, "load_models",
                    return_value={"body_full.pkl": object(), "head_full.pt": object()}))
                stack.enter_context(patch.object(
                    trial, "score_estimator",
                    side_effect=lambda model, features: [0.5] * len(features)))
                stack.enter_context(patch.object(
                    trial, "reject_scores",
                    side_effect=lambda model, records: [0.5] * len(records)))
                stack.enter_context(patch.object(
                    trial, "decision_texts", return_value=["5", "NONE"]))
                stack.enter_context(patch.object(
                    trial, "source_sha256", side_effect=lambda item: "src:" + item["chat_id"]))
                stack.enter_context(patch.object(trial, "digest", side_effect=fake_digest))
                stack.enter_context(patch.object(
                    trial.llm_final, "annotation_hashes", return_value={"a": "b"}))
                stack.enter_context(patch.object(
                    trial, "validate", return_value={"rows": 2, "positive": {}}))
                stack.enter_context(patch.object(
                    trial, "answer_diff", return_value={
                        "rows": 2, "changed": 1, "to_none": 0, "from_none": 0}))
                stack.enter_context(patch.object(trial, "TEST_ROWS", 2))
                stack.enter_context(patch.object(trial, "TEST_CANDIDATES", 3))
                report = trial.submission(output)
            self.assertEqual(report["phase"], "submission_candidate")
            self.assertFalse(report["uploaded"])
            self.assertFalse(report["platform_upload_performed"])
            self.assertEqual(report["manual_attempt"], 4)
            self.assertEqual(report["counts"], {"rows": 2, "candidates": 3})
            self.assertEqual(report["answer_diff"]["changed"], 1)
            self.assertGreaterEqual(len(state_calls), 2)
            self.assertEqual(protected_calls, [1, 1])
            with open(candidate / "answer.csv", encoding="utf-8", newline="") as stream:
                answer = list(csv.DictReader(stream))
            self.assertEqual([item["target_price"] for item in answer], ["5", "NONE"])
            scores = json.loads(
                (candidate / "scores.json").read_text(encoding="utf-8"))
            self.assertEqual(scores["llm"], [0.4] * 3)
            self.assertTrue((candidate / "records.json").exists())
            self.assertTrue((candidate / "predictions.json").exists())

    def test_old_answer_change_during_submission_blocks_report(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "fit"
            output.mkdir()
            old = root / "artifacts" / "submission_v4_candidate"
            old.mkdir(parents=True)
            (old / "answer.csv").write_text("chat_id,target_price\ne0,5\n", encoding="utf-8")
            candidate = root / "artifacts" / "submission_v4_bge_candidate"
            calls = []
            with ExitStack() as stack:
                stack.enter_context(patch.object(trial, "CANDIDATE", candidate))
                stack.enter_context(patch.object(trial, "V4_CANDIDATE", old))
                stack.enter_context(patch.object(trial, "OLD_ANSWER_DIRS", (old,)))
                stack.enter_context(patch.object(
                    trial, "require_fit_report", return_value=(fit_report_payload(), {})))
                stack.enter_context(patch.object(trial, "require_cv_passed"))
                stack.enter_context(patch.object(trial, "check_fit_bindings"))
                stack.enter_context(patch.object(trial, "require_fit_audit", return_value={}))
                stack.enter_context(patch.object(
                    trial, "require_val_passed",
                    return_value={"protected_answer_sha256": {"p": "s"}}))
                stack.enter_context(patch.object(
                    trial, "protected_answer_hashes",
                    side_effect=lambda: calls.append(1) or {"p": "s" if len(calls) == 1
                                                            else "changed"}))
                stack.enter_context(patch.object(trial, "load_context", return_value={}))
                stack.enter_context(patch.object(trial, "check_fit_state"))
                stack.enter_context(patch.object(
                    trial.llm_final_annotations, "load_external_annotations",
                    return_value=(sample_rows(), {})))
                stack.enter_context(patch.object(trial, "Encoded", side_effect=fake_encoded))
                stack.enter_context(patch.object(trial, "check_alignment"))
                stack.enter_context(patch.object(
                    trial.chain_final, "verify_test_scores",
                    return_value={"base": [0.1] * 3, "legacy": [0.2] * 3,
                                  "llm": [0.3] * 3}))
                stack.enter_context(patch.object(
                    trial, "load_ranker", return_value=(object(), nn.Linear(2, 1))))
                stack.enter_context(patch.object(
                    trial.bge_trial, "encode_split",
                    side_effect=lambda rows, tokenizer, annotations: fake_encoded(rows)))
                stack.enter_context(patch.object(
                    trial.bge_trial, "encoder_predict",
                    side_effect=lambda model, data, device: [0.4] * len(data.candidates)))
                stack.enter_context(patch.object(
                    trial.chain_final, "llm_matrix",
                    side_effect=lambda data, base, legacy, llm, annotations:
                    np.zeros((len(data.candidates), LLM_DIM))))
                stack.enter_context(patch.object(
                    trial.chain_final, "load_models",
                    return_value={"body_full.pkl": object(), "head_full.pt": object()}))
                stack.enter_context(patch.object(
                    trial, "score_estimator",
                    side_effect=lambda model, features: [0.5] * len(features)))
                stack.enter_context(patch.object(
                    trial, "reject_scores",
                    side_effect=lambda model, records: [0.5] * len(records)))
                stack.enter_context(patch.object(
                    trial, "decision_texts", return_value=["5", "NONE"]))
                stack.enter_context(patch.object(
                    trial, "source_sha256", side_effect=lambda item: "src:" + item["chat_id"]))
                stack.enter_context(patch.object(trial, "digest", side_effect=fake_digest))
                stack.enter_context(patch.object(
                    trial.llm_final, "annotation_hashes", return_value={"a": "b"}))
                stack.enter_context(patch.object(
                    trial, "validate", return_value={"rows": 2, "positive": {}}))
                stack.enter_context(patch.object(trial, "TEST_ROWS", 2))
                stack.enter_context(patch.object(trial, "TEST_CANDIDATES", 3))
                with self.assertRaises(ValueError):
                    trial.submission(output)
            self.assertFalse((candidate / "candidate_report.json").exists())


if __name__ == "__main__":
    unittest.main()
