import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import llm_final
import llm_final_annotations as annotations
from baseline import fingerprint
from llm_pilot import digest


def message(side, text):
    return {"side": side, "text": text}


def row(chat_id, text="Бюджет 50", target="999999", vertical="Goods"):
    return {
        "chat_id": chat_id, "vertical": vertical, "target": target,
        "messages": [message(False, text)],
    }


def state():
    return {
        "source_sha256": {"base": "1"}, "data_sha256": {"data": "1"},
        "runtime_manifest": {"actual": {
            "runtime_manifest_path": "manifest.json", "runtime_manifest_sha256": "runtime",
        }},
        "runtime_manifest_sha256": "runtime",
    }


class SanitizeTests(unittest.TestCase):
    def test_target_is_removed_and_source_hash_is_preserved(self):
        raw = row("a", "Бюджет 50", target="999999")
        safe = annotations.sanitize_row(raw)
        self.assertEqual(set(safe), {"chat_id", "vertical", "messages", "group"})
        self.assertNotIn("target", safe)
        self.assertEqual(safe["group"], fingerprint(raw))
        self.assertEqual(
            annotations.llm_rewriting.source_sha256(safe),
            annotations.llm_rewriting.source_sha256(raw))

    def test_prompt_never_contains_the_target(self):
        raw = row("a", "Бюджет 50", target="999999")
        entries = annotations.llm_rewriting.prepare_entries([annotations.sanitize_row(raw)])
        prompt = json.dumps(entries[0]["messages"], ensure_ascii=False)
        self.assertNotIn("999999", prompt)
        self.assertNotIn("target", prompt)

    def test_rows_digest_binds_source_and_order(self):
        first = annotations.sanitize_row(row("a", "Бюджет 50"))
        second = annotations.sanitize_row(row("b", "Бюджет 70"))
        original = annotations.rows_digest([first, second])
        self.assertEqual(original, annotations.rows_digest([first, second]))
        self.assertNotEqual(original, annotations.rows_digest([second, first]))
        changed = dict(first, messages=[message(False, "Бюджет 60")])
        self.assertNotEqual(original, annotations.rows_digest([changed, second]))


class ExternalMetadataTests(unittest.TestCase):
    def build(self, rows):
        with patch.object(annotations, "digest", side_effect=lambda path: f"sha:{path}"):
            with patch.object(annotations, "wrapper_source_hashes", return_value={"own": "1"}):
                with patch.object(annotations, "selected_cv_hashes", return_value={"cv": "1"}):
                    with patch.object(
                            annotations.llm_rewriting, "source_hashes", return_value={"base": "1"}):
                        with patch.object(
                                annotations.llm_rewriting, "data_hashes", return_value={"data": "1"}):
                            return annotations.external_metadata("val", rows, state())

    def test_metadata_binds_input_rows_sources_and_cv(self):
        rows = [annotations.sanitize_row(row("a"))]
        external = self.build(rows)
        self.assertEqual(external["protocol"], annotations.PROTOCOL)
        self.assertEqual(external["split"], "val")
        self.assertEqual(external["rows_sha256"], annotations.rows_digest(rows))
        self.assertEqual(external["source_sha256"], {"own": "1"})
        self.assertEqual(external["base_source_sha256"], {"base": "1"})
        self.assertEqual(external["selected_cv_sha256"], {"cv": "1"})
        self.assertEqual(external["input_sha256"], "sha:val.csv")

    def test_changed_rows_or_sources_are_rejected(self):
        rows = [annotations.sanitize_row(row("a"))]
        with patch.object(annotations, "digest", side_effect=lambda path: f"sha:{path}"):
            with patch.object(annotations, "wrapper_source_hashes", return_value={"own": "1"}):
                with patch.object(annotations, "selected_cv_hashes", return_value={"cv": "1"}):
                    with patch.object(
                            annotations.llm_rewriting, "source_hashes", return_value={"base": "1"}):
                        with patch.object(
                                annotations.llm_rewriting, "data_hashes", return_value={"data": "1"}):
                            with patch.object(annotations, "verify_runtime_unchanged"):
                                external = self.build(rows)
                                annotations.check_external_state(external, "val", rows)
                                changed = [annotations.sanitize_row(row("a", "Другой 50"))]
                                with self.assertRaisesRegex(ValueError, "rows changed"):
                                    annotations.check_external_state(external, "val", changed)
                                tampered = dict(external, base_source_sha256={"base": "2"})
                                with self.assertRaisesRegex(ValueError, "source changed"):
                                    annotations.check_external_state(tampered, "val", rows)


class DelegationTests(unittest.TestCase):
    def test_strict_gate_delegates_to_the_shared_final_guard(self):
        with patch.object(llm_final, "require_passed", return_value={}) as gate:
            annotations._strict_passed_gate(Path("fit"), Path("report.json"))
        gate.assert_called_once_with(Path("fit"), report_path=Path("report.json"))


class GateTests(unittest.TestCase):
    def setUp(self):
        self.gate = patch.object(annotations, "_strict_passed_gate").start()
        self.addCleanup(patch.stopall)

    def report(self, fit_directory):
        fit_directory = Path(fit_directory)
        (fit_directory / "plan.json").write_text("{}", encoding="utf-8")
        (fit_directory / "fit_report.json").write_text("{}", encoding="utf-8")
        (fit_directory / "ranker.pt").write_bytes(b"ranker")
        (fit_directory / "catboost.pkl").write_bytes(b"catboost")
        return {
            "phase": "val_evaluated", "selected": "catboost", "passed": True,
            "fit_plan_sha256": digest(fit_directory / "plan.json"),
            "fit_report_sha256": digest(fit_directory / "fit_report.json"),
            "model_sha256": {
                "ranker.pt": digest(fit_directory / "ranker.pt"),
                "catboost.pkl": digest(fit_directory / "catboost.pkl"),
            },
            "source_sha256": {"llm_final.py": "source"},
            "annotation_sha256": {"annotations.jsonl": "annotations"},
        }

    def test_valid_pass_is_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            report = self.report(folder)
            path = Path(folder) / "val_report.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            result = annotations.require_passed_report(path, folder)
            self.assertTrue(result["passed"])

    def test_failed_wrong_phase_or_wrong_selection_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            report = self.report(folder)
            path = Path(folder) / "val_report.json"
            for change, message in (
                    ({"passed": False}, "did not pass"),
                    ({"phase": "fit_complete"}, "selected catboost"),
                    ({"selected": "lightgbm"}, "selected catboost")):
                path.write_text(json.dumps(dict(report, **change)), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    annotations.require_passed_report(path, folder)

    def test_pass_flag_without_model_hashes_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            report = self.report(folder)
            path = Path(folder) / "val_report.json"
            path.write_text(json.dumps({k: v for k, v in report.items() if k != "model_sha256"}),
                            encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "model hashes"):
                annotations.require_passed_report(path, folder)
            report["model_sha256"] = {}
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "model hashes"):
                annotations.require_passed_report(path, folder)

    def test_strict_gate_failure_blocks_before_test_loader(self):
        with tempfile.TemporaryDirectory() as folder:
            report = self.report(folder)
            path = Path(folder) / "val_report.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            self.gate.side_effect = ValueError("frozen state changed")
            with patch.object(annotations, "load_rows",
                              side_effect=AssertionError("test rows were read")):
                with self.assertRaisesRegex(ValueError, "frozen state changed"):
                    annotations.load_external_rows("test", path, folder)

    def test_strict_gate_is_called_with_the_report(self):
        with tempfile.TemporaryDirectory() as folder:
            report = self.report(folder)
            path = Path(folder) / "val_report.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            annotations.require_passed_report(path, folder)
        self.gate.assert_called_once_with(Path(folder), path)

    def test_tampered_model_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            report = self.report(folder)
            (Path(folder) / "ranker.pt").write_bytes(b"tampered")
            path = Path(folder) / "val_report.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                annotations.require_passed_report(path, folder)


class LoaderTests(unittest.TestCase):
    def test_failed_gate_blocks_before_the_test_loader(self):
        with patch.object(annotations, "require_passed_report",
                          side_effect=ValueError("validation blocked")):
            with patch.object(annotations, "load_rows",
                              side_effect=AssertionError("test rows were read")):
                with self.assertRaisesRegex(ValueError, "validation blocked"):
                    annotations.load_external_rows("test")

    def test_validation_split_is_targetless_and_allowed(self):
        raw = [row("a", target="999999")]
        with patch.object(annotations, "load_rows", return_value=raw):
            rows = annotations.load_external_rows("val")
        self.assertEqual(rows[0]["group"], fingerprint(raw[0]))
        self.assertNotIn("target", rows[0])

    def test_external_annotations_reuse_the_frozen_loader(self):
        rows = [annotations.sanitize_row(row("a"))]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "external.json"
            path.write_text(json.dumps({"protocol": annotations.PROTOCOL}), encoding="utf-8")
            with patch.object(annotations, "load_external_rows", return_value=rows):
                with patch.object(annotations, "check_external_state") as checker:
                    with patch.object(annotations.llm_rewriting, "load_annotations",
                                      return_value={"a": {"tags": {}}}) as loader:
                        result = annotations.load_external_annotations("val", folder)
        self.assertEqual(result, (rows, {"a": {"tags": {}}}))
        checker.assert_called_once()
        loader.assert_called_once()


class GenerateTests(unittest.TestCase):
    def test_generate_checks_external_state_before_and_after(self):
        calls = []
        manifest = {
            "endpoint": "http://127.0.0.1:8087", "model_alias": "adsb-qwen-ablation",
            "api_key_file": "key.txt", "actual": {"runtime_manifest_path": "m.json"},
        }
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(os.environ, {"ADSB_LLM_API_KEY_FILE": "key.txt"}):
                with patch.object(annotations, "load_runtime_manifest", return_value=manifest):
                    with patch.object(annotations.llm_rewriting, "validate_workers", return_value=4):
                        with patch.object(annotations, "_get_json", return_value={"status": "ok"}):
                            with patch.object(annotations, "verify_model_alias"):
                                with patch.object(annotations, "load_external_rows", return_value=[]):
                                    with patch.object(annotations, "frozen_state", return_value=state()):
                                        with patch.object(annotations, "external_metadata",
                                                          return_value={}):
                                            with patch.object(
                                                    annotations, "check_external_state",
                                                    side_effect=lambda *a: calls.append(a)):
                                                with patch.object(
                                                        annotations.llm_rewriting,
                                                        "prepare_entries", return_value=[]):
                                                    with patch.object(
                                                            annotations.llm_rewriting,
                                                            "tokenize_entries"):
                                                        with patch.object(
                                                                annotations.llm_rewriting,
                                                                "build_plan", return_value={}):
                                                            with patch.object(
                                                                    annotations, "create_plan"):
                                                                with patch.object(
                                                                        annotations.llm_rewriting,
                                                                        "_exclusive_json"):
                                                                    with patch.object(
                                                                            annotations.llm_rewriting,
                                                                            "run_annotations",
                                                                            return_value=[]):
                                                                        with patch.object(
                                                                                annotations.llm_rewriting,
                                                                                "check_generation_state"):
                                                                            with patch.object(
                                                                                    annotations.llm_rewriting,
                                                                                    "build_report",
                                                                                    return_value={}):
                                                                                with patch.object(
                                                                                        annotations,
                                                                                        "digest",
                                                                                        return_value="h"):
                                                                                    report = annotations.generate(
                                                                                        "val", "m.json",
                                                                                        folder, 4, 120)
        self.assertEqual(len(calls), 2)
        self.assertEqual(report["plan_sha256"], "h")
        self.assertEqual(report["annotations_sha256"], "h")


class OutputTests(unittest.TestCase):
    def test_full_coverage_writer_keeps_skipped_rows(self):
        entries = [{
            "index": 0, "chat_id": "a", "group": "g", "vertical": "Goods",
            "candidate_count": 0, "candidate_ids": [], "source_sha256": "s",
            "prompt_sha256": None, "prompt_tokens": None, "error": "no_candidates",
        }]
        with tempfile.TemporaryDirectory() as folder:
            records = annotations.llm_rewriting.run_annotations(
                entries, folder, "alias", "http://127.0.0.1", 1, 1)
            lines = (Path(folder) / "annotations.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(records), len(entries))
        self.assertEqual(len(lines), len(entries))
        self.assertEqual(records[0]["status"], "skip")
        self.assertEqual(records[0]["skip_reason"], "no_candidates")
        self.assertIsNone(records[0]["raw"])

    def test_output_is_exclusive_for_every_file(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "val"
            annotations.prepare_output(output)
            for name in annotations.OUTPUT_FILES:
                path = output / name
                path.write_text("{}", encoding="utf-8")
                with self.assertRaises(FileExistsError):
                    annotations.prepare_output(output)
                path.unlink()


if __name__ == "__main__":
    unittest.main()
