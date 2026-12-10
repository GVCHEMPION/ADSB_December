import json
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import chain_final as final
from baseline import VERTICALS
from candidates import Candidate
from cb_crossfit import row_folds
from llm_rewriting import source_sha256
from refusal import RejectionModel
from round2 import apply_policy, metrics


class Guard(dict):
    def __getitem__(self, key):
        if key in ("catboost", "thresholds"):
            raise AssertionError(f"old {key} scores were read")
        return dict.__getitem__(self, key)


def make_sparse(specs, vertical="Goods"):
    rows = []
    candidates = []
    ranges = []
    for index, texts in enumerate(specs):
        start = len(candidates)
        for text in texts:
            candidates.append(Candidate(0, 0, len(text), text, float(text or 0)))
        ranges.append((start, len(candidates)))
        rows.append({
            "chat_id": f"c{index}", "group": f"g{index}", "vertical": vertical,
            "target": texts[0] if texts else "NONE",
            "messages": [{"side": False, "text": texts[0] if texts else ""}],
        })
    return SimpleNamespace(rows=rows, candidates=candidates, row_ranges=ranges)


def category_metrics(macro, f1=0.8):
    result = {vertical: {"f1": f1, "T": 1, "P": 1, "C": 1} for vertical in VERTICALS}
    result["macro_f1"] = macro
    return result


class TuneSourceTests(unittest.TestCase):
    def test_tune_payload_reads_only_raw_source_scores(self):
        tune = make_sparse([["10"], ["20"]])
        payload = Guard({
            "order": ["c0", "c1"], "base": [0.1, 0.2], "legacy": [0.3, 0.4],
            "llm": [0.5, 0.6], "catboost": [0.7, 0.8],
            "thresholds": dict.fromkeys(VERTICALS, 0.9),
            "candidate_signature": final.candidate_signature(tune),
        })
        with patch.object(final, "read_json", return_value=payload):
            raw = final.tune_payload(tune, tune.rows)
        self.assertEqual(raw["base"], [0.1, 0.2])
        self.assertEqual(raw["legacy"], [0.3, 0.4])
        self.assertEqual(raw["llm"], [0.5, 0.6])

    def test_tune_order_tamper_is_rejected(self):
        tune = make_sparse([["10"], ["20"]])
        payload = Guard({
            "order": ["c1", "c0"], "base": [0.1, 0.2], "legacy": [0.3, 0.4],
            "llm": [0.5, 0.6], "catboost": [0.7, 0.8],
            "thresholds": dict.fromkeys(VERTICALS, 0.9),
            "candidate_signature": final.candidate_signature(tune),
        })
        with patch.object(final, "read_json", return_value=payload):
            with self.assertRaisesRegex(ValueError, "order differs"):
                final.tune_payload(tune, tune.rows)


class TestSourceTests(unittest.TestCase):
    def test_test_payload_reads_only_raw_source_scores(self):
        sparse = make_sparse([["10"], ["20"]])
        payload = Guard({
            "order": ["c0", "c1"], "base": [0.1, 0.2], "legacy": [0.3, 0.4],
            "llm": [0.5, 0.6], "catboost": [0.7, 0.8],
            "thresholds": dict.fromkeys(VERTICALS, 0.9),
            "candidate_signature": final.candidate_signature(sparse),
        })
        report = {"scores_sha256": "sha", "annotation_sha256": {"a": "b"},
                  "test_input_sha256": "sha"}
        with patch.object(final, "read_json", side_effect=[payload, report]), patch.object(
                final, "digest", return_value="sha"), patch.object(
                final.llm_final, "annotation_hashes", return_value={"a": "b"}):
            raw = final.verify_test_scores(sparse, sparse.rows)
        self.assertEqual(raw["base"], [0.1, 0.2])
        self.assertEqual(raw["legacy"], [0.3, 0.4])
        self.assertEqual(raw["llm"], [0.5, 0.6])

    def test_test_candidate_signature_tamper_is_rejected(self):
        sparse = make_sparse([["10"], ["20"]])
        payload = Guard({
            "order": ["c0", "c1"], "base": [0.1, 0.2], "legacy": [0.3, 0.4],
            "llm": [0.5, 0.6], "catboost": [0.7, 0.8],
            "thresholds": dict.fromkeys(VERTICALS, 0.9),
            "candidate_signature": "0" * 64,
        })
        report = {"scores_sha256": "sha", "annotation_sha256": {"a": "b"},
                  "test_input_sha256": "sha"}
        with patch.object(final, "read_json", side_effect=[payload, report]), patch.object(
                final, "digest", return_value="sha"), patch.object(
                final.llm_final, "annotation_hashes", return_value={"a": "b"}):
            with self.assertRaisesRegex(ValueError, "candidate signature"):
                final.verify_test_scores(sparse, sparse.rows)


class ValSourceTests(unittest.TestCase):
    def build(self):
        sparse = make_sparse([["10"], ["20"]])
        thresholds = dict.fromkeys(VERTICALS, 0.5)
        scores = [0.9, 0.8]
        records = final.make_records(sparse, scores)
        texts, _ = apply_policy(records, None, thresholds)
        return sparse, thresholds, scores, records, texts

    def test_v3_validation_reproduction_uses_scores_and_thresholds_only_for_the_guard(self):
        sparse, thresholds, scores, records, texts = self.build()
        reference = {"thresholds": thresholds, "metrics": metrics(records, texts)}
        payload = {
            "phase": "val_candidate_frozen", "order": ["c0", "c1"], "texts": texts,
            "scores": scores, "base": [0.1, 0.2], "legacy": [0.3, 0.4],
            "llm": [0.5, 0.6], "thresholds": thresholds,
            "source_sha256": [[row["chat_id"], source_sha256(row)] for row in sparse.rows],
            "annotation_sha256": {"a": "b"},
        }
        with patch.object(final, "read_json", return_value=payload), patch.object(
                final.llm_final, "annotation_hashes", return_value={"a": "b"}):
            raw = final.verify_val_scores(sparse, sparse.rows, reference)
        self.assertEqual(raw["base"], [0.1, 0.2])
        self.assertNotIn("thresholds", raw)

    def test_v3_validation_text_tamper_is_rejected(self):
        sparse, thresholds, scores, records, texts = self.build()
        reference = {"thresholds": thresholds, "metrics": metrics(records, texts)}
        payload = {
            "phase": "val_candidate_frozen", "order": ["c0", "c1"], "texts": ["NONE", "NONE"],
            "scores": scores, "base": [0.1, 0.2], "legacy": [0.3, 0.4],
            "llm": [0.5, 0.6], "thresholds": thresholds,
            "source_sha256": [[row["chat_id"], source_sha256(row)] for row in sparse.rows],
            "annotation_sha256": {"a": "b"},
        }
        with patch.object(final, "read_json", return_value=payload), patch.object(
                final.llm_final, "annotation_hashes", return_value={"a": "b"}):
            with self.assertRaisesRegex(ValueError, "do not reproduce"):
                final.verify_val_scores(sparse, sparse.rows, reference)


class BodyOofTests(unittest.TestCase):
    def test_every_candidate_gets_one_oof_score_and_holdout_is_excluded(self):
        specs = [["0"], ["1", "2"], [], ["3"], ["4", "5"], ["6"], ["7"], ["8"], ["9"],
                 ["10"], ["11"], ["12"]]
        tune = make_sparse(specs)
        features = [[index] for index in range(len(tune.candidates))]
        holdouts = row_folds(tune.rows)
        calls = []

        def fitter(name, fit_features, fit_labels, predict_features):
            fit_ids = [int(value[0]) for value in fit_features]
            predict_ids = [int(value[0]) for value in predict_features]
            calls.append((fit_ids, predict_ids))
            return SimpleNamespace(), [0.5] * len(predict_ids)

        scores, entries = final.body_oof(tune, features, holdouts, fitter=fitter)
        self.assertEqual(scores, [0.5] * len(tune.candidates))
        self.assertEqual(len(calls), 3)
        predicted = sorted(index for _, predict_ids in calls for index in predict_ids)
        self.assertEqual(predicted, list(range(len(tune.candidates))))
        for (fit_ids, predict_ids), holdout in zip(calls, holdouts):
            holdout_set = set(final.candidate_indices(tune, holdout))
            self.assertFalse(holdout_set & set(fit_ids))
            self.assertEqual(sorted(predict_ids), sorted(holdout_set))
        self.assertEqual(holdouts, row_folds(tune.rows))


class GateTests(unittest.TestCase):
    def test_macro_must_exceed_v3(self):
        prior = category_metrics(final.V3_VAL_MACRO)
        result = category_metrics(final.V3_VAL_MACRO)
        self.assertFalse(final.val_gate(result, prior))
        result["macro_f1"] = final.V3_VAL_MACRO + 0.001
        self.assertTrue(final.val_gate(result, prior))

    def test_category_drop_over_limit_fails(self):
        prior = category_metrics(final.V3_VAL_MACRO)
        result = category_metrics(final.V3_VAL_MACRO + 0.001)
        result["Goods"]["f1"] = prior["Goods"]["f1"] - 0.03
        self.assertFalse(final.val_gate(result, prior))
        result["Goods"]["f1"] = prior["Goods"]["f1"] - 0.02
        self.assertTrue(final.val_gate(result, prior))


class GuardTests(unittest.TestCase):
    def test_chain_cv_pass_and_audit_flags_are_required(self):
        plan = {"protocol": "chain-crossfit-cv-v1", "state": {}}
        report = {"state_sha256": "state", "passed": True,
                  "winner": "catboost_chain_crossfit"}
        audit = {
            "report_sha256": "report", "passed": True, "new_cb_models_verified": 30,
            "head_models_verified": 20,
        }
        for key in final.CHAIN_AUDIT_TRUE:
            audit[key] = True
        for key in final.CHAIN_AUDIT_FALSE:
            audit[key] = False
        with patch.object(final.chain_crossfit_trial, "load_a_documents"), patch.object(
                final.chain_crossfit_trial, "cv_state", return_value={}), patch.object(
                final.chain_crossfit_trial, "check_cv_state"), patch.object(
                final, "read_json", side_effect=[plan, report, audit]), patch.object(
                final, "digest_map", return_value="state"), patch.object(
                final, "digest", return_value="report"):
            self.assertTrue(final.require_chain_cv(SimpleNamespace(), {"state": 1})["report"]["passed"])
        audit["passed"] = False
        with patch.object(final.chain_crossfit_trial, "load_a_documents"), patch.object(
                final.chain_crossfit_trial, "cv_state", return_value={}), patch.object(
                final.chain_crossfit_trial, "check_cv_state"), patch.object(
                final, "read_json", side_effect=[plan, report, audit]), patch.object(
                final, "digest_map", return_value="state"), patch.object(
                final, "digest", return_value="report"):
            with self.assertRaisesRegex(ValueError, "audit did not pass"):
                final.require_chain_cv(SimpleNamespace(), {"state": 1})

    def test_chain_cv_failure_blocks_fit_before_training(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(
                final, "prepare_fit"), patch.object(
                final, "load_context", return_value={}), patch.object(
                final, "read_json", return_value={}), patch.object(
                final, "require_chain_cv", side_effect=ValueError("chain CV did not pass")), patch.object(
                final, "body_oof") as body:
            with self.assertRaisesRegex(ValueError, "chain CV did not pass"):
                final.fit(Path(folder))
            body.assert_not_called()

    def test_v3_validation_tamper_blocks_fit_and_val_before_annotations(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(
                final, "prepare_fit"), patch.object(
                final, "load_context", return_value={}), patch.object(
                final, "read_json", return_value={}), patch.object(
                final, "require_chain_cv"), patch.object(
                final, "require_v3", side_effect=ValueError("v3 validation did not pass")), patch.object(
                final, "body_oof") as body:
            with self.assertRaisesRegex(ValueError, "v3 validation did not pass"):
                final.fit(Path(folder))
            body.assert_not_called()
        with tempfile.TemporaryDirectory() as folder, patch.object(
                final, "prepare_val"), patch.object(
                final, "require_fit_report", return_value=({}, {})), patch.object(
                final, "load_context", return_value={}), patch.object(
                final, "read_json", return_value={}), patch.object(
                final, "require_chain_cv"), patch.object(
                final, "require_v3", side_effect=ValueError("v3 validation did not pass")), patch.object(
                final.llm_final_annotations, "load_external_annotations") as load:
            with self.assertRaisesRegex(ValueError, "v3 validation did not pass"):
                final.val(Path(folder))
            load.assert_not_called()

    def test_failed_validation_blocks_submission_before_test_load(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(
                final, "require_fit_report", return_value=({}, {})), patch.object(
                final, "require_val_passed", side_effect=ValueError("validation did not pass")), patch.object(
                final.llm_final_annotations, "load_external_annotations") as load:
            with self.assertRaisesRegex(ValueError, "validation did not pass"):
                final.submission(Path(folder), Path(folder) / "candidate")
            load.assert_not_called()

    def test_one_validation_marker_only(self):
        with tempfile.TemporaryDirectory() as folder:
            final.prepare_val(Path(folder))
            (Path(folder) / "val_started.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "already started"):
                final.prepare_val(Path(folder))

    def test_submission_path_refuses_root_and_v3(self):
        with self.assertRaisesRegex(ValueError, "forbidden"):
            final.prepare_submission(Path("."))
        with self.assertRaisesRegex(ValueError, "forbidden"):
            final.prepare_submission(Path("artifacts/submission_v3_candidate"))
        with tempfile.TemporaryDirectory() as folder:
            candidate = Path(folder) / "candidate"
            candidate.mkdir()
            (candidate / "answer.csv").write_text("x", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "already started"):
                final.prepare_submission(candidate)


class ArtifactTests(unittest.TestCase):
    def test_fit_report_hashes_every_model_and_artifact(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output / "fit_plan.json").write_text(
                json.dumps({"state": {"s": 1}}), encoding="utf-8")
            models = {}
            for name in final.MODEL_FILES:
                (output / name).write_bytes(name.encode("utf-8"))
                models[name] = final.digest(output / name)
            artifacts = {}
            for name in ("fit_data.json", "fit_frame.json"):
                (output / name).write_bytes(name.encode("utf-8"))
                artifacts[name] = final.digest(output / name)
            report = {
                "phase": "fit_complete", "selected": "catboost", "passed": True,
                "plan_sha256": final.digest(output / "fit_plan.json"),
                "state": {"s": 1}, "thresholds": dict.fromkeys(VERTICALS, 0.5),
                "model_sha256": models, "artifact_sha256": artifacts,
            }
            (output / "fit_report.json").write_text(json.dumps(report), encoding="utf-8")
            loaded, plan = final.require_fit_report(output)
            self.assertEqual(loaded["model_sha256"], models)
            self.assertEqual(plan["state"], {"s": 1})
            (output / "body_full.pkl").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "model artifact changed"):
                final.require_fit_report(output)

    def test_models_load_with_weights_only_and_hash_guard(self):
        head = RejectionModel()
        with torch.no_grad():
            head.linear.weight.fill_(0.25)
            head.linear.bias.fill_(-0.5)
            head.mean.fill_(0.1)
            head.std.fill_(2.0)
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            final.save_head(output / "head_full.pt", head)
            with open(output / "body_full.pkl", "wb") as stream:
                pickle.dump({"value": 1}, stream)
            report = {"model_sha256": {
                "head_full.pt": final.digest(output / "head_full.pt"),
                "body_full.pkl": final.digest(output / "body_full.pkl"),
            }}
            models = final.load_models(output, report)
            self.assertTrue(torch.equal(models["head_full.pt"].linear.weight, head.linear.weight))
            self.assertEqual(models["body_full.pkl"], {"value": 1})
            (output / "head_full.pt").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "model artifact changed"):
                final.load_models(output, report)


if __name__ == "__main__":
    unittest.main()
