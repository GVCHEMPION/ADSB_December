import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import cb_crossfit_trial as core
import chain_crossfit_trial as trial
from baseline import VERTICALS
from boosting_trial import candidate_indices
from candidates import Candidate
from cb_crossfit import row_folds
from llm_stack_trial import group_hash
from refusal import N_FEATURES, RejectionModel, make_records, reject_scores


def category_metrics(macro, value=0.8):
    result = {vertical: {"f1": value, "T": 1, "P": 1, "C": 1} for vertical in VERTICALS}
    result["macro_f1"] = macro
    return result


def make_calibration(count=12):
    rows = []
    candidates = []
    ranges = []
    for index in range(count):
        text = str(index)
        start = len(candidates)
        candidates.append(SimpleNamespace(text=text))
        ranges.append((start, len(candidates)))
        rows.append({
            "chat_id": f"c{index}", "group": f"g{index}", "vertical": "Goods",
            "target": text, "messages": [{"side": False, "text": text}],
        })
    return SimpleNamespace(rows=rows, candidates=candidates, row_ranges=ranges)


def a_inner(calibration):
    holdouts = row_folds(calibration.rows)
    candidates = [candidate_indices(calibration, rows) for rows in holdouts]
    return {
        "holdout_rows": holdouts,
        "holdout_candidates": candidates,
        "fit_candidates": [
            [index for other, rows in enumerate(candidates) if other != item for index in rows]
            for item in range(len(candidates))
        ],
        "holdout_group_counts": [
            len({calibration.rows[index]["group"] for index in rows}) for rows in holdouts
        ],
        "holdout_groups_sha256": [
            group_hash([calibration.rows[index] for index in rows]) for rows in holdouts
        ],
    }


def a_documents():
    plan = {"protocol": "cb-crossfit-cv-v1", "phase": "cv_plan", "state": {"s": 1}}
    report = {
        "protocol": "cb-crossfit-cv-v1", "complete": True, "variant": "catboost_crossfit",
        "state_sha256": "state", "metrics": {"macro_f1": 0.8},
        "control": {"macro_f1": 0.8}, "passed": False,
    }
    audit = {
        "report_sha256": "report", "models_verified": 20,
        "model_sha256": {f"model_{index}": "0" for index in range(20)},
        "metrics": {"macro_f1": 0.8}, "control_metrics": {"macro_f1": 0.8},
        "passed": False,
    }
    for key in trial.A_AUDIT_TRUE:
        audit[key] = True
    for key in trial.A_AUDIT_FALSE:
        audit[key] = False
    return plan, report, audit


class ConstantTests(unittest.TestCase):
    def test_protocol_pins(self):
        self.assertEqual(trial.OUTER_K, 3)
        self.assertEqual(trial.OUTER_SALT, "cb-cal-crossfit-v1:")
        self.assertEqual(trial.INNER_K, 2)
        self.assertEqual(trial.INNER_SALT, "chain-cb-inner-v1:")
        self.assertEqual(trial.SEED, 731)
        self.assertEqual(trial.WINNER, "catboost")
        self.assertEqual(trial.VARIANT, "catboost_chain_crossfit")
        self.assertEqual(trial.V3_CV_MACRO, 0.8363727972656375)
        self.assertEqual(trial.MAX_CATEGORY_DROP, 0.02)
        self.assertEqual(trial.MIN_FOLD_IMPROVEMENTS, 3)
        self.assertEqual(N_FEATURES, 17)

    def test_plan_and_report_schema_are_frozen(self):
        control = {
            "name": "v3", "macro_f1": trial.V3_CV_MACRO,
            "fold_metrics": [category_metrics(0.8) for _ in range(5)],
            "report_sha256": "abc",
        }
        with patch.object(trial, "a_reference_hashes", return_value={"a": "1"}), patch.object(
                trial, "digest", return_value="sha"):
            plan = trial.build_plan(
                {"cleaning": {"rows": 1}}, control, {"state": 1}, 10, a_documents())
        self.assertEqual(tuple(plan), trial.PLAN_KEYS)
        self.assertEqual(plan["outer_k"], 3)
        self.assertEqual(plan["inner_k"], 2)
        self.assertEqual(plan["inner_salt"], "chain-cb-inner-v1:")
        self.assertEqual(plan["anchors"]["a_models_verified"], 20)
        self.assertEqual(plan["anchors"]["new_inner_cb_models"], 30)
        self.assertEqual(plan["anchors"]["new_head_models"], 20)
        summary = {
            "passed": False, "winner": None, "gates": {}, "metrics": {}, "interval": {},
            "fold_improvements": 0, "category_deltas": {},
        }
        report = trial.build_report(0.0, [], summary, control, {"state": 1})
        self.assertEqual(tuple(report), trial.REPORT_KEYS)
        self.assertTrue(report["complete"])
        self.assertEqual(report["limitations"], list(trial.LIMITATIONS))


class DocumentTests(unittest.TestCase):
    def test_valid_a_documents_are_accepted(self):
        plan, report, audit = a_documents()
        with patch.object(trial, "read_json", side_effect=[plan, report, audit]), patch.object(
                trial, "core_cv_state", return_value={"s": 1}), patch.object(
                trial, "digest_map", return_value="state"), patch.object(
                trial, "digest", return_value="report"):
            loaded = trial.load_a_documents(SimpleNamespace(), {"state": 1})
        self.assertEqual(loaded[0], plan)

    def test_a_audit_report_hash_is_enforced(self):
        plan, report, audit = a_documents()
        audit["report_sha256"] = "other"
        with patch.object(trial, "read_json", side_effect=[plan, report, audit]), patch.object(
                trial, "core_cv_state", return_value={"s": 1}), patch.object(
                trial, "digest_map", return_value="state"), patch.object(
                trial, "digest", return_value="report"):
            with self.assertRaisesRegex(ValueError, "audit report hash"):
                trial.load_a_documents(SimpleNamespace(), {"state": 1})

    def test_a_verified_model_count_is_enforced(self):
        plan, report, audit = a_documents()
        audit["models_verified"] = 19
        with patch.object(trial, "read_json", side_effect=[plan, report, audit]), patch.object(
                trial, "core_cv_state", return_value={"s": 1}), patch.object(
                trial, "digest_map", return_value="state"), patch.object(
                trial, "digest", return_value="report"):
            with self.assertRaisesRegex(ValueError, "verified model count"):
                trial.load_a_documents(SimpleNamespace(), {"state": 1})

    def test_a_audit_group_out_of_sample_flag_is_enforced(self):
        plan, report, audit = a_documents()
        audit["all_inner_predictions_are_group_out_of_sample"] = False
        with patch.object(trial, "read_json", side_effect=[plan, report, audit]), patch.object(
                trial, "core_cv_state", return_value={"s": 1}), patch.object(
                trial, "digest_map", return_value="state"), patch.object(
                trial, "digest", return_value="report"):
            with self.assertRaisesRegex(ValueError, "group_out_of_sample"):
                trial.load_a_documents(SimpleNamespace(), {"state": 1})


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        self.calibration = make_calibration(12)
        self.inner = a_inner(self.calibration)

    def test_recorded_a_holdouts_are_reproduced(self):
        result = trial.check_a_holdouts(self.calibration, self.inner)
        self.assertEqual(result["holdout_rows"], self.inner["holdout_rows"])

    def test_row_fold_tamper_is_rejected(self):
        inner = dict(self.inner)
        inner["holdout_rows"] = [list(reversed(rows)) for rows in self.inner["holdout_rows"]]
        with self.assertRaisesRegex(ValueError, "row folds"):
            trial.check_a_holdouts(self.calibration, inner)

    def test_candidate_order_tamper_is_rejected(self):
        inner = dict(self.inner)
        inner["holdout_candidates"] = [
            list(reversed(rows)) for rows in self.inner["holdout_candidates"]]
        with self.assertRaisesRegex(ValueError, "holdout candidates"):
            trial.check_a_holdouts(self.calibration, inner)

    def test_group_hash_tamper_is_rejected(self):
        inner = dict(self.inner)
        inner["holdout_groups_sha256"] = ["0" * 64 for _ in self.inner["holdout_groups_sha256"]]
        with self.assertRaisesRegex(ValueError, "group hashes"):
            trial.check_a_holdouts(self.calibration, inner)


class ModelHashTests(unittest.TestCase):
    def test_every_a_body_model_hash_is_bound_to_fold_and_audit(self):
        with tempfile.TemporaryDirectory() as folder:
            folder_path = Path(folder) / "fold_0"
            folder_path.mkdir()
            models = {}
            audit = {"model_sha256": {}}
            for name in trial.A_MODEL_NAMES:
                path = folder_path / name
                path.write_bytes(name.encode("utf-8"))
                models[name] = trial.digest(path)
                audit["model_sha256"][
                    f"artifacts\\cb_crossfit\\cv\\fold_0\\{name}"] = models[name]
            trial.check_a_model_hashes(0, folder_path, models, audit)
            (folder_path / "inner_1.pkl").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "body model hash"):
                trial.check_a_model_hashes(0, folder_path, models, audit)

    def test_audit_model_hash_tamper_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            folder_path = Path(folder) / "fold_0"
            folder_path.mkdir()
            models = {}
            audit = {"model_sha256": {}}
            for name in trial.A_MODEL_NAMES:
                path = folder_path / name
                path.write_bytes(name.encode("utf-8"))
                models[name] = trial.digest(path)
                audit["model_sha256"][
                    f"artifacts/cb_crossfit/cv/fold_0/{name}"] = models[name]
            audit["model_sha256"]["artifacts/cb_crossfit/cv/fold_0/full.pkl"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "audit body model entry"):
                trial.check_a_model_hashes(0, folder_path, models, audit)

    def test_model_name_set_is_frozen(self):
        with tempfile.TemporaryDirectory() as folder:
            folder_path = Path(folder) / "fold_0"
            folder_path.mkdir()
            with self.assertRaisesRegex(ValueError, "names differ"):
                trial.check_a_model_hashes(0, folder_path, {}, {"model_sha256": {}})


class HeadCheckpointTests(unittest.TestCase):
    def test_head_checkpoint_round_trips_exact_weights(self):
        model = RejectionModel()
        with torch.no_grad():
            model.linear.weight.copy_(
                torch.linspace(-0.3, 0.3, N_FEATURES).reshape(1, -1))
            model.linear.bias.fill_(0.1)
            model.mean.copy_(torch.linspace(0.0, 1.0, N_FEATURES))
            model.std.copy_(torch.linspace(1.0, 2.0, N_FEATURES))
        sample = {
            "chat_id": "c", "group": "g", "vertical": "Goods", "text": "100",
            "target": "100", "score": 0.9, "second_score": 0.1, "n_unique": 2,
            "n_candidates": 2, "best_occurrences": 1, "n_messages": 2, "has_unit": True,
        }
        expected = reject_scores(model, [sample])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "head.pt"
            sha = trial.save_head(path, model)
            self.assertEqual(sha, trial.digest(path))
            with self.assertRaises(FileExistsError):
                trial.save_head(path, model)
            restored = RejectionModel()
            restored.load_state_dict(torch.load(path, weights_only=True))
        self.assertTrue(torch.equal(restored.mean, model.mean))
        self.assertTrue(torch.equal(restored.std, model.std))
        self.assertTrue(torch.equal(restored.linear.weight, model.linear.weight))
        self.assertEqual(reject_scores(restored, [sample]), expected)


class GateTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            {"chat_id": "a", "group": "ga", "vertical": "Goods", "target": "100"},
            {"chat_id": "b", "group": "gb", "vertical": "Goods", "target": "NONE"},
        ]
        self.texts = ["100", "NONE"]
        self.control = {
            "texts": ["100", "NONE"], "macro_f1": 0.8, "metrics": category_metrics(0.8),
            "records": [
                {"chat_id": "a", "group": "ga", "vertical": "Goods", "target": "100"},
                {"chat_id": "b", "group": "gb", "vertical": "Goods", "target": "NONE"},
            ],
        }
        self.folds = [
            {"metrics": {"macro_f1": 0.81}, "control": {"fold_metric": {"macro_f1": 0.8}}}
            for _ in range(3)
        ] + [
            {"metrics": {"macro_f1": 0.79}, "control": {"fold_metric": {"macro_f1": 0.8}}}
            for _ in range(2)
        ]

    def test_gate_reuses_core_criteria_and_sets_chain_winner(self):
        with patch.object(core, "metrics", return_value=category_metrics(0.85)), patch.object(
                core, "paired_interval", return_value={"low": 0.01, "high": 0.1}):
            result = trial.summarize(self.records, self.texts, self.control, self.folds)
        self.assertTrue(result["passed"])
        self.assertEqual(result["winner"], trial.VARIANT)
        self.assertEqual(result["gates"]["fold_improvements"]["improved"], 3)
        self.assertTrue(result["gates"]["category_drop"]["passed"])

    def test_gate_failure_has_no_winner(self):
        with patch.object(core, "metrics", return_value=category_metrics(0.85)), patch.object(
                core, "paired_interval", return_value={"low": 0.0, "high": 0.1}):
            result = trial.summarize(self.records, self.texts, self.control, self.folds)
        self.assertFalse(result["passed"])
        self.assertIsNone(result["winner"])


class StateTests(unittest.TestCase):
    def test_frozen_state_tamper_is_rejected(self):
        state = {
            "old": 1, "chain_source_sha256": {"a": "1"},
            "chain_a_reference_sha256": {"b": "1"},
        }
        with patch.object(trial, "core_cv_state", return_value={"old": 1}), patch.object(
                trial, "source_hashes", return_value={"a": "1"}), patch.object(
                trial, "a_reference_hashes", return_value={"b": "1"}):
            trial.check_cv_state(state, SimpleNamespace(), {"state": 1})
        with patch.object(trial, "core_cv_state", return_value={"old": 1}), patch.object(
                trial, "source_hashes", return_value={"a": "1"}), patch.object(
                trial, "a_reference_hashes", return_value={"b": "2"}):
            with self.assertRaisesRegex(ValueError, "state changed"):
                trial.check_cv_state(state, SimpleNamespace(), {"state": 1})

    def test_cv_output_is_exclusive(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "cv"
            trial.prepare_cv(root)
            (root / "plan.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "already started"):
                trial.prepare_cv(root)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "cv"
            trial.prepare_cv(root)
            (root / "report.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "already completed"):
                trial.prepare_cv(root)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "cv"
            trial.prepare_cv(root)
            (root / "fold_0").mkdir()
            with self.assertRaisesRegex(ValueError, "folds already exist"):
                trial.prepare_cv(root)


class SaveFoldTests(unittest.TestCase):
    def build_case(self):
        specs = [
            [("10", 10.0), ("11", 11.0)], [("20", 20.0), ("21", 21.0)], [],
            [("30", 30.0)], [("40", 40.0)],
        ]
        rows = []
        candidates = []
        ranges = []
        for index, pairs in enumerate(specs):
            start = len(candidates)
            for text, amount in pairs:
                candidates.append(Candidate(0, 0, len(text), text, amount))
            ranges.append((start, len(candidates)))
            rows.append({
                "chat_id": f"c{index}", "group": f"g{index}", "vertical": "Goods",
                "target": pairs[0][0] if pairs else "NONE",
                "messages": [{"side": False, "text": pairs[0][0] if pairs else ""}],
            })
        calibration = SimpleNamespace(rows=rows, candidates=candidates, row_ranges=ranges)
        evaluation = SimpleNamespace(
            rows=[{
                "chat_id": "e0", "group": "eg0", "vertical": "Goods", "target": "50",
                "messages": [{"side": False, "text": "50"}],
            }],
            candidates=[Candidate(0, 0, 2, "50", 50.0), Candidate(0, 0, 2, "51", 51.0)],
            row_ranges=[(0, 2)],
        )
        frame = make_records(calibration, [0.5] * len(candidates))
        detail = {
            "index": 0, "holdout_rows": [0, 2], "training_rows": [1, 3, 4],
            "holdout_candidates": candidate_indices(calibration, [0, 2]),
            "training_candidates": candidate_indices(calibration, [1, 3, 4]),
            "folds": [[0, 1], [2]], "models": [object(), object()],
            "head": RejectionModel(), "oof": [0.1, 0.2, 0.3, 0.4],
            "training_records": [frame[1], frame[3], frame[4]],
            "holdout_records": [frame[0], frame[2]],
            "holdout_scores": [0.5, 0.5], "holdout_probabilities": [0.6, 0.0],
            "labels": {"rows": 3, "training": 3, "positive": 2, "negative": 1, "none": 0},
        }
        result = {
            "details": [detail], "full_head": RejectionModel(), "frame": frame,
            "row_probabilities": [0.1, 0.2, 0.0, 0.3, 0.4],
            "thresholds": dict.fromkeys(VERTICALS, 0.0),
        }
        a_fold = {
            "evaluation": [0.9, 0.2], "fold_sha256": "foldhash",
            "scores_sha256": "scorehash",
            "models": {name: "modelhash" for name in trial.A_MODEL_NAMES},
        }
        parts = {"fit": [{"group": "fg"}], "calibration": rows, "evaluation": evaluation.rows}
        control = {"fold_metrics": [{"macro_f1": 0.8}]}
        return calibration, evaluation, rows, result, a_fold, parts, control

    def test_save_writes_coherent_per_head_metadata_and_models(self):
        calibration, evaluation, rows, result, a_fold, parts, control = self.build_case()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "cv" / "fold_0"
            entry, records, texts = trial.save_chain_fold(
                root, 0, parts, calibration, evaluation, a_fold, result, control)
            head_folder = root / "head_0"
            inner = json.loads((head_folder / "inner.json").read_text(encoding="utf-8"))
            holdout = json.loads((head_folder / "holdout.json").read_text(encoding="utf-8"))
            saved = json.loads((root / "fold.json").read_text(encoding="utf-8"))

            self.assertEqual(inner["training_rows"], [1, 3, 4])
            self.assertEqual(inner["holdout_rows"], [0, 2])
            self.assertEqual(inner["training_candidates"], [2, 3, 4, 5])
            self.assertEqual(inner["holdout_candidates"], [0, 1])
            self.assertEqual(inner["folds"], [[0, 1], [2]])
            self.assertEqual(inner["fold_rows"], [[1, 3], [4]])
            self.assertEqual(inner["fold_candidates"], [[2, 3, 4], [5]])
            for key, value in inner["models"].items():
                path = head_folder / key
                self.assertTrue(path.exists(), key)
                self.assertEqual(trial.digest(path), value)
            self.assertEqual(holdout["records"], [result["frame"][0], result["frame"][2]])

            head_entry = entry["inner"][0]
            self.assertEqual(head_entry["holdout_group_count"], 2)
            self.assertEqual(
                head_entry["holdout_groups_sha256"], group_hash([rows[0], rows[2]]))
            self.assertEqual(head_entry["training_group_count"], 3)
            self.assertEqual(
                head_entry["training_groups_sha256"],
                group_hash([rows[1], rows[3], rows[4]]))
            self.assertEqual(head_entry["folds"], [[0, 1], [2]])
            for key, value in entry["models"].items():
                path = root / key
                self.assertTrue(path.exists(), key)
                self.assertEqual(trial.digest(path), value)
            self.assertEqual(saved["inner"][0]["fold_candidates"], [[2, 3, 4], [5]])
            self.assertEqual(texts, ["50"])
            self.assertEqual(records[0]["chat_id"], "e0")


if __name__ == "__main__":
    unittest.main()
