import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import semantic_head_trial as trial
from baseline import VERTICALS, Encoded
from boosting_trial import candidate_indices, slice_data, take_rows
from cb_crossfit import row_folds
from chain_crossfit import complement_rows, record_label_counts
from decision_trial import save_head
from llm_stack import TAG_KEYS
from refusal import make_records
from round2 import as_best, digest, metrics, predictions
from semantic_head import (
    N_FEATURES, SemanticRejectionModel, fit_semantic_rejector, make_semantic_records,
    semantic_scores,
)


def category_metrics(macro, value=0.8):
    result = {vertical: {"f1": value, "T": 1, "P": 1, "C": 1} for vertical in VERTICALS}
    result["macro_f1"] = macro
    return result


def make_data(specs):
    rows = []
    for spec in specs:
        rows.append({
            "chat_id": spec["chat_id"], "group": spec.get("group", spec["chat_id"]),
            "vertical": spec.get("vertical", "Goods"), "target": spec.get("target", "NONE"),
            "messages": [{"side": False, "text": text} for text in spec["messages"]],
        })
    return Encoded(rows)


def small_data(count=12):
    specs = []
    for index in range(count):
        text = str(100 + index)
        specs.append({
            "chat_id": f"c{index}", "group": f"g{index}",
            "vertical": VERTICALS[index % len(VERTICALS)],
            "target": text if index % 3 else "NONE",
            "messages": [f"{text} и {200 + index}"],
        })
    return make_data(specs)


class FakeEstimator:
    def __init__(self, offset=1):
        self.offset = offset

    def predict_proba(self, features):
        features = np.asarray(features, dtype=np.float64)
        raw = (features.sum(axis=1) + self.offset) % 53.0
        probabilities = np.abs(np.sin(raw)) * 0.999
        return np.column_stack([1.0 - probabilities, probabilities])


def write_inner_fixture(root, fold=0, index=0):
    data = small_data()
    matrix = np.asarray([
        [(position * 7 + column) % 17 / 17.0 for column in range(131)]
        for position in range(len(data.candidates))
    ])
    a_holdouts = row_folds(data.rows)
    holdout_rows = a_holdouts[index]
    training_rows = complement_rows(len(data.rows), holdout_rows)
    training_data = slice_data(data, training_rows)
    training_features = take_rows(matrix, data, training_rows)
    folds = row_folds(training_data.rows, k=2, salt=trial.INNER_SALT)
    local_candidates = [candidate_indices(training_data, fold) for fold in folds]
    fold_rows = [[training_rows[position] for position in fold] for fold in folds]
    global_candidates = [candidate_indices(data, rows) for rows in fold_rows]
    cv_root = Path(root) / "chain_crossfit/cv"
    folder = cv_root / f"fold_{fold}" / f"head_{index}"
    folder.mkdir(parents=True)
    models = {}
    oof = [None] * len(training_data.candidates)
    for number, holdout in enumerate(local_candidates):
        estimator = FakeEstimator(number + 1)
        path = folder / f"cb_{number}.pkl"
        path.write_bytes(pickle.dumps(estimator))
        models[path.name] = digest(path)
        values = trial.score_estimator(estimator, training_features[holdout])
        for position, value in zip(holdout, values):
            oof[position] = value
    labels = record_label_counts(make_records(training_data, oof))
    head_hash = save_head(folder / "head.pt", SemanticRejectionModel())
    a_oof = [position % 91 / 91.0 for position in range(len(data.candidates))]
    holdout_candidates = candidate_indices(data, holdout_rows)
    a_scores = [a_oof[position] for position in holdout_candidates]
    holdout_data = slice_data(data, holdout_rows)
    inner = {
        "holdout_rows": holdout_rows, "training_rows": training_rows,
        "holdout_candidates": holdout_candidates,
        "training_candidates": candidate_indices(data, training_rows),
        "folds": folds,
        "fold_rows": fold_rows,
        "fold_candidates": global_candidates, "oof_scores": oof,
        "labels": labels, "models": models,
    }
    holdout = {
        "records": make_records(holdout_data, a_scores),
        "a_oof_scores": a_scores,
        "probabilities": [0.5] * len(holdout_data.rows),
    }
    group_hash = __import__("llm_stack_trial").group_hash
    entry = {
        "index": index, **{key: inner[key] for key in (
            "holdout_rows", "training_rows", "holdout_candidates", "training_candidates",
            "folds", "fold_rows", "fold_candidates", "labels", "models")},
        "holdout_group_count": len({data.rows[row]["group"] for row in holdout_rows}),
        "holdout_groups_sha256": group_hash([data.rows[row] for row in holdout_rows]),
        "training_group_count": len({data.rows[row]["group"] for row in training_rows}),
        "training_groups_sha256": group_hash([data.rows[row] for row in training_rows]),
        "holdout_groups_excluded": True, "head_sha256": head_hash,
        "source_a_model": "a", "source_a_oof": "b",
    }
    (folder / "inner.json").write_text(json.dumps(inner), encoding="utf-8")
    (folder / "holdout.json").write_text(json.dumps(holdout), encoding="utf-8")
    a_fold = {
        "holdout_rows": a_holdouts,
        "holdout_candidates": [candidate_indices(data, rows) for rows in a_holdouts],
        "oof": a_oof, "evaluation": [0.25] * len(data.candidates),
        "models": {"inner_0.pkl": "a", "inner_1.pkl": "b", "inner_2.pkl": "c", "full.pkl": "d"},
        "fold_sha256": "fold", "scores_sha256": "scores",
    }
    return {
        "root": Path(root), "cv_root": cv_root, "folder": folder, "data": data,
        "matrix": matrix, "inner": inner, "entry": entry, "a_fold": a_fold,
        "holdout_rows": holdout_rows, "training_rows": training_rows,
    }


class ConstantTests(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(trial.PROTOCOL, "semantic-head-cv-v1")
        self.assertEqual(trial.VARIANT, "catboost_chain_semantic_head")
        self.assertEqual(trial.SEED, 731)
        self.assertEqual(trial.OUTER_K, 3)
        self.assertEqual(trial.INNER_K, 2)
        self.assertEqual(trial.INNER_SALT, "chain-cb-inner-v1:")
        self.assertEqual(trial.N_FEATURES, 29)
        self.assertEqual(trial.TAG_WIDTH, len(TAG_KEYS))
        self.assertEqual(trial.CONTROL_MACRO, 0.8442515837449429)
        self.assertEqual(trial.MAX_CATEGORY_DROP, 0.02)
        self.assertEqual(trial.MIN_FOLD_IMPROVEMENTS, 3)
        self.assertEqual(trial.reused_hashes.__defaults__[0], Path("."))

    def test_plan_and_report_schema(self):
        control = {
            "name": "frozen_v4_chain", "macro_f1": trial.CONTROL_MACRO,
            "metrics": category_metrics(trial.CONTROL_MACRO),
            "fold_metrics": [category_metrics(0.8) for _ in range(5)],
            "report_sha256": "abc",
        }
        with patch.object(trial, "digest", return_value="sha"):
            plan = trial.build_plan({"cleaning": {"rows": 1}}, control, {"s": 1}, 10)
        self.assertEqual(tuple(plan), trial.PLAN_KEYS)
        self.assertEqual(plan["features"]["width"], 29)
        self.assertEqual(plan["features"]["tag_keys"], list(TAG_KEYS))
        self.assertEqual(plan["inner_k"], 2)
        self.assertEqual(plan["inner_salt"], "chain-cb-inner-v1:")
        self.assertEqual(plan["replay"]["a_body_models"], 20)
        self.assertEqual(plan["replay"]["chain_body_models"], 30)
        self.assertEqual(plan["replay"]["new_head_models"], 20)
        self.assertEqual(plan["gate"]["one_variant"], True)
        summary = {
            "passed": False, "winner": None, "gates": {},
            "metrics": category_metrics(0.7), "interval": {},
            "fold_improvements": 0, "category_deltas": {},
        }
        folds = [{"services_errors": {"rows": 1, "T": 0}}]
        with patch.object(trial, "digest_map", return_value="state"):
            report = trial.build_report(0.0, folds, summary, control, {"s": 1})
        self.assertEqual(tuple(report), trial.REPORT_KEYS)
        self.assertTrue(report["complete"])
        self.assertEqual(report["metric_line"]["macro_f1"], 0.7)
        self.assertEqual(report["services_errors"]["rows"], 1)
        self.assertEqual(report["limitations"], list(trial.LIMITATIONS))

    def test_state_binds_sources_and_reused_artifacts(self):
        with patch.object(trial, "chain_cv_state", return_value={"base": 1}), patch.object(
                trial, "semantic_source_hashes", return_value={"semantic_head.py": "s"}), patch.object(
                trial, "reused_hashes", return_value={"artifacts/x": "r"}):
            state = trial.cv_state({}, {})
        self.assertEqual(state, {
            "base": 1, "semantic_source_sha256": {"semantic_head.py": "s"},
            "semantic_reused_sha256": {"artifacts/x": "r"},
        })
        self.assertEqual(
            sorted(state), ["base", "semantic_reused_sha256", "semantic_source_sha256"])

    def test_reused_bindings_cover_realistic_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for path in trial.reused_paths():
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(path.encode("utf-8"))
            hashes = trial.reused_hashes(root)
            self.assertEqual(set(hashes), set(trial.reused_paths()))
            for name in (
                "artifacts/cb_crossfit/cv/plan.json",
                "artifacts/cb_crossfit/cv/audit.json",
                "artifacts/cb_crossfit/cv/fold_0/score_vectors.json",
                "artifacts/cb_crossfit/cv/fold_0/inner_0.pkl",
                "artifacts/chain_crossfit/cv/report.json",
                "artifacts/chain_crossfit/cv/fold_0/fold.json",
                "artifacts/chain_crossfit/cv/fold_0/chain_oof.json",
                "artifacts/chain_crossfit/cv/fold_0/evaluation.json",
                "artifacts/chain_crossfit/cv/fold_0/head_0/inner.json",
                "artifacts/chain_crossfit/cv/fold_0/head_0/holdout.json",
                "artifacts/chain_crossfit/cv/fold_0/head_0/cb_0.pkl",
            ):
                self.assertIn(name, hashes)
            target = root / "artifacts/chain_crossfit/cv/fold_0/head_0/inner.json"
            target.write_bytes(b"changed")
            self.assertNotEqual(
                trial.reused_hashes(root)[
                    "artifacts/chain_crossfit/cv/fold_0/head_0/inner.json"],
                hashes["artifacts/chain_crossfit/cv/fold_0/head_0/inner.json"])


class GuardTests(unittest.TestCase):
    def test_cpu_only_guard(self):
        with patch.object(torch.cuda, "is_available", return_value=True):
            with self.assertRaises(RuntimeError):
                trial.check_cpu_only()
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertIsNone(trial.check_cpu_only())

    def test_cv_rejects_cuda_before_prepare(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(
                torch.cuda, "is_available", return_value=True), patch.object(
                trial, "prepare_cv") as prepare:
            with self.assertRaises(RuntimeError):
                trial.cv(Path(folder))
            prepare.assert_not_called()


class ReplayTests(unittest.TestCase):
    def test_inner_head_replay_closes_saved_vectors(self):
        with tempfile.TemporaryDirectory() as folder:
            fixture = write_inner_fixture(folder)
            with patch.object(trial, "CHAIN_CV", fixture["cv_root"]):
                result = trial.verify_inner_head(
                    fixture["data"], fixture["matrix"], {}, 0, 0, fixture["entry"],
                    fixture["a_fold"])
            self.assertEqual(result["training_rows"], fixture["training_rows"])
            self.assertEqual(result["oof"], fixture["inner"]["oof_scores"])
            training = {record["chat_id"] for record in result["training_records"]}
            holdout = {record["chat_id"] for record in result["holdout_records"]}
            self.assertTrue(training)
            self.assertTrue(holdout)
            self.assertFalse(training & holdout)
            self.assertEqual(
                len(result["training_records"]) + len(result["holdout_records"]),
                len(fixture["data"].rows))
            for record in result["training_records"] + result["holdout_records"]:
                self.assertEqual(len(record["tags"]), len(TAG_KEYS))

    def test_sliced_shortcut_scores_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            fixture = write_inner_fixture(folder)
            inner = dict(fixture["inner"])
            inner["oof_scores"] = [
                fixture["a_fold"]["oof"][position]
                for position in inner["training_candidates"]]
            (fixture["folder"] / "inner.json").write_text(
                json.dumps(inner), encoding="utf-8")
            with patch.object(trial, "CHAIN_CV", fixture["cv_root"]):
                with self.assertRaises(ValueError):
                    trial.verify_inner_head(
                        fixture["data"], fixture["matrix"], {}, 0, 0, fixture["entry"],
                        fixture["a_fold"])

    def test_body_model_tamper_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            fixture = write_inner_fixture(folder)
            (fixture["folder"] / "cb_0.pkl").write_bytes(b"tampered")
            with patch.object(trial, "CHAIN_CV", fixture["cv_root"]):
                with self.assertRaises(ValueError):
                    trial.verify_inner_head(
                        fixture["data"], fixture["matrix"], {}, 0, 0, fixture["entry"],
                        fixture["a_fold"])

    def test_verified_model_requires_matching_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pkl"
            path.write_bytes(pickle.dumps(FakeEstimator()))
            expected = digest(path)
            loaded = trial.verified_model(path, expected)
            self.assertEqual(loaded.offset, 1)
            with self.assertRaises(ValueError):
                trial.verified_model(path, "0" * 64)


class FoldDecisionTests(unittest.TestCase):
    def records(self):
        data = make_data([
            {"chat_id": "a", "target": "500", "messages": ["500"]},
            {"chat_id": "b", "target": "NONE", "messages": ["700"]},
            {"chat_id": "c", "target": "800", "messages": ["300"]},
        ])
        return data, make_semantic_records(data, [0.9, 0.6, 0.2], {})

    def test_thresholds_come_from_given_oof_probabilities(self):
        _, records = self.records()
        low = trial.fold_thresholds(records, [0.9, 0.95, 0.1])
        high = trial.fold_thresholds(records, [0.1, 0.2, 0.9])
        self.assertEqual(low, trial.fold_thresholds(records, [0.9, 0.95, 0.1]))
        self.assertNotEqual(low, high)
        self.assertEqual(low, __import__("baseline").tune_thresholds(
            as_best(records, [0.9, 0.95, 0.1])))

    def test_predictions_keep_selected_text(self):
        _, records = self.records()
        thresholds = dict.fromkeys(VERTICALS, 0.5)
        texts = trial.fold_texts(records, [0.99, 0.99, 0.0], thresholds)
        self.assertEqual(texts, ["500", "700", "NONE"])
        self.assertIn(texts[1], {records[1]["text"], "NONE"})


class ServiceTests(unittest.TestCase):
    def test_service_error_buckets(self):
        data = make_data([
            {"chat_id": "1", "vertical": "Services", "target": "NONE", "messages": ["500"]},
            {"chat_id": "2", "vertical": "Services", "target": "NONE", "messages": ["500"]},
            {"chat_id": "3", "vertical": "Services", "target": "500", "messages": ["500"]},
            {"chat_id": "4", "vertical": "Services", "target": "500", "messages": ["500 и 700"]},
            {"chat_id": "5", "vertical": "Services", "target": "900", "messages": ["500"]},
            {"chat_id": "6", "vertical": "Services", "target": "500", "messages": ["500 и 500"]},
        ])
        records = make_records(data, [0.2, 0.9, 0.2, 0.8, 0.4, 0.0, 0.7, 0.3])
        texts = ["NONE", "500", "NONE", "700", "500", "500"]
        self.assertEqual(data.rows[3]["target"], "500")
        counts = trial.service_counts(data, records, texts)
        self.assertEqual(counts["rows"], 6)
        self.assertEqual(counts["T"], 4)
        self.assertEqual(counts["P"], 4)
        self.assertEqual(counts["C"], 1)
        self.assertEqual(counts["correct_NONE"], 1)
        self.assertEqual(counts["false_price"], 1)
        self.assertEqual(counts["false_NONE"], 1)
        self.assertEqual(counts["wrong_price"], 2)
        self.assertEqual(counts["missing_gold"], 1)
        self.assertEqual(counts["multi_positive_rows"], 1)
        self.assertEqual(
            trial.merge_service_counts([counts, {"rows": 1}]), dict(counts, rows=7))

    def test_bucket_alignment_is_checked(self):
        data = make_data([
            {"chat_id": "1", "vertical": "Services", "target": "NONE", "messages": ["500"]}])
        records = make_records(data, [0.2])
        records[0]["chat_id"] = "other"
        with self.assertRaises(ValueError):
            trial.service_counts(data, records, ["NONE"])


class SaveTests(unittest.TestCase):
    def build(self, folder):
        calibration = make_data([
            {"chat_id": "a", "target": "500", "messages": ["500 и 500"]},
            {"chat_id": "b", "target": "NONE", "messages": ["привет"]},
            {"chat_id": "c", "target": "300", "messages": ["300"]},
            {"chat_id": "d", "target": "NONE", "messages": ["700"]},
        ])
        evaluation = make_data([
            {"chat_id": "e", "target": "500", "messages": ["500"]},
            {"chat_id": "f", "target": "NONE", "messages": ["беседа"]},
            {"chat_id": "g", "vertical": "Services", "target": "NONE",
             "messages": ["900"]},
            {"chat_id": "h", "target": "500", "messages": ["500 и 700"]},
        ])
        frame = make_semantic_records(calibration, [0.9, 0.1, 0.6, 0.2], {})
        evaluation_records = make_semantic_records(evaluation, [0.8, 0.3, 0.6, 0.4], {})
        details = []
        heads = []
        for index in range(3):
            head = fit_semantic_rejector(frame, seed=731)
            heads.append(head)
            details.append({
                "index": index, "head": head,
                "training_rows": list(range(len(calibration.rows))),
                "holdout_rows": [index % len(calibration.rows)],
                "training_candidates": candidate_indices(calibration, list(range(4))),
                "holdout_candidates": candidate_indices(calibration, [index % 4]),
                "folds": [[0, 1], [2, 3]],
                "labels": {"rows": 4},
                "models": {"cb_0.pkl": "h0", "cb_1.pkl": "h1"},
                "oof": [0.5, 0.5],
                "a_oof_scores": [0.5, 0.5],
                "probabilities": [0.4],
                "training_records": frame,
                "holdout_records": frame[:1],
            })
        full_head = heads[0]
        probabilities = semantic_scores(full_head, evaluation_records)
        thresholds = dict.fromkeys(VERTICALS, 0.5)
        texts = predictions(evaluation_records, probabilities, thresholds)
        result = {
            "full_head": full_head, "frame_records": frame,
            "row_probabilities": [0.5] * len(calibration.rows), "thresholds": thresholds,
            "evaluation_records": evaluation_records,
            "evaluation_probabilities": probabilities, "texts": texts,
            "metrics": metrics(evaluation_records, texts),
            "services_errors": trial.service_counts(
                evaluation, evaluation_records, texts),
        }
        parts = {
            "fit": calibration.rows[:1], "calibration": calibration.rows,
            "evaluation": evaluation.rows,
        }
        a_fold = {"fold_sha256": "f", "scores_sha256": "s", "models": {"inner_0.pkl": "a"}}
        replay = {"a_body_models": 4, "a_candidate_rows": 10}
        control = {"fold_metrics": [category_metrics(0.8) for _ in range(5)]}
        out = Path(folder) / "cv" / "fold_0"
        entry, saved_records, saved_texts = trial.save_fold(
            out, 0, parts, calibration, evaluation, a_fold, replay, details, result, control)
        return out, entry, saved_records, saved_texts, thresholds

    def test_real_save_path(self):
        with tempfile.TemporaryDirectory() as folder:
            out, entry, records, texts, thresholds = self.build(folder)
            self.assertTrue((out / "fold.json").exists())
            self.assertTrue((out / "chain_oof.json").exists())
            self.assertTrue((out / "semantic_full.json").exists())
            self.assertTrue((out / "full.pt").exists())
            for index in range(3):
                head_folder = out / f"head_{index}"
                self.assertTrue((head_folder / "semantic_head.pt").exists())
                self.assertTrue((head_folder / "semantic_fit.json").exists())
                self.assertTrue((head_folder / "semantic_holdout.json").exists())
                fit_payload = json.loads(
                    (head_folder / "semantic_fit.json").read_text(encoding="utf-8"))
                self.assertEqual(len(fit_payload["mean"]), N_FEATURES)
                self.assertEqual(len(fit_payload["std"]), N_FEATURES)
                self.assertEqual(len(fit_payload["oof_scores"]), 2)
                self.assertEqual(len(fit_payload["probabilities"]), 1)
                model = SemanticRejectionModel()
                model.load_state_dict(torch.load(head_folder / "semantic_head.pt"))
                self.assertEqual(model.mean.shape[0], N_FEATURES)
                self.assertEqual(
                    entry["models"][f"head_{index}/semantic_head.pt"],
                    digest(head_folder / "semantic_head.pt"))
                holdout_payload = json.loads(
                    (head_folder / "semantic_holdout.json").read_text(encoding="utf-8"))
                self.assertTrue(holdout_payload["records"])
                self.assertEqual(holdout_payload["probabilities"], [0.4])
            full_payload = json.loads(
                (out / "semantic_full.json").read_text(encoding="utf-8"))
            self.assertEqual(full_payload["thresholds"], thresholds)
            self.assertEqual(full_payload["predictions"], texts)
            self.assertEqual(full_payload["records"], records)
            self.assertTrue(any(record["text"] == "NONE" for record in records))
            self.assertTrue(any(record["n_candidates"] > 1 for record in records))
            self.assertEqual(entry["replay"]["new_head_models"], 4)
            self.assertEqual(entry["thresholds"], thresholds)
            self.assertEqual(entry["services_errors"]["rows"], 1)
            self.assertEqual(entry["metric_line"]["macro_f1"],
                             entry["metrics"]["macro_f1"])
            self.assertEqual(set(entry["metric_line"]), {"macro_f1", *VERTICALS})
            self.assertEqual(entry["models"]["full.pt"], digest(out / "full.pt"))
            self.assertEqual(texts, predictions(records, full_payload["probabilities"],
                                                thresholds))


if __name__ == "__main__":
    unittest.main()
