import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

import cheap_head_trial as trial
import cheap_heads as heads
from baseline import VERTICALS, Encoded
from boosting_trial import candidate_indices
from round2 import digest, metrics, predictions
from semantic_head import make_semantic_records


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


def save_calibration():
    return make_data([
        {"chat_id": "a", "vertical": "Goods", "target": "500", "messages": ["500 и 500"]},
        {"chat_id": "b", "vertical": "Goods", "target": "NONE", "messages": ["привет"]},
        {"chat_id": "c", "vertical": "Realty", "target": "700", "messages": ["700"]},
        {"chat_id": "d", "vertical": "Realty", "target": "NONE", "messages": ["701"]},
        {"chat_id": "e", "vertical": "Services", "target": "800", "messages": ["800"]},
        {"chat_id": "f", "vertical": "Services", "target": "NONE", "messages": ["801"]},
        {"chat_id": "g", "vertical": "Transport", "target": "900", "messages": ["900"]},
        {"chat_id": "h", "vertical": "Transport", "target": "NONE", "messages": ["901"]},
    ])


def save_evaluation():
    return make_data([
        {"chat_id": "i", "vertical": "Goods", "target": "500", "messages": ["500"]},
        {"chat_id": "j", "vertical": "Realty", "target": "NONE", "messages": ["702"]},
        {"chat_id": "k", "vertical": "Services", "target": "800", "messages": ["800"]},
        {"chat_id": "l", "vertical": "Transport", "target": "NONE", "messages": ["902"]},
    ])


def scores_for(data):
    return [0.05 + 0.01 * index for index in range(len(data.candidates))]


class VariantTests(unittest.TestCase):
    def test_configs_and_pins(self):
        for name, width in (("nonlinear", 29), ("balanced", 17)):
            config = trial.variant_config(name)
            self.assertEqual(config["name"], name)
            self.assertEqual(config["protocol"], f"cheap-{name}-head-cv-v1")
            self.assertEqual(config["variant"], f"catboost_chain_{name}_head")
            self.assertEqual(Path(config["cv"]), Path(f"artifacts/{name}_head/cv"))
            head = trial.head_config(name)
            self.assertEqual(head["features"], width)
            self.assertEqual(head["optimizer"], {
                "name": "AdamW", "lr": 0.03, "weight_decay": 0.1, "steps": 200})
            self.assertEqual(head["seed"], 731)
            self.assertFalse(head["positive_class_weighting"])
        self.assertEqual(trial.head_config("nonlinear")["module"],
                         "cheap_heads.NonlinearRejectionModel")
        self.assertEqual(trial.head_config("nonlinear")["hidden_width"], 8)
        self.assertEqual(trial.head_config("balanced")["module"], "refusal.RejectionModel")
        self.assertFalse(trial.head_config("nonlinear")["category_weighting"])
        self.assertTrue(trial.head_config("balanced")["category_weighting"])
        with self.assertRaises(ValueError):
            trial.variant_config("other")
        with self.assertRaises(ValueError):
            trial.head_config("other")

    def test_plan_and_report_schema(self):
        control = {
            "name": "frozen_v4_chain", "macro_f1": trial.CONTROL_MACRO,
            "metrics": category_metrics(trial.CONTROL_MACRO),
            "fold_metrics": [category_metrics(0.8) for _ in range(5)],
            "report_sha256": "abc",
        }
        for name, width in (("nonlinear", 29), ("balanced", 17)):
            with patch.object(trial, "digest", return_value="sha"):
                plan = trial.build_plan({"cleaning": {"rows": 1}}, control, {"s": 1}, 10, name)
            self.assertEqual(tuple(plan), trial.PLAN_KEYS)
            self.assertEqual(plan["features"]["width"], width)
            self.assertEqual(plan["head"]["features"], width)
            self.assertEqual(plan["replay"]["a_body_models"], 20)
            self.assertEqual(plan["replay"]["chain_body_models"], 30)
            self.assertEqual(plan["replay"]["new_head_models"], 20)
            summary = {
                "passed": False, "winner": None, "gates": {},
                "metrics": category_metrics(0.7), "interval": {},
                "fold_improvements": 0, "category_deltas": {},
            }
            folds = [{"services_errors": {"rows": 1, "T": 0}}]
            with patch.object(trial, "digest_map", return_value="state"):
                report = trial.build_report(0.0, folds, summary, control, {"s": 1}, name)
            self.assertEqual(tuple(report), trial.REPORT_KEYS)
            self.assertEqual(report["head"]["features"], width)
            self.assertEqual(report["metric_line"]["macro_f1"], 0.7)
            self.assertEqual(report["services_errors"]["rows"], 1)

    def test_state_binds_new_sources_and_variant(self):
        with patch.object(trial.ht, "cv_state", return_value={"base": 1}), patch.object(
                trial, "source_hashes", return_value={"cheap_heads.py": "s"}), patch.object(
                trial, "digest_map", return_value="v"):
            state = trial.cv_state({}, {}, "nonlinear")
        self.assertEqual(state, {
            "base": 1, "cheap_source_sha256": {"cheap_heads.py": "s"},
            "cheap_variant_sha256": "v",
        })

    def test_source_hashes_are_actual_digests(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in trial.SOURCES:
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(name, encoding="utf-8")
            hashes = trial.source_hashes(root)
        self.assertEqual(set(hashes), set(trial.SOURCES))
        self.assertEqual(len(set(hashes.values())), len(trial.SOURCES))
        self.assertIn("cheap_heads.py", hashes)
        self.assertIn("refusal.py", hashes)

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
                trial.cv("nonlinear", Path(folder))
            prepare.assert_not_called()


class SaveFoldTests(unittest.TestCase):
    def build(self, folder, variant):
        calibration = save_calibration()
        evaluation = save_evaluation()
        frame = make_semantic_records(calibration, scores_for(calibration), {})
        evaluation_records = make_semantic_records(evaluation, scores_for(evaluation), {})
        details = []
        for index in range(3):
            head = heads.fit_head(frame, variant, seed=731)
            details.append({
                "index": index, "head": head,
                "training_rows": list(range(len(calibration.rows))),
                "holdout_rows": [index % len(calibration.rows)],
                "training_candidates": candidate_indices(
                    calibration, list(range(len(calibration.rows)))),
                "holdout_candidates": candidate_indices(
                    calibration, [index % len(calibration.rows)]),
                "folds": [[0, 1], [2, 3, 4, 5, 6, 7]],
                "labels": {"rows": len(calibration.rows)},
                "models": {"cb_0.pkl": "h0", "cb_1.pkl": "h1"},
                "oof": [0.5] * len(calibration.candidates),
                "a_oof_scores": [0.5] * len(calibration.candidates),
                "probabilities": heads.head_scores(head, frame[index:index + 1], variant),
                "training_records": frame,
                "holdout_records": frame[index:index + 1],
            })
        full_head = heads.fit_head(frame, variant, seed=731)
        probabilities = heads.head_scores(full_head, evaluation_records, variant)
        thresholds = dict.fromkeys(VERTICALS, 0.5)
        texts = predictions(evaluation_records, probabilities, thresholds)
        result = {
            "full_head": full_head, "frame_records": frame,
            "row_probabilities": [0.5] * len(calibration.rows), "thresholds": thresholds,
            "evaluation_records": evaluation_records,
            "evaluation_probabilities": probabilities, "texts": texts,
            "metrics": metrics(evaluation_records, texts),
            "services_errors": trial.ht.service_counts(
                evaluation, evaluation_records, texts),
        }
        parts = {
            "fit": calibration.rows[:1], "calibration": calibration.rows,
            "evaluation": evaluation.rows,
        }
        a_fold = {"fold_sha256": "f", "scores_sha256": "s", "models": {"inner_0.pkl": "a"}}
        replay = {"a_body_models": 4, "a_candidate_rows": 10}
        control = {"fold_metrics": [category_metrics(0.8) for _ in range(5)]}
        out = Path(folder) / variant
        entry, records, saved_texts = trial.save_variant_fold(
            out, 0, parts, calibration, evaluation, a_fold, replay, details, result, control,
            variant)
        return out, entry, records, saved_texts, frame, details, result

    def test_real_save_for_both_variants(self):
        for variant, width in (("nonlinear", 29), ("balanced", 17)):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as folder:
                out, entry, records, texts, frame, details, result = self.build(folder, variant)
                self.assertTrue((out / "fold.json").exists())
                self.assertTrue((out / "chain_oof.json").exists())
                self.assertTrue((out / "semantic_full.json").exists())
                self.assertTrue((out / "full.pt").exists())
                self.assertEqual(entry["models"]["full.pt"], digest(out / "full.pt"))
                self.assertTrue(any(record["text"] == "NONE" for record in frame))
                self.assertTrue(any(record["n_candidates"] > 1 for record in frame))
                for index in range(3):
                    head_folder = out / f"head_{index}"
                    self.assertTrue((head_folder / "semantic_head.pt").exists())
                    self.assertTrue((head_folder / "semantic_fit.json").exists())
                    self.assertTrue((head_folder / "semantic_holdout.json").exists())
                    fit_payload = json.loads(
                        (head_folder / "semantic_fit.json").read_text(encoding="utf-8"))
                    self.assertEqual(len(fit_payload["mean"]), width)
                    self.assertEqual(len(fit_payload["std"]), width)
                    self.assertEqual(
                        entry["models"][f"head_{index}/semantic_head.pt"],
                        digest(head_folder / "semantic_head.pt"))
                if variant == "balanced":
                    hashes = entry["balanced_weights_sha256"]
                    self.assertEqual(set(hashes), {"head_0", "head_1", "head_2", "full"})
                    for name in ("head_0", "head_1", "head_2"):
                        path = out / name / "balanced_weights.json"
                        payload = json.loads(path.read_text(encoding="utf-8"))
                        self.assertEqual(payload["rows"], len(payload["weights"]))
                        self.assertEqual(set(payload["categories"]), set(VERTICALS))
                        self.assertEqual(hashes[name], digest(path))
                    path = out / "balanced_weights.json"
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    self.assertEqual(payload["rows"], len(payload["weights"]))
                    self.assertEqual(hashes["full"], digest(path))
                    saved_entry = json.loads(
                        (out / "fold.json").read_text(encoding="utf-8"))
                    self.assertEqual(saved_entry["balanced_weights_sha256"], hashes)
                else:
                    self.assertNotIn("balanced_weights_sha256", entry)
                    self.assertFalse((out / "balanced_weights.json").exists())


class RunFoldTests(unittest.TestCase):
    def test_callbacks_use_chain_oof_and_head_probabilities(self):
        parts = {
            "fit": [{"chat_id": "f", "group": "gf", "vertical": "Goods",
                     "target": "NONE", "messages": [{"side": False, "text": "100"}]}],
            "calibration": [
                {"chat_id": "a", "group": "ga", "vertical": "Goods",
                 "target": "500", "messages": [{"side": False, "text": "500"}]},
                {"chat_id": "b", "group": "gb", "vertical": "Realty",
                 "target": "NONE", "messages": [{"side": False, "text": "700"}]},
                {"chat_id": "c", "group": "gc", "vertical": "Services",
                 "target": "800", "messages": [{"side": False, "text": "800"}]},
            ],
            "evaluation": [
                {"chat_id": "d", "group": "gd", "vertical": "Transport",
                 "target": "900", "messages": [{"side": False, "text": "900"}]},
                {"chat_id": "e", "group": "ge", "vertical": "Goods",
                 "target": "NONE", "messages": [{"side": False, "text": "501"}]},
            ],
        }
        calibration = Encoded(parts["calibration"])
        evaluation = Encoded(parts["evaluation"])
        cal_scores = [0.4] * len(calibration.candidates)
        eval_scores = [0.5] * len(evaluation.candidates)
        a_oof = [0.99] * len(calibration.candidates)
        inner_records = make_semantic_records(calibration, [0.11] * len(calibration.candidates), {})
        holdout_records = [inner_records[index:index + 1] for index in range(3)]
        entries = [{}, {}, {}]
        a_fold = {"holdout_rows": [[0], [1], [2]]}
        chain_doc = {"entry": {"inner": entries}, "a_evaluation": list(eval_scores)}

        def verify_inner(cal, matrix, annotations, fold, index, entry, source):
            return {
                "training_rows": [position for position in range(len(cal.rows))
                                  if position != index],
                "holdout_rows": [index],
                "training_candidates": candidate_indices(
                    cal, [position for position in range(len(cal.rows)) if position != index]),
                "holdout_candidates": candidate_indices(cal, [index]),
                "folds": [[0, 1]], "labels": {"rows": 1},
                "models": {"cb_0.pkl": "h"}, "oof": [0.11] * len(cal.candidates),
                "a_oof_scores": [0.99] * len(cal.candidates),
                "training_records": inner_records,
                "holdout_records": holdout_records[index],
            }

        fits = []
        scored = []

        def fit(records, variant, seed):
            fits.append(list(records))
            return "head"

        def score(model, records, variant):
            scored.append(list(records))
            return [0.5] * len(records)

        thresholds = Mock(return_value=dict.fromkeys(VERTICALS, 0.5))
        context = {"rows": parts["calibration"] + parts["evaluation"],
                   "cache": {0: {"base": [0.1]}}}
        checks = {
            "calibration_base": cal_scores, "calibration_legacy": cal_scores,
            "calibration_llm": cal_scores, "evaluation_base": eval_scores,
            "evaluation_legacy": eval_scores, "evaluation_llm": eval_scores,
        }
        with patch.object(trial, "outer_split", return_value=parts), patch.object(
                trial, "checked_scores", return_value=checks), patch.object(
                trial, "validate_encoder_cache") as cache_guard, patch.object(
                trial.ht, "checked_matrix",
                side_effect=lambda data, *args: np.ones((len(data.candidates), 131))), patch.object(
                trial, "load_a_fold", return_value=a_fold), patch.object(
                trial.ht, "chain_documents", return_value=chain_doc), patch.object(
                trial.ht, "verify_a_bodies",
                return_value={"a_evaluation": list(eval_scores), "a_oof": a_oof,
                              "a_body_models": 4, "a_candidate_rows": 6}) as body_replay, patch.object(
                trial.ht, "verify_inner_head", side_effect=verify_inner), patch.object(
                trial.ht, "fold_thresholds", thresholds), patch.object(
                trial, "save_variant_fold",
                return_value=("entry", "records", "texts")) as save:
            result = trial.run_fold(
                context, {0: {}}, {}, 0, Path("out"), {}, ({}, {}, {}), "nonlinear",
                fit=fit, score=score)
        self.assertEqual(result, ("entry", "records", "texts"))
        self.assertEqual(len(fits), 4)
        for records in fits[:3]:
            self.assertEqual({record["score"] for record in records}, {0.11})
        self.assertEqual({record["score"] for record in fits[3]}, {0.99})
        self.assertEqual(len(scored), 4)
        thresholds.assert_called_once()
        records, probabilities = thresholds.call_args.args
        self.assertEqual(len(probabilities), len(calibration.rows))
        self.assertEqual(probabilities, [0.5, 0.5, 0.5])
        save.assert_called_once()
        cache_guard.assert_called_once()
        body_replay.assert_called_once()
        saved_result = save.call_args.args[8]
        self.assertEqual(saved_result["thresholds"], dict.fromkeys(VERTICALS, 0.5))
        self.assertIs(saved_result["full_head"], "head")


if __name__ == "__main__":
    unittest.main()
