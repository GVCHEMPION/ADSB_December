import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

import listwise_trial as trial
from llm_stack import LLM_DIM
from refusal import RejectionModel
from round2 import digest as file_digest, metrics
from reserve_common import VERTICALS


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


def fake_parts():
    fit = [row(f"f{index}", f"fg{index}", "Goods", str(index), [str(index)])
           for index in range(6)]
    calibration = [
        row("c0", "cg0", "Goods", "1", ["1"]), row("c1", "cg1", "Transport", "NONE", ["2"]),
        row("c2", "cg2", "Realty", "3", ["3"]), row("c3", "cg3", "Services", "NONE", ["4"]),
    ]
    evaluation = [
        row("e0", "eg0", "Goods", "5", ["5", "5"]),
        row("eNONE", "eg1", "Transport", "NONE", ["7"]),
        row("e2", "eg2", "Realty", "9", ["9"]),
        row("e3", "eg3", "Services", "12", ["12"]),
    ]
    return {"fit": fit, "calibration": calibration, "evaluation": evaluation}


def control_payload():
    fold_metric = {vertical: {"f1": 0.8, "T": 1, "P": 1, "C": 1}
                   for vertical in VERTICALS}
    fold_metric["macro_f1"] = 0.8
    return {
        "name": "frozen_v4_chain", "macro_f1": 0.8, "metrics": fold_metric,
        "records": [], "texts": [], "fold_metrics": [fold_metric] * 5,
        "report_sha256": "abc", "bindings": {"plan.json": "sha"},
    }


class OutputGuardTests(unittest.TestCase):
    def test_existing_plan_folds_or_report_refuse_a_rerun(self):
        for name in ("plan.json", "report.json", "fold_0"):
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder) / "cv"
                root.mkdir()
                (root / name).write_text("{}", encoding="utf-8")
                with self.assertRaises(ValueError):
                    trial.prepare_output(root)


class StateTests(unittest.TestCase):
    def test_state_extension_detects_new_source_or_control_change(self):
        control = {"bindings": {"plan.json": "model"}}
        with patch.object(trial, "chain_cv_state", side_effect=lambda *args: {"base": 1}), patch.object(
                trial, "source_hashes", return_value={"listwise": "a"}), patch.object(
                trial, "reserve_hashes", return_value={"reserve": "b"}), patch.object(
                trial, "digest", return_value="model"):
            state = trial.cv_state({}, {}, control)
            self.assertEqual(state["base"], 1)
            self.assertEqual(state["listwise_source_sha256"], {"listwise": "a"})
            self.assertEqual(state["reserve_common_sha256"], {"reserve": "b"})
            self.assertEqual(
                state["chain_final_source_sha256"],
                {"chain_final.py": "model", "test_chain_final.py": "model"})
            self.assertEqual(state["control_bindings"], {"plan.json": "model"})
            self.assertEqual(state["model_weights_sha256"], "model")
            trial.check_cv_state(state, {}, {}, control)
            changed = {"bindings": {"plan.json": "other"}}
            with self.assertRaises(ValueError):
                trial.check_cv_state(state, {}, {}, changed)

    def test_state_extension_detects_chain_final_dependency_change(self):
        control = {"bindings": {}}
        with patch.object(trial, "chain_cv_state", side_effect=lambda *args: {}), patch.object(
                trial, "source_hashes", return_value={}), patch.object(
                trial, "reserve_hashes", return_value={}), patch.object(
                trial, "digest", return_value="model"):
            state = trial.cv_state({}, {}, control)
            self.assertIn("chain_final.py", state["chain_final_source_sha256"])
            with patch.object(trial, "chain_final_hashes",
                              return_value={"chain_final.py": "changed"}):
                with self.assertRaises(ValueError):
                    trial.check_cv_state(state, {}, {}, control)

    def test_state_extension_detects_new_code_hash(self):
        control = {"bindings": {}}
        with patch.object(trial, "chain_cv_state", side_effect=lambda *args: {}), patch.object(
                trial, "source_hashes", return_value={"listwise": "a"}), patch.object(
                trial, "reserve_hashes", return_value={}), patch.object(
                trial, "digest", return_value="model"):
            state = trial.cv_state({}, {}, control)
            with patch.object(trial, "source_hashes", return_value={"listwise": "b"}):
                with self.assertRaises(ValueError):
                    trial.check_cv_state(state, {}, {}, control)


class ControlFileTests(unittest.TestCase):
    def test_control_files_are_rehashed_after_load(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "plan.json").write_text("old", encoding="utf-8")
            (root / "fold_0").mkdir()
            (root / "fold_0/evaluation.json").write_text("old", encoding="utf-8")
            bindings = {
                "plan.json": file_digest(root / "plan.json"),
                "fold_0/evaluation.json": file_digest(root / "fold_0/evaluation.json"),
            }
            control = {"bindings": dict(bindings)}

            def hashed(path):
                return file_digest(path) if str(path).startswith(str(root)) else "model"

            with patch.object(trial, "CONTROL", root), patch.object(
                    trial, "chain_cv_state", side_effect=lambda *args: {}), patch.object(
                    trial, "source_hashes", return_value={}), patch.object(
                    trial, "reserve_hashes", return_value={}), patch.object(
                    trial, "chain_final_hashes", return_value={}), patch.object(
                    trial, "digest", side_effect=hashed):
                state = trial.cv_state({}, {}, control)
                self.assertEqual(state["control_bindings"], bindings)
                trial.check_cv_state(state, {}, {}, control)
                (root / "fold_0/evaluation.json").write_text("changed", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "control changed"):
                    trial.check_cv_state(state, {}, {}, control)
            self.assertEqual(control["bindings"], bindings)


class ReportTests(unittest.TestCase):
    def test_report_and_fold_lines_name_all_four_categories(self):
        parts = fake_parts()
        evaluation = fake_encoded(parts["evaluation"])
        from refusal import make_records
        records = make_records(evaluation, [0.5] * len(evaluation.candidates))
        texts = [record["text"] for record in records]
        result = metrics(records, texts)
        summary = {
            "passed": True, "winner": trial.VARIANT, "gates": {},
            "metrics": result, "interval": {"low": 0.1, "high": 0.2},
            "fold_improvements": 4, "category_deltas": {},
        }
        report = trial.build_report(0.0, [], summary, control_payload(), {"s": 1})
        self.assertEqual(tuple(report), trial.REPORT_KEYS)
        self.assertEqual(list(report["metric_line"]), ["macro_f1", *VERTICALS])
        self.assertEqual(list(report["control"]["metric_line"]), ["macro_f1", *VERTICALS])
        self.assertTrue(report["complete"])


class PipelineTests(unittest.TestCase):
    def test_run_fold_keeps_fit_rows_and_writes_every_artifact(self):
        parts = fake_parts()
        capture = {"fit": None, "holdouts": None, "oof": None, "seed": None,
                   "matrix_llm": [], "save_model": 0, "save_head": 0}
        thresholds = {vertical: 0.5 for vertical in VERTICALS}

        def train(fit_rows, annotations, seed, device):
            capture["fit"] = [item["chat_id"] for item in fit_rows]
            return object(), nn.Linear(2, 1), fake_encoded(fit_rows), [{"epoch": 1}]

        def checked(fold, calibration, evaluation, cached, payload):
            return {
                "calibration_base": [0.1] * len(calibration.candidates),
                "calibration_legacy": [0.2] * len(calibration.candidates),
                "evaluation_base": [0.1] * len(evaluation.candidates),
                "evaluation_legacy": [0.2] * len(evaluation.candidates),
            }

        def matrix(data, base, legacy, llm, annotations):
            capture["matrix_llm"].append(list(llm))
            return torch.zeros((len(data.candidates), LLM_DIM))

        def body_oof(calibration, features, holdouts):
            capture["holdouts"] = [list(part) for part in holdouts]
            scores = [0.5] * len(calibration.candidates)
            entries = []
            for index, holdout in enumerate(holdouts):
                training = [item for other, part in enumerate(holdouts) if other != index
                            for item in part]
                entries.append({
                    "index": index, "holdout_rows": list(holdout),
                    "training_rows": training, "holdout_candidates": [],
                    "training_candidates": [], "model": {"body": index},
                    "holdout_scores": [0.5] * len(holdout),
                })
            return scores, entries

        def chain_fold(calibration, features, a_oof, holdouts, seed=731):
            capture["oof"] = list(a_oof)
            capture["seed"] = seed
            details = []
            for index, holdout in enumerate(holdouts):
                training = [item for other, part in enumerate(holdouts) if other != index
                            for item in part]
                details.append({
                    "index": index, "holdout_rows": list(holdout),
                    "training_rows": training, "holdout_candidates": [],
                    "training_candidates": [], "folds": [list(holdout)],
                    "oof": [0.5] * len(holdout), "models": [{"cb": 1}, {"cb": 2}],
                    "head": RejectionModel(), "holdout_scores": [0.5] * len(holdout),
                    "holdout_probabilities": [0.5] * len(holdout),
                })
            return {
                "frame": [], "row_probabilities": [0.5] * len(calibration.rows),
                "thresholds": thresholds, "details": details,
                "full_head": RejectionModel(),
            }

        def fit_full(name, fit_features, fit_labels, predict_features):
            return {"full": "body"}, [0.5] * len(predict_features)

        real_save_model = trial.save_model
        real_save_head = trial.save_head

        def counted_model(path, estimator):
            capture["save_model"] += 1
            return real_save_model(path, estimator)

        def counted_head(path, model):
            capture["save_head"] += 1
            return real_save_head(path, model)

        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            root = Path(folder) / "cv"
            root.mkdir()
            stack.enter_context(patch.object(
                trial, "outer_split", return_value=parts))
            stack.enter_context(patch.object(trial, "assert_partition"))
            stack.enter_context(patch.object(trial, "verify_spans"))
            stack.enter_context(patch.object(trial, "Encoded", side_effect=fake_encoded))
            stack.enter_context(patch.object(
                trial, "train_listwise_encoder", side_effect=train))
            stack.enter_context(patch.object(
                trial, "LLMRewriteTokenized",
                side_effect=lambda rows, tokenizer, annotations, max_length, suffix_budget:
                fake_encoded(rows)))
            stack.enter_context(patch.object(trial, "check_alignment"))
            stack.enter_context(patch.object(trial, "validate_encoder_cache"))
            stack.enter_context(patch.object(
                trial, "checked_scores", side_effect=checked))
            stack.enter_context(patch.object(
                trial, "predict_scores",
                side_effect=lambda model, data, device: [0.4] * len(data.candidates)))
            stack.enter_context(patch.object(
                trial, "predict_logits",
                side_effect=lambda model, data, device: [0.0] * len(data.candidates)))
            stack.enter_context(patch.object(
                trial, "extended_matrix", side_effect=matrix))
            stack.enter_context(patch.object(
                trial, "chain_final", SimpleNamespace(body_oof=body_oof)))
            stack.enter_context(patch.object(
                trial, "chain", SimpleNamespace(chain_fold=chain_fold)))
            stack.enter_context(patch.object(
                trial, "fit_predict", side_effect=fit_full))
            stack.enter_context(patch.object(
                trial, "score_estimator",
                side_effect=lambda estimator, features: [0.5] * len(features)))
            stack.enter_context(patch.object(trial, "decision_texts", side_effect=lambda
                                             records, scores, values: [
                                                 "NONE" if item["chat_id"] == "eNONE"
                                                 else item["text"] for item in records]))
            stack.enter_context(patch.object(
                trial, "reject_scores",
                side_effect=lambda model, records: [0.5] * len(records)))
            stack.enter_context(patch.object(trial, "save_model", side_effect=counted_model))
            stack.enter_context(patch.object(trial, "save_head", side_effect=counted_head))
            entry, records, texts = trial.run_fold(
                {"rows": parts["fit"] + parts["calibration"] + parts["evaluation"],
                 "cache": {0: {}}},
                {}, {}, 0, root, control_payload())
            fold = root / "fold_0"
            for name in ("ranker.pt", "training.json", "encoder_calibration.json",
                         "encoder_evaluation.json", "softmax_diagnostics.json",
                         "body/inner.json", "body/full.pkl", "head_0/head.pt",
                         "head_1/head.pt", "head_2/head.pt", "full.pt",
                         "chain_oof.json", "decision.json", "fold.json"):
                self.assertTrue((fold / name).exists(), name)

        self.assertEqual(capture["save_model"], 10)
        self.assertEqual(capture["save_head"], 4)
        self.assertEqual(capture["fit"], [item["chat_id"] for item in parts["fit"]])
        fit_groups = {item["group"] for item in parts["fit"]}
        self.assertFalse(fit_groups & {item["group"] for item in parts["evaluation"]})
        holdouts = capture["holdouts"]
        self.assertEqual(sorted(index for part in holdouts for index in part),
                         list(range(len(parts["calibration"]))))
        self.assertEqual(capture["oof"], [0.5] * 4)
        self.assertEqual(capture["seed"], 731)
        self.assertEqual(entry["thresholds"], thresholds)
        self.assertEqual(entry["evaluation"]["none_targets"], 1)
        self.assertGreaterEqual(entry["evaluation"]["multi_candidate_rows"], 1)
        self.assertEqual(list(entry["metric_line"]), ["macro_f1", *VERTICALS])
        self.assertEqual(len(capture["matrix_llm"]), 2)
        self.assertEqual(capture["matrix_llm"][1], [0.4] * 5)


if __name__ == "__main__":
    unittest.main()
