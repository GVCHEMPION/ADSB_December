import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import baseline
import cue_features
import cue_trial as trial
import listwise_trial
import llm_stack
import structural_features
from candidates import extract_candidates
from llm_stack import LLM_DIM
from refusal import RejectionModel
from reserve_common import VERTICALS
from round2 import digest as file_digest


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
        "report_sha256": "abc", "bindings": {},
    }


def encoded(rows):
    candidates = []
    ranges = []
    for item in rows:
        start = len(candidates)
        candidates.extend(extract_candidates(item["messages"]))
        ranges.append((start, len(candidates)))
    return SimpleNamespace(
        rows=rows, candidates=candidates, row_ranges=ranges, marker_fallbacks=0)


def matrix_rows():
    return [
        {"chat_id": "a", "group": "ga", "vertical": "Goods", "target": "5000",
         "messages": [{"side": False, "text": "хочу 5000 рублей"},
                      {"side": True, "text": "дам 7000"}]},
        {"chat_id": "b", "group": "gb", "vertical": "Services", "target": "NONE",
         "messages": [{"side": False, "text": "готов 3000"}]},
        {"chat_id": "c", "group": "gc", "vertical": "Realty", "target": "NONE",
         "messages": [{"side": False, "text": "без чисел"}]},
    ]


def scored(data, value=0.5):
    return [value] * len(data.candidates)


class MatrixTests(unittest.TestCase):
    def setUp(self):
        self.data = encoded(matrix_rows())
        self.base = scored(self.data, 0.2)
        self.legacy = scored(self.data, 0.3)
        self.llm = scored(self.data, 0.4)
        self.start = len(structural_features.NUMERIC_KEYS) + len(baseline.VERTICALS)

    def test_width_is_131_and_only_the_48_block_changes(self):
        original = llm_stack.matrix(self.data, self.base, self.legacy, self.llm)
        corrected = trial.matrix(self.data, self.base, self.legacy, self.llm)
        self.assertEqual(LLM_DIM, 131)
        self.assertEqual(corrected.shape, (len(self.data.candidates), LLM_DIM))
        mask = np.ones(LLM_DIM, dtype=bool)
        mask[self.start:self.start + structural_features.SEMANTIC_DIM] = False
        self.assertTrue(np.array_equal(original[:, mask], corrected[:, mask]))
        self.assertTrue(np.array_equal(
            corrected[:, self.start:self.start + structural_features.SEMANTIC_DIM],
            cue_features.semantic_block(self.data)))

    def test_target_is_ignored(self):
        corrected = trial.matrix(self.data, self.base, self.legacy, self.llm)
        for item, target in zip(self.data.rows, ("NONE", "5000", "7000")):
            item["target"] = target
        again = trial.matrix(self.data, self.base, self.legacy, self.llm)
        self.assertTrue(np.array_equal(corrected, again))

    def test_candidate_order_is_preserved(self):
        before = [(item.message, item.start, item.end, item.text)
                  for item in self.data.candidates]
        trial.matrix(self.data, self.base, self.legacy, self.llm)
        after = [(item.message, item.start, item.end, item.text)
                 for item in self.data.candidates]
        self.assertEqual(before, after)

    def test_no_candidate_frame_stays_empty(self):
        rows = [{"chat_id": "z", "group": "gz", "vertical": "Goods", "target": "NONE",
                 "messages": [{"side": False, "text": "без чисел"}]}]
        data = encoded(rows)
        result = trial.matrix(data, [], [], [])
        self.assertEqual(result.shape, (0, LLM_DIM))

    def test_duplicate_candidate_texts_keep_the_same_width(self):
        rows = [{"chat_id": "d", "group": "gd", "vertical": "Goods", "target": "5000",
                 "messages": [{"side": False, "text": "хочу 5000 и 5000"}]}]
        data = encoded(rows)
        self.assertEqual(len(data.candidates), 2)
        result = trial.matrix(data, scored(data), scored(data), scored(data))
        self.assertEqual(result.shape, (2, LLM_DIM))


class CpuGuardTests(unittest.TestCase):
    def test_cuda_visible_is_rejected(self):
        with patch.object(trial.torch.cuda, "is_available", return_value=True):
            with self.assertRaises(RuntimeError):
                trial.check_cpu_only()

    def test_masked_cuda_passes(self):
        with patch.object(trial.torch.cuda, "is_available", return_value=False):
            trial.check_cpu_only()


class StateTests(unittest.TestCase):
    def state(self, control):
        with patch.object(trial, "chain_cv_state", side_effect=lambda *args: {"base": 1}), \
                patch.object(trial, "source_hashes", return_value={"cue": "a"}), \
                patch.object(trial, "listwise_hashes", return_value={"listwise": "b"}), \
                patch.object(trial, "reserve_hashes", return_value={"reserve": "c"}), \
                patch.object(trial, "chain_final_hashes", return_value={"chain": "d"}):
            return trial.cv_state({}, {}, control)

    def test_state_binds_sources_control_layout_and_dimensions(self):
        state = self.state({"bindings": {}})
        self.assertEqual(state["base"], 1)
        self.assertEqual(state["cue_source_sha256"], {"cue": "a"})
        self.assertEqual(state["listwise_source_sha256"], {"listwise": "b"})
        self.assertEqual(state["reserve_common_sha256"], {"reserve": "c"})
        self.assertEqual(state["chain_final_source_sha256"], {"chain": "d"})
        self.assertEqual(state["feature_layout"], {
            "width": 131, "numeric": 48, "verticals": 4, "semantic_dim": 48,
            "semantic_start": 52,
            "semantic_hash": "sha256 first 4 bytes big endian modulo 48",
        })

    def test_changed_cue_source_or_control_is_rejected(self):
        control = {"bindings": {}}
        with ExitStack() as stack:
            stack.enter_context(patch.object(
                trial, "chain_cv_state", side_effect=lambda *args: {"base": 1}))
            stack.enter_context(patch.object(
                trial, "source_hashes", return_value={"cue": "a"}))
            stack.enter_context(patch.object(
                trial, "listwise_hashes", return_value={"listwise": "b"}))
            stack.enter_context(patch.object(
                trial, "reserve_hashes", return_value={"reserve": "c"}))
            stack.enter_context(patch.object(
                trial, "chain_final_hashes", return_value={"chain": "d"}))
            state = trial.cv_state({}, {}, control)
            with patch.object(trial, "source_hashes", return_value={"cue": "changed"}):
                with self.assertRaises(ValueError):
                    trial.check_cv_state(state, {}, {}, control)
            with patch.object(trial, "control_hashes",
                              return_value={"plan.json": "changed"}):
                with self.assertRaises(ValueError):
                    trial.check_cv_state(state, {}, {}, control)
            trial.check_cv_state(state, {}, {}, control)

    def test_control_files_are_rehashed_from_disk(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "plan.json").write_text("x", encoding="utf-8")
            good = file_digest(root / "plan.json")
            with patch.object(trial, "CONTROL", root):
                self.assertEqual(
                    trial.control_hashes({"bindings": {"plan.json": good}}),
                    {"plan.json": good})
                with self.assertRaises(ValueError):
                    trial.control_hashes({"bindings": {"plan.json": "0" * 64}})


class SchemaTests(unittest.TestCase):
    def test_plan_and_report_schema(self):
        control = control_payload()
        plan = trial.build_plan({"cleaning": {"rows": 1}}, control, {"s": 1}, 10)
        self.assertEqual(tuple(plan), trial.PLAN_KEYS)
        self.assertEqual(plan["variant"], trial.VARIANT)
        self.assertEqual(plan["chain"]["models_per_outer"], {"cb": 10, "head": 4})
        summary = {
            "passed": False, "winner": None, "gates": {}, "metrics": control["metrics"],
            "interval": {}, "fold_improvements": 0, "category_deltas": {},
        }
        report = trial.build_report(0.0, [], summary, control, {"s": 1})
        self.assertEqual(tuple(report), trial.REPORT_KEYS)
        self.assertTrue(report["complete"])
        self.assertEqual(report["limitations"], list(trial.LIMITATIONS))


class OutputGuardTests(unittest.TestCase):
    def test_existing_plan_folds_or_report_refuse_a_rerun(self):
        for name in ("plan.json", "report.json", "fold_0"):
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder) / "cv"
                root.mkdir()
                (root / name).write_text("{}", encoding="utf-8")
                with self.assertRaises(ValueError):
                    trial.prepare_output(root)


class PipelineTests(unittest.TestCase):
    def test_run_fold_keeps_order_and_writes_every_artifact(self):
        parts = fake_parts()
        capture = {"fit": None, "holdouts": None, "oof": None, "seed": None,
                   "matrix": [], "thresholds": None, "save_model": 0, "save_head": 0}
        thresholds = {vertical: 0.5 for vertical in VERTICALS}

        def checked(fold, calibration, evaluation, cached, payload):
            return {
                "calibration_base": [0.1] * len(calibration.candidates),
                "calibration_legacy": [0.2] * len(calibration.candidates),
                "calibration_llm": [0.3] * len(calibration.candidates),
                "evaluation_base": [0.1] * len(evaluation.candidates),
                "evaluation_legacy": [0.2] * len(evaluation.candidates),
                "evaluation_llm": [0.3] * len(evaluation.candidates),
            }

        def matrix(data, base, legacy, llm, annotations):
            capture["matrix"].append(
                (data, list(base), list(legacy), list(llm), annotations))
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

        def decision(records, scores, values):
            capture["thresholds"] = values
            return ["NONE" if item["chat_id"] == "eNONE" else item["text"]
                    for item in records]

        real_save_model = listwise_trial.save_model
        real_save_head = listwise_trial.save_head

        def counted_model(path, estimator):
            capture["save_model"] += 1
            return real_save_model(path, estimator)

        def counted_head(path, model):
            capture["save_head"] += 1
            return real_save_head(path, model)

        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            root = Path(folder) / "cv"
            root.mkdir()
            stack.enter_context(patch.object(trial, "outer_split", return_value=parts))
            stack.enter_context(patch.object(trial, "assert_partition"))
            stack.enter_context(patch.object(trial, "verify_spans"))
            stack.enter_context(patch.object(trial, "Encoded", side_effect=fake_encoded))
            stack.enter_context(patch.object(trial, "validate_encoder_cache"))
            stack.enter_context(patch.object(trial, "checked_scores", side_effect=checked))
            stack.enter_context(patch.object(trial, "matrix", side_effect=matrix))
            stack.enter_context(patch.object(
                trial, "chain_final", SimpleNamespace(body_oof=body_oof)))
            stack.enter_context(patch.object(
                trial, "chain", SimpleNamespace(chain_fold=chain_fold)))
            stack.enter_context(patch.object(trial, "fit_predict", side_effect=fit_full))
            stack.enter_context(patch.object(
                trial, "score_estimator",
                side_effect=lambda estimator, features: [0.5] * len(features)))
            stack.enter_context(patch.object(trial, "decision_texts", side_effect=decision))
            stack.enter_context(patch.object(
                trial, "reject_scores",
                side_effect=lambda model, records: [0.5] * len(records)))
            stack.enter_context(patch.object(
                listwise_trial, "save_model", side_effect=counted_model))
            stack.enter_context(patch.object(
                listwise_trial, "save_head", side_effect=counted_head))
            entry, records, texts = trial.run_fold(
                {"rows": parts["fit"] + parts["calibration"] + parts["evaluation"],
                 "cache": {0: {}}},
                {}, {}, 0, root, control_payload())
            fold = root / "fold_0"
            for name in ("body/inner.json", "body/inner_0.pkl", "body/full.pkl",
                         "head_0/head.pt", "head_1/head.pt", "head_2/head.pt",
                         "head_0/cb_0.pkl", "full.pt", "chain_oof.json",
                         "decision.json", "fold.json"):
                self.assertTrue((fold / name).exists(), name)

        self.assertEqual(capture["save_model"], 10)
        self.assertEqual(capture["save_head"], 4)
        calibration = fake_encoded(parts["calibration"])
        evaluation = fake_encoded(parts["evaluation"])
        self.assertEqual([item.text for item in capture["matrix"][0][0].candidates],
                         [item.text for item in calibration.candidates])
        self.assertEqual([item.text for item in capture["matrix"][1][0].candidates],
                         [item.text for item in evaluation.candidates])
        self.assertEqual(capture["matrix"][0][3], [0.3] * len(calibration.candidates))
        self.assertEqual(capture["matrix"][1][3], [0.3] * len(evaluation.candidates))
        holdouts = capture["holdouts"]
        self.assertEqual(sorted(index for part in holdouts for index in part),
                         list(range(len(parts["calibration"]))))
        self.assertEqual(capture["oof"], [0.5] * len(calibration.candidates))
        self.assertEqual(capture["seed"], 731)
        self.assertEqual(capture["thresholds"], thresholds)
        self.assertEqual(entry["thresholds"], thresholds)
        self.assertEqual(entry["evaluation"]["none_targets"], 1)
        self.assertEqual(entry["evaluation"]["multi_candidate_rows"], 1)
        self.assertEqual(entry["services"], {"T": 1, "P": 1, "C": 1})
        self.assertEqual(list(entry["metric_line"]), ["macro_f1", *VERTICALS])
        self.assertFalse({item["group"] for item in parts["evaluation"]}
                         & {item["group"] for item in parts["calibration"]})


if __name__ == "__main__":
    unittest.main()
