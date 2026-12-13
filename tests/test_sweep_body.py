import json
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import sweep_body as trial
from llm_stack import LLM_DIM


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
    return SimpleNamespace(rows=rows, candidates=candidates, row_ranges=ranges)


def fake_parts():
    calibration = [
        row("c0", "cg0", "Goods", "1", ["1", "2"]),
        row("c1", "cg1", "Transport", "NONE", ["3"]),
        row("c2", "cg2", "Realty", "4", ["4"]),
        row("c3", "cg3", "Services", "NONE", ["5"]),
    ]
    evaluation = [
        row("e0", "eg0", "Goods", "6", ["6"]),
        row("e1", "eg1", "Transport", "NONE", ["7", "8"]),
        row("e2", "eg2", "Realty", "9", ["9"]),
        row("e3", "eg3", "Services", "10", ["10"]),
    ]
    return fake_encoded(calibration), fake_encoded(evaluation)


class RunBodyTests(unittest.TestCase):
    def invoke(self, booster="catboost", cal_matrix=None, ev_matrix=None):
        calibration, evaluation = fake_parts()
        cal_matrix = (np.zeros((len(calibration.candidates), LLM_DIM))
                      if cal_matrix is None else cal_matrix)
        ev_matrix = (np.zeros((len(evaluation.candidates), LLM_DIM))
                     if ev_matrix is None else ev_matrix)
        capture = {}
        thresholds = {name: 0.5 for name in ("Goods", "Transport", "Realty", "Services")}

        def crossfit(features, labels, data, folds, model="catboost", fitter=None):
            capture["crossfit"] = (model, data, list(folds), features.shape, len(labels))
            return [0.3] * len(data.candidates), [{"fold": index} for index in range(len(folds))]

        def chain(calibration, features, a_oof, holdouts, seed=731, model="catboost"):
            capture["chain"] = (model, seed, list(holdouts), len(a_oof))
            return {
                "frame": [], "row_probabilities": [0.5] * len(calibration.rows),
                "thresholds": dict(thresholds), "details": [], "full_head": "head",
            }

        def fit(name, fit_features, fit_labels, predict_features):
            capture["fit"] = (name, fit_features.shape, len(fit_labels), predict_features.shape)
            return "full", [0.25] * len(predict_features)

        def reject(model, records):
            capture["reject"] = (model, len(records))
            return [0.75] * len(records)

        def decide(records, probabilities, values):
            capture["decision"] = (len(probabilities), values)
            return [record["text"] for record in records]

        with ExitStack() as stack:
            stack.enter_context(patch.object(
                trial, "row_folds", return_value=[[0, 1], [2], [3]]))
            stack.enter_context(patch.object(trial, "crossfit_oof", side_effect=crossfit))
            stack.enter_context(patch.object(trial, "chain_fold", side_effect=chain))
            stack.enter_context(patch.object(trial, "fit_predict", side_effect=fit))
            stack.enter_context(patch.object(trial, "reject_scores", side_effect=reject))
            stack.enter_context(patch.object(trial, "decision_texts", side_effect=decide))
            stack.enter_context(patch.object(
                trial, "metrics", side_effect=lambda records, texts: {"macro_f1": 0.5}))
            result = trial.run_body(
                calibration, evaluation, cal_matrix, ev_matrix, booster)
        return result, capture, calibration, evaluation, thresholds

    def test_result_schema_and_json_roundtrip(self):
        result, capture, calibration, evaluation, thresholds = self.invoke()
        self.assertEqual(tuple(result), (
            "records", "texts", "metrics", "thresholds", "body", "probabilities", "oof",
            "row_probabilities"))
        self.assertEqual(len(result["records"]), len(evaluation.rows))
        self.assertEqual(len(result["texts"]), len(evaluation.rows))
        self.assertEqual(result["metrics"], {"macro_f1": 0.5})
        self.assertEqual(result["thresholds"], thresholds)
        self.assertEqual(result["body"], [0.25] * len(evaluation.candidates))
        self.assertEqual(result["probabilities"], [0.75] * len(evaluation.rows))
        self.assertEqual(result["oof"], [0.3] * len(calibration.candidates))
        self.assertEqual(result["row_probabilities"], [0.5] * len(calibration.rows))
        self.assertEqual(capture["chain"][1], 731)
        self.assertEqual(capture["chain"][2], [[0, 1], [2], [3]])
        self.assertEqual(capture["reject"], ("head", len(evaluation.rows)))
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_booster_is_forwarded_to_every_stage(self):
        for booster in ("catboost", "lightgbm", "xgboost"):
            with self.subTest(booster=booster):
                result, capture, calibration, evaluation, _ = self.invoke(booster)
                self.assertEqual(capture["crossfit"][0], booster)
                self.assertEqual(capture["chain"][0], booster)
                self.assertEqual(capture["fit"][0], booster)
                self.assertEqual(len(result["body"]), len(evaluation.candidates))

    def test_unknown_booster_is_rejected(self):
        calibration, evaluation = fake_parts()
        cal_matrix = np.zeros((len(calibration.candidates), LLM_DIM))
        ev_matrix = np.zeros((len(evaluation.candidates), LLM_DIM))
        with self.assertRaises(ValueError):
            trial.run_body(calibration, evaluation, cal_matrix, ev_matrix, "bogus")

    def test_overlapping_groups_are_rejected(self):
        calibration, evaluation = fake_parts()
        evaluation.rows[0]["group"] = calibration.rows[0]["group"]
        cal_matrix = np.zeros((len(calibration.candidates), LLM_DIM))
        ev_matrix = np.zeros((len(evaluation.candidates), LLM_DIM))
        with self.assertRaises(ValueError):
            trial.run_body(calibration, evaluation, cal_matrix, ev_matrix)

    def test_matrix_lengths_must_match_candidates(self):
        calibration, evaluation = fake_parts()
        cal_matrix = np.zeros((len(calibration.candidates) + 1, LLM_DIM))
        ev_matrix = np.zeros((len(evaluation.candidates), LLM_DIM))
        with self.assertRaises(ValueError):
            trial.run_body(calibration, evaluation, cal_matrix, ev_matrix)


class MatricesTests(unittest.TestCase):
    def invoke(self, fold=2):
        calibration, evaluation = fake_parts()
        cal_probs = [0.4] * len(calibration.candidates)
        ev_probs = [0.6] * len(evaluation.candidates)
        annotations = {"c0": {"tags": {}}}
        seen = []
        capture = {}

        def checked(number, cal, ev, cached, payload):
            capture["checked"] = (number, cal, ev, cached, payload)
            return {
                "calibration_base": [0.1], "calibration_legacy": [0.2],
                "evaluation_base": [0.3], "evaluation_legacy": [0.4],
            }

        def validate(number, cal, ev, cached):
            capture["validate"] = (number, cal, ev, cached)

        def matrix(data, base, legacy, probabilities, values):
            seen.append((data, base, legacy, list(probabilities), values))
            return np.zeros((len(data.candidates), LLM_DIM))

        with ExitStack() as stack:
            stack.enter_context(patch.object(
                trial, "load_score_cache", return_value={fold: {"cached": fold}}))
            stack.enter_context(patch.object(
                trial, "load_llm_cache", return_value={fold: {"payload": fold}}))
            stack.enter_context(patch.object(trial, "checked_scores", side_effect=checked))
            stack.enter_context(patch.object(
                trial, "validate_encoder_cache", side_effect=validate))
            stack.enter_context(patch.object(trial, "extended_matrix", side_effect=matrix))
            result = trial.matrices(
                fold, calibration, evaluation, cal_probs, ev_probs, annotations)
            return result, seen, capture, (calibration, evaluation, cal_probs, ev_probs,
                                           annotations)

    def test_fold_specific_base_and_legacy_build_131_columns(self):
        result, seen, capture, args = self.invoke()
        calibration, evaluation, cal_probs, ev_probs, annotations = args
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].shape, (len(calibration.candidates), 131))
        self.assertEqual(result[1].shape, (len(evaluation.candidates), 131))
        self.assertEqual(LLM_DIM, 131)
        self.assertEqual(capture["checked"][0], 2)
        self.assertEqual(capture["checked"][3], {"cached": 2})
        self.assertEqual(capture["checked"][4], {"payload": 2})
        self.assertEqual(capture["validate"][0], 2)
        self.assertEqual(capture["validate"][3], {"cached": 2})
        self.assertEqual(seen[0], (calibration, [0.1], [0.2], cal_probs, annotations))
        self.assertEqual(seen[1], (evaluation, [0.3], [0.4], ev_probs, annotations))

    def test_width_mismatch_is_rejected(self):
        calibration, evaluation = fake_parts()
        cal_probs = [0.4] * len(calibration.candidates)
        ev_probs = [0.6] * len(evaluation.candidates)
        with ExitStack() as stack:
            stack.enter_context(patch.object(
                trial, "load_score_cache", return_value={0: {}}))
            stack.enter_context(patch.object(
                trial, "load_llm_cache", return_value={0: {}}))
            stack.enter_context(patch.object(
                trial, "checked_scores", return_value={
                    "calibration_base": [], "calibration_legacy": [],
                    "evaluation_base": [], "evaluation_legacy": []}))
            stack.enter_context(patch.object(trial, "validate_encoder_cache"))
            stack.enter_context(patch.object(
                trial, "extended_matrix",
                side_effect=lambda data, *args: np.zeros((len(data.candidates), LLM_DIM - 1))))
            with self.assertRaises(ValueError):
                trial.matrices(0, calibration, evaluation, cal_probs, ev_probs, {})


if __name__ == "__main__":
    unittest.main()
