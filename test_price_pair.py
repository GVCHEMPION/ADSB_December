import math
import unittest
from types import SimpleNamespace

import torch

from candidates import Candidate
from price_pair import (N_PAIR, fit_pair, pair_matrix, pair_probabilities, pair_records,
                        pair_training, rerank)
from refusal import _logit, make_records


def row(target="NONE", size=3, chat_id="1", vertical="Goods"):
    result = {"chat_id": chat_id, "vertical": vertical,
              "messages": [{"side": False, "text": "x"} for _ in range(size)]}
    if target != "__MISSING__":
        result["target"] = target
    return result


def dataset(rows, texts, messages=None):
    candidates, ranges = [], []
    for index, row_texts in enumerate(texts):
        start = len(candidates)
        offsets = [0] * len(row_texts) if messages is None else messages[index]
        for offset, text in zip(offsets, row_texts):
            candidates.append(Candidate(offset, 0, 1, text, None))
        ranges.append((start, len(candidates)))
    return SimpleNamespace(rows=rows, candidates=candidates, row_ranges=ranges)


def pair_record(text="10", second="20", value=0.0, target="10"):
    result = {"text": text, "second": second, "pair": [float(value)] * N_PAIR}
    if target != "__MISSING__":
        result["target"] = target
    return result


def training():
    return ([pair_record(value=5.0, target="10") for _ in range(5)]
            + [pair_record(value=-5.0, target="20") for _ in range(3)])


class PairRecordsTests(unittest.TestCase):
    def test_matches_refusal_records_and_fills_pair(self):
        data = dataset([row(target="10к")], [["10к", "20", "10к"]], [[0, 1, 2]])
        body = [0.9, 0.7, 0.6]
        bge = [0.8, 0.5, 0.2]
        expected = make_records(data, body)[0]
        result = pair_records(data, body, bge)[0]
        for key, value in expected.items():
            self.assertEqual(result[key], value, key)
        self.assertEqual(result["second"], "20")
        values = [
            _logit(0.9) - _logit(0.7),
            _logit(0.8) - _logit(0.5),
            math.log1p(3) - math.log1p(2),
            math.log1p(2) - math.log1p(1),
            1.0 - 0.5,
            1.0,
        ]
        self.assertEqual(result["pair"], values)

    def test_max_per_unique_text_uses_best_occurrence(self):
        data = dataset([row()], [["10", "20", "20"]], [[0, 1, 2]])
        result = pair_records(data, [0.6, 0.4, 0.9], [0.2, 0.3, 0.7])[0]
        self.assertEqual(result["text"], "20")
        self.assertEqual(result["second"], "10")
        self.assertAlmostEqual(result["pair"][0], _logit(0.9) - _logit(0.6))
        self.assertAlmostEqual(result["pair"][1], _logit(0.7) - _logit(0.2))
        self.assertAlmostEqual(result["pair"][3], math.log1p(2) - math.log1p(1))

    def test_tie_keeps_first_candidate(self):
        data = dataset([row()], [["10", "20"]], [[0, 1]])
        result = pair_records(data, [0.5, 0.5], [0.5, 0.5])[0]
        self.assertEqual(result["text"], "10")
        self.assertEqual(result["second"], "20")
        self.assertEqual(result["pair"][0], 0.0)

    def test_single_unique_text_has_zero_pair(self):
        data = dataset([row()], [["10", "10"]], [[0, 1]])
        result = pair_records(data, [0.9, 0.6], [0.8, 0.2])[0]
        self.assertEqual(result["second"], "NONE")
        self.assertEqual(result["pair"], [0.0] * N_PAIR)

    def test_rows_are_split(self):
        data = dataset([row(size=2), row(size=1, chat_id="2")],
                       [["10", "20"], ["30"]], [[0, 1], [0]])
        records = pair_records(data, [0.9, 0.2, 0.5], [0.1, 0.8, 0.5])
        self.assertEqual([record["text"] for record in records], ["10", "30"])
        self.assertEqual([record["second"] for record in records], ["20", "NONE"])

    def test_bge_scores_are_validated(self):
        data = dataset([row()], [["10", "20"]], [[0, 1]])
        with self.assertRaises(ValueError):
            pair_records(data, [0.5, 0.4], [0.5])
        with self.assertRaises(ValueError):
            pair_records(data, [0.5, 0.4], [0.5, math.nan])
        with self.assertRaises(ValueError):
            pair_records(data, [0.5, 0.4], [0.5, 1.5])
        with self.assertRaises(ValueError):
            pair_records(data, [0.5], [0.5, 0.4])

    def test_pair_does_not_read_target(self):
        first = dataset([row(target="10")], [["10", "20"]], [[0, 1]])
        second = dataset([row(target="20")], [["10", "20"]], [[0, 1]])
        left = pair_records(first, [0.5, 0.4], [0.2, 0.8])
        right = pair_records(second, [0.5, 0.4], [0.2, 0.8])
        self.assertEqual([record["pair"] for record in left],
                         [record["pair"] for record in right])

    def test_extreme_scores_stay_finite(self):
        data = dataset([row()], [["10", "20"]], [[0, 1]])
        pair = pair_records(data, [1.0, 0.0], [0.0, 1.0])[0]["pair"]
        self.assertEqual(len(pair), N_PAIR)
        self.assertTrue(all(math.isfinite(value) for value in pair))


class PairTrainingTests(unittest.TestCase):
    def test_selection_and_labels(self):
        records = [
            pair_record(target="10"),
            pair_record(text="30", second="40", target="40"),
            pair_record(text="50", second="NONE", target="50"),
            pair_record(text="60", second="70", target="80"),
            pair_record(text="90", second="95", target="NONE"),
            pair_record(text="110", second="120", target="__MISSING__"),
        ]
        selected, labels = pair_training(records)
        self.assertEqual([record["text"] for record in selected], ["10", "30"])
        self.assertEqual(labels, [1.0, 0.0])

    def test_needs_records_and_both_classes(self):
        with self.assertRaises(ValueError):
            pair_training([])
        with self.assertRaises(ValueError):
            pair_training([pair_record(target="10")])
        with self.assertRaises(ValueError):
            pair_training([pair_record(target="20")])

    def test_missing_pair_keys_are_rejected(self):
        with self.assertRaises(ValueError):
            pair_training([{"text": "10", "second": "20", "target": "10"}])
        with self.assertRaises(ValueError):
            pair_training([{"text": "10", "pair": [0.0] * N_PAIR, "target": "10"}])

    def test_wrong_pair_width_and_non_finite_are_rejected(self):
        with self.assertRaises(ValueError):
            pair_training([dict(pair_record(target="10"), pair=[0.0])])
        with self.assertRaises(ValueError):
            pair_training([dict(pair_record(target="10"), pair=[math.nan] * N_PAIR)])

    def test_normalization_uses_training_only(self):
        records = training()
        model = fit_pair(records)
        matrix = pair_matrix(records)
        self.assertTrue(torch.allclose(model.mean, matrix.mean(dim=0)))
        self.assertTrue(torch.all(model.std > 0))
        mean, std = model.mean.clone(), model.std.clone()
        pair_probabilities(model, [pair_record(value=100.0)])
        self.assertTrue(torch.equal(model.mean, mean))
        self.assertTrue(torch.equal(model.std, std))

    def test_fit_is_seeded(self):
        left = fit_pair(training())
        right = fit_pair(training())
        self.assertTrue(torch.equal(left.linear.weight, right.linear.weight))
        probabilities = pair_probabilities(left, [pair_record(value=5.0)])
        self.assertTrue(math.isfinite(probabilities[0]))


class RerankTests(unittest.TestCase):
    def test_keeps_first_when_first_wins(self):
        evaluation = [pair_record(value=5.0)]
        self.assertEqual(rerank(training(), evaluation, ["10"]), ["10"])

    def test_swaps_when_second_wins(self):
        evaluation = [pair_record(value=-5.0)]
        self.assertEqual(rerank(training(), evaluation, ["10"]), ["20"])

    def test_preserves_none_and_single_texts(self):
        evaluation = [pair_record(second="NONE"), pair_record(text="30", second="NONE")]
        self.assertEqual(rerank([], evaluation, ["NONE", "30"]), ["NONE", "30"])

    def test_needs_no_training_without_switchable_rows(self):
        self.assertEqual(rerank([], [pair_record(second="NONE")], ["10"]), ["10"])

    def test_evaluation_target_is_ignored(self):
        first = [pair_record(value=-5.0, target="10")]
        second = [pair_record(value=-5.0, target="20")]
        self.assertEqual(rerank(training(), first, ["10"]),
                         rerank(training(), second, ["10"]))

    def test_prediction_must_be_first_or_none(self):
        evaluation = [pair_record()]
        with self.assertRaises(ValueError):
            rerank(training(), evaluation, ["30"])
        with self.assertRaises(ValueError):
            rerank(training(), evaluation, ["20"])

    def test_lengths_must_match(self):
        with self.assertRaises(ValueError):
            rerank(training(), [pair_record()], [])

    def test_evaluation_pair_features_are_finite(self):
        evaluation = [dict(pair_record(value=-5.0), pair=[math.nan] * N_PAIR)]
        with self.assertRaises(ValueError):
            rerank(training(), evaluation, ["10"])

    def test_deterministic_output(self):
        evaluation = [pair_record(value=-5.0), pair_record(value=5.0)]
        self.assertEqual(rerank(training(), evaluation, ["10", "10"]),
                         rerank(training(), evaluation, ["10", "10"]))

    def test_output_uses_original_texts(self):
        evaluation = [pair_record(value=value) for value in (-5.0, 0.0, 5.0)]
        result = rerank(training(), evaluation, ["10"] * 3)
        self.assertTrue(set(result) <= {"10", "20"})
        self.assertEqual(len(result), 3)


if __name__ == "__main__":
    unittest.main()
