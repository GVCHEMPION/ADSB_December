import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import chain_crossfit as chain


def make_data(rows):
    candidates = []
    ranges = []
    for row in rows:
        start = len(candidates)
        for text in row["candidate_texts"]:
            candidates.append(SimpleNamespace(text=text))
        ranges.append((start, len(candidates)))
    return SimpleNamespace(rows=rows, candidates=candidates, row_ranges=ranges)


def make_row(index, texts, target=None, group=None):
    return {
        "chat_id": f"c{index}", "group": group or f"g{index}", "vertical": "Goods",
        "target": target if target is not None else (texts[0] if texts else "NONE"),
        "candidate_texts": texts,
        "messages": [{"side": False, "text": texts[0] if texts else ""}],
    }


def simple_calibration(count=12):
    rows = [make_row(index, [str(index)]) for index in range(count)]
    return make_data(rows)


class ConstantTests(unittest.TestCase):
    def test_protocol_pins(self):
        self.assertEqual(chain.K, 2)
        self.assertEqual(chain.SALT, "chain-cb-inner-v1:")
        self.assertEqual(chain.SEED, 731)
        self.assertEqual(chain.MODEL, "catboost")


class PartitionTests(unittest.TestCase):
    def test_partition_must_cover_every_row_once(self):
        calibration = simple_calibration(12)
        with self.assertRaisesRegex(ValueError, "cover every row exactly once"):
            chain.check_holdout_partition(calibration, [[0, 1, 2], [3, 4, 5], [6, 7, 8]])
        with self.assertRaisesRegex(ValueError, "cover every row exactly once"):
            chain.check_holdout_partition(
                calibration, [[0, 1, 2, 3], [3, 4, 5, 6], [7, 8, 9, 10, 11]])

    def test_overlapping_groups_are_rejected(self):
        rows = [make_row(index, [str(index)], group="shared" if index < 2 else f"g{index}")
                for index in range(12)]
        calibration = make_data(rows)
        with self.assertRaisesRegex(ValueError, "groups overlap"):
            chain.check_holdout_partition(calibration, [[0, 2, 3, 4], [1, 5, 6, 7], [8, 9, 10, 11]])

    def test_assemble_rejects_duplicate_and_missing_rows(self):
        parts = [{"rows": [0, 1], "probabilities": [0.1, 0.2]},
                 {"rows": [1, 2], "probabilities": [0.3, 0.4]}]
        with self.assertRaisesRegex(ValueError, "more than once"):
            chain.assemble_row_probabilities(3, parts)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            chain.assemble_row_probabilities(4, [{"rows": [0], "probabilities": [0.1]}])

    def test_assembled_rows_keep_source_order(self):
        parts = [{"rows": [2], "probabilities": [0.9]},
                 {"rows": [0, 1], "probabilities": [0.1, 0.5]}]
        self.assertEqual(chain.assemble_row_probabilities(3, parts), [0.1, 0.5, 0.9])


class LeakageTests(unittest.TestCase):
    def setUp(self):
        self.calibration = simple_calibration(12)
        self.holdouts = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
        self.features = np.asarray([[index] for index in range(12)], dtype=float)
        self.a_oof = [0.99] * 12

    def run_fold(self):
        calls = []
        head_calls = []

        def inner_fitter(model, fit_features, fit_labels, predict_features):
            fit_ids = [int(value[0]) for value in fit_features]
            predict_ids = [int(value[0]) for value in predict_features]
            calls.append((fit_ids, predict_ids))
            return SimpleNamespace(), [0.1] * len(predict_features)

        def head_fitter(records, seed=0):
            head_calls.append(records)
            return SimpleNamespace()

        def scorer(model, records):
            return [0.5] * len(records)

        result = chain.chain_fold(
            self.calibration, self.features, self.a_oof, self.holdouts,
            inner_fitter=inner_fitter, head_fitter=head_fitter, scorer=scorer)
        return result, calls, head_calls

    def test_head_holdout_rows_never_enter_inner_fits_or_head_fits(self):
        result, calls, head_calls = self.run_fold()
        for number, holdout in enumerate(self.holdouts):
            holdout_set = set(holdout)
            for fit_ids, predict_ids in calls[number * 2:(number + 1) * 2]:
                self.assertFalse(holdout_set & set(fit_ids))
                self.assertFalse(holdout_set & set(predict_ids))
            training = {int(record["chat_id"][1:]) for record in head_calls[number]}
            self.assertFalse(holdout_set & training)
        self.assertEqual(len(calls), 6)
        self.assertEqual(len(head_calls), 4)

    def test_sliced_a_oof_cannot_supply_training_head_features(self):
        result, calls, head_calls = self.run_fold()
        for number in range(3):
            for record in head_calls[number]:
                self.assertAlmostEqual(record["score"], 0.1)
        self.assertTrue(all(record["score"] == 0.99 for record in head_calls[3]))
        self.assertEqual(result["row_probabilities"], [0.5] * 12)

    def test_inner_folds_are_group_disjoint(self):
        result, calls, head_calls = self.run_fold()
        for detail in result["details"]:
            training_rows = detail["training_rows"]
            groups = [
                {self.calibration.rows[training_rows[index]]["group"] for index in fold}
                for fold in detail["folds"]
            ]
            self.assertFalse(groups[0] & groups[1])
            self.assertEqual(
                groups[0] | groups[1],
                {self.calibration.rows[index]["group"] for index in training_rows})

    def test_holdout_records_use_a_oof_and_match_frame(self):
        calibration = simple_calibration(4)
        rows = [[0], [1], [2], [3]]
        a_oof = [0.1, 0.2, 0.3, 0.4]
        features = np.asarray([[index] for index in range(4)], dtype=float)

        def inner_fitter(model, fit_features, fit_labels, predict_features):
            return SimpleNamespace(), [0.5] * len(predict_features)

        def head_fitter(records, seed=0):
            return SimpleNamespace()

        result = chain.chain_fold(
            calibration, features, a_oof, rows,
            inner_fitter=inner_fitter, head_fitter=head_fitter,
            scorer=lambda model, records: [0.5] * len(records))
        detail = result["details"][2]
        self.assertEqual(detail["holdout_scores"], [0.3])
        self.assertEqual(detail["holdout_records"][0], result["frame"][2])


class NoCandidateTests(unittest.TestCase):
    def test_empty_candidate_row_gets_none_and_zero_probability(self):
        rows = [make_row(index, [str(index)]) for index in range(12)]
        rows[2] = make_row(2, [])
        calibration = make_data(rows)
        holdouts = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
        features = np.asarray([[index] for index in range(11)], dtype=float)

        def inner_fitter(model, fit_features, fit_labels, predict_features):
            return SimpleNamespace(), [0.2] * len(predict_features)

        def head_fitter(records, seed=0):
            return SimpleNamespace()

        result = chain.chain_fold(
            calibration, features, [0.3] * 11, holdouts,
            inner_fitter=inner_fitter, head_fitter=head_fitter,
            scorer=lambda model, records: [record["score"] for record in records])
        self.assertEqual(result["row_probabilities"][2], 0.0)
        records = result["details"][0]["holdout_records"]
        self.assertEqual([record["text"] for record in records if record["chat_id"] == "c2"],
                         ["NONE"])
        self.assertEqual(result["details"][0]["labels"]["none"], 0)


class ThresholdAndHeadTests(unittest.TestCase):
    def test_threshold_reads_chain_probabilities_only(self):
        calibration = simple_calibration(2)
        records = chain.make_records(calibration, [0.9, 0.8])
        captured = {}

        def tune(best):
            captured["scores"] = [score for _, score, _ in best]
            return {"Goods": 0.5}

        with patch.object(chain, "tune_thresholds", side_effect=tune):
            result = chain.chain_thresholds(records, [0.2, 0.3])
        self.assertEqual(result, {"Goods": 0.5})
        self.assertEqual(captured["scores"], [0.2, 0.3])

    def test_final_head_fits_on_a_oof_records(self):
        calibration = simple_calibration(3)
        a_oof = [0.1, 0.2, 0.3]
        captured = []

        def fitter(records, seed=0):
            captured.append(records)
            return SimpleNamespace()

        frame, head = chain.final_head(calibration, a_oof, fitter=fitter)
        self.assertEqual(len(captured), 1)
        self.assertEqual([record["score"] for record in captured[0]], a_oof)
        self.assertEqual(frame, captured[0])
        self.assertFalse(hasattr(head, "target"))

    def test_positive_count_does_not_overflow_int8(self):
        labels = np.asarray([1] * 300 + [0] * 20, dtype=np.int8)
        self.assertEqual(chain.positive_count(labels, range(len(labels))), 300)


if __name__ == "__main__":
    unittest.main()
