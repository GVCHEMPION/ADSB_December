import json
import tempfile
import unittest
from pathlib import Path

import nested_base as base
from baseline import Encoded
from boosting_trial import candidate_indices
from cb_crossfit import row_folds
from llm_stack import LLM_DIM


def make_rows():
    return [
        {
            "chat_id": "f0", "group": "g0", "vertical": "Goods", "target": "1000",
            "messages": [{"side": False, "text": "Куплю за 1000 рублей"}],
        },
        {
            "chat_id": "f1", "group": "g1", "vertical": "Transport", "target": "2000",
            "messages": [{"side": False, "text": "Беру 2000"}],
        },
        {
            "chat_id": "f2", "group": "g2", "vertical": "Realty", "target": "NONE",
            "messages": [{"side": False, "text": "Договоримся"}],
        },
        {
            "chat_id": "f3", "group": "g3", "vertical": "Services", "target": "3000",
            "messages": [{"side": False, "text": "Оплата 3000 рублей"}],
        },
        {
            "chat_id": "f4", "group": "g4", "vertical": "Goods", "target": "1000",
            "messages": [{"side": False, "text": "За 1000 или 2000 рублей"}],
        },
        {
            "chat_id": "f5", "group": "g5", "vertical": "Transport", "target": "5000",
            "messages": [{"side": False, "text": "Готов дать 5000"}],
        },
        {
            "chat_id": "f6", "group": "g6", "vertical": "Realty", "target": "7000",
            "messages": [{"side": False, "text": "Аренда 7000 рублей"}],
        },
        {
            "chat_id": "f7", "group": "g7", "vertical": "Services", "target": "NONE",
            "messages": [{"side": False, "text": "Обсудим"}],
        },
    ]


def fake_fitter(rows, calls, value=0.25):
    def fit(training, holdout):
        calls.append(([rows[index]["chat_id"] for index in training],
                      [rows[index]["chat_id"] for index in holdout]))
        count = len(Encoded([rows[index] for index in holdout]).candidates)
        return [value] * count, {"fit": [rows[index]["chat_id"] for index in training]}
    return fit


class ConstantTests(unittest.TestCase):
    def test_protocol_pins(self):
        self.assertEqual(base.SALT, "nested-base-v1:")
        self.assertEqual(base.K, 2)
        self.assertEqual(base.SEED, 2841)
        self.assertEqual(base.MODELS, ("sparse", "legacy", "llm"))
        self.assertEqual(base.OUTPUT, Path("artifacts/nested_base"))


class FoldTests(unittest.TestCase):
    def test_folds_are_group_disjoint_and_complete(self):
        rows = make_rows()
        folds = base.fold_rows(rows)
        self.assertEqual(len(folds), 2)
        groups = [{rows[index]["group"] for index in fold} for fold in folds]
        self.assertFalse(groups[0] & groups[1])
        self.assertEqual(groups[0] | groups[1], {row["group"] for row in rows})
        self.assertEqual(sorted(index for fold in folds for index in fold), list(range(len(rows))))

    def test_overlapping_holdouts_are_rejected(self):
        rows = make_rows()
        data = Encoded(rows)
        fit = fake_fitter(rows, [])
        with self.assertRaisesRegex(ValueError, "groups overlap"):
            base.inner_fold_scores(data, [[0, 1], [1, 2]], fit)

    def test_overlapping_folds_keep_outer_salt(self):
        rows = make_rows()
        self.assertEqual(base.fold_rows(rows), row_folds(rows, k=2, salt="nested-base-v1:"))


class OofTests(unittest.TestCase):
    def test_fake_base_fit_captures_fit_partition_and_scatters_once(self):
        rows = make_rows()
        folds = base.fold_rows(rows)
        calls = {name: [] for name in base.MODELS}
        fitters = {name: fake_fitter(rows, calls[name]) for name in base.MODELS}
        result = base.base_oof(rows, {}, outer_fold=2, fitters=fitters)
        self.assertEqual(result["seed"], base.SEED + 2)
        self.assertEqual(len(result["data"].candidates), len(result["matrix"]))
        self.assertEqual(result["matrix"].shape[1], LLM_DIM)
        self.assertEqual(len(result["labels"]), len(result["matrix"]))
        for name in base.MODELS:
            self.assertEqual(len(calls[name]), 2)
            for number, (training, holdout) in enumerate(calls[name]):
                expected_holdout = {rows[index]["chat_id"] for index in folds[number]}
                expected_training = {
                    rows[index]["chat_id"]
                    for other, fold in enumerate(folds) if other != number for index in fold
                }
                self.assertEqual(set(holdout), expected_holdout)
                self.assertEqual(set(training), expected_training)
                self.assertFalse(set(training) & set(holdout))
            scores = result["oof"][name]
            self.assertEqual(len(scores), len(result["data"].candidates))
            self.assertTrue(all(value == 0.25 for value in scores))
        expected = [0.25] * len(result["data"].candidates)
        self.assertEqual(result["oof"]["sparse"], expected)
        self.assertEqual(
            result["entries"]["legacy"][0]["holdout_candidates"],
            candidate_indices(result["data"], folds[0]))
        self.assertEqual(
            result["entries"]["legacy"][0]["training_candidates"],
            candidate_indices(result["data"], folds[1]))
        self.assertEqual(result["matrix_sha256"], base.matrix_digest(result["matrix"]))

    def test_invalid_score_count_is_rejected(self):
        data = Encoded(make_rows())
        folds = base.fold_rows(make_rows())
        with self.assertRaisesRegex(ValueError, "score count"):
            base.inner_fold_scores(data, folds, lambda training, holdout: ([0.1], None))


class ArtifactTests(unittest.TestCase):
    def test_artifacts_save_paths_scores_and_no_or_multi_candidate_rows(self):
        rows = make_rows()
        folds = base.fold_rows(rows)
        fitters = {
            name: fake_fitter(rows, [], value=0.4) for name in base.MODELS
        }
        result = base.base_oof(rows, {}, outer_fold=1, fitters=fitters)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "base"
            hashes = base.save_base_artifacts(folder, result)
            self.assertEqual(len(hashes), base.K * len(base.MODELS))
            for name in base.MODELS:
                self.assertTrue((folder / f"{name}_1.pt").exists())
            scores = json.loads((folder / "scores.json").read_text(encoding="utf-8"))
            metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(scores["order"], [row["chat_id"] for row in rows])
            self.assertEqual(len(scores["scores"]["sparse"]), scores["candidates"])
            self.assertEqual(metadata["rows"], 8)
            self.assertEqual(metadata["candidates"], len(result["data"].candidates))
            self.assertEqual(metadata["matrix_shape"], list(result["matrix"].shape))
            self.assertEqual(metadata["matrix_sha256"], result["matrix_sha256"])
            zero_row = next(row for row in rows if row["chat_id"] == "f2")
            zero_start, zero_end = result["data"].row_ranges[rows.index(zero_row)]
            self.assertEqual(zero_start, zero_end)
            multi_start, multi_end = result["data"].row_ranges[4]
            self.assertGreater(multi_end - multi_start, 1)
            saved = __import__("torch").load(folder / "sparse_0.pt", weights_only=False)
            self.assertEqual(saved["fit"], [
                rows[index]["chat_id"] for index in result["entries"]["sparse"][0]["training_rows"]
            ])
            for key, value in hashes.items():
                self.assertEqual(value, __import__("round2").digest(folder / key))


if __name__ == "__main__":
    unittest.main()
