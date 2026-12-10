import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import nested_base as base
from baseline import Encoded, Model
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


def fake_fitter(calls, value=0.25):
    def fit(training, holdout):
        calls.append(([row["chat_id"] for row in training],
                      [row["chat_id"] for row in holdout]))
        count = len(Encoded(holdout).candidates)
        return [value] * count, {"fit": [row["chat_id"] for row in training]}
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
        fit = fake_fitter([])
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
        fitters = {name: fake_fitter(calls[name]) for name in base.MODELS}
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
            name: fake_fitter([], value=0.4) for name in base.MODELS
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
            self.assertEqual(metadata["rows"], 8)
            self.assertEqual(metadata["candidates"], len(result["data"].candidates))
            self.assertEqual(metadata["matrix_shape"], list(result["matrix"].shape))
            self.assertEqual(metadata["matrix_sha256"], result["matrix_sha256"])
            self.assertEqual(scores["order"], [row["chat_id"] for row in rows])
            self.assertEqual(scores["row_ranges"],
                             [list(pair) for pair in result["data"].row_ranges])
            self.assertEqual(len(scores["row_ranges"]), len(rows))
            self.assertEqual(sum(end - start for start, end in scores["row_ranges"]),
                             scores["candidates"])
            self.assertEqual(scores["row_ranges"][-1][1], scores["candidates"])
            for name in base.MODELS:
                self.assertEqual(len(scores["scores"][name]), scores["candidates"])
                self.assertNotEqual(len(scores["scores"][name]), len(scores["row_ranges"]))
                for start, end in scores["row_ranges"]:
                    self.assertGreaterEqual(start, 0)
                    self.assertLessEqual(start, end)
                    self.assertLessEqual(end, len(scores["scores"][name]))
            self.assertEqual(len(scores["scores"]["sparse"]), scores["candidates"])
            zero_row = next(row for row in rows if row["chat_id"] == "f2")
            zero_start, zero_end = result["data"].row_ranges[rows.index(zero_row)]
            self.assertEqual(scores["row_ranges"][rows.index(zero_row)], [zero_start, zero_end])
            self.assertEqual(zero_start, zero_end)
            multi_start, multi_end = result["data"].row_ranges[4]
            self.assertGreater(multi_end - multi_start, 1)
            self.assertEqual(scores["row_ranges"][4], [multi_start, multi_end])
            saved = __import__("torch").load(folder / "sparse_0.pt", weights_only=False)
            self.assertEqual(saved["fit"], [
                rows[index]["chat_id"] for index in result["entries"]["sparse"][0]["training_rows"]
            ])
            for key, value in hashes.items():
                self.assertEqual(value, __import__("round2").digest(folder / key))


class DefaultFitterTests(unittest.TestCase):
    def test_sparse_fitter_receives_row_dicts_and_uses_no_epoch_selection(self):
        rows = make_rows()
        folds = base.fold_rows(rows)
        training = [rows[index] for index in folds[1]]
        holdout = [rows[index] for index in folds[0]]
        captured = {}

        def fake_fit_model(fit, tune, epochs, device, select_epoch, learning_rate):
            captured.update({
                "fit": fit.rows, "tune": tune.rows, "epochs": epochs,
                "select": select_epoch, "lr": learning_rate,
            })
            model = Model()
            return {"state_dict": {key: value.detach().cpu()
                                   for key, value in model.state_dict().items()}}, []

        fitter = base.sparse_fitter(2841, torch.device("cpu"))
        with patch.object(base, "fit_model", side_effect=fake_fit_model):
            scores, _ = fitter(training, holdout)
        self.assertTrue(all(isinstance(row, dict) for row in captured["fit"]))
        self.assertTrue(all(isinstance(row, dict) for row in captured["tune"]))
        self.assertEqual([row["chat_id"] for row in captured["fit"]],
                         [row["chat_id"] for row in training])
        self.assertEqual([row["chat_id"] for row in captured["tune"]],
                         [row["chat_id"] for row in holdout])
        self.assertFalse({row["group"] for row in captured["fit"]}
                         & {row["group"] for row in captured["tune"]})
        self.assertEqual(captured["epochs"], 10)
        self.assertFalse(captured["select"])
        self.assertEqual(captured["lr"], 0.003)
        self.assertEqual(len(scores), len(Encoded(holdout).candidates))

    def test_real_default_base_oof_passes_row_dicts_for_all_three_fitters(self):
        rows = make_rows()
        folds = base.fold_rows(rows)
        captured = {"fit": [], "tokenized": []}

        class FakeTokenized:
            def __init__(self, values, tokenizer, max_length=256, suffix_budget=None):
                self.rows = list(values)
                self.marker_fallbacks = 0
                captured["tokenized"].append(self.rows)

        class FakeLLMTokenized(FakeTokenized):
            def __init__(self, values, tokenizer, annotations, max_length=256,
                         suffix_budget=None):
                super().__init__(values, tokenizer, max_length, suffix_budget)
                self.annotations = annotations

        def fake_fit_model(fit, tune, epochs, device, select_epoch, learning_rate):
            captured["fit"].append((fit.rows, tune.rows))
            model = Model()
            return {"state_dict": {key: value.detach().cpu()
                                   for key, value in model.state_dict().items()}}, []

        def fake_predict_scores(model, data, device, batch_size=64):
            return [0.5] * len(Encoded(data.rows).candidates)

        with patch.multiple(
                base, fit_model=fake_fit_model,
                load_components=lambda *args, **kwargs: (object(), torch.nn.Linear(1, 1)),
                train_model=lambda *args, **kwargs: [],
                predict_scores=fake_predict_scores,
                Tokenized=FakeTokenized, LLMRewriteTokenized=FakeLLMTokenized,
                check_model=lambda: None):
            result = base.base_oof(rows, {}, outer_fold=0, device=torch.device("cpu"))
        self.assertEqual(len(captured["fit"]), 2)
        for number, (fit_rows, tune_rows) in enumerate(captured["fit"]):
            self.assertTrue(all(isinstance(row, dict) for row in fit_rows))
            self.assertTrue(all(isinstance(row, dict) for row in tune_rows))
            self.assertEqual([row["chat_id"] for row in fit_rows],
                             [rows[index]["chat_id"] for index in folds[1 - number]])
            self.assertEqual([row["chat_id"] for row in tune_rows],
                             [rows[index]["chat_id"] for index in folds[number]])
        self.assertEqual(len(captured["tokenized"]), 8)
        for entries in (captured["tokenized"][0:4], captured["tokenized"][4:8]):
            for offset, fold_number in ((0, 0), (2, 1)):
                train_rows = entries[offset]
                holdout_rows = entries[offset + 1]
                self.assertTrue(all(isinstance(row, dict) for row in train_rows))
                self.assertTrue(all(isinstance(row, dict) for row in holdout_rows))
                self.assertEqual([row["chat_id"] for row in train_rows],
                                 [rows[index]["chat_id"] for index in folds[1 - fold_number]])
                self.assertEqual([row["chat_id"] for row in holdout_rows],
                                 [rows[index]["chat_id"] for index in folds[fold_number]])
        self.assertEqual(result["matrix"].shape[1], LLM_DIM)
        self.assertEqual(len(result["matrix"]), len(result["data"].candidates))
        self.assertEqual([entry["holdout_rows"] for entry in result["entries"]["sparse"]],
                         folds)


if __name__ == "__main__":
    unittest.main()
