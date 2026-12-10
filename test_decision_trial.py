import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import numpy as np

import decision_trial as trial
from baseline import VERTICALS, tune_thresholds
from boosting_trial import candidate_indices, candidate_labels, candidate_signature
from candidates import Candidate
from llm_stack_trial import group_hash
from refusal import N_FEATURES, RejectionModel, reject_scores
from round2 import as_best


def record(chat_id="c", group="g", vertical="Goods", text="100", target="100",
           score=0.9, second=0.1):
    return {
        "chat_id": chat_id, "group": group, "vertical": vertical, "text": text,
        "target": target, "score": score, "second_score": second, "n_unique": 2,
        "n_candidates": 2, "best_occurrences": 1, "n_messages": 2, "has_unit": True,
    }


def category_metrics(macro, value=0.8):
    result = {vertical: {"f1": value, "T": 1, "P": 1, "C": 1} for vertical in VERTICALS}
    result["macro_f1"] = macro
    return result


def fake_data(count, prefix="c", positives=None):
    rows = []
    candidates = []
    ranges = []
    for index in range(count):
        text = str(10 + index)
        if positives is None:
            target = text if index % 2 == 0 else "NONE"
        else:
            target = text if index < positives else "NONE"
        rows.append({
            "chat_id": f"{prefix}{index}", "group": f"{prefix}g{index}", "vertical": "Goods",
            "target": target,
            "messages": [{"side": False, "text": text}],
        })
        start = len(candidates)
        candidates.append(Candidate(0, 0, len(text), text, float(10 + index)))
        ranges.append((start, len(candidates)))
    return SimpleNamespace(rows=rows, candidates=candidates, row_ranges=ranges)


def build_split(calibration, evaluation):
    fit_rows, tune_rows = trial.split_calibration(calibration.rows)
    labels = candidate_labels(calibration)
    fit_indices = candidate_indices(calibration, fit_rows)
    tune_indices = candidate_indices(calibration, tune_rows)
    positive = trial.positive_count(labels, fit_indices)
    return {
        "fit_rows": fit_rows, "tune_rows": tune_rows,
        "fit_candidate_indices": fit_indices, "tune_candidate_indices": tune_indices,
        "fit_groups_sha256": group_hash([calibration.rows[index] for index in fit_rows]),
        "tune_groups_sha256": group_hash([calibration.rows[index] for index in tune_rows]),
        "fit_group_count": len({calibration.rows[index]["group"] for index in fit_rows}),
        "tune_group_count": len({calibration.rows[index]["group"] for index in tune_rows}),
        "fit_candidates": len(fit_indices), "tune_candidates": len(tune_indices),
        "fit_positive_candidates": positive,
        "fit_labels": {"positive": positive, "negative": len(fit_indices) - positive},
        "calibration_candidate_signature": candidate_signature(calibration),
        "evaluation_candidate_signature": candidate_signature(evaluation),
    }


def thresholds():
    return {vertical: 0.5 for vertical in VERTICALS}


class ConstantTests(unittest.TestCase):
    def test_protocol_pins(self):
        self.assertEqual(trial.K, 3)
        self.assertEqual(trial.SALT, "decision-head-v1:")
        self.assertEqual(trial.SEED, 731)
        self.assertEqual(trial.WINNER, "catboost")
        self.assertEqual(trial.VARIANT, "catboost_decision_head")
        self.assertEqual(trial.V3_CV_MACRO, 0.8363727972656375)
        self.assertEqual(trial.MAX_CATEGORY_DROP, 0.02)
        self.assertEqual(trial.MIN_FOLD_IMPROVEMENTS, 3)
        self.assertEqual(N_FEATURES, 17)

    def test_plan_schema_is_frozen(self):
        control = {
            "name": "v3", "macro_f1": trial.V3_CV_MACRO,
            "fold_metrics": [category_metrics(0.8) for _ in range(5)],
            "report_sha256": "abc",
        }
        plan = trial.build_plan({"cleaning": {"rows": 1}}, control, {"state": 1}, 10)
        self.assertEqual(tuple(plan), trial.PLAN_KEYS)
        self.assertEqual(plan["k"], 3)
        self.assertEqual(plan["salt"], "decision-head-v1:")
        self.assertEqual(plan["seed"], 731)
        self.assertEqual(plan["head"]["features"], 17)
        self.assertTrue(plan["gate"]["one_variant"])
        self.assertFalse(plan["gate"]["familywise_99_guarantee"])
        self.assertEqual(plan["gate"]["validation"], "not read for new metrics")
        self.assertFalse(plan["features"]["reference_thresholds_used"])

    def test_report_schema_is_frozen(self):
        control = {"name": "v3", "macro_f1": 0.8, "fold_metrics": []}
        summary = {
            "passed": False, "winner": None, "gates": {}, "metrics": {}, "interval": {},
            "fold_improvements": 0, "category_deltas": {},
        }
        report = trial.build_report(0.0, [], summary, control, {"state": 1})
        self.assertEqual(tuple(report), trial.REPORT_KEYS)
        self.assertTrue(report["complete"])
        self.assertEqual(report["limitations"], list(trial.LIMITATIONS))


class SplitSourceTests(unittest.TestCase):
    def setUp(self):
        self.calibration = fake_data(100)
        self.evaluation = fake_data(7, "e")
        self.split = build_split(self.calibration, self.evaluation)

    def test_original_catboost_split_is_reproduced(self):
        info = trial.check_split_source(
            self.calibration, self.evaluation, self.split, 0)
        self.assertEqual(info["tune_rows"], self.split["tune_rows"])
        self.assertEqual(info["fit_rows"], self.split["fit_rows"])
        self.assertEqual(info["tune_indices"], self.split["tune_candidate_indices"])

    def assert_split_rejected(self, key, value):
        split = dict(self.split)
        split[key] = value
        with self.assertRaisesRegex(ValueError, "split field"):
            trial.check_split_source(self.calibration, self.evaluation, split, 0)

    def test_tune_rows_mismatch_is_rejected(self):
        self.assert_split_rejected("tune_rows", self.split["tune_rows"][:-1])

    def test_candidate_order_mismatch_is_rejected(self):
        self.assert_split_rejected(
            "tune_candidate_indices", list(reversed(self.split["tune_candidate_indices"])))

    def test_candidate_signature_mismatch_is_rejected(self):
        self.assert_split_rejected("calibration_candidate_signature", "0" * 64)

    def test_group_hash_mismatch_is_rejected(self):
        self.assert_split_rejected("tune_groups_sha256", "0" * 64)

    def test_count_mismatch_is_rejected(self):
        self.assert_split_rejected("tune_candidates", self.split["tune_candidates"] + 1)

    def test_fold_metadata_mismatch_is_rejected(self):
        info = trial.check_split_source(
            self.calibration, self.evaluation, self.split, 0)
        metadata = {
            "fold": 0,
            "rows": {"fit": 0, "calibration": len(self.calibration.rows),
                     "evaluation": len(self.evaluation.rows)},
            "split_rows": {"fit": len(info["fit_rows"]), "tune": len(info["tune_rows"])},
            "split_groups": {"fit": info["fit_group_count"],
                             "tune": info["tune_group_count"]},
            "split_candidates": {
                "fit": len(info["fit_indices"]), "tune": len(info["tune_indices"]),
                "evaluation": len(self.evaluation.candidates),
            },
            "candidate_signatures": {
                "calibration": info["calibration_candidate_signature"],
                "evaluation": info["evaluation_candidate_signature"],
            },
        }
        trial.check_fold_metadata(
            0, self.calibration, self.evaluation, info, metadata, 0)
        metadata["candidate_signatures"]["evaluation"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "candidate signatures"):
            trial.check_fold_metadata(
                0, self.calibration, self.evaluation, info, metadata, 0)

    def test_positive_count_handles_int8_range(self):
        labels = np.asarray([1] * 724 + [0] * 2565, dtype=np.int8)
        indices = list(range(len(labels)))
        self.assertEqual(trial.positive_count(labels, indices), 724)
        self.assertEqual(trial.positive_count(labels, [0, 724, 3288]), 1)

    def test_many_positive_fit_labels_bind_without_overflow(self):
        calibration = fake_data(3289, positives=724)
        evaluation = fake_data(5, "e")
        split = build_split(calibration, evaluation)
        fit_positive = trial.positive_count(
            candidate_labels(calibration), candidate_indices(calibration, split["fit_rows"]))
        self.assertGreater(fit_positive, 127)
        self.assertEqual(split["fit_positive_candidates"], fit_positive)
        info = trial.check_split_source(calibration, evaluation, split, 0)
        self.assertEqual(info["fit_rows"], split["fit_rows"])


class LabelTests(unittest.TestCase):
    def test_only_exact_correct_non_none_is_positive(self):
        records = [
            record(text="100", target="100"),
            record(text="200", target="100"),
            record(text="300", target="NONE"),
            record(text="400", target="400"),
            record(text="400", target="400"),
            record(text="500", target="500"),
        ]
        counts = trial.head_label_counts(records)
        self.assertEqual(counts["rows"], 6)
        self.assertEqual(counts["training"], 6)
        self.assertEqual(counts["positive"], 4)
        self.assertEqual(counts["negative"], 2)
        self.assertEqual(counts["none"], 0)

    def test_none_rows_are_excluded(self):
        records = [record(text="NONE", target="100"), record(text="100", target="100")]
        counts = trial.head_label_counts(records)
        self.assertEqual(counts["training"], 1)
        self.assertEqual(counts["none"], 1)
        self.assertEqual(counts["positive"], 1)
        self.assertEqual(counts["negative"], 0)

    def test_repeated_answer_is_labeled_independently(self):
        records = [
            record(chat_id="a", text="100", target="100"),
            record(chat_id="b", text="100", target="200"),
            record(chat_id="c", text="100", target="NONE"),
        ]
        counts = trial.head_label_counts(records)
        self.assertEqual((counts["positive"], counts["negative"]), (1, 2))


class HeadFoldTests(unittest.TestCase):
    def test_group_duplicates_stay_together_and_cover_rows(self):
        records = [record(chat_id=f"c{index}", group=f"g{index}", text="100", target="100")
                   for index in range(60)]
        records.extend([record(chat_id="dup1", group="g0"), record(chat_id="dup2", group="g0")])
        folds = trial.head_folds(records)
        self.assertEqual(len(folds), 3)
        assigned = sorted(index for fold in folds for index in fold)
        self.assertEqual(assigned, list(range(len(records))))
        group_fold = {}
        for number, fold in enumerate(folds):
            for index in fold:
                group = records[index]["group"]
                self.assertEqual(group_fold.setdefault(group, number), number)
        self.assertEqual(len(group_fold), 60)

    def test_empty_fold_is_rejected(self):
        records = [record(chat_id=f"c{index}", group="same") for index in range(4)]
        with self.assertRaisesRegex(ValueError, "Empty decision head"):
            trial.head_folds(records)

    def test_single_fold_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            trial.head_folds([record()], k=1)


class OOFTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            record(chat_id=f"c{index}", group=f"g{index}", text="100",
                   target="100" if index % 2 == 0 else "NONE")
            for index in range(90)
        ]
        self.folds = trial.head_folds(self.records)

    def test_every_row_gets_one_oof_score_from_other_groups(self):
        calls = []

        def fitter(records, seed=0):
            calls.append([item["chat_id"] for item in records])
            return SimpleNamespace()

        def scorer(model, records):
            return [0.25] * len(records)

        probabilities, models = trial.oof_head(
            self.records, self.folds, fitter=fitter, scorer=scorer)
        self.assertEqual(len(models), 3)
        self.assertEqual(len(probabilities), len(self.records))
        self.assertTrue(all(value == 0.25 for value in probabilities))
        for fold, call in zip(self.folds, calls):
            holdout = {self.records[index]["chat_id"] for index in fold}
            self.assertFalse(holdout & set(call))
            self.assertEqual(len(call), len(self.records) - len(fold))

    def test_heldout_targets_are_not_passed_to_the_fitter(self):
        calls = []

        def fitter(records, seed=0):
            calls.append({item["chat_id"] for item in records})
            return SimpleNamespace()

        def scorer(model, records):
            return [0.5] * len(records)

        trial.oof_head(self.records, self.folds, fitter=fitter, scorer=scorer)
        for fold, call in zip(self.folds, calls):
            holdout = {self.records[index]["chat_id"] for index in fold}
            self.assertFalse(call & holdout)

    def test_oof_uses_parameters_fitted_on_training_rows_only(self):
        def fitter(records, seed=0):
            return SimpleNamespace(mean=sum(item["score"] for item in records) / len(records))

        def scorer(model, records):
            return [model.mean] * len(records)

        probabilities, models = trial.oof_head(
            self.records, self.folds, fitter=fitter, scorer=scorer)
        for fold, model in zip(self.folds, models):
            holdout = set(fold)
            train = [item["score"] for index, item in enumerate(self.records)
                     if index not in holdout]
            expected = sum(train) / len(train)
            self.assertAlmostEqual(model.mean, expected)
            for index in fold:
                self.assertAlmostEqual(probabilities[index], expected)

    def test_scorer_length_is_checked(self):
        def fitter(records, seed=0):
            return SimpleNamespace()

        def scorer(model, records):
            return [0.5] * (len(records) - 1)

        with self.assertRaisesRegex(ValueError, "score count"):
            trial.oof_head(self.records, self.folds, fitter=fitter, scorer=scorer)

    def test_single_class_fit_failure_is_not_hidden(self):
        def fitter(records, seed=0):
            raise ValueError("training records need both classes")

        with self.assertRaisesRegex(ValueError, "both classes"):
            trial.oof_head(self.records, self.folds, fitter=fitter, scorer=reject_scores)

    def test_incomplete_coverage_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "every row exactly once"):
            trial.oof_head(self.records, self.folds[:-1], fitter=lambda records, seed=0: None)

    def test_thresholds_use_head_oof_not_reference_thresholds(self):
        records = [
            record(chat_id="a", text="10", target="10"),
            record(chat_id="b", text="20", target="NONE"),
            record(chat_id="c", text="30", target="30"),
        ]
        probabilities = [0.9, 0.1, 0.4]
        expected = tune_thresholds(as_best(records, probabilities))
        self.assertEqual(trial.head_thresholds(records, probabilities), expected)


class ScoreVectorTests(unittest.TestCase):
    class Guard(dict):
        def __getitem__(self, key):
            if key == "thresholds":
                raise AssertionError("reference thresholds were read")
            return dict.__getitem__(self, key)

    def test_reference_thresholds_are_never_read(self):
        payload = self.Guard({
            "tune": [0.1], "evaluation": [0.6], "thresholds": {"Goods": 0.9},
        })
        tune, evaluation = trial.load_catboost_scores(payload, 0, 1, 1)
        self.assertEqual(tune, [0.1])
        self.assertEqual(evaluation, [0.6])

    def test_unexpected_keys_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            trial.load_catboost_scores({"tune": [0.1]}, 0, 1, 1)

    def test_score_count_is_checked(self):
        with self.assertRaisesRegex(ValueError, "score count"):
            trial.load_catboost_scores(
                {"tune": [0.1], "evaluation": [0.2], "thresholds": {}}, 0, 2, 1)


class DecisionTests(unittest.TestCase):
    def test_only_best_text_or_none_is_returned(self):
        records = [
            record(chat_id="a", text="100"),
            record(chat_id="b", text="200"),
            record(chat_id="c", text="NONE", target="100"),
        ]
        texts = trial.decision_texts(records, [0.9, 0.1, 0.9], thresholds())
        self.assertEqual(texts, ["100", "NONE", "NONE"])

    def test_ranking_change_is_rejected(self):
        records = [record(text="100"), record(text="200")]
        with patch.object(trial, "predictions", return_value=["200", "NONE"]):
            with self.assertRaisesRegex(ValueError, "changed the best"):
                trial.decision_texts(records, [0.9, 0.0], thresholds())

    def test_length_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "counts differ"):
            trial.decision_texts([record()], [0.5, 0.5], thresholds())

    def test_confusion_counts_follow_metrics(self):
        counts = trial.confusion_counts(category_metrics(0.8))
        self.assertEqual(counts["Goods"], {"T": 1, "P": 1, "C": 1})


class GateTests(unittest.TestCase):
    def control(self, macro=0.8):
        return {
            "name": "v3", "macro_f1": macro, "metrics": category_metrics(macro),
            "records": [
                {"chat_id": "a", "group": "ga", "vertical": "Goods", "target": "100"},
                {"chat_id": "b", "group": "gb", "vertical": "Goods", "target": "NONE"},
            ],
            "texts": ["100", "NONE"],
            "fold_metrics": [category_metrics(macro) for _ in range(5)],
        }

    def run_summary(self, result, low=0.01, deltas=(0.01, 0.01, 0.01, -0.01, -0.01)):
        control = self.control()
        folds = [
            {"metrics": {"macro_f1": 0.8 + delta},
             "control": {"fold_metric": {"macro_f1": 0.8}}}
            for delta in deltas
        ]
        with patch.object(trial, "metrics", return_value=result), patch.object(
                trial, "paired_interval", return_value={"low": low, "high": low + 0.01}):
            return trial.summarize(control["records"], control["texts"], control, folds)

    def test_all_criteria_can_pass(self):
        result = self.run_summary(category_metrics(0.85, 0.85))
        self.assertTrue(result["passed"])
        self.assertEqual(result["winner"], trial.VARIANT)
        self.assertEqual(result["fold_improvements"], 3)
        self.assertTrue(result["gates"]["category_drop"]["passed"])

    def test_low_bound_must_be_positive(self):
        result = self.run_summary(category_metrics(0.85, 0.85), low=0.0)
        self.assertFalse(result["passed"])
        self.assertFalse(result["gates"]["primary_macro_interval"]["passed"])

    def test_macro_delta_must_be_positive(self):
        result = self.run_summary(category_metrics(0.8))
        self.assertFalse(result["passed"])
        self.assertFalse(result["gates"]["primary_macro_interval"]["passed"])

    def test_two_fold_improvements_are_not_enough(self):
        result = self.run_summary(
            category_metrics(0.85, 0.85), deltas=(0.01, 0.01, -0.01, -0.01, -0.01))
        self.assertFalse(result["passed"])
        self.assertFalse(result["gates"]["fold_improvements"]["passed"])

    def test_category_drop_is_rejected(self):
        result = self.run_summary(category_metrics(0.85, 0.77))
        self.assertFalse(result["passed"])
        self.assertFalse(result["gates"]["category_drop"]["passed"])

    def test_pooled_row_order_mismatch_is_rejected(self):
        control = self.control()
        records = [dict(item) for item in control["records"]]
        records[0]["chat_id"] = "b"
        records[1]["chat_id"] = "a"
        with self.assertRaisesRegex(ValueError, "chat_id differs"):
            trial.summarize(records, control["texts"], control, [])


class StateTests(unittest.TestCase):
    def test_state_tamper_is_rejected(self):
        context = {"rows": []}
        reference_plan = {"state": 1}
        with patch.object(trial, "core_cv_state", return_value={"old": 1}), patch.object(
                trial, "source_hashes", return_value={"decision_trial.py": "x"}), patch.object(
                trial, "reference_hashes", return_value={"a": "1"}):
            state = trial.cv_state(context, reference_plan)
            self.assertIn("decision_source_sha256", state)
            trial.check_cv_state(state, context, reference_plan)
        with patch.object(trial, "core_cv_state", return_value={"old": 1}), patch.object(
                trial, "source_hashes", return_value={"decision_trial.py": "x"}), patch.object(
                trial, "reference_hashes", return_value={"a": "2"}):
            with self.assertRaisesRegex(ValueError, "state changed"):
                trial.check_cv_state(state, context, reference_plan)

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

    def test_head_checkpoint_is_exclusive_and_loadable(self):
        model = RejectionModel()
        with torch.no_grad():
            model.linear.weight.copy_(
                torch.linspace(-0.3, 0.3, N_FEATURES).reshape(1, -1))
            model.linear.bias.fill_(0.1)
            model.mean.copy_(torch.linspace(0.0, 1.0, N_FEATURES))
            model.std.copy_(torch.linspace(1.0, 2.0, N_FEATURES))
        sample = record()
        expected = reject_scores(model, [sample])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "inner_0.pt"
            sha = trial.save_head(path, model)
            self.assertEqual(sha, trial.digest(path))
            with self.assertRaises(FileExistsError):
                trial.save_head(path, model)
            restored = RejectionModel()
            restored.load_state_dict(torch.load(path, weights_only=True))
        self.assertTrue(torch.equal(restored.mean, model.mean))
        self.assertTrue(torch.equal(restored.std, model.std))
        self.assertEqual(reject_scores(restored, [sample]), expected)


class ProvenanceTests(unittest.TestCase):
    def test_saved_catboost_model_hash_and_audit_are_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            stack = Path(folder)
            folder_path = stack / "fold_0"
            folder_path.mkdir()
            path = folder_path / "catboost.pkl"
            path.write_bytes(b"model")
            key = "artifacts\\llm_stack\\fold_0\\catboost.pkl"
            audit = {
                "saved_models": {
                    key: {"sha256": trial.digest(path), "tune_and_eval_prediction_exact": True},
                },
                "folds": [
                    {
                        "fold": index, "groups_disjoint": True,
                        "split_and_signatures_match": True, "thresholds_recomputed": True,
                        "all_saved_boosters_reloaded_and_prediction_exact": True,
                        "all_config_records_and_metrics_match": True,
                    }
                    for index in range(5)
                ],
            }
            self.assertEqual(trial.check_model_provenance(0, audit, stack), trial.digest(path))
            audit["saved_models"][key]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "model hash"):
                trial.check_model_provenance(0, audit, stack)

    def test_audit_prediction_flag_is_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            stack = Path(folder)
            (stack / "fold_0").mkdir()
            path = stack / "fold_0" / "catboost.pkl"
            path.write_bytes(b"model")
            audit = {
                "saved_models": {
                    "artifacts\\llm_stack\\fold_0\\catboost.pkl": {
                        "sha256": trial.digest(path),
                        "tune_and_eval_prediction_exact": False,
                    },
                },
                "folds": [
                    {
                        "fold": index, "groups_disjoint": True,
                        "split_and_signatures_match": True, "thresholds_recomputed": True,
                        "all_saved_boosters_reloaded_and_prediction_exact": True,
                        "all_config_records_and_metrics_match": True,
                    }
                    for index in range(5)
                ],
            }
            with self.assertRaisesRegex(ValueError, "prediction audit"):
                trial.check_model_provenance(0, audit, stack)


if __name__ == "__main__":
    unittest.main()
