import inspect
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import robust_threshold_trial as trial
from baseline import VERTICALS, Encoded, tune_thresholds
from decision_trial import save_head
from refusal import RejectionModel, _features, make_records
from round2 import digest


def make_data(specs):
    rows = []
    for spec in specs:
        rows.append({
            "chat_id": spec["chat_id"], "group": spec.get("group", spec["chat_id"]),
            "vertical": spec.get("vertical", "Goods"), "target": spec.get("target", "NONE"),
            "messages": [{"side": False, "text": text} for text in spec["messages"]],
        })
    return Encoded(rows)


def sample():
    specs = []
    scores = []
    for index in range(8):
        vertical = VERTICALS[index % len(VERTICALS)]
        text = str(100 + index * 10)
        specs.append({
            "chat_id": f"c{index}", "group": f"g{index // 2}", "vertical": vertical,
            "target": text if index % 2 == 0 else "NONE", "messages": [text],
        })
        scores.append(0.9 - index * 0.05)
    data = make_data(specs)
    return data, make_records(data, scores), scores


def category_metrics(macro, value=0.8):
    result = {vertical: {"f1": value, "T": 1, "P": 1, "C": 1} for vertical in VERTICALS}
    result["macro_f1"] = macro
    return result


def fake_control():
    return {
        "name": "frozen_v4_chain", "macro_f1": trial.ht.CONTROL_MACRO,
        "metrics": category_metrics(trial.ht.CONTROL_MACRO),
        "fold_metrics": [category_metrics(0.8) for _ in range(5)],
        "report_sha256": "abc",
    }


def fitted_head(records):
    training = [record for record in records if record["text"] != "NONE"]
    features = torch.tensor([_features(record) for record in training], dtype=torch.float32)
    model = RejectionModel()
    model.mean.copy_(features.mean(dim=0))
    std = features.std(dim=0, unbiased=False)
    model.std.copy_(torch.where(std < 1e-6, torch.ones_like(std), std))
    return model


def fake_fold_data():
    calibration = make_data([
        {"chat_id": "a", "group": "g1", "vertical": "Goods", "target": "500",
         "messages": ["500"]},
        {"chat_id": "b", "group": "g1", "vertical": "Goods", "target": "NONE",
         "messages": ["700"]},
        {"chat_id": "c", "group": "g2", "vertical": "Transport", "target": "NONE",
         "messages": ["800"]},
        {"chat_id": "d", "group": "g3", "vertical": "Realty", "target": "999",
         "messages": ["300"]},
        {"chat_id": "e", "group": "g4", "vertical": "Services", "target": "NONE",
         "messages": ["900"]},
    ])
    frame = make_records(calibration, [0.9, 0.8, 0.7, 0.6, 0.5])
    evaluation = make_data([
        {"chat_id": "x", "group": "g9", "vertical": "Goods", "target": "500",
         "messages": ["500"]},
        {"chat_id": "y", "group": "g9", "vertical": "Services", "target": "NONE",
         "messages": ["200"]},
    ])
    evaluation_records = make_records(evaluation, [0.95, 0.2])
    return {
        "rows": {"fit": 1, "calibration": 5, "evaluation": 2},
        "groups": {"fit": 1, "calibration": 4, "evaluation": 1},
        "evaluation": evaluation, "frame": frame,
        "row_probabilities": [0.9, 0.8, 0.7, 0.6, 0.5],
        "old_thresholds": dict.fromkeys(VERTICALS, 0.5),
        "evaluation_records": evaluation_records,
        "evaluation_probabilities": [0.95, 0.2],
        "source": {"chain_folder": "artifacts/chain_crossfit/cv/fold_0",
                   "body_models": 10, "head_models": 4},
    }


class ConstantTests(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(trial.PROTOCOL, "robust-threshold-cv-v1")
        self.assertEqual(trial.VARIANT, "catboost_chain_robust_thresholds")
        self.assertEqual(trial.B, 200)
        self.assertEqual(trial.SEED, 731)
        self.assertEqual(trial.FALLBACK, 1.1)
        self.assertEqual(trial.ht.CONTROL_MACRO, 0.8442515837449429)
        self.assertEqual(trial.SOURCES, (
            "robust_threshold_trial.py", "test_robust_threshold_trial.py"))

    def test_bootstrap_has_no_evaluation_input(self):
        parameters = list(inspect.signature(trial.bootstrap_thresholds).parameters)
        self.assertEqual(parameters, ["frame_records", "row_probabilities", "repetitions", "seed"])
        self.assertNotIn("evaluation", " ".join(parameters))

    def test_source_hashes_bind_both_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in trial.SOURCES:
                (root / name).write_bytes(name.encode("utf-8"))
            hashes = trial.source_hashes(root)
            self.assertEqual(set(hashes), set(trial.SOURCES))
            (root / "robust_threshold_trial.py").write_bytes(b"changed")
            self.assertNotEqual(hashes["robust_threshold_trial.py"],
                                trial.source_hashes(root)["robust_threshold_trial.py"])

    def test_state_and_plan_bind_configuration(self):
        with patch.object(trial.ht, "cv_state", return_value={"base": 1}), patch.object(
                trial, "source_hashes", return_value={"robust_threshold_trial.py": "s"}):
            state = trial.cv_state({}, {})
        self.assertEqual(state, {
            "base": 1, "robust_source_sha256": {"robust_threshold_trial.py": "s"}})
        control = fake_control()
        with patch.object(trial.ht, "environment_versions", return_value={"torch": "cpu"}):
            plan = trial.build_plan({"cleaning": {"rows": 1}}, control, state, 10)
        self.assertEqual(tuple(plan), trial.PLAN_KEYS)
        self.assertEqual(plan["bootstrap"], 200)
        self.assertEqual(plan["seed"], 731)
        self.assertEqual(plan["algorithm"]["fallback"], 1.1)
        self.assertIn("median", plan["algorithm"]["final"])
        self.assertFalse(plan["algorithm"]["evaluation_rows_used_for_thresholds"])
        self.assertEqual(plan["replay"]["a_body_models"], 20)
        self.assertEqual(plan["replay"]["chain_body_models"], 30)
        self.assertEqual(plan["replay"]["head_models"], 20)
        self.assertEqual(plan["replay"]["new_models"], 0)
        self.assertEqual(plan["replay"]["a_body_models"]
                         + plan["replay"]["chain_body_models"], 50)
        self.assertEqual(plan["algorithm"]["fold_seed"], "seed + outer fold index")
        self.assertEqual(plan["control"]["macro_f1"], trial.ht.CONTROL_MACRO)
        self.assertIn(str(trial.ht.CONTROL_MACRO), plan["gate"]["primary"])

    def test_report_schema(self):
        summary = {
            "passed": False, "winner": None, "gates": {},
            "metrics": category_metrics(0.7), "interval": {},
            "fold_improvements": 0, "category_deltas": {},
        }
        with patch.object(trial.ht, "merge_service_counts", return_value={"rows": 1}), \
                patch.object(trial.ht, "digest_map", return_value="state"):
            report = trial.build_report(
                0.0, [{"services_errors": {"rows": 1}}], summary, fake_control(), {"s": 1})
        self.assertEqual(tuple(report), trial.REPORT_KEYS)
        self.assertTrue(report["complete"])
        self.assertEqual(report["metric_line"]["macro_f1"], 0.7)
        self.assertEqual(report["services_errors"], {"rows": 1})
        self.assertEqual(report["limitations"], list(trial.LIMITATIONS))


class BootstrapTests(unittest.TestCase):
    def test_deterministic_two_hundred_replicates(self):
        _, frame, probabilities = sample()
        first = trial.bootstrap_thresholds(frame, probabilities)
        second = trial.bootstrap_thresholds(frame, probabilities)
        other = trial.bootstrap_thresholds(frame, probabilities, seed=732)
        self.assertEqual(len(first), 200)
        self.assertEqual(first, second)
        self.assertNotEqual(first, other)

    def test_whole_groups_members_and_duplicates(self):
        _, frame, _ = sample()
        index = trial.group_index(frame)
        groups = sorted(index)
        draws = trial.group_draws(groups, 200, trial.SEED)
        self.assertTrue(any(len(draw) != len(set(draw)) for draw in draws))
        for draw in draws:
            positions = [position for group in draw for position in index[group]]
            self.assertEqual(len(positions), sum(len(index[group]) for group in draw))
            for group in set(draw):
                actual = [position for position in positions if frame[position]["group"] == group]
                self.assertEqual(actual, index[group] * draw.count(group))

    def test_median_even_and_final(self):
        self.assertEqual(trial.median([4, 1, 3]), 3)
        self.assertEqual(trial.median([1, 2, 3, 4]), 2.5)
        replicates = [dict.fromkeys(VERTICALS, value / 10.0) for value in range(200)]
        final = trial.final_thresholds(replicates)
        self.assertEqual(final["Goods"], 9.95)
        self.assertEqual(set(final), set(VERTICALS))

    def test_replicates_keep_baseline_f1_and_ties(self):
        _, frame, probabilities = sample()
        captured = []

        def capture(best):
            captured.append(best)
            return tune_thresholds(best)

        with patch.object(trial, "tune_thresholds", side_effect=capture):
            result = trial.bootstrap_thresholds(
                frame, probabilities, repetitions=4, seed=731)
        self.assertEqual(len(captured), 4)
        self.assertEqual([tune_thresholds(best) for best in captured], result)
        tied = [best for best in captured if len({item[1] for item in best}) < len(best)]
        self.assertTrue(tied)
        for best, thresholds in zip(captured, result):
            self.assertEqual(tune_thresholds(best), thresholds)

    def test_missing_and_empty_categories_keep_frame_and_fallback(self):
        frame = make_records(make_data([
            {"chat_id": "1", "group": "g1", "vertical": "Goods", "target": "500",
             "messages": ["500"]},
            {"chat_id": "2", "group": "g2", "vertical": "Transport", "target": "NONE",
             "messages": ["700"]},
            {"chat_id": "3", "group": "g3", "vertical": "Realty", "target": "999",
             "messages": ["300"]},
        ]), [0.9, 0.4, 0.2])
        original = json.loads(json.dumps(frame))
        result = trial.bootstrap_thresholds(frame, [0.9, 0.4, 0.2], repetitions=3)
        self.assertEqual(frame, original)
        self.assertEqual(len(result), 3)
        for thresholds in result:
            self.assertEqual(set(thresholds), set(VERTICALS))
            self.assertEqual(thresholds["Transport"], 1.1)
            self.assertEqual(thresholds["Realty"], 1.1)
            self.assertEqual(thresholds["Services"], 1.1)


class ReplayGuardTests(unittest.TestCase):
    def test_replayed_oof_requires_exact_old_vector(self):
        parts = [
            {"rows": [0, 2], "probabilities": [0.1, 0.3]},
            {"rows": [1], "probabilities": [0.2]},
        ]
        self.assertEqual(trial.replayed_oof(parts, 3, [0.1, 0.2, 0.3]),
                         [0.1, 0.2, 0.3])
        with self.assertRaises(ValueError):
            trial.replayed_oof(parts, 3, [0.1, 0.2, 0.9])
        with self.assertRaises(ValueError):
            trial.replayed_oof(parts[:1], 3, [0.1, 0.2, 0.3])

    def test_reloaded_head_digest_and_buffers(self):
        data, records, _ = sample()
        head = fitted_head(records)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "head.pt"
            saved = save_head(path, head)
            loaded = trial.load_reference_head(path, saved, records)
            self.assertTrue(torch.equal(loaded.mean, head.mean))
            self.assertTrue(torch.equal(loaded.std, head.std))
            with self.assertRaises(ValueError):
                trial.load_reference_head(path, "0" * 64, records)
            state = torch.load(path, map_location="cpu", weights_only=True)
            state["mean"][0] += 1.0
            torch.save(state, path)
            with self.assertRaises(ValueError):
                trial.load_reference_head(path, digest(path), records)

    def test_tampered_body_model_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cb_0.pkl"
            path.write_bytes(pickle.dumps({"weight": 1}))
            self.assertEqual(trial.ht.verified_model(path, digest(path)), {"weight": 1})
            with self.assertRaises(ValueError):
                trial.ht.verified_model(path, "0" * 64)


class SaveAndGuardTests(unittest.TestCase):
    def build_fold(self, folder):
        root = Path(folder) / "cv"
        control = fake_control()
        patches = [
            patch.object(trial.ht, "service_counts", wraps=trial.ht.service_counts),
            patch("refusal.fit_rejector", side_effect=AssertionError("fit called")),
            patch("boosting_trial.fit_predict", side_effect=AssertionError("fit called")),
            patch("boosting_trial.train_fold", side_effect=AssertionError("fit called")),
            patch("semantic_head.fit_semantic_rejector",
                  side_effect=AssertionError("fit called")),
            patch("encoder.predict_scores", side_effect=AssertionError("encoder called")),
            patch("encoder.load_components", side_effect=AssertionError("encoder called")),
            patch("encoder_trial.train_ranker", side_effect=AssertionError("encoder called")),
        ]
        with patches[0], patches[1], patches[2], patches[3], patches[4], \
                patches[5], patches[6], patches[7]:
            entry, texts = trial.run_fold(root, 0, fake_fold_data(), control)
        return root / "fold_0", entry, texts

    def test_real_save_path_keeps_frame_and_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            out, entry, texts = self.build_fold(folder)
            data = fake_fold_data()
            for name in ("calibration.json", "thresholds.json", "evaluation.json", "fold.json"):
                self.assertTrue((out / name).exists())
            thresholds = json.loads((out / "thresholds.json").read_text(encoding="utf-8"))
            self.assertEqual(thresholds["seed"], 731)
            self.assertEqual(thresholds["repetitions"], 200)
            self.assertEqual(len(thresholds["thresholds"]), 200)
            self.assertEqual(thresholds["fallback"], 1.1)
            self.assertEqual(thresholds["group_count"], 4)
            self.assertEqual(thresholds["groups_sha256"], trial.hash_payload(sorted({"g1", "g2", "g3", "g4"})))
            self.assertEqual(thresholds["frame_sha256"], trial.hash_payload(data["frame"]))
            self.assertEqual(thresholds["final"], entry["thresholds"])
            calibration = json.loads((out / "calibration.json").read_text(encoding="utf-8"))
            self.assertEqual(calibration["frame"], data["frame"])
            self.assertEqual(calibration["row_probabilities"], data["row_probabilities"])
            evaluation = json.loads((out / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual([r["text"] for r in evaluation["records"]],
                             [r["text"] for r in data["evaluation_records"]])
            for record, text in zip(evaluation["records"], texts):
                self.assertIn(text, (record["text"], "NONE"))
            self.assertEqual(evaluation["thresholds"], entry["thresholds"])
            self.assertEqual(evaluation["predictions"], texts)
            self.assertEqual(entry["hashes"]["thresholds_sha256"],
                             digest(out / "thresholds.json"))
            self.assertEqual(entry["source"]["chain_folder"],
                             "artifacts/chain_crossfit/cv/fold_0")
            self.assertEqual(entry["source"]["body_models"], 10)
            self.assertEqual(entry["source"]["head_models"], 4)
            self.assertEqual(entry["replay"], {
                "body_models": 10, "head_models": 4, "new_models": 0})
            self.assertEqual(entry["metric_line"]["macro_f1"],
                             entry["metrics"]["macro_f1"])
            self.assertEqual(entry["control"]["delta"],
                             entry["metrics"]["macro_f1"] - 0.8)

    def test_fold_seed_is_seed_plus_fold(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "cv"
            calls = []
            real = trial.bootstrap_thresholds

            def capture(frame, probabilities, repetitions=trial.B, seed=trial.SEED):
                calls.append({"seed": seed, "repetitions": repetitions})
                return real(frame, probabilities, repetitions, seed)

            with patch.object(trial, "bootstrap_thresholds", side_effect=capture):
                entry, _ = trial.run_fold(root, 3, fake_fold_data(), fake_control())
            self.assertEqual(calls, [{"seed": 734, "repetitions": 200}])
            metadata = json.loads(
                (root / "fold_3" / "thresholds.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["seed"], 734)
            self.assertEqual(len(metadata["thresholds"]), 200)
            self.assertEqual(metadata["thresholds"], trial.bootstrap_thresholds(
                fake_fold_data()["frame"], fake_fold_data()["row_probabilities"],
                seed=734))
            self.assertEqual(entry["thresholds"], metadata["final"])

    def test_cv_sets_four_threads_after_guard(self):
        with patch.object(trial, "check_cpu_only") as guard, patch.object(
                trial, "prepare_cv"), patch.object(
                trial.torch, "set_num_threads") as threads, patch.object(
                trial, "load_context", side_effect=RuntimeError("stop")):
            with self.assertRaises(RuntimeError):
                trial.cv(Path("unused"))
        guard.assert_called_once()
        threads.assert_called_once_with(4)

    def test_cpu_guard_runs_before_prepare(self):
        with patch.object(torch.cuda, "is_available", return_value=True):
            with self.assertRaises(RuntimeError):
                trial.check_cpu_only()
        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
                trial, "prepare_cv") as prepare:
            with self.assertRaises(RuntimeError):
                trial.cv(Path("unused"))
            prepare.assert_not_called()
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertIsNone(trial.check_cpu_only())


if __name__ == "__main__":
    unittest.main()
