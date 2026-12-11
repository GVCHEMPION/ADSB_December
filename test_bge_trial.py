import io
import json
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import bge_trial as trial
from llm_stack import LLM_DIM
from refusal import RejectionModel, make_records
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
        rows=rows, candidates=candidates, row_ranges=ranges, marker_fallbacks=0,
        rewrite_metadata=[{"annotation_source": "llm"}] * len(candidates),
        rewrite_summary={"llm": len(rows), "legacy": 0})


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


def fixed_state():
    return {
        "bge_model": {"manifest_sha256": "model-manifest", "weights_sha256": "weights"},
        "bge_smoke": {
            "sha256": "smoke-sha", "passed": True, "protocol": trial.SMOKE_PROTOCOL,
            "selected": {"micro_batch": 4, "accumulation": 8, "effective_batch": 32,
                         "peak_ok": True, "cap_bytes": 13743475916},
        },
        "protocol_doc_sha256": "plan-doc",
    }


def smoke_payload():
    return {
        "protocol": trial.SMOKE_PROTOCOL, "passed": True, "precision": "fp32",
        "gradient_checkpointing": True, "use_reentrant": False,
        "source": {"verified_before": True, "verified_after": True},
        "model": {"manifest_sha256": "model-manifest", "weights_sha256": "weights"},
        "selected": {
            "micro_batch": 4, "accumulation": 8, "effective_batch": 32, "steps": 2,
            "max_memory_allocated": 900, "max_memory_reserved": 950,
            "cap_bytes": 1000, "peak_ok": True,
        },
        "profiles": [{
            "micro_batch": 4, "accumulation": 8, "effective_batch": 32,
            "max_memory_allocated": 900, "max_memory_reserved": 950,
            "cap_bytes": 1000, "peak_ok": True,
        }],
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
    def enter(self, stack, **changes):
        defaults = {
            "chain_cv_state": lambda *args: {"base": 1},
            "source_hashes": lambda: {"bge_encoder.py": "a"},
            "reserve_hashes": lambda: {"reserve_common.py": "b"},
            "chain_final_hashes": lambda: {"chain_final.py": "c"},
            "control_hashes": lambda control: {"plan.json": "m"},
            "model_binding": lambda: {
                "manifest_sha256": "model-manifest", "weights_sha256": "weights"},
            "smoke_binding": lambda model=None: {"sha256": "smoke-sha", "passed": True},
            "protocol_sha": lambda: "plan-doc",
        }
        defaults.update(changes)
        for name, function in defaults.items():
            stack.enter_context(patch.object(trial, name, side_effect=function))

    def test_state_pins_sources_model_smoke_and_protocol(self):
        control = {"bindings": {"plan.json": "model"}}
        with ExitStack() as stack:
            self.enter(stack)
            state = trial.cv_state({}, {}, control)
            self.assertEqual(state["base"], 1)
            self.assertEqual(state["bge_source_sha256"], {"bge_encoder.py": "a"})
            self.assertEqual(state["control_bindings"], {"plan.json": "m"})
            self.assertEqual(state["bge_model"]["weights_sha256"], "weights")
            self.assertEqual(state["bge_smoke"]["sha256"], "smoke-sha")
            self.assertEqual(state["protocol_doc_sha256"], "plan-doc")
            self.assertEqual(state["bge_settings"], trial.SETTINGS)
            trial.check_cv_state(state, {}, {}, control)

    def test_changed_source_model_smoke_control_or_protocol_fails(self):
        control = {"bindings": {"plan.json": "model"}}
        changes = (
            ("source_hashes", {"bge_encoder.py": "changed"}),
            ("model_binding", {"manifest_sha256": "changed", "weights_sha256": "changed"}),
            ("smoke_binding", {"sha256": "changed", "passed": True}),
            ("control_hashes", {"plan.json": "changed"}),
            ("protocol_sha", "changed"),
        )
        for name, changed in changes:
            with self.subTest(name=name), ExitStack() as stack:
                self.enter(stack)
                state = trial.cv_state({}, {}, control)
                stack.enter_context(patch.object(trial, name, return_value=changed))
                with self.assertRaises(ValueError):
                    trial.check_cv_state(state, {}, {}, control)


    def test_state_reuses_one_model_binding_for_smoke(self):
        seen = []

        def smoke(model=None):
            seen.append(model)
            return {"sha256": "smoke-sha", "passed": True}

        with ExitStack() as stack:
            self.enter(stack, smoke_binding=smoke)
            state = trial.cv_state({}, {}, {"bindings": {}})
        self.assertEqual(state["bge_model"], {
            "manifest_sha256": "model-manifest", "weights_sha256": "weights"})
        self.assertEqual(seen, [{
            "manifest_sha256": "model-manifest", "weights_sha256": "weights"}])


class SourceBindingTests(unittest.TestCase):
    def test_source_tuple_covers_every_live_bge_helper(self):
        expected = {
            "bge_encoder.py", "test_bge_encoder.py", "bge_trial.py", "test_bge_trial.py",
            "bge_smoke.py", "test_bge_smoke.py", "bge_setup.py", "test_bge_setup.py",
        }
        self.assertTrue(expected <= set(trial.BGE_SOURCES))
        with patch.object(trial, "digest", side_effect=lambda path: f"digest:{path}"):
            hashes = trial.source_hashes()
        self.assertEqual(set(hashes), set(trial.BGE_SOURCES))
        self.assertEqual(hashes["bge_smoke.py"], "digest:bge_smoke.py")
        self.assertEqual(hashes["test_bge_setup.py"], "digest:test_bge_setup.py")


class SmokeBindingTests(unittest.TestCase):
    def binding(self, payload, model=None):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "smoke.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with patch.object(trial, "SMOKE", path):
                return trial.smoke_binding(model)

    def test_genuine_current_payload_passes(self):
        binding = self.binding(smoke_payload(), {
            "manifest_sha256": "model-manifest", "weights_sha256": "weights"})
        self.assertTrue(binding["passed"])
        self.assertIs(binding["use_reentrant"], False)
        self.assertEqual(binding["selected"]["steps"], 2)

    def test_tampered_model_hash_or_reentrancy_rejects(self):
        model = {"manifest_sha256": "model-manifest", "weights_sha256": "weights"}
        tampered = smoke_payload()
        tampered["model"]["weights_sha256"] = "other"
        with self.assertRaises(ValueError):
            self.binding(tampered, model)
        reentrant = smoke_payload()
        reentrant["use_reentrant"] = True
        with self.assertRaises(ValueError):
            self.binding(reentrant, model)

    def test_unverified_weights_or_excess_peak_rejects(self):
        model = {"manifest_sha256": "model-manifest", "weights_sha256": "weights"}
        unverified = smoke_payload()
        unverified["source"]["verified_after"] = False
        with self.assertRaises(ValueError):
            self.binding(unverified, model)
        excess = smoke_payload()
        excess["selected"]["max_memory_reserved"] = 1001
        with self.assertRaises(ValueError):
            self.binding(excess, model)


class PlanTests(unittest.TestCase):
    def test_plan_pins_the_fixed_protocol_and_usage_budget(self):
        plan = trial.build_plan(
            {"cleaning": {"rows": 10}}, control_payload(), fixed_state(), 42)
        self.assertEqual(tuple(plan), trial.PLAN_KEYS)
        self.assertEqual(plan["protocol"], trial.PROTOCOL)
        self.assertEqual(plan["phase"], "cv_plan")
        self.assertEqual(plan["outer_split"], "round2.outer_split")
        self.assertEqual(plan["folds"], 5)
        settings = plan["encoder"]["settings"]
        self.assertEqual(settings, {
            "epochs": 3, "max_length": 256, "micro_batch": 4, "effective_batch": 32,
            "encoder_lr": 2e-5, "head_lr": 3e-4, "weight_decay": 0.01, "clip_norm": 1.0,
            "seed": 2841, "predict_batch": 4, "checkpointing": True, "precision": "fp32",
        })
        self.assertEqual(plan["loss"]["name"], "candidate_bce")
        self.assertEqual(plan["chain"]["models_per_outer"],
                         {"encoder": 1, "cb": 10, "head": 4})
        self.assertEqual(plan["features"]["width"], 131)
        self.assertEqual(plan["smoke"]["sha256"], "smoke-sha")
        self.assertIn("fit-only", plan["chain"]["thresholds"])
        self.assertEqual(plan["annotations"]["rows"], 42)


class InventoryTests(unittest.TestCase):
    def populate(self, folder):
        body = folder / "body"
        body.mkdir(parents=True)
        (folder / "ranker.pt").write_bytes(b"")
        for index in range(3):
            (body / f"inner_{index}.pkl").write_bytes(b"")
        (body / "full.pkl").write_bytes(b"")
        for index in range(3):
            head = folder / f"head_{index}"
            head.mkdir()
            (head / "head.pt").write_bytes(b"")
            for number in range(2):
                (head / f"cb_{number}.pkl").write_bytes(b"")
        (folder / "full.pt").write_bytes(b"")

    def test_five_fold_inventory_is_seventy_five_models(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            entries = []
            for fold in range(5):
                target = root / f"fold_{fold}"
                self.populate(target)
                self.assertEqual(trial.check_inventory(target), trial.EXPECTED_INVENTORY)
                entries.append({"inventory": trial.inventory(target)})
            self.assertEqual(trial.inventory_total(entries), {
                "encoder": 5, "cb": 50, "heads": 20, "total": 75})

    def test_extra_or_missing_model_breaks_the_inventory(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "fold_0"
            self.populate(target)
            trial.check_inventory(target)
            (target / "body" / "inner_3.pkl").write_bytes(b"")
            with self.assertRaises(ValueError):
                trial.check_inventory(target)


class CheckpointTests(unittest.TestCase):
    def test_encoder_checkpoint_is_cpu_only_and_replays_with_weights_only(self):
        parts = fake_parts()
        calibration = fake_encoded(parts["calibration"])
        evaluation = fake_encoded(parts["evaluation"])
        fit = fake_encoded(parts["fit"])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checksum = trial.save_encoder(
                root, nn.Linear(2, 1), [{"epoch": 1, "loss": 0.5}], fit,
                calibration, evaluation, [0.4] * len(calibration.candidates),
                [0.6] * len(evaluation.candidates),
                np.zeros((len(calibration.candidates), LLM_DIM)),
                np.zeros((len(evaluation.candidates), LLM_DIM)))
            self.assertEqual(len(checksum), 64)
            payload = torch.load(root / "ranker.pt", weights_only=True)
            self.assertEqual(payload["settings"], trial.SETTINGS)
            self.assertTrue(all(value.device.type == "cpu"
                                for value in payload["state_dict"].values()))
            replay = nn.Linear(2, 1)
            replay.load_state_dict(payload["state_dict"])
            with torch.no_grad():
                self.assertEqual(replay(torch.zeros(1, 2)).shape, (1, 1))
            for name in ("training.json", "fit.json", "calibration.json", "evaluation.json"):
                self.assertTrue((root / name).is_file(), name)
            binding = trial.read_json(root / "fit.json")
            self.assertEqual(binding["rows"], [item["chat_id"] for item in parts["fit"]])


class ReportTests(unittest.TestCase):
    def report(self, passed):
        parts = fake_parts()
        evaluation = fake_encoded(parts["evaluation"])
        records = make_records(evaluation, [0.5] * len(evaluation.candidates))
        texts = [record["text"] for record in records]
        summary = {
            "passed": passed, "winner": trial.VARIANT if passed else None, "gates": {},
            "metrics": metrics(records, texts), "interval": {"low": 0.1, "high": 0.2},
            "fold_improvements": 4, "category_deltas": {},
        }
        folds = [{"inventory": dict(trial.EXPECTED_INVENTORY)} for _ in range(5)]
        return trial.build_report(0.0, folds, summary, control_payload(), {"s": 1})

    def test_scientific_rejection_is_complete_valid_and_exits_zero(self):
        report = self.report(False)
        self.assertEqual(tuple(report), trial.REPORT_KEYS)
        self.assertTrue(report["complete"])
        self.assertFalse(report["passed"])
        self.assertIsNone(report["winner"])
        self.assertEqual(report["model_inventory"], {
            "encoder": 5, "cb": 50, "heads": 20, "total": 75})
        self.assertEqual(list(report["metric_line"]), ["macro_f1", *VERTICALS])
        self.assertEqual(list(report["control"]["metric_line"]), ["macro_f1", *VERTICALS])
        with patch.object(trial, "cv", return_value=report):
            self.assertEqual(trial.main(["--output", "unused"]), 0)

    def test_there_is_no_validation_or_final_command(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            trial.main(["--validate"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            trial.main(["final"])
        self.assertFalse(hasattr(trial, "validate"))
        self.assertFalse(hasattr(trial, "final_fit"))


class PipelineTests(unittest.TestCase):
    def test_run_fold_keeps_fit_rows_and_writes_audit_artifacts(self):
        parts = fake_parts()
        capture = {"fit": None, "seed": None, "device": None, "align": [],
                   "matrix_llm": []}
        thresholds = {vertical: 0.5 for vertical in VERTICALS}

        def train(fit_rows, annotations, seed, device):
            capture["fit"] = [item["chat_id"] for item in fit_rows]
            capture["seed"] = seed
            capture["device"] = device
            return object(), nn.Linear(2, 1), fake_encoded(fit_rows), [{"epoch": 1}]

        def checked(fold, calibration, evaluation, cached, payload):
            return {
                "calibration_base": [0.1] * len(calibration.candidates),
                "calibration_legacy": [0.2] * len(calibration.candidates),
                "evaluation_base": [0.1] * len(evaluation.candidates),
                "evaluation_legacy": [0.2] * len(evaluation.candidates),
            }

        def align(encoded, tokenized):
            capture["align"].append(
                (len(encoded.candidates), len(tokenized.candidates)))

        def matrix(data, base, legacy, llm, annotations):
            capture["matrix_llm"].append(list(llm))
            return np.zeros((len(data.candidates), LLM_DIM))

        def body_oof(calibration, features, holdouts):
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

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        folder = temporary.name
        with ExitStack() as stack:
            root = Path(folder) / "cv"
            root.mkdir()
            stack.enter_context(patch.object(
                trial, "require_cuda", return_value=torch.device("cpu")))
            stack.enter_context(patch.object(trial, "outer_split", return_value=parts))
            stack.enter_context(patch.object(trial, "assert_partition"))
            stack.enter_context(patch.object(trial, "verify_spans"))
            stack.enter_context(patch.object(trial, "Encoded", side_effect=fake_encoded))
            stack.enter_context(patch.object(trial, "train_bge_encoder", side_effect=train))
            stack.enter_context(patch.object(
                trial, "LLMRewriteTokenized",
                side_effect=lambda rows, tokenizer, annotations, max_length, suffix_budget:
                fake_encoded(rows)))
            stack.enter_context(patch.object(trial, "check_alignment", side_effect=align))
            stack.enter_context(patch.object(trial, "validate_encoder_cache"))
            stack.enter_context(patch.object(trial, "checked_scores", side_effect=checked))
            stack.enter_context(patch.object(
                trial, "encoder_predict",
                side_effect=lambda model, data, device: [0.4] * len(data.candidates)))
            stack.enter_context(patch.object(
                trial, "extended_matrix", side_effect=matrix))
            stack.enter_context(patch.object(
                trial, "chain_final", SimpleNamespace(body_oof=body_oof)))
            stack.enter_context(patch.object(
                trial, "chain", SimpleNamespace(chain_fold=chain_fold)))
            stack.enter_context(patch.object(trial, "fit_predict", side_effect=fit_full))
            stack.enter_context(patch.object(
                trial, "score_estimator",
                side_effect=lambda estimator, features: [0.5] * len(features)))
            stack.enter_context(patch.object(
                trial, "reject_scores",
                side_effect=lambda model, records: [0.5] * len(records)))
            stack.enter_context(patch.object(
                trial, "decision_texts",
                side_effect=lambda records, scores, values: [
                    "NONE" if item["chat_id"] == "eNONE" else item["text"]
                    for item in records]))
            entry, records, texts = trial.run_fold(
                {"rows": parts["fit"] + parts["calibration"] + parts["evaluation"],
                 "cache": {0: {}}},
                {}, {}, 0, root, control_payload())

        fold = root / "fold_0"
        for name in ("ranker.pt", "training.json", "fit.json", "calibration.json",
                     "evaluation.json", "body/inner.json", "body/full.pkl",
                     "head_0/head.pt", "head_1/head.pt", "head_2/head.pt", "full.pt",
                     "chain_oof.json", "decision.json", "fold.json"):
            self.assertTrue((fold / name).exists(), name)
        self.assertEqual(capture["fit"], [item["chat_id"] for item in parts["fit"]])
        self.assertEqual(capture["seed"], 2841)
        self.assertEqual(capture["device"].type, "cpu")
        self.assertEqual(capture["align"], [(4, 4), (5, 5)])
        self.assertFalse({item["chat_id"] for item in parts["evaluation"]}
                         & set(capture["fit"]))
        self.assertEqual(entry["inventory"], trial.EXPECTED_INVENTORY)
        self.assertEqual(entry["matrix"]["width"], 131)
        self.assertEqual(list(entry["metric_line"]), ["macro_f1", *VERTICALS])
        self.assertEqual(entry["encoder"]["loss"], "candidate_bce")
        self.assertEqual(entry["encoder"]["settings"], trial.SETTINGS)
        self.assertEqual(capture["matrix_llm"], [[0.4] * 4, [0.4] * 5])
        decision = trial.read_json(fold / "decision.json")
        self.assertEqual(decision["records"][0]["target"], "5")
        self.assertEqual(decision["predictions"][0], "5")
        payload = torch.load(fold / "ranker.pt", weights_only=True)
        self.assertTrue(all(value.device.type == "cpu"
                            for value in payload["state_dict"].values()))
        replay = nn.Linear(2, 1)
        replay.load_state_dict(payload["state_dict"])
        replay(torch.zeros(1, 2))


class SourceDigestGuardTests(unittest.TestCase):
    def test_control_binding_digest_matches_a_real_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plan.json"
            path.write_text("{}", encoding="utf-8")
            self.assertEqual(file_digest(path), trial.digest(path))


if __name__ == "__main__":
    unittest.main()
