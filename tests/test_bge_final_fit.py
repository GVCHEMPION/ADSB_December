import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import bge_encoder
import bge_final_fit as final
import bge_trial
import chain_crossfit
import chain_final
import llm_stack
import encoder
from baseline import VERTICALS
from refusal import RejectionModel


class TinyEncoder(torch.nn.Module):
    def __init__(self, vocab=8, hidden=3):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden)
        self.embedding = torch.nn.Embedding(vocab, hidden)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def tiny_model(seed=0):
    torch.manual_seed(seed)
    return encoder.PriceModel(TinyEncoder(), 1)


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload), encoding="utf-8")


def cv_bundle(directory, state):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    plan = {"protocol": bge_trial.PROTOCOL, "phase": "cv_plan", "state": state}
    write_json(directory / "plan.json", plan)
    report = {
        "state_sha256": final.digest_map(state), "variant": bge_trial.VARIANT,
        "passed": True, "model_inventory": dict(final.CV_INVENTORY),
    }
    write_json(directory / "report.json", report)
    audit = {
        "protocol": bge_trial.PROTOCOL, "phase": "independent_audit",
        "verified": True, "passed": True, "encoder_tolerance": 1e-6,
        "evidence": {
            "plan_sha256": final.digest(directory / "plan.json"),
            "report_sha256": final.digest(directory / "report.json"),
            "state_sha256": report["state_sha256"], "models_checked": 75,
            "encoder_max_abs": 0.0,
        },
    }
    write_json(directory / "audit.json", audit)
    return plan, report, audit


class ConstantTests(unittest.TestCase):
    def test_settings_inventory_and_protocol_are_frozen(self):
        self.assertEqual(final.SETTINGS, dict(bge_encoder.SETTINGS))
        self.assertEqual(final.SETTINGS, dict(bge_trial.SETTINGS))
        self.assertEqual(final.MODEL_FILES, chain_final.MODEL_FILES)
        self.assertEqual(len(final.MODEL_FILES), 14)
        self.assertEqual(len(final.ENCODER_FILES), 4)
        self.assertEqual(final.INVENTORY, {"encoder": 1, "cb": 10, "heads": 4, "total": 15})
        self.assertEqual(final.CV_INVENTORY,
                         {"encoder": 5, "cb": 50, "heads": 20, "total": 75})
        self.assertEqual(final.CV_MODELS, 75)
        self.assertEqual(llm_stack.LLM_DIM, 131)
        self.assertEqual(final.PROTOCOL, "bge-m3-final-v1")
        self.assertEqual(final.VARIANT, "bge_m3_final")
        self.assertEqual(len(final.FIT_FILES), 22)
        final.require_settings()

    def test_changed_settings_are_rejected(self):
        changed = dict(final.SETTINGS)
        changed["epochs"] = 4
        with patch.object(final, "SETTINGS", changed):
            with self.assertRaisesRegex(ValueError, "settings differ"):
                final.require_settings()


class BindingTests(unittest.TestCase):
    def test_source_hashes_bind_all_four_new_modules(self):
        with patch.object(final, "digest", side_effect=lambda path: f"sha:{path}"):
            hashes = final.source_hashes()
        self.assertEqual(set(hashes), {
            "bge_final_fit.py", "test_bge_final_fit.py", "bge_final.py", "test_bge_final.py"})
        self.assertEqual(hashes["bge_final.py"], "sha:bge_final.py")
        self.assertEqual(hashes["test_bge_final.py"], "sha:test_bge_final.py")

    def test_v4_control_binds_old_val_and_submission(self):
        with patch.object(final, "digest", side_effect=lambda path: f"sha:{path}"):
            hashes = final.v4_control_hashes()
        self.assertEqual(set(hashes), {
            "artifacts/chain_final/val_report.json",
            "artifacts/submission_v4_candidate/answer.csv",
            "artifacts/submission_v4_candidate/audit.json",
        })


class CvBindingTests(unittest.TestCase):
    def test_cv_audit_and_inventory_are_required(self):
        state = {"s": 1}
        with tempfile.TemporaryDirectory() as folder:
            reference = Path(folder) / "llm_cv"
            reference.mkdir()
            write_json(reference / "plan.json", {})
            cv_bundle(folder, state)
            with patch.object(final, "BGE_CV", Path(folder)), patch.object(
                    final.chain_final, "LLM_CV", reference), patch.object(
                    final, "load_control", return_value=object()), patch.object(
                    final.bge_trial, "cv_state", return_value=state):
                binding = final.require_bge_cv({})
                self.assertEqual(binding["state_sha256"], final.digest_map(state))

                audit = json.loads((Path(folder) / "audit.json").read_text(encoding="utf-8"))
                audit["verified"] = False
                write_json(Path(folder) / "audit.json", audit)
                with self.assertRaisesRegex(ValueError, "audit"):
                    final.require_bge_cv({})

            cv_bundle(folder, state)
            audit_path = Path(folder) / "audit.json"
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            audit["evidence"]["models_checked"] = 74
            write_json(audit_path, audit)
            with patch.object(final, "BGE_CV", Path(folder)), patch.object(
                    final.chain_final, "LLM_CV", reference), patch.object(
                    final, "load_control", return_value=object()), patch.object(
                    final.bge_trial, "cv_state", return_value=state):
                with self.assertRaisesRegex(ValueError, "model count"):
                    final.require_bge_cv({})

    def test_changed_live_cv_state_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            reference = Path(folder) / "llm_cv"
            reference.mkdir()
            write_json(reference / "plan.json", {})
            cv_bundle(folder, {"s": 1})
            with patch.object(final, "BGE_CV", Path(folder)), patch.object(
                    final.chain_final, "LLM_CV", reference), patch.object(
                    final, "load_control", return_value=object()), patch.object(
                    final.bge_trial, "cv_state", return_value={"s": 2}):
                with self.assertRaisesRegex(ValueError, "state changed"):
                    final.require_bge_cv({})

    def test_per_fold_inventory_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            cv_bundle(folder, {"s": 1})
            report_path = Path(folder) / "report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["model_inventory"] = dict(bge_trial.EXPECTED_INVENTORY)
            write_json(report_path, report)
            with patch.object(final, "BGE_CV", Path(folder)):
                with self.assertRaisesRegex(ValueError, "inventory"):
                    final.bge_cv_binding()

    def test_encoder_replay_tolerance_is_required(self):
        with tempfile.TemporaryDirectory() as folder:
            cv_bundle(folder, {"s": 1})
            audit_path = Path(folder) / "audit.json"
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            audit["evidence"]["encoder_max_abs"] = 1.0
            write_json(audit_path, audit)
            with patch.object(final, "BGE_CV", Path(folder)):
                with self.assertRaisesRegex(ValueError, "replay tolerance"):
                    final.bge_cv_binding()

            cv_bundle(folder, {"s": 1})
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            audit["encoder_tolerance"] = 1e-4
            write_json(audit_path, audit)
            with patch.object(final, "BGE_CV", Path(folder)):
                with self.assertRaisesRegex(ValueError, "replay tolerance"):
                    final.bge_cv_binding()


class StateTests(unittest.TestCase):
    def test_frozen_state_binds_inputs_without_new_output(self):
        parts = {
            "chain_final": {"verdict": "v4"}, "sources": {"a": "sha"},
            "cv": {"state_sha256": "cv"}, "v4": {"answer.csv": "sha"},
            "bge_sources": {"bge_trial.py": "sha"}, "doc": "doc-sha",
        }
        with patch.object(final, "source_hashes", return_value=parts["sources"]), patch.object(
                final, "digest", return_value=parts["doc"]), patch.object(
                final.bge_trial, "source_hashes", return_value=parts["bge_sources"]), patch.object(
                final, "bge_cv_binding", return_value=parts["cv"]), patch.object(
                final.chain_final, "require_v3", return_value=({}, {}, {})), patch.object(
                final.chain_final, "frozen_state", return_value=parts["chain_final"]), patch.object(
                final, "v4_control_hashes", return_value=parts["v4"]), patch.object(
                final, "require_bge_cv", return_value=parts["cv"]):
            state = final.frozen_state({})
            final.check_state(state, {})
        self.assertEqual(state["base"], parts["chain_final"])
        self.assertEqual(state["bge_cv"], parts["cv"])
        self.assertNotIn("artifacts/bge_m3_final", json.dumps(state))

    def test_check_state_detects_drift(self):
        calls = {"sources": {"a": "sha"}}

        def sources():
            return dict(calls["sources"])

        with patch.object(final, "source_hashes", side_effect=sources), patch.object(
                final, "digest", return_value="doc"), patch.object(
                final.bge_trial, "source_hashes", return_value={"b": "sha"}), patch.object(
                final, "bge_cv_binding", return_value={"c": "sha"}), patch.object(
                final.chain_final, "require_v3", return_value=({}, {}, {})), patch.object(
                final.chain_final, "frozen_state", return_value={"d": "sha"}), patch.object(
                final, "v4_control_hashes", return_value={"e": "sha"}), patch.object(
                final, "require_bge_cv", return_value={"c": "sha"}):
            state = final.frozen_state({})
            calls["sources"] = {"a": "changed"}
            with self.assertRaisesRegex(ValueError, "state changed"):
                final.check_state(state, {})

    def test_check_state_runs_live_cv_guard_before_frozen_compare(self):
        calls = []

        def guard(context):
            calls.append(context)
            raise ValueError("BGE-M3 CV input or source state changed")

        with patch.object(final, "require_bge_cv", side_effect=guard), patch.object(
                final, "frozen_state", return_value={"s": 1}):
            with self.assertRaisesRegex(ValueError, "state changed"):
                final.check_state({"s": 1}, {"rows": []})
        self.assertEqual(calls, [{"rows": []}])


class PrepareTests(unittest.TestCase):
    def test_prepare_fit_guards_old_and_nonempty_outputs(self):
        for forbidden in (Path("."), Path("answer.csv"),
                          chain_final.OUTPUT, chain_final.CANDIDATE):
            with self.subTest(path=str(forbidden)):
                with self.assertRaisesRegex(ValueError, "forbidden"):
                    final.prepare_fit(forbidden)
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "bge_m3_final"
            final.prepare_fit(output)
            self.assertTrue(output.is_dir())

            write_json(output / "fit_report.json", {})
            with self.assertRaisesRegex(ValueError, "already started"):
                final.prepare_fit(output)

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "bge_m3_final"
            output.mkdir()
            (output / "fit_audit.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "already started"):
                final.prepare_fit(output)


class FitTests(unittest.TestCase):
    def fixtures(self):
        tune_rows = [{"chat_id": f"t{index}", "group": f"gt{index}"}
                     for index in range(final.TUNE_ROWS)]
        fit_rows = [{"chat_id": f"f{index}", "group": f"gf{index}"}
                    for index in range(3)]
        control_rows = [{"chat_id": f"c{index}", "group": f"gc{index}"}
                        for index in range(2)]
        tune = SimpleNamespace(rows=tune_rows, candidates=[None] * final.TUNE_CANDIDATES,
                              row_ranges=[])
        training = SimpleNamespace(
            rows=fit_rows + control_rows, candidates=[None] * 5,
            row_ranges=[(index, index + 1) for index in range(5)],
            marker_fallbacks=0, rewrite_metadata=[{"annotation_source": "llm"}],
            rewrite_summary={"rows": 5})
        thresholds = dict.fromkeys(VERTICALS, 0.5)
        inner_body = [
            {"index": index, "holdout_rows": [index], "training_rows": [0, 1],
             "holdout_candidates": [index], "training_candidates": [0, 1],
             "holdout_scores": [0.5], "model": {"body": index}}
            for index in range(3)
        ]
        result = {
            "details": [
                {"index": index, "holdout_rows": [index], "training_rows": [0, 1],
                 "holdout_candidates": [index], "training_candidates": [0, 1],
                 "folds": [[0], [1]], "oof": [0.5], "holdout_probabilities": [0.5],
                 "labels": {"rows": 2}, "models": [{"m": index}, {"m": -index}],
                 "head": RejectionModel()}
                for index in range(3)
            ],
            "row_probabilities": [0.5] * final.TUNE_ROWS,
            "thresholds": thresholds, "frame": [], "full_head": RejectionModel(),
        }
        return tune_rows, fit_rows, control_rows, tune, training, inner_body, result, thresholds

    def test_fit_trains_on_fit_and_control_and_persists_canonical_outputs(self):
        (tune_rows, fit_rows, control_rows, tune, training, inner_body,
         result, thresholds) = self.fixtures()
        calls = {}

        def train(rows, annotations, seed, device):
            calls["train"] = {"rows": list(rows), "seed": seed, "device": device}
            return object(), tiny_model(), training, [{"epoch": 1, "loss": 0.5}]

        def matrix(*args):
            calls["matrix"] = args
            return np.zeros((final.TUNE_CANDIDATES, llm_stack.LLM_DIM), dtype=np.float32)

        def encode(rows, tokenizer, annotations):
            calls["encode"] = {"rows": list(rows), "tokenizer": tokenizer}
            return SimpleNamespace(rows=tune_rows, candidates=[None] * final.TUNE_CANDIDATES,
                                   row_ranges=[])

        def predict(model, data, device, batch_size=None):
            calls["predict"] = {"data": data, "batch_size": batch_size}
            return [0.5] * final.TUNE_CANDIDATES

        def fold(*args, **kwargs):
            calls["fold"] = kwargs
            return result

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old_final = root / "chain_final"
            old_candidate = root / "submission_v4_candidate"
            old_final.mkdir()
            old_candidate.mkdir()
            (old_final / "val_report.json").write_text("{}", encoding="utf-8")
            (old_candidate / "answer.csv").write_text("x", encoding="utf-8")
            (old_candidate / "audit.json").write_text("{}", encoding="utf-8")
            snapshot = sorted(path.name for path in old_final.iterdir())
            candidate_snapshot = sorted(path.name for path in old_candidate.iterdir())
            output = root / "bge_m3_final"
            real_digest = final.digest

            def fake_digest(path):
                text = str(Path(path))
                return real_digest(path) if text.startswith(str(output)) else "sha"

            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(final, "load_context",
                                                 return_value={"rows": []}))
                stack.enter_context(patch.object(
                    final, "partition",
                    return_value={"fit": fit_rows, "control": control_rows,
                                  "tune": tune_rows}))
                stack.enter_context(patch.object(final, "assert_partition"))
                stack.enter_context(patch.object(
                    final.chain_final, "require_v3",
                    return_value=({}, {}, {"metrics": {"macro_f1": 0.84}})))
                stack.enter_context(patch.object(final, "require_bge_cv",
                                                 return_value={"plan_sha256": "cv"}))
                stack.enter_context(patch.object(final, "load_annotations",
                                                 return_value={"f0": {}}))
                stack.enter_context(patch.object(final, "Encoded", return_value=tune))
                stack.enter_context(patch.object(
                    final.chain_final, "tune_payload",
                    return_value={"base": [0.5] * final.TUNE_CANDIDATES,
                                  "legacy": [0.5] * final.TUNE_CANDIDATES,
                                  "llm": [0.9] * final.TUNE_CANDIDATES}))
                stack.enter_context(patch.object(final, "build_state",
                                                 return_value={"s": 1}))
                stack.enter_context(patch.object(final, "check_state"))
                stack.enter_context(patch.object(final.bge_encoder, "train_bge",
                                                 side_effect=train))
                stack.enter_context(patch.object(final, "encode_split",
                                                 side_effect=encode))
                stack.enter_context(patch.object(final, "check_alignment"))
                stack.enter_context(patch.object(
                    final.bge_encoder, "predict_scores", side_effect=predict))
                stack.enter_context(patch.object(final, "llm_matrix", side_effect=matrix))
                stack.enter_context(patch.object(final, "row_folds",
                                                 return_value=[[0], [1]]))
                stack.enter_context(patch.object(
                    final, "candidate_indices",
                    side_effect=lambda data, rows: list(rows)))
                stack.enter_context(patch.object(
                    final, "candidate_labels",
                    return_value=np.zeros(final.TUNE_CANDIDATES, dtype=np.int8)))
                stack.enter_context(patch.object(
                    final.chain_final, "body_oof",
                    return_value=([0.5] * final.TUNE_CANDIDATES, inner_body)))
                stack.enter_context(patch.object(final, "chain_fold", side_effect=fold))
                stack.enter_context(patch.object(
                    final, "fit_predict",
                    return_value=(object(), [0.5] * final.TUNE_CANDIDATES)))
                stack.enter_context(patch.object(final, "candidate_signature",
                                                 return_value="sig"))
                stack.enter_context(patch.object(final, "source_sha256",
                                                 return_value="src"))
                stack.enter_context(patch.object(final, "digest", side_effect=fake_digest))
                stack.enter_context(patch.object(
                    final.chain_final, "OUTPUT", old_final))
                stack.enter_context(patch.object(
                    final.chain_final, "CANDIDATE", old_candidate))
                report = final.fit(output)

            trained = [row["chat_id"] for row in calls["train"]["rows"]]
            self.assertEqual(trained, [f"f{index}" for index in range(3)]
                             + [f"c{index}" for index in range(2)])
            self.assertEqual(calls["train"]["seed"], 2841)
            self.assertNotIn("t0", trained)
            self.assertEqual(calls["encode"]["rows"], tune_rows)
            self.assertEqual(calls["predict"]["batch_size"], 4)
            self.assertEqual(calls["fold"], {"seed": chain_crossfit.SEED})
            self.assertEqual(calls["matrix"][0], tune)
            self.assertEqual(calls["matrix"][3], [0.5] * final.TUNE_CANDIDATES)

            self.assertEqual(report["phase"], "fit_complete")
            self.assertEqual(report["protocol"], final.PROTOCOL)
            self.assertTrue(report["passed"])
            self.assertEqual(report["model_inventory"], final.INVENTORY)
            self.assertEqual(set(report["model_sha256"]), set(final.MODEL_FILES))
            self.assertEqual(set(report["encoder_sha256"]), set(final.ENCODER_FILES))
            self.assertEqual(set(report["artifact_sha256"]),
                             {"fit_data.json", "fit_frame.json"})
            self.assertEqual(report["encoder"]["settings"], final.SETTINGS)
            self.assertEqual(report["encoder"]["revision"], final.REVISION)
            self.assertEqual(report["thresholds"], thresholds)
            self.assertNotIn("verified", report)
            self.assertIn("not performed", report["scope"])
            self.assertEqual(report["state"], {"s": 1})

            tune_payload = json.loads(
                (output / "encoder_tune.json").read_text(encoding="utf-8"))
            self.assertEqual(set(tune_payload), {
                "order", "base", "legacy", "llm", "candidate_signature", "matrix_sha256"})
            self.assertEqual(tune_payload["order"],
                             [row["chat_id"] for row in tune_rows])
            self.assertEqual(tune_payload["llm"], [0.5] * final.TUNE_CANDIDATES)
            self.assertEqual(tune_payload["candidate_signature"], "sig")
            self.assertEqual(len(tune_payload["matrix_sha256"]), 64)

            fit_data = json.loads((output / "fit_data.json").read_text(encoding="utf-8"))
            self.assertEqual(set(fit_data), {
                "order", "rows", "candidates", "candidate_signature", "holdout_rows",
                "holdout_candidates", "inner_body", "body_oof", "row_probabilities",
                "thresholds", "details"})
            self.assertEqual(fit_data["holdout_rows"], [[0], [1]])
            self.assertEqual(fit_data["thresholds"], thresholds)
            self.assertEqual([entry["labels"] for entry in fit_data["details"]],
                             [{"rows": 2}] * 3)
            self.assertEqual(len(fit_data["inner_body"]), 3)
            self.assertEqual(set(fit_data["details"][0]["model_sha256"]),
                             {"crossfit_0_0.pkl", "crossfit_0_1.pkl"})

            plan = json.loads((output / "fit_plan.json").read_text(encoding="utf-8"))
            self.assertEqual(plan["phase"], "fit")
            self.assertEqual(plan["state"], {"s": 1})
            self.assertEqual(plan["encoder"]["settings"], final.SETTINGS)
            self.assertEqual(plan["cv"], {"plan_sha256": "cv"})
            self.assertTrue(all((output / name).exists()
                                for name in final.FIT_FILES if name != "fit_report.json"))
            self.assertFalse((output / "val_started.json").exists())
            self.assertFalse((output / "val_report.json").exists())
            self.assertEqual(sorted(path.name for path in old_final.iterdir()), snapshot)
            self.assertEqual(sorted(path.name for path in old_candidate.iterdir()),
                             candidate_snapshot)
            self.assertEqual((old_candidate / "answer.csv").read_text(encoding="utf-8"), "x")

            with patch.object(final, "load_context", return_value={"rows": []}), \
                    patch.object(final, "check_state"):
                loaded, loaded_plan = final.require_fit_report(output)
            self.assertEqual(loaded["plan_sha256"], report["plan_sha256"])
            self.assertEqual(loaded_plan["state"], {"s": 1})

            (output / "ranker.pt").write_bytes(b"tampered")
            with patch.object(final, "load_context", return_value={"rows": []}), \
                    patch.object(final, "check_state"):
                with self.assertRaisesRegex(ValueError, "encoder artifact changed"):
                    final.require_fit_report(output)

    def test_require_fit_report_rejects_missing_encoder_hashes(self):
        report = {
            "protocol": final.PROTOCOL, "phase": "fit_complete", "passed": True,
            "encoder": {"revision": final.REVISION, "settings": final.SETTINGS},
        }
        with patch.object(final.chain_final, "require_fit_report",
                          return_value=(report, {"protocol": final.PROTOCOL,
                                                 "phase": "fit"})):
            with self.assertRaisesRegex(ValueError, "encoder hashes"):
                final.require_fit_report("unused")

    def test_require_fit_report_rejects_frozen_state_drift(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            for name in final.ENCODER_FILES:
                (output / name).write_bytes(name.encode("utf-8"))
            report = {
                "protocol": final.PROTOCOL, "phase": "fit_complete", "passed": True,
                "encoder": {"revision": final.REVISION, "settings": dict(final.SETTINGS)},
                "encoder_sha256": {name: final.sha256_file(output / name)
                                   for name in final.ENCODER_FILES},
                "state": {"s": 1},
            }
            plan = {"protocol": final.PROTOCOL, "phase": "fit"}
            with patch.object(final.chain_final, "require_fit_report",
                              return_value=(report, plan)), patch.object(
                    final, "load_context", return_value={}), patch.object(
                    final, "check_state",
                    side_effect=ValueError("Frozen BGE final input or source state changed")):
                with self.assertRaisesRegex(ValueError, "state changed"):
                    final.require_fit_report(output)


class LoadRankerTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny_model(5)

    def write_output(self, folder):
        output = Path(folder)
        torch.save({
            "state_dict": {key: value.detach().cpu()
                           for key, value in self.model.state_dict().items()},
            "revision": final.REVISION, "settings": dict(final.SETTINGS),
        }, output / "ranker.pt")
        report = {
            "phase": "fit_complete", "passed": True,
            "encoder": {"revision": final.REVISION, "settings": dict(final.SETTINGS)},
            "encoder_sha256": {"ranker.pt": final.sha256_file(output / "ranker.pt")},
        }
        write_json(output / "fit_report.json", report)
        return output

    def test_load_ranker_streams_hash_and_loads_weights_only(self):
        calls = []
        real_load = torch.load

        def recording_load(*args, **kwargs):
            calls.append(kwargs)
            return real_load(*args, **kwargs)

        def digest_forbidden(path):
            raise AssertionError("round2.digest must not read the encoder checkpoint")

        with tempfile.TemporaryDirectory() as folder:
            output = self.write_output(folder)
            loaded_tokenizer, loaded_model = tiny_model(5), tiny_model(9)

            def components(model_dir, device):
                self.assertIsNone(model_dir)
                self.assertEqual(device, "cpu")
                return loaded_tokenizer, loaded_model

            with patch.object(final.bge_encoder, "load_components",
                              side_effect=components), patch.object(
                    encoder, "load_components",
                    side_effect=AssertionError("old loader used")), patch.object(
                    final, "digest", side_effect=digest_forbidden), patch.object(
                    final.torch, "load", side_effect=recording_load):
                tokenizer, model = final.load_ranker(output, "cpu")
            self.assertIs(tokenizer, loaded_tokenizer)
            self.assertIs(model, loaded_model)
            self.assertEqual(calls, [{"map_location": "cpu", "weights_only": True}])
            self.assertTrue(torch.equal(model.encoder.embedding.weight,
                                       self.model.encoder.embedding.weight))
            self.assertFalse(model.training)

            report = json.loads((output / "fit_report.json").read_text(encoding="utf-8"))
            report["encoder"]["settings"] = dict(final.SETTINGS, epochs=4)
            write_json(output / "fit_report.json", report)
            with self.assertRaisesRegex(ValueError, "metadata differs"):
                final.load_ranker(output)

            report["encoder"]["settings"] = dict(final.SETTINGS)
            write_json(output / "fit_report.json", report)
            (output / "ranker.pt").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                final.load_ranker(output)


if __name__ == "__main__":
    unittest.main()
