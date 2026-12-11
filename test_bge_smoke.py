import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

import bge_smoke


class FakeTokenizer:
    def __init__(self):
        self.markers = []
        self.pad_token_id = 0
        self.unk_token_id = 0

    def __len__(self):
        return bge_smoke.VOCAB_SIZE + len(self.markers)

    def add_special_tokens(self, mapping):
        for token in mapping["additional_special_tokens"]:
            if token not in self.markers:
                self.markers.append(token)

    def convert_tokens_to_ids(self, token):
        if token in self.markers:
            return bge_smoke.MARKER_IDS[self.markers.index(token)]
        return self.unk_token_id

    def pad(self, features, padding=True, max_length=None, return_tensors=None):
        width = max_length if padding == "max_length" else max(len(f["input_ids"]) for f in features)
        ids = []
        for feature in features:
            values = list(feature["input_ids"])[:width]
            values += [self.pad_token_id] * (width - len(values))
            ids.append(values)
        tensor = torch.tensor(ids, dtype=torch.long)
        return {
            "input_ids": tensor,
            "attention_mask": (tensor != self.pad_token_id).long(),
            "token_type_ids": torch.zeros_like(tensor),
        }


class FakeAutoTokenizer:
    calls = []

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.calls.append((args, kwargs))
        return FakeTokenizer()


class PinnedEncoder(torch.nn.Module):
    def __init__(self, hidden=1024, embed_dim=4):
        super().__init__()
        self.config = SimpleNamespace(
            architectures=["XLMRobertaModel"], model_type="xlm-roberta",
            hidden_size=hidden, num_hidden_layers=24, num_attention_heads=16,
            vocab_size=bge_smoke.VOCAB_SIZE, max_position_embeddings=8194,
            type_vocab_size=1)
        self.embed_dim = embed_dim
        self.embedding = torch.nn.Embedding(bge_smoke.VOCAB_SIZE, embed_dim)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

    def get_input_embeddings(self):
        return self.embedding

    def resize_token_embeddings(self, new_num_tokens, mean_resizing=True):
        if mean_resizing is not False:
            raise AssertionError("mean_resizing must be False")
        self.embedding = torch.nn.Embedding(new_num_tokens, self.embed_dim)
        return self.embedding


class TinyEncoder(torch.nn.Module):
    def __init__(self, hidden=4, vocab=16):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden)
        self.embedding = torch.nn.Embedding(vocab, hidden)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


class CheckpointEncoder(TinyEncoder):
    def __init__(self):
        super().__init__()
        self.config.use_cache = True
        self.kwargs = None
        self._checkpointing = False

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.kwargs = gradient_checkpointing_kwargs
        self._checkpointing = True

    @property
    def is_gradient_checkpointing(self):
        return self._checkpointing


class FakeAutoModel:
    calls = []
    info = {key: [] for key in bge_smoke.LOAD_KEYS}
    encoder_factory = PinnedEncoder

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.calls.append((args, kwargs))
        return cls.encoder_factory(), dict(cls.info)


class SmokeTests(unittest.TestCase):
    def setUp(self):
        FakeAutoTokenizer.calls = []
        FakeAutoModel.calls = []
        FakeAutoModel.info = {key: [] for key in bge_smoke.LOAD_KEYS}
        FakeAutoModel.encoder_factory = PinnedEncoder
        self.patchers = [
            patch.object(bge_smoke, "AutoTokenizer", FakeAutoTokenizer),
            patch.object(bge_smoke, "AutoModel", FakeAutoModel),
        ]
        for patcher in self.patchers:
            patcher.start()

    def tearDown(self):
        for patcher in self.patchers:
            patcher.stop()

    def tiny_batch(self, total):
        ids = torch.tensor([[1, 3, 2, 0]] * total, dtype=torch.long)
        labels = torch.tensor([0.0, 1.0] * (total // 2) + [0.0] * (total % 2))
        return (
            {"input_ids": ids, "attention_mask": torch.ones_like(ids),
             "token_type_ids": torch.zeros_like(ids)},
            labels,
        )

    def test_build_model_uses_local_safe_flags_and_markers(self):
        tokenizer, model, detail = bge_smoke.build_model("local-model", device="cpu")
        self.assertEqual(FakeAutoTokenizer.calls[-1][0], ("local-model",))
        self.assertEqual(FakeAutoTokenizer.calls[-1][1], {
            "local_files_only": True, "trust_remote_code": False, "use_fast": True})
        self.assertEqual(FakeAutoModel.calls[-1][0], ("local-model",))
        self.assertEqual(FakeAutoModel.calls[-1][1], {
            "local_files_only": True, "trust_remote_code": False,
            "use_safetensors": True, "output_loading_info": True})
        self.assertEqual(detail["loading_info"], {key: [] for key in bge_smoke.LOAD_KEYS})
        self.assertEqual(detail["input_names"], ["input_ids", "attention_mask", "token_type_ids"])
        self.assertEqual(detail["config"], bge_smoke.PINNED_CONFIG)
        self.assertEqual(detail["tokenizer"], {
            "base_vocab": bge_smoke.VOCAB_SIZE,
            "marker_ids": list(bge_smoke.MARKER_IDS),
            "resized_vocab": bge_smoke.RESIZED_VOCAB,
        })
        self.assertEqual(model.marker_id, bge_smoke.MARKER_IDS[0])
        self.assertEqual(len(model.encoder.get_input_embeddings().weight),
                         bge_smoke.RESIZED_VOCAB)
        self.assertEqual(len(tokenizer), bge_smoke.RESIZED_VOCAB)

    def test_manifest_verify_delegates_to_prepared_helper(self):
        calls = []

        def verifier(path):
            calls.append(path)
            return {"repo": bge_smoke.REPO_ID, "revision": bge_smoke.REVISION}

        self.assertEqual(bge_smoke.manifest_verify("local-model", verifier=verifier),
                         {"repo": bge_smoke.REPO_ID, "revision": bge_smoke.REVISION})
        self.assertEqual(calls, [Path("local-model")])

    def test_each_loading_info_mismatch_blocks(self):
        for key in bge_smoke.LOAD_KEYS:
            with self.subTest(key=key):
                FakeAutoModel.info = {name: [] for name in bge_smoke.LOAD_KEYS}
                FakeAutoModel.info[key] = ["pooler.dense.weight"]
                with self.assertRaises(ValueError):
                    bge_smoke.build_model("local-model")

    def test_config_pin_blocks(self):
        FakeAutoModel.encoder_factory = lambda: PinnedEncoder(hidden=768)
        with self.assertRaises(ValueError):
            bge_smoke.build_model("local-model")

    def test_check_batch_requires_markers_width_types_and_labels(self):
        labels = torch.zeros(bge_smoke.EXAMPLES)
        ids = torch.zeros((bge_smoke.EXAMPLES, bge_smoke.MAX_LENGTH), dtype=torch.long)
        ids[:, 0] = bge_smoke.MARKER_IDS[0]
        ids[:, 1] = bge_smoke.MARKER_IDS[1]
        batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids),
                 "token_type_ids": torch.zeros_like(ids)}
        bge_smoke.check_batch(batch, labels, *bge_smoke.MARKER_IDS)
        changed = {name: value.clone() for name, value in batch.items()}
        changed["token_type_ids"][0, 0] = 1
        with self.assertRaises(ValueError):
            bge_smoke.check_batch(changed, labels, *bge_smoke.MARKER_IDS)
        changed = {name: value.clone() for name, value in batch.items()}
        changed["input_ids"][0, 2] = bge_smoke.MARKER_IDS[0]
        with self.assertRaises(ValueError):
            bge_smoke.check_batch(changed, labels, *bge_smoke.MARKER_IDS)
        changed = {name: value.clone() for name, value in batch.items()}
        changed["input_ids"][0, 1] = 0
        with self.assertRaises(ValueError):
            bge_smoke.check_batch(changed, labels, *bge_smoke.MARKER_IDS)
        changed = {name: value.clone() for name, value in batch.items()}
        changed["input_ids"] = ids[:, :bge_smoke.MAX_LENGTH - 1]
        with self.assertRaises(ValueError):
            bge_smoke.check_batch(changed, labels, *bge_smoke.MARKER_IDS)
        with self.assertRaises(ValueError):
            bge_smoke.check_batch(batch, labels[:-1], *bge_smoke.MARKER_IDS)

    def test_prepare_batch_uses_first_examples_at_full_width(self):
        feature = {"input_ids": [1, bge_smoke.MARKER_IDS[0], 2, bge_smoke.MARKER_IDS[1]],
                   "attention_mask": [1, 1, 1, 1], "token_type_ids": [0, 0, 0, 0]}
        data = SimpleNamespace(features=[dict(feature) for _ in range(40)],
                               labels=torch.zeros(40))
        tokenizer = FakeTokenizer()
        tokenizer.add_special_tokens({"additional_special_tokens": list(bge_smoke.MARKERS)})
        batch, labels = bge_smoke.prepare_batch(tokenizer, data)
        self.assertEqual(batch["input_ids"].shape, (bge_smoke.EXAMPLES, bge_smoke.MAX_LENGTH))
        self.assertEqual(labels.shape, (bge_smoke.EXAMPLES,))

    def test_choose_fit_rows_stops_at_limit(self):
        rows = [{"messages": [{"side": False, "text": "Возьму за 100 и 200"}]}
                for _ in range(20)]
        chosen, total = bge_smoke.choose_fit_rows(rows, limit=32)
        self.assertEqual(total, 32)
        self.assertEqual(len(chosen), 16)
        with self.assertRaises(ValueError):
            bge_smoke.choose_fit_rows(rows[:2], limit=32)

    def test_fit_rows_uses_only_fit_partition(self):
        rows = [{"group": f"g{index}"} for index in range(60)]
        fit = bge_smoke.fit_rows({"rows": rows})
        parts = bge_smoke.outer_split(rows, 0)
        self.assertEqual(fit, parts["fit"])
        self.assertFalse({id(row) for row in fit}
                         & {id(row) for row in parts["evaluation"]})

    def test_accumulation_matches_full_batch_with_remainder(self):
        batch, labels = self.tiny_batch(5)
        base = bge_smoke.PriceModel(TinyEncoder(), 3)
        full = copy.deepcopy(base)
        accumulated = copy.deepcopy(base)
        F.binary_cross_entropy_with_logits(full(**batch), labels).backward()
        accumulated.zero_grad(set_to_none=True)
        for start in range(0, 5, 2):
            end = min(start + 2, 5)
            part = {key: value[start:end] for key, value in batch.items()}
            bge_smoke.micro_loss(accumulated(**part), labels[start:end], 5).backward()
        for expected, actual in zip(full.parameters(), accumulated.parameters()):
            self.assertTrue(torch.allclose(expected.grad, actual.grad, atol=1e-6))

    def test_run_steps_uses_expected_optimizer_and_two_steps(self):
        model = bge_smoke.PriceModel(TinyEncoder(), 3)
        batch, labels = self.tiny_batch(6)
        with patch.object(bge_smoke.torch.optim, "AdamW",
                          wraps=torch.optim.AdamW) as adam:
            result = bge_smoke.run_steps(
                model, batch, labels, micro=2, accumulation=3, device="cpu", total=6)
        kwargs = adam.call_args.kwargs
        self.assertIs(kwargs["foreach"], False)
        self.assertAlmostEqual(kwargs["weight_decay"], bge_smoke.SETTINGS["weight_decay"])
        groups = adam.call_args.args[0]
        self.assertEqual([group["lr"] for group in groups],
                         [bge_smoke.SETTINGS["encoder_lr"], bge_smoke.SETTINGS["head_lr"]])
        self.assertEqual(result["steps"], 2)
        self.assertTrue(all(math.isfinite(value) for value in result["losses"]))
        self.assertTrue(all(math.isfinite(value) for value in result["grad_norms"]))

    def test_profile_ladder_uses_cap_and_skips_oom(self):
        self.assertEqual(bge_smoke.PROFILES, ((8, 4), (4, 8)))
        self.assertEqual([micro * accumulation for micro, accumulation
                          in bge_smoke.PROFILES], [32, 32])
        self.assertEqual(bge_smoke.memory_cap(1000, 1000), 800)
        self.assertEqual(bge_smoke.memory_cap(100, 1000), 90)
        fits = {"oom": False, "max_memory_allocated": 790,
                "max_memory_reserved": 800, "cap_bytes": 800}
        over = {"oom": False, "max_memory_allocated": 801,
                "max_memory_reserved": 800, "cap_bytes": 800}
        second = {"oom": False, "max_memory_allocated": 10,
                  "max_memory_reserved": 20, "cap_bytes": 100}
        oom = {"oom": True, "cap_bytes": 100}
        self.assertTrue(bge_smoke.profile_fits(fits))
        self.assertFalse(bge_smoke.profile_fits(over))
        self.assertIs(bge_smoke.choose_profile([fits]), fits)
        self.assertIs(bge_smoke.choose_profile([over, second]), second)
        self.assertIs(bge_smoke.choose_profile([oom, second]), second)
        self.assertIsNone(bge_smoke.choose_profile([over, oom]))

    def test_checkpointing_helper_sets_kwargs_cache_and_property(self):
        encoder = CheckpointEncoder()
        metadata = bge_smoke.enable_checkpointing(encoder)
        self.assertEqual(encoder.kwargs, {"use_reentrant": False})
        self.assertTrue(encoder.is_gradient_checkpointing)
        self.assertFalse(encoder.config.use_cache)
        self.assertEqual(metadata, {
            "gradient_checkpointing": True,
            "use_reentrant": False,
            "use_cache": False,
        })

    def test_flag_keeps_default_profiles_and_uses_only_four_by_eight(self):
        self.assertEqual(bge_smoke.select_profiles(False), ((8, 4), (4, 8)))
        self.assertEqual(bge_smoke.select_profiles(True), ((4, 8),))
        self.assertEqual(bge_smoke.execution_metadata(False), {
            "gradient_checkpointing": False,
            "use_reentrant": None,
            "profile_plan": [[8, 4], [4, 8]],
        })
        self.assertEqual(bge_smoke.execution_metadata(True), {
            "gradient_checkpointing": True,
            "use_reentrant": False,
            "profile_plan": [[4, 8]],
        })

    def test_base_report_carries_checkpointing_metadata(self):
        manifest = {
            "repo": bge_smoke.REPO_ID,
            "revision": bge_smoke.REVISION,
            "files": [{"name": "model.safetensors", "sha256": "abc"}],
            "source": {"original": {"name": "pytorch_model.bin"}},
        }
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "bge-m3"
            model.mkdir()
            (model / "download_manifest.json").write_text("{}", encoding="utf-8")
            with patch.object(bge_smoke, "MODEL", model):
                report = bge_smoke.base_report(manifest, checkpointing=True)
        self.assertTrue(report["gradient_checkpointing"])
        self.assertFalse(report["use_reentrant"])
        self.assertEqual(report["profile_plan"], [[4, 8]])
        self.assertEqual(report["model"]["weights_sha256"], "abc")

    def test_cli_forwards_checkpointing_flag(self):
        report = {"passed": True, "gradient_checkpointing": True,
                  "selected": {"micro_batch": 4}}
        with patch.object(bge_smoke, "run", return_value=report) as run:
            self.assertEqual(
                bge_smoke.main(["--checkpointing", "--output", "flagged.json"]), 0)
        run.assert_called_once_with("flagged.json", checkpointing=True)
        report = {"passed": True, "gradient_checkpointing": False,
                  "selected": {"micro_batch": 8}}
        with patch.object(bge_smoke, "run", return_value=report) as run:
            self.assertEqual(bge_smoke.main(["--output", "default.json"]), 0)
        run.assert_called_once_with("default.json", checkpointing=False)

    def test_gpu_guard_blocks_before_model_or_data_effects(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "smoke.json"
            with patch.object(bge_smoke.torch.cuda, "is_available", return_value=False), \
                    patch.object(bge_smoke, "manifest_verify") as verify:
                with self.assertRaises(RuntimeError):
                    bge_smoke.run(output)
            verify.assert_not_called()
            self.assertEqual(FakeAutoTokenizer.calls, [])
            self.assertEqual(FakeAutoModel.calls, [])
            failure = json.loads(output.read_text(encoding="utf-8"))
            self.assertFalse(failure["passed"])
            self.assertFalse(failure["gradient_checkpointing"])
            self.assertEqual(failure["profile_plan"], [[8, 4], [4, 8]])

    def test_manifest_change_blocks(self):
        bge_smoke.check_manifest_unchanged({"files": []}, {"files": []})
        with self.assertRaises(ValueError):
            bge_smoke.check_manifest_unchanged({"files": []}, {"files": [1]})

    def test_failure_finalize_records_load_and_after_hash(self):
        manifest = {"repo": bge_smoke.REPO_ID, "revision": bge_smoke.REVISION}
        report = {"source": {"verified_after": False}}
        attempts = [{"micro_batch": 4, "accumulation": 8, "oom": True}]
        detail = {"model_class": "XLMRobertaModel", "loading_info": {}}
        with patch.object(bge_smoke, "manifest_verify", return_value=manifest) as verify:
            selected = bge_smoke.finalize_profiles(
                report, manifest, attempts, detail, None)
        self.assertIsNone(selected)
        self.assertEqual(report["profiles"], attempts)
        self.assertEqual(report["load"], detail)
        self.assertTrue(report["source"]["verified_after"])
        verify.assert_called_once()

    def test_success_finalize_selects_and_verifies(self):
        manifest = {"repo": bge_smoke.REPO_ID, "revision": bge_smoke.REVISION}
        report = {"source": {"verified_after": False}}
        selected = {
            "micro_batch": 4, "accumulation": 8, "effective_batch": 32,
            "steps": 2, "max_memory_allocated": 1, "max_memory_reserved": 2,
            "cap_bytes": 3, "peak_ok": True, "extra": "drop",
        }
        with patch.object(bge_smoke, "manifest_verify", return_value=manifest):
            result = bge_smoke.finalize_profiles(
                report, manifest, [], {"model_class": "X"}, selected)
        self.assertIs(result, selected)
        self.assertEqual(report["selected"]["micro_batch"], 4)
        self.assertNotIn("extra", report["selected"])
        self.assertTrue(report["source"]["verified_after"])

    def test_exclusive_write_never_overwrites_or_writes_tensors(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "smoke.json"
            bge_smoke.exclusive_write(path, {"passed": True})
            with self.assertRaises(FileExistsError):
                bge_smoke.exclusive_write(path, {"passed": False})
            self.assertTrue(json.loads(path.read_text(encoding="utf-8"))["passed"])
            tensor_path = Path(folder) / "tensor.json"
            with self.assertRaises(TypeError):
                bge_smoke.exclusive_write(tensor_path, {"value": torch.zeros(1)})
            self.assertFalse(tensor_path.exists())

    def test_source_never_loads_pickle(self):
        source = Path(bge_smoke.__file__).read_text(encoding="utf-8")
        self.assertNotIn("torch.load", source)
        self.assertNotIn("pickle", source)


if __name__ == "__main__":
    unittest.main()
