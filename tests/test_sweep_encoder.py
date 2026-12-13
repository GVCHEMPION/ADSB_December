import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from torch.nn import functional as F
from transformers import (ModernBertConfig, ModernBertForMaskedLM, ModernBertModel,
                          PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaModel)

import bge_encoder
import encoder
import sweep_encoder

WORDS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "Товары", "100", "Продавец"]
HIDDEN = 8


def save_tokenizer(path, model_input_names):
    backend = Tokenizer(
        models.WordLevel({word: index for index, word in enumerate(WORDS)},
                         unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", WORDS.index("[CLS]")), ("[SEP]", WORDS.index("[SEP]"))])
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]",
        cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]",
        model_max_length=64, model_input_names=model_input_names)
    tokenizer.save_pretrained(path)


def save_model(path, config, model_class):
    path.mkdir(parents=True, exist_ok=True)
    model_class(config).save_pretrained(path)


def patch_json(path, name, updates):
    file = path / name
    data = json.loads(file.read_text(encoding="utf-8"))
    data.update(updates)
    file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def xlm_config(vocab):
    return XLMRobertaConfig(
        vocab_size=vocab, hidden_size=HIDDEN, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=16, max_position_embeddings=64,
        type_vocab_size=1, pad_token_id=0)


def modern_config(vocab):
    return ModernBertConfig(
        vocab_size=vocab, hidden_size=HIDDEN, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=16, max_position_embeddings=64,
        pad_token_id=0, local_attention=16, global_attn_every_n_layers=2,
        reference_compile=True)


class Fixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.TemporaryDirectory()
        root = Path(cls.root.name)
        names = ["input_ids", "attention_mask"]
        typed_names = ["input_ids", "token_type_ids", "attention_mask"]

        cls.xlm = root / "xlm"
        save_model(cls.xlm, xlm_config(len(WORDS)), XLMRobertaModel)
        save_tokenizer(cls.xlm, names)

        cls.xlm_no_pooler = root / "xlm-no-pooler"
        save_model(cls.xlm_no_pooler, xlm_config(len(WORDS)), XLMRobertaModel)
        save_tokenizer(cls.xlm_no_pooler, names)
        weights = load_file(cls.xlm_no_pooler / "model.safetensors")
        pooler = [key for key in weights if key.startswith("pooler.")]
        for key in pooler:
            del weights[key]
        save_file(weights, cls.xlm_no_pooler / "model.safetensors")

        cls.modern = root / "modern"
        save_model(cls.modern, modern_config(len(WORDS) + 3), ModernBertModel)
        save_tokenizer(cls.modern, typed_names)

        cls.modern_narrow = root / "modern-narrow"
        save_model(cls.modern_narrow, modern_config(len(WORDS)), ModernBertModel)
        save_tokenizer(cls.modern_narrow, typed_names)

        cls.modern_mlm = root / "modern-mlm"
        save_model(cls.modern_mlm, modern_config(len(WORDS) + 3), ModernBertForMaskedLM)
        save_tokenizer(cls.modern_mlm, typed_names)

        cls.modern_extra = root / "modern-extra"
        save_model(cls.modern_extra, modern_config(len(WORDS) + 3), ModernBertModel)
        save_tokenizer(cls.modern_extra, typed_names)
        weights = load_file(cls.modern_extra / "model.safetensors")
        weights["mystery.weight"] = torch.zeros(2)
        save_file(weights, cls.modern_extra / "model.safetensors")

        cls.modern_missing = root / "modern-missing"
        save_model(cls.modern_missing, modern_config(len(WORDS) + 3), ModernBertModel)
        save_tokenizer(cls.modern_missing, typed_names)
        weights = load_file(cls.modern_missing / "model.safetensors")
        required = sorted(key for key in weights if key.startswith("layers.0."))
        del weights[required[0]]
        save_file(weights, cls.modern_missing / "model.safetensors")

        cls.modern_compiled = root / "modern-compiled"
        save_model(cls.modern_compiled, modern_config(len(WORDS) + 3), ModernBertModel)
        save_tokenizer(cls.modern_compiled, typed_names)
        patch_json(cls.modern_compiled, "config.json", {"reference_compile": True})

        cls.modern_backend = root / "modern-backend"
        save_model(cls.modern_backend, modern_config(len(WORDS) + 3), ModernBertModel)
        save_tokenizer(cls.modern_backend, typed_names)
        patch_json(cls.modern_backend, "tokenizer_config.json",
                   {"tokenizer_class": "TokenizersBackend"})

        cls.modern_unknown = root / "modern-unknown"
        save_model(cls.modern_unknown, modern_config(len(WORDS) + 3), ModernBertModel)
        save_tokenizer(cls.modern_unknown, typed_names)
        patch_json(cls.modern_unknown, "tokenizer_config.json",
                   {"tokenizer_class": "MissingTokenizerClass"})

        cls.modern_rope = root / "modern-rope"
        save_model(cls.modern_rope, modern_config(len(WORDS) + 3), ModernBertModel)
        save_tokenizer(cls.modern_rope, typed_names)
        patch_json(cls.modern_rope, "config.json", {
            "layer_types": ["full_attention"],
            "rope_parameters": {
                "full_attention": {"rope_theta": 123456.0, "rope_type": "default"},
                "sliding_attention": {"rope_theta": 321.0, "rope_type": "default"},
            },
        })

        cls.modern_bad_layers = root / "modern-bad-layers"
        save_model(cls.modern_bad_layers, modern_config(len(WORDS) + 3), ModernBertModel)
        save_tokenizer(cls.modern_bad_layers, typed_names)
        patch_json(cls.modern_bad_layers, "config.json",
                   {"layer_types": ["sliding_attention"]})

        cls.modern_bad_rope = root / "modern-bad-rope"
        save_model(cls.modern_bad_rope, modern_config(len(WORDS) + 3), ModernBertModel)
        save_tokenizer(cls.modern_bad_rope, typed_names)
        patch_json(cls.modern_bad_rope, "config.json", {
            "rope_parameters": {
                "full_attention": {"rope_theta": 160000.0, "rope_type": "default"},
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "linear"},
            },
        })

    @classmethod
    def tearDownClass(cls):
        cls.root.cleanup()


class BuildTests(Fixtures):
    def test_xlm_resizes_to_marker_vocabulary(self):
        tokenizer, model = sweep_encoder.build(self.xlm, "cpu", 5)
        rows = int(model.encoder.get_input_embeddings().weight.shape[0])
        self.assertIsInstance(model, encoder.PriceModel)
        self.assertIsNone(model.aux_head)
        self.assertEqual(rows, len(WORDS) + 2)
        self.assertEqual(rows, len(tokenizer))
        self.assertTrue(all(parameter.dtype == torch.float32
                            for parameter in model.parameters()))
        ids = [tokenizer.convert_tokens_to_ids(token) for token in sweep_encoder.MARKERS]
        self.assertLess(max(ids), rows)

    def test_modernbert_strips_token_type_ids_and_keeps_pad_rows(self):
        tokenizer, model = sweep_encoder.build(self.modern, "cpu", 5)
        rows = int(model.encoder.get_input_embeddings().weight.shape[0])
        self.assertEqual(tokenizer.model_input_names, ["input_ids", "attention_mask"])
        self.assertEqual(rows, len(WORDS) + 3)
        self.assertEqual(len(tokenizer), len(WORDS) + 2)
        self.assertFalse(model.encoder.config.reference_compile)
        encoded = tokenizer(*sweep_encoder.PROBE)
        self.assertNotIn("token_type_ids", encoded)
        ids = [tokenizer.convert_tokens_to_ids(token) for token in sweep_encoder.MARKERS]
        self.assertLess(max(ids), rows)

    def test_modernbert_resizes_and_forwards_with_markers(self):
        tokenizer, model = sweep_encoder.build(self.modern_narrow, "cpu", 5)
        rows = int(model.encoder.get_input_embeddings().weight.shape[0])
        self.assertEqual(rows, len(WORDS) + 2)
        batch = tokenizer(*sweep_encoder.PROBE, return_tensors="pt")
        model.eval()
        with torch.no_grad():
            logits, auxiliary = model.forward_both(**batch)
        self.assertEqual(tuple(logits.shape), (1,))
        self.assertIsNone(auxiliary)
        self.assertTrue(bool(torch.isfinite(logits).all()))

    def test_backend_tokenizer_class_loads_local_json(self):
        tokenizer, model = sweep_encoder.build(self.modern_backend, "cpu", 5)
        self.assertIsNone(model.aux_head)
        self.assertEqual(tokenizer.model_input_names, ["input_ids", "attention_mask"])
        self.assertEqual(tokenizer.pad_token_id, 0)
        self.assertEqual(len({tokenizer.cls_token_id, tokenizer.sep_token_id}), 2)
        self.assertEqual(int(model.encoder.get_input_embeddings().weight.shape[0]),
                         len(WORDS) + 3)

    def test_unknown_tokenizer_class_still_rejected(self):
        with self.assertRaises(ValueError):
            sweep_encoder.build(self.modern_unknown, "cpu", 5)

    def test_resize_preserves_checkpoint_rows(self):
        weights = load_file(self.modern_narrow / "model.safetensors")
        key = next(name for name in weights if name.endswith("tok_embeddings.weight"))
        _, model = sweep_encoder.build(self.modern_narrow, "cpu", 5)
        rows = model.encoder.get_input_embeddings().weight
        self.assertTrue(torch.equal(rows[:len(WORDS)], weights[key]))
        self.assertEqual(int(rows.shape[0]), len(WORDS) + 2)

    def test_new_rope_parameters_reach_modernbert(self):
        _, model = sweep_encoder.build(self.modern_rope, "cpu", 5)
        config = model.encoder.config
        self.assertEqual(config.global_rope_theta, 123456.0)
        self.assertEqual(config.local_rope_theta, 321.0)
        self.assertEqual(config.layer_types, ["full_attention"])

    def test_inconsistent_layer_types_are_rejected(self):
        with self.assertRaises(ValueError):
            sweep_encoder.build(self.modern_bad_layers, "cpu", 5)

    def test_unsupported_rope_type_is_rejected(self):
        with self.assertRaises(ValueError):
            sweep_encoder.build(self.modern_bad_rope, "cpu", 5)

    def test_modernbert_accepts_unused_mlm_head(self):
        _, model = sweep_encoder.build(self.modern_mlm, "cpu", 5)
        self.assertEqual(int(model.encoder.get_input_embeddings().weight.shape[0]),
                         len(WORDS) + 3)

    def test_xlm_accepts_missing_pooler(self):
        _, model = sweep_encoder.build(self.xlm_no_pooler, "cpu", 5)
        self.assertEqual(int(model.encoder.get_input_embeddings().weight.shape[0]),
                         len(WORDS) + 2)

    def test_build_rejects_unknown_and_missing_weights(self):
        with self.assertRaises(ValueError):
            sweep_encoder.build(self.modern_extra, "cpu", 5)
        with self.assertRaises(ValueError):
            sweep_encoder.build(self.modern_missing, "cpu", 5)

    def test_build_disables_optional_compilation(self):
        _, model = sweep_encoder.build(self.modern_compiled, "cpu", 5)
        self.assertFalse(model.encoder.config.reference_compile)

    def test_build_auxiliary_head_shares_frozen_head_hidden(self):
        _, model = sweep_encoder.build(self.xlm, "cpu", 5, auxiliary=True)
        self.assertIsNotNone(model.aux_head)
        self.assertEqual(model.aux_head.in_features, 2 * HIDDEN)
        self.assertTrue(all(parameter.dtype == torch.float32
                            for parameter in model.parameters()))

    def test_build_is_seed_deterministic(self):
        _, first = sweep_encoder.build(self.xlm, "cpu", 9)
        _, second = sweep_encoder.build(self.xlm, "cpu", 9)
        self.assertTrue(torch.equal(first.encoder.get_input_embeddings().weight,
                                    second.encoder.get_input_embeddings().weight))

    def test_build_reads_installed_modernbert_source(self):
        _, model = sweep_encoder.build(self.modern, "cpu", 5)
        self.assertEqual(model.encoder.config.model_type, "modernbert")


class TinyEncoder(torch.nn.Module):
    def __init__(self, vocab=8, hidden=3):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden)
        self.embedding = torch.nn.Embedding(vocab, hidden)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


class FakeData:
    def __init__(self, features, labels, targets):
        self.features = features
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.candidates = list(range(len(labels)))
        self.rows = [{"target": "100" if flag else "NONE"} for flag in targets]
        self.row_ranges = [(index, index + 1) for index in range(len(labels))]
        self.requests = []

    def batch(self, indices, device):
        order = list(indices)
        self.requests.append(order)
        ids = torch.stack([self.features[index] for index in order])
        return ({"input_ids": ids, "attention_mask": torch.ones_like(ids)},
                self.labels[order].to(device))


class GradRecorder:
    def __init__(self, model):
        self.model = model
        self.grads = None
        self.steps = 0

    def zero_grad(self, set_to_none=True):
        for parameter in self.model.parameters():
            parameter.grad = None

    def step(self):
        self.steps += 1
        self.grads = [parameter.grad.detach().clone()
                      if parameter.grad is not None else None
                      for parameter in self.model.parameters()]


class EventOptimizer:
    def __init__(self):
        self.events = []

    def zero_grad(self, set_to_none=True):
        self.events.append("zero")

    def step(self):
        self.events.append("step")


def make_data(count, targets=None):
    torch.manual_seed(123)
    rows = torch.randint(2, 8, (count, 5))
    rows[:, 1] = 1
    labels = [float(index % 2) for index in range(count)]
    targets = [index % 2 == 0 for index in range(count)] if targets is None else targets
    return FakeData(list(rows), labels, targets)


def price_model(seed=0, auxiliary=False):
    torch.manual_seed(seed)
    return sweep_encoder.SweepPriceModel(TinyEncoder(), 1, auxiliary=auxiliary)


def shuffled(count, seed):
    order = list(range(count))
    random.Random(seed).shuffle(order)
    return order


def full_batch_grads(model, data, order):
    model.zero_grad(set_to_none=True)
    batch, labels = data.batch(order, "cpu")
    F.binary_cross_entropy_with_logits(model(**batch), labels).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), bge_encoder.SETTINGS["clip_norm"])
    return [parameter.grad.detach().clone()
            if parameter.grad is not None else None
            for parameter in model.parameters()]


class ModelTests(unittest.TestCase):
    def test_main_logits_match_frozen_price_model(self):
        data = make_data(4)
        batch, _ = data.batch([0, 1, 2, 3], "cpu")
        model = price_model(auxiliary=True)
        model.eval()
        with torch.no_grad():
            expected = encoder.PriceModel.forward(model, **batch)
            actual, auxiliary = model.forward_both(**batch)
            passed = model(**batch)
        torch.testing.assert_close(expected, actual)
        self.assertEqual(tuple(actual.shape), (4,))
        self.assertEqual(tuple(auxiliary.shape), (4,))
        self.assertTrue(torch.equal(passed, actual))

    def test_single_marker_is_required(self):
        data = make_data(2)
        batch, _ = data.batch([0, 1], "cpu")
        batch["input_ids"][1][1] = 2
        with self.assertRaises(ValueError):
            price_model()(**batch)


class TrainTests(unittest.TestCase):
    def test_accumulation_gradients_match_full_batch(self):
        for count in (32, 12, 13):
            with self.subTest(count=count):
                data = make_data(count)
                model = price_model()
                recorder = GradRecorder(model)
                with patch.object(sweep_encoder, "make_optimizer", return_value=recorder):
                    sweep_encoder.train(model, data, "cpu", 7, epochs=1)
                expected = full_batch_grads(price_model(), data, shuffled(count, 7))
                self.assertEqual(recorder.steps, 1)
                for actual, want in zip(recorder.grads, expected):
                    torch.testing.assert_close(actual, want, rtol=1e-5, atol=1e-7)

    def test_optimizer_update_matches_full_batch(self):
        for count in (32, 20, 7):
            with self.subTest(count=count):
                data = make_data(count)
                model = price_model()
                sweep_encoder.train(model, data, "cpu", 7, epochs=1)
                reference = price_model()
                optimizer = sweep_encoder.make_optimizer(reference)
                optimizer.zero_grad(set_to_none=True)
                batch, labels = data.batch(shuffled(count, 7), "cpu")
                F.binary_cross_entropy_with_logits(reference(**batch), labels).backward()
                torch.nn.utils.clip_grad_norm_(
                    reference.parameters(), bge_encoder.SETTINGS["clip_norm"])
                optimizer.step()
                for actual, want in zip(model.parameters(), reference.parameters()):
                    torch.testing.assert_close(actual, want, rtol=1e-4, atol=1e-8)

    def test_one_zero_grad_and_step_per_effective_batch(self):
        data = make_data(40)
        optimizer = EventOptimizer()
        with patch.object(sweep_encoder, "make_optimizer", return_value=optimizer):
            history = sweep_encoder.train(price_model(), data, "cpu", 3, epochs=2)
        self.assertEqual(optimizer.events, ["zero", "step"] * 4)
        self.assertEqual([entry["optimizer_steps"] for entry in history], [2, 2])
        self.assertEqual([entry["candidates"] for entry in history], [40, 40])
        self.assertEqual([entry["epoch"] for entry in history], [1, 2])
        self.assertTrue(all(entry["loss"] == entry["loss"] for entry in history))

    def test_seed_controls_candidate_order(self):
        first = make_data(20)
        second = make_data(20)
        sweep_encoder.train(price_model(), first, "cpu", 11, epochs=1)
        sweep_encoder.train(price_model(), second, "cpu", 11, epochs=1)
        self.assertEqual(first.requests, second.requests)
        self.assertEqual([index for request in first.requests for index in request],
                         shuffled(20, 11))

    def test_gradients_freed_after_training(self):
        model = price_model()
        sweep_encoder.train(model, make_data(8), "cpu", 1, epochs=1)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_batch_arguments_are_validated(self):
        data = make_data(4)
        with self.assertRaises(ValueError):
            sweep_encoder.train(price_model(), data, "cpu", 1, epochs=0)
        with self.assertRaises(ValueError):
            sweep_encoder.train(price_model(), data, "cpu", 1, micro=7)
        with self.assertRaises(ValueError):
            sweep_encoder.train(price_model(), data, "cpu", 1, micro=0)
        with self.assertRaises(ValueError):
            sweep_encoder.train(encoder.PriceModel(TinyEncoder(), 1), data, "cpu", 1)
        with self.assertRaises(ValueError):
            sweep_encoder.train(price_model(), FakeData([], [], []), "cpu", 1)

    def test_bf16_autocasts_forward_and_keeps_bce_float32(self):
        data = make_data(8)
        dtypes = []
        calls = []
        real_autocast = torch.autocast
        original = F.binary_cross_entropy_with_logits

        def autocast_spy(*args, **kwargs):
            calls.append(kwargs)
            return real_autocast(*args, **kwargs)

        def bce_spy(logits, labels, **kwargs):
            dtypes.append(logits.dtype)
            return original(logits, labels, **kwargs)

        with patch.object(sweep_encoder.torch, "autocast", autocast_spy), \
                patch.object(sweep_encoder.F, "binary_cross_entropy_with_logits", bce_spy):
            sweep_encoder.train(price_model(), data, "cpu", 1, epochs=1, bf16=True)
        self.assertTrue(calls[0]["enabled"])
        self.assertEqual(calls[0]["dtype"], torch.bfloat16)
        self.assertEqual(dtypes, [torch.float32])

    def test_auxiliary_targets_and_weight(self):
        data = make_data(8, targets=[True, False, True, False, True, False, True, False])
        calls = []
        original = F.binary_cross_entropy_with_logits

        def bce_spy(logits, labels, **kwargs):
            value = original(logits, labels, **kwargs)
            calls.append((labels.detach().clone(), float(value.detach())))
            return value

        with patch.object(sweep_encoder.F, "binary_cross_entropy_with_logits", bce_spy):
            history = sweep_encoder.train(price_model(auxiliary=True), data, "cpu", 7,
                                          epochs=1, auxiliary=True)
        self.assertEqual(len(calls), 2)
        expected = sweep_encoder.row_indicators(data)[shuffled(8, 7)].tolist()
        self.assertEqual(calls[1][0].tolist(), expected)
        expected = calls[0][1] + sweep_encoder.AUX_WEIGHT * calls[1][1]
        self.assertAlmostEqual(history[0]["loss"], expected, places=6)

    def test_auxiliary_head_is_trained(self):
        model = price_model(auxiliary=True)
        before = model.aux_head.weight.detach().clone()
        sweep_encoder.train(model, make_data(8), "cpu", 3, epochs=1, auxiliary=True)
        self.assertFalse(torch.equal(before, model.aux_head.weight))

    def test_auxiliary_loss_requires_auxiliary_head(self):
        with self.assertRaises(ValueError):
            sweep_encoder.train(price_model(), make_data(4), "cpu", 3, auxiliary=True)

    def test_optimizer_includes_auxiliary_parameters(self):
        model = price_model(auxiliary=True)
        optimizer = sweep_encoder.make_optimizer(model)
        self.assertEqual({id(parameter) for parameter in optimizer.param_groups[1]["params"]},
                         {id(parameter) for parameter in
                          list(model.head.parameters()) + list(model.aux_head.parameters())})
        self.assertEqual([group["lr"] for group in optimizer.param_groups], [2e-5, 3e-4])
        self.assertEqual(optimizer.param_groups[0]["weight_decay"], 0.01)
        self.assertFalse(optimizer.param_groups[0]["foreach"])


class IndicatorTests(unittest.TestCase):
    def test_row_indicators_repeat_per_candidate(self):
        data = SimpleNamespace(
            rows=[{"target": "100"}, {"target": "NONE"}],
            row_ranges=[(0, 2), (2, 3)], candidates=[0, 0, 0])
        self.assertEqual(sweep_encoder.row_indicators(data).tolist(), [1.0, 1.0, 0.0])

    def test_row_indicators_require_matching_layout(self):
        data = SimpleNamespace(rows=[{"target": "1"}], row_ranges=[(0, 1)],
                               candidates=[0, 0])
        with self.assertRaises(ValueError):
            sweep_encoder.row_indicators(data)
        with self.assertRaises(ValueError):
            sweep_encoder.row_indicators(SimpleNamespace(candidates=[0]))


class SourceTests(unittest.TestCase):
    def test_source_uses_offline_safetensors_only(self):
        source = Path(sweep_encoder.__file__).read_text(encoding="utf-8")
        for needle in ("local_files_only=True", "use_safetensors=True",
                       "trust_remote_code=False", "use_fast=True",
                       "mean_resizing=False"):
            self.assertIn(needle, source)
        self.assertNotIn("torch.load", source)
        self.assertNotIn("pickle", source)
        self.assertNotIn("except Exception", source)
        self.assertIn("TokenizersBackend", source)


if __name__ == "__main__":
    unittest.main()
