import math
import random
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

import bge_encoder
import bge_smoke
import encoder
import encoder_trial


class TinyEncoder(torch.nn.Module):
    def __init__(self, vocab=8, hidden=3):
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


class BadLogitModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = TinyEncoder()
        self.head = torch.nn.Linear(6, 1)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        return torch.full((input_ids.shape[0],), float("nan"), requires_grad=True)


class FakeData:
    def __init__(self, features, labels):
        self.features = features
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.candidates = list(range(len(labels)))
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


def make_data(count):
    torch.manual_seed(123)
    rows = torch.randint(2, 8, (count, 5))
    rows[:, 1] = 1
    labels = [float(index % 2) for index in range(count)]
    return FakeData(list(rows), labels)


def price_model(seed=0, encoder_cls=TinyEncoder):
    torch.manual_seed(seed)
    return encoder.PriceModel(encoder_cls(), 1)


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


class SettingsTests(unittest.TestCase):
    def test_settings_match_frozen_protocol(self):
        self.assertEqual(bge_encoder.SETTINGS, {
            "epochs": 3, "max_length": 256, "micro_batch": 4,
            "effective_batch": 32, "encoder_lr": 2e-5, "head_lr": 3e-4,
            "weight_decay": 0.01, "clip_norm": 1.0, "seed": 2841,
            "predict_batch": 4, "checkpointing": True, "precision": "fp32",
        })


class TrainTests(unittest.TestCase):
    def test_accumulation_gradients_match_full_batch(self):
        for count in (32, 12, 13):
            with self.subTest(count=count):
                data = make_data(count)
                model = price_model()
                recorder = GradRecorder(model)
                with patch.object(bge_encoder, "make_optimizer", return_value=recorder):
                    bge_encoder.train_model(model, data, "cpu", epochs=1, seed=7)
                expected = full_batch_grads(price_model(), data, shuffled(count, 7))
                self.assertEqual(recorder.steps, 1)
                for actual, want in zip(recorder.grads, expected):
                    torch.testing.assert_close(actual, want, rtol=1e-5, atol=1e-7)

    def test_optimizer_update_matches_full_batch(self):
        for count in (32, 20, 7):
            with self.subTest(count=count):
                data = make_data(count)
                model = price_model()
                bge_encoder.train_model(model, data, "cpu", epochs=1, seed=7)
                reference = price_model()
                optimizer = bge_encoder.make_optimizer(reference)
                optimizer.zero_grad(set_to_none=True)
                batch, labels = data.batch(shuffled(count, 7), "cpu")
                F.binary_cross_entropy_with_logits(reference(**batch), labels).backward()
                torch.nn.utils.clip_grad_norm_(
                    reference.parameters(), bge_encoder.SETTINGS["clip_norm"])
                optimizer.step()
                for actual, want in zip(model.parameters(), reference.parameters()):
                    torch.testing.assert_close(actual, want, rtol=1e-4, atol=1e-8)

    def test_one_step_and_one_zero_grad_per_effective_batch(self):
        data = make_data(40)
        optimizer = EventOptimizer()
        with patch.object(bge_encoder, "make_optimizer", return_value=optimizer):
            history = bge_encoder.train_model(price_model(), data, "cpu",
                                              epochs=1, seed=3)
        self.assertEqual(optimizer.events, ["zero", "step", "zero", "step"])
        self.assertEqual(history[0]["optimizer_steps"], 2)
        self.assertEqual(history[0]["candidates"], 40)

    def test_optimizer_reads_local_settings_only(self):
        legacy = encoder_trial.SETTINGS
        original = dict(legacy)
        try:
            legacy.update({"encoder_lr": 0.5, "head_lr": 0.5, "weight_decay": 0.5})
            optimizer = bge_encoder.make_optimizer(price_model())
        finally:
            legacy.clear()
            legacy.update(original)
        self.assertEqual([group["lr"] for group in optimizer.param_groups],
                         [2e-5, 3e-4])
        self.assertEqual(optimizer.param_groups[0]["weight_decay"], 0.01)
        self.assertEqual(optimizer.param_groups[1]["weight_decay"], 0.01)
        self.assertFalse(optimizer.param_groups[0]["foreach"])

    def test_gradients_freed_after_training(self):
        model = price_model()
        bge_encoder.train_model(model, make_data(8), "cpu", epochs=1)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_gradients_freed_after_failure(self):
        model = price_model()
        seen = []

        def fail(actual):
            seen.append(any(parameter.grad is not None
                            for parameter in actual.parameters()))
            raise ValueError("boom")

        with patch.object(bge_encoder, "check_gradients", side_effect=fail):
            with self.assertRaises(ValueError):
                bge_encoder.train_model(model, make_data(4), "cpu", epochs=1)
        self.assertEqual(seen, [True])
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_each_epoch_covers_all_candidates_once(self):
        data = make_data(70)
        history = bge_encoder.train_model(price_model(), data, "cpu",
                                          epochs=2, seed=5)
        self.assertEqual(len(history), 2)
        self.assertEqual([entry["epoch"] for entry in history], [1, 2])
        per_epoch = len(data.requests) // 2
        self.assertEqual(per_epoch, 18)
        for epoch in range(2):
            seen = [index for request in data.requests[epoch * per_epoch:(epoch + 1) * per_epoch]
                    for index in request]
            self.assertEqual(sorted(seen), list(range(70)))
        for entry in history:
            self.assertEqual(entry["optimizer_steps"], 3)
            self.assertEqual(entry["candidates"], 70)
            self.assertTrue(math.isfinite(entry["loss"]))
            self.assertNotIn("peak_vram", entry)

    def test_empty_or_invalid_data_rejected(self):
        model = price_model()
        with self.assertRaises(ValueError):
            bge_encoder.train_model(model, FakeData([], []), "cpu")
        with self.assertRaises(ValueError):
            bge_encoder.train_model(model, make_data(4), "cpu", epochs=0)

    def test_non_finite_logits_rejected(self):
        with self.assertRaises(ValueError):
            bge_encoder.train_model(BadLogitModel(), make_data(4), "cpu", epochs=1)

    def test_gradient_checks_reject_missing_and_non_finite(self):
        model = price_model()
        with self.assertRaises(ValueError):
            bge_encoder.check_gradients(model)
        data = make_data(4)
        batch, labels = data.batch([0, 1, 2, 3], "cpu")
        F.binary_cross_entropy_with_logits(model(**batch), labels).backward()
        bge_encoder.check_gradients(model)
        model.head.weight.grad[0, 0] = float("inf")
        with self.assertRaises(ValueError):
            bge_encoder.check_gradients(model)
        model.head.weight.grad[0, 0] = 0.0
        for parameter in model.encoder.parameters():
            parameter.grad = None
        with self.assertRaises(ValueError):
            bge_encoder.check_gradients(model)


class LoaderTests(unittest.TestCase):
    def test_build_fit_keeps_all_rows_and_frozen_length(self):
        calls = []

        class FakeTokenized:
            def __init__(self, rows, tokenizer, annotations, max_length=256):
                calls.append((rows, tokenizer, annotations, max_length))

        rows = [{"chat_id": "a"}, {"chat_id": "b", "target": "NONE"}]
        annotations = {"a": {}}
        result = bge_encoder.build_fit(rows, "tok", annotations,
                                       tokenized_cls=FakeTokenized)
        self.assertIsInstance(result, FakeTokenized)
        self.assertIs(calls[0][0], rows)
        self.assertEqual(calls[0][1], "tok")
        self.assertEqual(calls[0][2], annotations)
        self.assertEqual(calls[0][3], 256)

    def test_load_components_uses_strict_builder_and_checkpointing(self):
        model = encoder.PriceModel(CheckpointEncoder(), 1)
        with patch.object(bge_smoke, "build_model",
                          return_value=(object(), model, {})) as build, \
                patch.object(bge_smoke, "manifest_verify") as verify:
            tokenizer, loaded = bge_encoder.load_components("local-model", "cpu")
        build.assert_called_once_with("local-model", "cpu")
        verify.assert_not_called()
        self.assertIs(loaded, model)
        self.assertTrue(model.encoder.is_gradient_checkpointing)
        self.assertEqual(model.encoder.kwargs, {"use_reentrant": False})
        self.assertFalse(model.encoder.config.use_cache)
        self.assertTrue(all(parameter.dtype == torch.float32
                            for parameter in model.parameters()))

    def test_load_components_defaults_to_prepared_model(self):
        model = encoder.PriceModel(CheckpointEncoder(), 1)
        with patch.object(bge_smoke, "build_model",
                          return_value=(object(), model, {})) as build:
            bge_encoder.load_components()
        build.assert_called_once_with(bge_smoke.MODEL, "cpu")

    def test_source_never_loads_remote_or_pickle(self):
        source = Path(bge_encoder.__file__).read_text(encoding="utf-8")
        self.assertNotIn("torch.load", source)
        self.assertNotIn("pickle", source)
        self.assertNotIn("from_pretrained", source)
        self.assertNotIn("bge_smoke.make_optimizer", source)


class TrainBgeTests(unittest.TestCase):
    def test_manifest_before_init_seed_and_components_wired(self):
        events = []
        model = encoder.PriceModel(CheckpointEncoder(), 1)
        fit = object()
        history = [{"epoch": 1, "loss": 0.5, "optimizer_steps": 1, "candidates": 4}]

        def build(model_dir, device):
            events.append(("build", torch.random.initial_seed()))
            return object(), model, {}

        def build_fit(rows, tokenizer, annotations):
            events.append(("fit", rows, annotations))
            return fit

        def train(actual_model, data, device, epochs, seed):
            events.append(("train", seed, data))
            return history

        rows = [{"chat_id": "a"}]
        annotations = {"a": {}}
        with patch.object(bge_smoke, "manifest_verify",
                          side_effect=lambda: events.append("manifest")) as verify, \
                patch.object(bge_smoke, "build_model", side_effect=build) as build_model, \
                patch.object(bge_encoder, "build_fit", side_effect=build_fit), \
                patch.object(bge_encoder, "train_model", side_effect=train) as train_model:
            result = bge_encoder.train_bge(rows, annotations, 2841, "cpu")
        verify.assert_called_once()
        build_model.assert_called_once_with(bge_smoke.MODEL, "cpu")
        train_model.assert_called_once()
        self.assertEqual(events[0], "manifest")
        self.assertEqual(events[1][0], "build")
        self.assertEqual(events[1][1], 2841)
        self.assertEqual(events[2], ("fit", rows, annotations))
        self.assertEqual(events[3], ("train", 2841, fit))
        self.assertIs(result[2], fit)
        self.assertIs(result[3], history)
        self.assertTrue(model.encoder.is_gradient_checkpointing)
        self.assertFalse(model.encoder.config.use_cache)

    def test_predict_scores_defaults_to_batch_four(self):
        model = price_model()
        data = make_data(6)
        with patch.object(encoder, "predict_scores",
                          return_value=[0.5] * 6) as predict:
            scores = bge_encoder.predict_scores(model, data, "cpu")
            bge_encoder.predict_scores(model, data, "cpu", batch_size=2)
        self.assertEqual(scores, [0.5] * 6)
        self.assertEqual([call.kwargs["batch_size"] for call in predict.call_args_list],
                         [4, 2])
        with self.assertRaises(ValueError):
            bge_encoder.predict_scores(model, data, "cpu", batch_size=0)


if __name__ == "__main__":
    unittest.main()
