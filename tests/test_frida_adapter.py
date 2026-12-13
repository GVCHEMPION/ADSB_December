import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from torch.nn import functional as F
from transformers import RobertaTokenizerFast, T5Config, T5EncoderModel

import bge_smoke
import encoder
import frida_adapter
import sweep_encoder

WORDS = ["<pad>", "<s>", "</s>", "<unk>", "<mask>", "Товары", "100", "Продавец"]
HIDDEN = 8


def t5_config(vocab):
    return T5Config(
        vocab_size=vocab, d_model=HIDDEN, d_ff=16, num_layers=1,
        num_heads=2, d_kv=4, pad_token_id=0, eos_token_id=1,
        is_encoder_decoder=True, use_cache=True, tie_word_embeddings=False)


def save_tokenizer(path):
    backend = Tokenizer(
        models.WordLevel({word: index for index, word in enumerate(WORDS)},
                         unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.RobertaProcessing(
        sep=("</s>", WORDS.index("</s>")), cls=("<s>", WORDS.index("<s>")),
        trim_offsets=True, add_prefix_space=False)
    tokenizer = RobertaTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", pad_token="<pad>",
        cls_token="<s>", sep_token="</s>", mask_token="<mask>",
        model_max_length=64)
    tokenizer.save_pretrained(path)
    patch_json(path, "tokenizer_config.json", {"tokenizer_class": "RobertaTokenizer"})
    (path / "vocab.json").unlink()


def save_model(path, config):
    path.mkdir(parents=True, exist_ok=True)
    T5EncoderModel(config).save_pretrained(path)


def patch_json(path, name, updates):
    file = path / name
    data = json.loads(file.read_text(encoding="utf-8"))
    data.update(updates)
    file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def encode_batch(tokenizer):
    encoded = tokenizer(*sweep_encoder.PROBE)
    features = [{"input_ids": encoded["input_ids"],
                 "attention_mask": encoded["attention_mask"]} for _ in range(2)]
    return tokenizer.pad(features, return_tensors="pt"), torch.tensor([1.0, 0.0])


class Fixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.TemporaryDirectory()
        root = Path(cls.root.name)
        config = t5_config(len(WORDS))

        cls.t5 = root / "t5"
        save_model(cls.t5, config)
        save_tokenizer(cls.t5)

        cls.t5_missing = root / "t5-missing"
        save_model(cls.t5_missing, config)
        save_tokenizer(cls.t5_missing)
        weights = load_file(cls.t5_missing / "model.safetensors")
        del weights["encoder.final_layer_norm.weight"]
        save_file(weights, cls.t5_missing / "model.safetensors")

        cls.t5_extra = root / "t5-extra"
        save_model(cls.t5_extra, config)
        save_tokenizer(cls.t5_extra)
        weights = load_file(cls.t5_extra / "model.safetensors")
        weights["mystery.weight"] = torch.zeros(2)
        save_file(weights, cls.t5_extra / "model.safetensors")

        cls.t5_decoder = root / "t5-decoder"
        save_model(cls.t5_decoder, config)
        save_tokenizer(cls.t5_decoder)
        weights = load_file(cls.t5_decoder / "model.safetensors")
        weights["decoder.block.0.layer.0.SelfAttention.q.weight"] = torch.zeros(4, 4)
        save_file(weights, cls.t5_decoder / "model.safetensors")

        cls.t5_typed = root / "t5-typed"
        save_model(cls.t5_typed, config)
        save_tokenizer(cls.t5_typed)
        patch_json(cls.t5_typed, "tokenizer_config.json", {
            "model_input_names": ["input_ids", "token_type_ids", "attention_mask"]})

        cls.t5_bad_specials = root / "t5-bad-specials"
        save_model(cls.t5_bad_specials, config)
        save_tokenizer(cls.t5_bad_specials)
        patch_json(cls.t5_bad_specials, "tokenizer_config.json", {"pad_token": "<unk>"})

        cls.not_t5 = root / "not-t5"
        save_model(cls.not_t5, config)
        save_tokenizer(cls.not_t5)
        patch_json(cls.not_t5, "config.json", {"model_type": "bert"})

    @classmethod
    def tearDownClass(cls):
        cls.root.cleanup()


class BuildTests(Fixtures):
    def test_build_resizes_markers_to_tokenizer(self):
        tokenizer, model = frida_adapter.build(self.t5, "cpu", 5)
        rows = int(model.encoder.get_input_embeddings().weight.shape[0])
        self.assertIsInstance(model, encoder.PriceModel)
        self.assertIsNone(model.aux_head)
        self.assertEqual(rows, len(WORDS) + 2)
        self.assertEqual(rows, len(tokenizer))
        ids = [tokenizer.convert_tokens_to_ids(token) for token in sweep_encoder.MARKERS]
        self.assertLess(max(ids), rows)
        self.assertTrue(all(parameter.dtype == torch.float32
                            for parameter in model.parameters()))

    def test_build_keeps_encoder_without_decoder(self):
        _, model = frida_adapter.build(self.t5, "cpu", 5)
        self.assertIsInstance(model.encoder, T5EncoderModel)
        self.assertFalse(hasattr(model.encoder, "decoder"))
        self.assertFalse(hasattr(model, "decoder"))

    def test_build_produces_roberta_inputs_without_token_type_ids(self):
        tokenizer, _ = frida_adapter.build(self.t5, "cpu", 5)
        self.assertTrue(tokenizer.is_fast)
        self.assertEqual(tokenizer.model_input_names, ["input_ids", "attention_mask"])
        encoded = tokenizer(*sweep_encoder.PROBE)
        self.assertEqual(set(encoded), {"input_ids", "attention_mask"})
        self.assertNotIn("token_type_ids", encoded)

    def test_build_forward_uses_cls_and_marker(self):
        tokenizer, model = frida_adapter.build(self.t5, "cpu", 5)
        batch, _ = encode_batch(tokenizer)
        logits, auxiliary = model.forward_both(**batch)
        self.assertEqual(logits.shape, (2,))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertIsNone(auxiliary)

    def test_build_auxiliary_head_shares_frozen_head_hidden(self):
        _, model = frida_adapter.build(self.t5, "cpu", 5, auxiliary=True)
        self.assertIsNotNone(model.aux_head)
        self.assertEqual(model.aux_head.in_features, 2 * HIDDEN)

    def test_build_rejects_unknown_and_missing_weights(self):
        with self.assertRaises(ValueError):
            frida_adapter.build(self.t5_extra, "cpu", 5)
        with self.assertRaises(ValueError):
            frida_adapter.build(self.t5_missing, "cpu", 5)

    def test_build_ignores_decoder_weights(self):
        _, model = frida_adapter.build(self.t5_decoder, "cpu", 5)
        self.assertFalse(hasattr(model.encoder, "decoder"))

    def test_build_rejects_token_type_ids_tokenizer(self):
        with self.assertRaises(ValueError):
            frida_adapter.build(self.t5_typed, "cpu", 5)

    def test_build_rejects_colliding_special_tokens(self):
        with self.assertRaises(ValueError):
            frida_adapter.build(self.t5_bad_specials, "cpu", 5)

    def test_build_rejects_non_t5_config(self):
        with self.assertRaises(ValueError):
            frida_adapter.build(self.not_t5, "cpu", 5)

    def test_build_is_seed_deterministic(self):
        _, first = frida_adapter.build(self.t5, "cpu", 9)
        _, second = frida_adapter.build(self.t5, "cpu", 9)
        self.assertTrue(torch.equal(first.encoder.get_input_embeddings().weight,
                                    second.encoder.get_input_embeddings().weight))


class TrainingCompatibilityTests(Fixtures):
    def test_full_encoder_backward_with_checkpointing(self):
        tokenizer, model = frida_adapter.build(self.t5, "cpu", 3)
        bge_smoke.enable_checkpointing(model.encoder)
        model.train()
        batch, labels = encode_batch(tokenizer)
        loss = F.binary_cross_entropy_with_logits(model(**batch), labels)
        loss.backward()
        gradients = [parameter.grad for parameter in model.encoder.parameters()
                     if parameter.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
        self.assertIsNotNone(model.head.weight.grad)

    def test_frozen_encoder_backward_with_checkpointing(self):
        tokenizer, model = frida_adapter.build(self.t5, "cpu", 3)
        bge_smoke.enable_checkpointing(model.encoder)
        model.encoder.requires_grad_(False)
        model.train()
        batch, labels = encode_batch(tokenizer)
        loss = F.binary_cross_entropy_with_logits(model(**batch), labels)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).all())
        self.assertTrue(all(parameter.grad is None
                            for parameter in model.encoder.parameters()))
        self.assertIsNotNone(model.head.weight.grad)
        self.assertTrue(torch.isfinite(model.head.weight.grad).all())


class SourceTests(unittest.TestCase):
    def test_source_reuses_sweep_encoder_and_stays_offline(self):
        source = Path(frida_adapter.__file__).read_text(encoding="utf-8")
        for needle in ("T5EncoderModel", "SweepPriceModel", "fit_embeddings",
                       "check_loading_info", "check_inputs",
                       "local_files_only=True", "use_safetensors=True",
                       "trust_remote_code=False"):
            self.assertIn(needle, source)
        for forbidden in ("torch.load", "pickle", "T5ForConditionalGeneration",
                          "T5Model(", "decoder", "AutoModel"):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
