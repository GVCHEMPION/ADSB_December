import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import sweep_gpu as gpu
from test_sweep_encoder import make_data, price_model
from timeline_trial import exclusive_write


class ScreenTests(unittest.TestCase):
    def test_partial_training_preserves_frozen_weights(self):
        model = price_model()
        model.encoder.encoder = torch.nn.Module()
        blocks = torch.nn.ModuleList(torch.nn.Linear(3, 3) for _ in range(24))
        model.encoder.encoder.block = blocks
        model.encoder.get_input_embeddings = lambda: model.encoder.embedding
        gpu.freeze_lower_half(model)
        self.assertFalse(model.encoder.embedding.weight.requires_grad)
        self.assertFalse(blocks[11].weight.requires_grad)
        self.assertTrue(blocks[12].weight.requires_grad)
        frozen = gpu.frozen_digest(model)
        model.encoder.embedding.register_forward_hook(lambda _, args, out: blocks[-1](out))
        before = blocks[-1].weight.detach().clone()
        gpu.sweep_encoder.train(model, make_data(8), "cpu", 2841, epochs=1)
        self.assertEqual(gpu.frozen_digest(model), frozen)
        self.assertFalse(torch.equal(before, blocks[-1].weight))

    def test_fold_gate_and_resume(self):
        for value, count in ((0.85, 1), (0.86, 5)):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                exclusive_write(root / "folds.json", [{"metrics": {"odds": {"macro_f1": 0.86}}}])

                def fold(folder, path, i, rows, tags, config):
                    weights = folder / f"fold_{i}.pt"
                    weights.write_bytes(b"fixture")
                    exclusive_write(folder / f"fold_{i}.json", {
                        "metadata": {"checkpoint_sha256": gpu.sha256_file(weights)},
                        "metrics": {"macro_f1": value, **dict.fromkeys(
                            ("Goods", "Realty", "Services", "Transport"), {"f1": value})}})

                with patch.multiple(gpu, OUT=root, V5=root, PLAN=Path("sweep_gpu.py"),
                                    model_dir=lambda key: root, outer_split=lambda rows, i: {"fit": []},
                                    smoke=lambda *args: {"bf16": True}), \
                        patch.object(gpu, "fold_run", side_effect=fold) as train, \
                        patch.object(gpu, "finish", return_value=False) as finish:
                    self.assertFalse(gpu.run("kasya", [], {}, True))
                    self.assertEqual(train.call_count, count)
                    self.assertEqual(finish.called, count == 5)
                    (root / "kasya/fold_0.pt").write_bytes(b"changed")
                    with self.assertRaisesRegex(ValueError, "Checkpoint mismatch"):
                        gpu.run("kasya", [], {}, True)
                    self.assertEqual(train.call_count, count)
