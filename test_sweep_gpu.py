import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sweep_gpu as gpu
from timeline_trial import exclusive_write


class ScreenTests(unittest.TestCase):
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
