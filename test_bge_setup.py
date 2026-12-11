import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import load_file

import bge_setup

CONFIG = {"architectures": ["XLMRobertaModel"], "model_type": "xlm-roberta"}
SUPPORT = ("config.json", "tokenizer.json", "tokenizer_config.json",
           "special_tokens_map.json", "sentencepiece.bpe.model")


class NotTensor:
    pass


def write_model(folder, state, config=None):
    source = Path(folder) / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(config or CONFIG), encoding="utf-8")
    (source / "tokenizer.json").write_text("{}", encoding="utf-8")
    (source / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (source / "special_tokens_map.json").write_text("{}", encoding="utf-8")
    (source / "sentencepiece.bpe.model").write_text("sp", encoding="utf-8")
    torch.save(state, source / bge_setup.ORIGINAL)
    specs = []
    for name in SUPPORT + (bge_setup.ORIGINAL,):
        path = source / name
        specs.append({"name": name, "size": path.stat().st_size,
                      "sha256": bge_setup.sha256_file(path)})
    return source, specs


def small_state():
    return {"weight": torch.arange(6, dtype=torch.float32).reshape(2, 3).t(),
            "ids": torch.arange(3)}


class ConversionTests(unittest.TestCase):
    def test_sha256_and_git_blob_mismatch_stops_before_load(self):
        for algorithm in ("sha256", "git_blob_sha1"):
            with self.subTest(algorithm=algorithm), tempfile.TemporaryDirectory() as folder:
                source, specs = write_model(folder, small_state())
                broken = [dict(spec) for spec in specs]
                for spec in broken:
                    if algorithm == "sha256" and spec["name"] == bge_setup.ORIGINAL:
                        spec["sha256"] = "0" * 64
                    if algorithm == "git_blob_sha1" and spec["name"] == "config.json":
                        spec.pop("sha256")
                        spec["git_blob_sha1"] = "0" * 40
                model = Path(folder) / "model"
                with patch.object(bge_setup.torch, "load") as loader:
                    with self.assertRaises(ValueError):
                        bge_setup.convert(source, model, broken)
                    loader.assert_not_called()

    def test_auto_map_config_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            config = dict(CONFIG, auto_map={"AutoModel": "remote.Custom"})
            source, specs = write_model(folder, small_state(), config)
            model = Path(folder) / "model"
            with self.assertRaisesRegex(ValueError, "remote code"):
                bge_setup.convert(source, model, specs)
            self.assertFalse((model / "model.safetensors").exists())

    def test_unsupported_global_stops_without_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            source, specs = write_model(folder, {"bad": NotTensor()})
            model = Path(folder) / "model"
            with patch.object(bge_setup.torch, "load", wraps=torch.load) as loader:
                with self.assertRaises(Exception):
                    bge_setup.convert(source, model, specs)
                self.assertEqual(loader.call_args.kwargs,
                                 {"map_location": "cpu", "weights_only": True})
            self.assertFalse((model / "model.safetensors").exists())
            self.assertFalse((model / "download_manifest.json").exists())

    def test_non_tensor_state_rejected(self):
        for payload in ({"value": 1}, {"value": {"inner": torch.ones(1)}}):
            with self.subTest(payload=str(payload)), tempfile.TemporaryDirectory() as folder:
                source, specs = write_model(folder, payload)
                with self.assertRaisesRegex(ValueError, "tensor"):
                    bge_setup.convert(source, Path(folder) / "model", specs)

    def test_roundtrip_preserves_values_and_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            state = small_state()
            source, specs = write_model(folder, state)
            model = Path(folder) / "model"
            with patch.object(bge_setup.torch, "load", wraps=torch.load) as loader:
                manifest = bge_setup.convert(source, model, specs)
                self.assertEqual(loader.call_args.kwargs,
                                 {"map_location": "cpu", "weights_only": True})
            loaded = load_file(str(model / "model.safetensors"), device="cpu")
            self.assertEqual(set(loaded), set(state))
            for key, value in state.items():
                self.assertEqual(loaded[key].dtype, value.dtype)
                self.assertTrue(torch.equal(loaded[key], value))
            with safe_open(str(model / "model.safetensors"), framework="pt", device="cpu") as handle:
                self.assertEqual(handle.metadata()["format"], "pt")
            self.assertEqual(manifest["conversion"]["weights_only"], True)
            self.assertEqual(manifest["conversion"]["key_count"], 2)
            self.assertEqual(manifest["conversion"]["parameter_count"], 9)
            self.assertEqual(manifest["revision"], bge_setup.REVISION)

    def test_source_retained_and_active_excludes_pickle(self):
        with tempfile.TemporaryDirectory() as folder:
            source, specs = write_model(folder, small_state())
            model = Path(folder) / "model"
            bge_setup.convert(source, model, specs)
            self.assertTrue((source / bge_setup.ORIGINAL).is_file())
            self.assertEqual({path.name for path in model.iterdir()},
                             set(SUPPORT) | {"model.safetensors", "download_manifest.json"})
            (model / "weights.bin").write_bytes(b"x")
            with self.assertRaises(ValueError):
                bge_setup.verify_manifest(model, specs)

    def test_valid_manifest_reused_and_tamper_fails_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            source, specs = write_model(folder, small_state())
            model = Path(folder) / "model"
            first = bge_setup.convert(source, model, specs)
            second = bge_setup.convert(source, model, specs)
            self.assertEqual(first, second)
            manifest_path = model / "download_manifest.json"
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            payload["files"][0]["sha256"] = "0" * 64
            manifest_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                bge_setup.verify_manifest(model, specs)
            with patch.object(bge_setup, "read_state") as reader:
                with self.assertRaises(ValueError):
                    bge_setup.convert(source, model, specs)
                reader.assert_not_called()

    def test_partial_failure_leaves_no_manifest_or_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            source, specs = write_model(folder, small_state())
            model = Path(folder) / "model"
            with patch.object(bge_setup, "save_file", side_effect=RuntimeError("disk")):
                with self.assertRaises(RuntimeError):
                    bge_setup.convert(source, model, specs)
            self.assertFalse((model / "model.safetensors").exists())
            self.assertFalse((model / "download_manifest.json").exists())
            self.assertEqual(list(model.glob("*.tmp-*")), [])

    def test_mutated_support_file_with_updated_manifest_fails(self):
        for name, algorithm in (("config.json", "git_blob_sha1"), ("tokenizer.json", "sha256")):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                source, specs = write_model(folder, small_state())
                specs = [dict(spec) for spec in specs]
                if algorithm == "git_blob_sha1":
                    for spec in specs:
                        if spec["name"] == name:
                            spec["git_blob_sha1"] = bge_setup.git_blob_sha1(source / name)
                            spec.pop("sha256")
                model = Path(folder) / "model"
                bge_setup.convert(source, model, specs)
                target = model / name
                target.write_text(target.read_text(encoding="utf-8") + "\n", encoding="utf-8")
                manifest_path = model / "download_manifest.json"
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
                for entry in payload["files"]:
                    if entry["name"] == name:
                        entry["size"] = target.stat().st_size
                        entry["sha256"] = bge_setup.sha256_file(target)
                manifest_path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaises(ValueError):
                    bge_setup.verify_manifest(model, specs)

    def test_changed_converter_identity_keeps_existing_checkpoint_valid(self):
        with tempfile.TemporaryDirectory() as folder:
            source, specs = write_model(folder, small_state())
            model = Path(folder) / "model"
            manifest = bge_setup.convert(source, model, specs)
            recorded = manifest["converter_sha256"]
            with patch.object(bge_setup, "self_sha256", return_value="f" * 64):
                reused = bge_setup.convert(source, model, specs)
            self.assertEqual(reused["converter_sha256"], recorded)
            (model / "model.safetensors").write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                bge_setup.verify_manifest(model, specs)

    def test_budget_guard_stops_before_load(self):
        with tempfile.TemporaryDirectory() as folder:
            source, specs = write_model(folder, small_state())
            broken = [dict(spec, size=bge_setup.MAX_TOTAL) for spec in specs]
            with patch.object(bge_setup.torch, "load") as loader:
                with self.assertRaisesRegex(ValueError, "budget"):
                    bge_setup.convert(source, Path(folder) / "model", broken)
                loader.assert_not_called()


class DownloadTests(unittest.TestCase):
    def test_download_uses_pinned_public_source(self):
        with tempfile.TemporaryDirectory() as folder:
            state = small_state()
            source, specs = write_model(folder, state)
            (source / bge_setup.ORIGINAL).unlink()

            def fetch(**kwargs):
                torch.save(state, source / bge_setup.ORIGINAL)

            with patch.object(bge_setup, "hf_hub_download", side_effect=fetch) as downloader:
                bge_setup.download(source, specs)
            kwargs = downloader.call_args.kwargs
            self.assertEqual(kwargs["repo_id"], "BAAI/bge-m3")
            self.assertEqual(kwargs["revision"], bge_setup.REVISION)
            self.assertIs(kwargs["token"], False)
            self.assertEqual(kwargs["endpoint"], "https://huggingface.co")
            self.assertEqual(kwargs["local_dir"], str(source))
            with patch.object(bge_setup, "hf_hub_download") as skipped:
                bge_setup.download(source, specs)
                skipped.assert_not_called()

    def test_mismatched_existing_file_fails_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            source, specs = write_model(folder, small_state())
            (source / "config.json").write_text("{}", encoding="utf-8")
            with patch.object(bge_setup, "hf_hub_download") as downloader:
                with self.assertRaises(ValueError):
                    bge_setup.download(source, specs)
                downloader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
