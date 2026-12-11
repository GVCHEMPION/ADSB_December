import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
from collections.abc import Mapping
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

REPO_ID = "BAAI/bge-m3"
REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
ENDPOINT = "https://huggingface.co"
LICENSE = "MIT"
PAPER = "2402.03216"
SOURCE = Path("artifacts/models/bge-m3-source")
MODEL = Path("artifacts/models/bge-m3")
MAX_TOTAL = 4_000_000_000
CHUNK = 1024 * 1024
ORIGINAL = "pytorch_model.bin"
PACKAGES = ("torch", "transformers", "huggingface-hub", "safetensors", "tokenizers")
FILES = (
    {"name": ORIGINAL, "size": 2271145830,
     "sha256": "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38"},
    {"name": "tokenizer.json", "size": 17098108,
     "sha256": "21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08"},
    {"name": "sentencepiece.bpe.model", "size": 5069051,
     "sha256": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865"},
    {"name": "config.json", "size": 687,
     "git_blob_sha1": "e6eda1c72da8f9dc30fdd9b69c73d35af3b7a7ad"},
    {"name": "tokenizer_config.json", "size": 444,
     "git_blob_sha1": "dc69ac559dcba2694012009aaa108c614541789a"},
    {"name": "special_tokens_map.json", "size": 964,
     "git_blob_sha1": "b1879d702821e753ffe4245048eee415d54a9385"},
)


def sha256_file(path, chunk=CHUNK):
    hasher = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            hasher.update(block)
    return hasher.hexdigest()


def git_blob_sha1(path):
    hasher = hashlib.sha1(b"blob " + str(Path(path).stat().st_size).encode() + b"\0")
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            hasher.update(block)
    return hasher.hexdigest()


def self_sha256():
    return sha256_file(Path(__file__).resolve())


def code_hashes():
    root = Path(__file__).resolve().parent
    return {name: sha256_file(root / name) for name in ("bge_setup.py", "test_bge_setup.py")
            if (root / name).is_file()}


def package_versions():
    return {name: importlib.metadata.version(name) for name in PACKAGES}


def verify_file(path, spec):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing pinned file: {path}")
    if path.stat().st_size != spec["size"]:
        raise ValueError(f"Pinned file size changed: {path}")
    if "sha256" in spec:
        actual = sha256_file(path)
        if actual != spec["sha256"]:
            raise ValueError(f"Pinned file sha256 changed: {path}")
        return actual
    if "git_blob_sha1" in spec:
        if git_blob_sha1(path) != spec["git_blob_sha1"]:
            raise ValueError(f"Pinned file git blob hash changed: {path}")
        return sha256_file(path)
    raise ValueError(f"Pinned file has no expected hash: {path}")


def check_config(config):
    if config.get("architectures") != ["XLMRobertaModel"]:
        raise ValueError("Pinned config architecture changed")
    if config.get("model_type") != "xlm-roberta":
        raise ValueError("Pinned config model type changed")
    if "auto_map" in config or "trust_remote_code" in config:
        raise ValueError("Pinned config requests remote code")


def verify_source(source_root=SOURCE, files=FILES):
    source_root = Path(source_root)
    if sum(spec["size"] for spec in files) > MAX_TOTAL:
        raise ValueError("Pinned source exceeds total model budget")
    verified = []
    for spec in files:
        actual = verify_file(source_root / spec["name"], spec)
        expected = {key: spec[key] for key in ("sha256", "git_blob_sha1") if key in spec}
        verified.append({"name": spec["name"], "size": spec["size"], "sha256": actual,
                         "expected": expected})
    check_config(json.loads((source_root / "config.json").read_text(encoding="utf-8")))
    return verified


def download(source_root=SOURCE, files=FILES):
    source_root = Path(source_root)
    source_root.mkdir(parents=True, exist_ok=True)
    for spec in files:
        path = source_root / spec["name"]
        if path.exists():
            verify_file(path, spec)
            print(json.dumps({"file": spec["name"], "status": "verified"}), flush=True)
            continue
        hf_hub_download(repo_id=REPO_ID, filename=spec["name"], revision=REVISION,
                        local_dir=str(source_root), token=False, endpoint=ENDPOINT)
        verify_file(path, spec)
        print(json.dumps({"file": spec["name"], "status": "downloaded"}), flush=True)
    return verify_source(source_root, files)


def check_state(state):
    if not isinstance(state, Mapping) or not state:
        raise ValueError("Torch payload is not a non-empty tensor mapping")
    checked = {}
    for key, value in state.items():
        if not isinstance(key, str) or not torch.is_tensor(value):
            raise ValueError("Torch payload contains a non-tensor entry")
        if value.layout != torch.strided:
            raise ValueError(f"Torch payload tensor is not dense: {key}")
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError(f"Torch payload tensor is not finite: {key}")
        checked[key] = value.contiguous()
    return checked


def read_state(path):
    return check_state(torch.load(path, map_location="cpu", weights_only=True))


def verify_roundtrip(path, state):
    loaded = load_file(str(path), device="cpu")
    if set(loaded) != set(state):
        raise ValueError("Converted tensor keys changed")
    for key, value in state.items():
        other = loaded[key]
        if (other.shape != value.shape or other.dtype != value.dtype
                or not torch.equal(other, value)):
            raise ValueError(f"Converted tensor values changed: {key}")


def write_copy(source, target):
    temp = target.with_name(target.name + ".tmp")
    shutil.copyfile(source, temp)
    os.replace(temp, target)


def write_json(path, payload):
    temp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temp, path)


def convert(source_root=SOURCE, model_root=MODEL, files=FILES):
    source_root, model_root = Path(source_root), Path(model_root)
    manifest_path = model_root / "download_manifest.json"
    if manifest_path.exists():
        return verify_manifest(model_root, files)
    source_files = verify_source(source_root, files)
    state = read_state(source_root / ORIGINAL)
    model_root.mkdir(parents=True, exist_ok=True)
    converted = model_root / "model.safetensors"
    temp = converted.with_name(f"{converted.name}.tmp-{os.getpid()}")
    try:
        save_file(state, str(temp), metadata={"format": "pt"})
        verify_roundtrip(temp, state)
        support_bytes = sum(spec["size"] for spec in files if spec["name"] != ORIGINAL)
        if support_bytes + temp.stat().st_size > MAX_TOTAL:
            raise ValueError("Converted model exceeds size budget")
        os.replace(temp, converted)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    for spec in files:
        if spec["name"] != ORIGINAL:
            write_copy(source_root / spec["name"], model_root / spec["name"])
    active = []
    for spec in files:
        if spec["name"] == ORIGINAL:
            continue
        target = model_root / spec["name"]
        active.append({"name": spec["name"], "size": target.stat().st_size,
                       "sha256": sha256_file(target)})
    active.append({"name": converted.name, "size": converted.stat().st_size,
                   "sha256": sha256_file(converted)})
    dtypes = {}
    for value in state.values():
        key = str(value.dtype)
        dtypes[key] = dtypes.get(key, 0) + 1
    manifest = {
        "repo": REPO_ID,
        "origin": f"{ENDPOINT}/{REPO_ID}",
        "revision": REVISION,
        "license": LICENSE,
        "paper": PAPER,
        "architecture": "XLMRobertaModel",
        "files": active,
        "source": {
            "root": str(source_root),
            "files": source_files,
            "original": next(entry for entry in source_files if entry["name"] == ORIGINAL),
        },
        "conversion": {
            "weights_only": True,
            "map_location": "cpu",
            "strict": True,
            "metadata_format": "pt",
            "key_count": len(state),
            "parameter_count": int(sum(value.numel() for value in state.values())),
            "dtypes": dtypes,
        },
        "packages": package_versions(),
        "code_sha256": code_hashes(),
        "converter_sha256": self_sha256(),
        "total_bytes": sum(entry["size"] for entry in active),
    }
    write_json(manifest_path, manifest)
    return verify_manifest(model_root, files)


def verify_manifest(model_root=MODEL, files=FILES):
    model_root = Path(model_root)
    manifest_path = model_root / "download_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing model manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("repo") != REPO_ID or manifest.get("revision") != REVISION:
        raise ValueError("Model manifest is not for the pinned revision")
    support = {spec["name"] for spec in files if spec["name"] != ORIGINAL}
    recorded = {entry["name"]: entry for entry in manifest.get("files", [])}
    if set(recorded) != support | {"model.safetensors"}:
        raise ValueError("Model manifest file set changed")
    for name, entry in recorded.items():
        target = model_root / name
        if target.stat().st_size != entry["size"] or sha256_file(target) != entry["sha256"]:
            raise ValueError(f"Model artifact changed: {name}")
    for item in model_root.iterdir():
        if item.suffix in {".bin", ".pt", ".pth", ".py"}:
            raise ValueError(f"Unexpected pickle or code file: {item.name}")
    check_config(json.loads((model_root / "config.json").read_text(encoding="utf-8")))
    original = manifest.get("source", {}).get("original", {})
    pinned = next(spec for spec in files if spec["name"] == ORIGINAL)
    if (original.get("name") != ORIGINAL or original.get("size") != pinned["size"]
            or original.get("sha256") != pinned["sha256"]):
        raise ValueError("Source weights origin changed")
    if manifest.get("converter_sha256") != self_sha256():
        raise ValueError("Converter changed since conversion")
    total = sum(entry["size"] for entry in recorded.values())
    if manifest.get("total_bytes") != total or total > MAX_TOTAL:
        raise ValueError("Model artifact exceeds size budget")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    if args.verify_only:
        manifest = verify_manifest()
        status = "verified"
    elif (MODEL / "download_manifest.json").exists():
        manifest = verify_manifest()
        status = "verified_reuse"
    else:
        download()
        print(json.dumps({"source": str(SOURCE), "status": "verified"}), flush=True)
        manifest = convert()
        status = "converted"
    print(json.dumps({"model": str(MODEL), "status": status,
                      "revision": manifest["revision"],
                      "manifest_sha256": sha256_file(MODEL / "download_manifest.json")}),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
