import argparse
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from bge_setup import ENDPOINT, MAX_TOTAL, sha256_file, verify_file
from boosting_trial import read_json
from timeline_trial import exclusive_write


ROOT = Path("artifacts/encoder_sweep/models")
REPOS = {
    "kasya": ("Quakeer444/Kasya-embed-150M", "852321007b9259b88526f6146ca6ed85a1acf139"),
    "user2_small": ("deepvk/USER2-small", "23f65b34cf7632032061f5cc66c14714e6d4cee4"),
    "user2": ("deepvk/USER2-base", "94bbff0cc696f26dc93b275fc874657727df0c29"),
    "ru_small": ("MTSAIR/RuModernBertSmall", "d3a019b2d1dab84c71763c9eb1bd29635bd0ee37"),
    "ru_base": ("MTSAIR/RuModernBertBase", "0349fc55356f1de8db5ddc16e259048f881eab05"),
    "user_bge": ("deepvk/USER-bge-m3", "0cc6cfe48e260fb0474c753087a69369e88709ae"),
}
REQUIRED = {"config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"}
ALLOWED = REQUIRED | {"special_tokens_map.json", "sentencepiece.bpe.model"}
PLAN = ROOT / "sources.json"


def sources():
    api = HfApi(token=False, endpoint=ENDPOINT)
    plan = {}
    for key, (repo, revision) in REPOS.items():
        info = api.model_info(repo, revision=revision, files_metadata=True, timeout=30)
        if info.sha != revision or info.id.lower() != repo.lower():
            raise ValueError(f"Unverified revision: {repo}")
        files = {}
        for item in info.siblings:
            if item.rfilename not in ALLOWED:
                continue
            checksum = {"sha256": item.lfs.sha256} if item.lfs else {"git_blob_sha1": item.blob_id}
            files[item.rfilename] = {"size": item.size, **checksum}
        plan[key] = {"repo": repo, "revision": revision, "files": files}
    return plan


def check(plan):
    if set(plan) != set(REPOS):
        raise ValueError("Unexpected model list")
    total = 0
    for key, entry in plan.items():
        files = entry["files"]
        if (entry["repo"], entry["revision"]) != REPOS[key] or not REQUIRED <= set(files) <= ALLOWED:
            raise ValueError(f"Invalid source: {key}")
        if len(files["model.safetensors"].get("sha256", "")) != 64:
            raise ValueError("Missing weight hash")
        for spec in files.values():
            if spec["size"] <= 0:
                raise ValueError("Empty file")
            total += spec["size"]
    if total >= MAX_TOTAL:
        raise ValueError("Download budget exceeded")
    return total


def model_dir(key, download=False):
    if sha256_file(PLAN) != "9267b99a33918d2eff74662ac53d6728592dca4135f8a9ba560e423af2df1ed8":
        raise ValueError("Pinned HF metadata changed")
    plan = read_json(PLAN)
    check(plan)
    entry = plan[key]
    directory = ROOT / key
    for name, spec in entry["files"].items():
        path = directory / name
        if download and not path.exists():
            hf_hub_download(repo_id=entry["repo"], revision=entry["revision"], filename=name,
                            local_dir=str(directory), token=False, endpoint=ENDPOINT)
        verify_file(path, spec)
    if any(p.name not in entry["files"] for p in directory.iterdir() if p.name != ".cache"):
        raise ValueError("Unexpected local model file")
    return directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("plan", "download", "verify"))
    args = parser.parse_args()
    if args.action == "plan":
        manifest = sources()
        print("Total bytes:", check(manifest))
        exclusive_write(PLAN, manifest)
    else:
        for key in REPOS:
            print(model_dir(key, args.action == "download"), "verified", flush=True)
