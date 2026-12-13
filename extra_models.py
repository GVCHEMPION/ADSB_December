from pathlib import Path

from huggingface_hub import hf_hub_download

from bge_setup import ENDPOINT, verify_file


ROOT = Path("artifacts/extra_sweep/models")
REPOS = {
    "rosberta": ("ai-forever/ru-en-RoSBERTa", "89fb1651989adbb1cfcfdedafd7d102951ad0555"),
    "frida": ("ai-forever/FRIDA", "850455b605544a944739b25f81ddf812b6e3d0d5"),
}
FILES = {
    "rosberta": {
        "config.json": (715, "8706aaa5ea6363f4483b727d6d9078ec7727019f"),
        "tokenizer.json": (5986394, "0503189e65ec41840c6209838a327555fc80dffc"),
        "tokenizer_config.json": (1211, "704d1afc1beba2d28ed5b98eba324e95b388dfec"),
        "model.safetensors": (1614876488, "afcb28012e36e06c978c3724728dd4b307be21df273eb42453ea69a65d29148e"),
    },
    "frida": {
        "config.json": (823, "d81fbec6157c756b73945731a0739880aa23ea65"),
        "tokenizer.json": (5592981, "9e227e04bd74483855b046cdd236058fecc9b937"),
        "tokenizer_config.json": (1187, "57490e5c65f6b9b7217f47dda3695a915273055d"),
        "model.safetensors": (3293631728, "f48a05972031f3e9b4799b548a148215097f148332c8a68c3bf575497d6a0d43"),
    },
}
for files in FILES.values():
    files["special_tokens_map.json"] = (958, "14f7c9ed7b0bde6d23ee7b6a24ac2996789d1a0b")


def verify(key, name, download=False):
    repo, rev = REPOS[key]
    directory = ROOT / key
    path = directory / name
    size, checksum = FILES[key][name]
    if download and not path.exists():
        hf_hub_download(repo_id=repo, revision=rev, filename=name, token=False,
                        endpoint=ENDPOINT, local_dir=str(directory))
    kind = "sha256" if name == "model.safetensors" else "git_blob_sha1"
    verify_file(path, {"size": size, kind: checksum})


def model_dir(key):
    for name in FILES[key]:
        verify(key, name)
    directory = ROOT / key
    if {p.name for p in directory.iterdir()} - {".cache", *FILES[key]}:
        raise ValueError("Unexpected local model file")
    return directory


if __name__ == "__main__":
    print(sum(size for files in FILES.values() for size, _ in files.values()), flush=True)
    for weights in (False, True):
        for key in REPOS:
            for name in FILES[key]:
                if (name == "model.safetensors") == weights:
                    verify(key, name, download=True)
                    print(key, name, "verified", flush=True)
