from pathlib import Path

import torch

import bge_smoke
import sweep_encoder
from baseline import Encoded, partition
from bge_trial import encode_split, encoder_predict
from boosting_trial import assert_partition, candidate_signature, read_json
from fusion_trial import check_alignment
from llm_final import final_training_rows
from multi_encoder import NAMES
from round2 import digest
from sweep_gpu import clear
from sweep_models import model_dir
from sweep_trial import OUT, inputs, protected
from timeline_trial import exclusive_write
from v5_final import require


ROOT = Path("artifacts/sixth_fit")
BGE = Path("artifacts/bge_m3_final")
MODELS = NAMES[:3]


def context():
    rows, tags = inputs()
    splits = partition(rows)
    assert_partition(splits)
    fit, tune = final_training_rows(splits), splits["tune"]
    require((len(fit), len(tune)) == (16880, 2979), "Unexpected final split")
    ref = read_json(BGE / "encoder_fit.json")
    require(ref["rows"] == [r["chat_id"] for r in fit] and
            ref["groups"] == [r["group"] for r in fit], "Fit order mismatch")
    tune = Encoded(tune)
    raw = read_json(BGE / "encoder_tune.json")
    require(raw["order"] == [r["chat_id"] for r in tune.rows] and
            raw["candidate_signature"] == candidate_signature(tune), "Tune order mismatch")
    return fit, tune, tags


def binding():
    proof = OUT / "verify_all/decision_audit.json"
    cv = read_json(proof)
    require(cv["verified"] and cv["passed"] and cv["improved"] == 5 and
            cv["metrics"]["macro_f1"] == 0.8686149877137089, "CV not accepted")
    require(digest(BGE / "fit_report.json") ==
            "4d5848411764fac15c5fe0ad6cb4dff0059cc75c465b43ab4d4107e37e1d883b", "BGE changed")
    files = [proof, BGE / "encoder_fit.json", BGE / "encoder_tune.json", "train.csv",
             "sixth-plan.md", "sixth_fit.py", "sweep_encoder.py", "sweep_models.py",
             "bge_trial.py", "llm_rewriting.py", "verify_all.py", "service_verify.py", "multi_encoder.py"]
    return {str(p): digest(p) for p in files}


def build(name):
    aux = name == "kasya_aux"
    return sweep_encoder.build(model_dir("kasya" if aux else name), "cuda", 2841, auxiliary=aux)


def fit_one(name, fit, tune, tags):
    clear()
    free, total = torch.cuda.mem_get_info()
    cap = bge_smoke.memory_cap(free, total)
    torch.cuda.memory.set_per_process_memory_fraction(cap / total)
    tok, model = build(name)
    data = encode_split(fit, tok, tags)
    require(candidate_signature(data) == read_json(BGE / "encoder_fit.json")["candidate_signature"],
            "Train candidate drift")
    history = sweep_encoder.train(model, data, "cuda", 2841, micro=8, bf16=True, auxiliary=name == "kasya_aux")
    encoded = encode_split(tune.rows, tok, tags)
    check_alignment(tune, encoded)
    scores = encoder_predict(model, encoded, "cuda")
    peak = torch.cuda.max_memory_reserved()
    require(peak <= cap, "Memory cap exceeded")
    file = ROOT / f"{name}.pt"
    with file.open("xb") as stream:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, stream)
    exclusive_write(file.with_suffix(".json"), dict(history=history, weights=digest(file), peak=peak,
                                                    cap=cap, scores=scores, signature=candidate_signature(tune)))


def reload(name):
    file = ROOT / f"{name}.pt"
    record = read_json(file.with_suffix(".json"))
    require(record["weights"] == digest(file), "Checkpoint mismatch")
    tok, model = build(name)
    model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return tok, model.eval(), record


def main():
    torch.set_num_threads(4)
    fit, tune, tags = context()
    state = binding()
    ROOT.mkdir(exist_ok=True)
    plan = ROOT / "plan.json"
    if not plan.exists():
        exclusive_write(plan, state)
    require(read_json(plan) == state, "Fit binding changed")
    result = {}
    for name in MODELS:
        print("FIT", name, flush=True)
        if not (ROOT / f"{name}.json").exists():
            fit_one(name, fit, tune, tags)
        clear()
        tok, model, record = reload(name)
        data = encode_split(tune.rows, tok, tags)
        check_alignment(tune, data)
        scores = encoder_predict(model, data, "cuda")
        require(record["signature"] == candidate_signature(tune) and scores == record["scores"],
                "Tune replay differs")
        del model
        result[name] = digest(ROOT / f"{name}.json")
        print("REPLAY", name, len(scores), "exact", flush=True)
    protected()
    require(binding() == state, "Fit inputs changed")
    exclusive_write(ROOT / "encoder_audit.json", dict(verified=True, plan=digest(plan), reports=result))


if __name__ == "__main__":
    main()
