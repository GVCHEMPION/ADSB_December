from pathlib import Path

import torch

import bge_smoke
import extra_models
import sweep_encoder
from bge_trial import encode_split, encoder_predict
from boosting_trial import candidate_signature, read_json
from fusion_trial import check_alignment
from round2 import digest
from seven_eval import BASE, verified
from sixth_fit import BGE, context
from sweep_gpu import clear, frozen_digest
from sweep_trial import OUT, protected
from timeline_trial import exclusive_write
from v5_final import require


ROOT = Path("artifacts/seven_fit")
MODEL = ROOT / "rosberta.pt"
WINNER = OUT / "seven_union_both"


def accepted():
    proof = read_json(WINNER / "vs_v6.json")
    require(proof["passed"] and proof["audit"] == digest(WINNER / "decision_audit.json")
            and proof["reference"] == digest(BASE / "decision_audit.json")
            and proof["metrics"]["macro_f1"] == 0.8725452707928085, "CV gate failed")
    for i in range(5):
        require(verified(WINNER, i)["metadata"]["code"] == digest("seven_union.py"), "Rule drift")
    protected()


def build():
    return sweep_encoder.build(extra_models.model_dir("rosberta"), "cuda", 2841)


def score(tok, model, data, tags):
    encoded = encode_split(data.rows, tok, tags)
    check_alignment(data, encoded)
    return encoder_predict(model, encoded, "cuda")


def reload():
    state = read_json(ROOT / "rosberta.json")
    require(state["weights"] == digest(MODEL) and state["code"] == digest(__file__), "Weights drift")
    tok, model = build()
    model.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
    return tok, model.eval(), state


def main():
    torch.set_num_threads(4)
    accepted()
    fit, tune, tags = context()
    ROOT.mkdir(exist_ok=False)
    free, total = torch.cuda.mem_get_info()
    cap = bge_smoke.memory_cap(free, total)
    torch.cuda.memory.set_per_process_memory_fraction(cap / total)
    tok, model = build()
    frozen = frozen_digest(model)
    train = encode_split(fit, tok, tags)
    require(candidate_signature(train) == read_json(BGE / "encoder_fit.json")["candidate_signature"],
            "Train candidates changed")
    history = sweep_encoder.train(model, train, "cuda", 2841, micro=8, bf16=True)
    scores = score(tok, model, tune, tags)
    require(frozen_digest(model) == frozen and torch.cuda.max_memory_reserved() <= cap, "Training drift")
    with MODEL.open("xb") as stream:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, stream)
    exclusive_write(ROOT / "rosberta.json", dict(weights=digest(MODEL), scores=scores, history=history,
                                                code=digest(__file__), signature=candidate_signature(tune)))
    del model, train
    clear()
    tok, model, state = reload()
    require(state["scores"] == score(tok, model, tune, tags), "Tune replay failed")
    exclusive_write(ROOT / "audit.json", dict(encoder=digest(ROOT / "rosberta.json"),
                                             cv=digest(WINNER / "vs_v6.json")))
    print("Exact replay", len(scores))


if __name__ == "__main__":
    main()
