import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from baseline import Encoded, Model, candidate_scores, fit_model
from boosting_trial import candidate_indices, candidate_labels, candidate_signature, check_scores
from cb_crossfit import row_folds
from encoder import Tokenized, load_components, predict_scores, train_model
from encoder_trial import MODEL, REVISION, SETTINGS, check_model
from llm_rewriting import LLMRewriteTokenized
from llm_rewriting_trial import LLM_REWRITE_SETTINGS
from llm_stack import LLM_DIM, matrix as extended_matrix
from rewriting_trial import exclusive_write
from round2 import PLAN as ROUND2_PLAN, digest


OUTPUT = Path("artifacts/nested_base")
SALT = "nested-base-v1:"
K = 2
MODELS = ("sparse", "legacy", "llm")
SEED = SETTINGS["seed"]


def fold_rows(rows):
    return row_folds(rows, k=K, salt=SALT)


def group_hash(rows):
    payload = json.dumps(sorted({row["group"] for row in rows}), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def matrix_digest(matrix):
    return hashlib.sha256(np.ascontiguousarray(matrix, dtype=np.float32).tobytes()).hexdigest()


def check_fold_partition(data, folds):
    groups = [{data.rows[index]["group"] for index in fold} for fold in folds]
    seen = set()
    for group_set in groups:
        if seen & group_set:
            raise ValueError("Nested base fold groups overlap")
        seen |= group_set
    if seen != {row["group"] for row in data.rows}:
        raise ValueError("Nested base folds do not cover all groups")


def inner_fold_scores(data, folds, fit):
    if not callable(fit):
        raise ValueError("Base fitter is not callable")
    check_fold_partition(data, folds)
    oof = [None] * len(data.candidates)
    models = []
    entries = []
    for number, holdout in enumerate(folds):
        training = [
            index for other, rows in enumerate(folds) if other != number for index in rows
        ]
        if not training:
            raise ValueError("Nested base fold has no training rows")
        holdout_indices = candidate_indices(data, holdout)
        training_indices = candidate_indices(data, training)
        if not holdout_indices:
            raise ValueError("Nested base holdout has no candidates")
        holdout_groups = {data.rows[index]["group"] for index in holdout}
        training_groups = {data.rows[index]["group"] for index in training}
        if holdout_groups & training_groups:
            raise ValueError("Nested base training and holdout groups overlap")
        scores, model = fit(
            [data.rows[index] for index in training], [data.rows[index] for index in holdout])
        values = check_scores(scores, len(holdout_indices), f"nested base holdout {number}")
        for index, value in zip(holdout_indices, values):
            if oof[index] is not None:
                raise ValueError("Nested base candidate OOF assigned more than once")
            oof[index] = value
        models.append(model)
        entries.append({
            "index": number, "holdout_rows": holdout, "training_rows": training,
            "holdout_candidates": holdout_indices, "training_candidates": training_indices,
            "holdout_scores": values,
            "holdout_group_sha256": group_hash([data.rows[index] for index in holdout]),
        })
    if any(value is None for value in oof):
        raise ValueError("Nested base candidate OOF is incomplete")
    return oof, models, entries


def sparse_fitter(seed, device):
    def fit(training, holdout):
        torch.manual_seed(seed)
        train = Encoded(training)
        target = Encoded(holdout)
        checkpoint, _ = fit_model(
            train, target, ROUND2_PLAN["epochs"], device, False, ROUND2_PLAN["learning_rate"])
        model = Model().to(device)
        model.load_state_dict(checkpoint["state_dict"])
        return candidate_scores(model, target, device), checkpoint
    return fit


def legacy_fitter(seed, device):
    def fit(training, holdout):
        torch.manual_seed(seed)
        tokenizer, model = load_components(str(MODEL), device)
        train = Tokenized(training, tokenizer, max_length=SETTINGS["max_length"])
        target = Tokenized(holdout, tokenizer, max_length=SETTINGS["max_length"])
        train_model(
            model, train, device, epochs=SETTINGS["epochs"],
            batch_size=SETTINGS["batch_size"], seed=seed)
        scores = predict_scores(model, target, device)
        checkpoint = {
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "revision": REVISION, "settings": dict(SETTINGS),
        }
        return scores, checkpoint
    return fit


def llm_fitter(seed, annotations, device):
    def fit(training, holdout):
        torch.manual_seed(seed)
        tokenizer, model = load_components(str(MODEL), device)
        settings = LLM_REWRITE_SETTINGS
        train = LLMRewriteTokenized(
            training, tokenizer, annotations, max_length=settings["max_length"],
            suffix_budget=settings["suffix_budget"])
        target = LLMRewriteTokenized(
            holdout, tokenizer, annotations, max_length=settings["max_length"],
            suffix_budget=settings["suffix_budget"])
        train_model(
            model, train, device, epochs=settings["epochs"],
            batch_size=settings["batch_size"], seed=seed)
        scores = predict_scores(model, target, device)
        checkpoint = {
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "revision": REVISION, "settings": dict(settings),
        }
        return scores, checkpoint
    return fit


def base_fitters(outer_fold, annotations, device):
    check_model()
    seed = SEED + outer_fold
    return {
        "sparse": sparse_fitter(seed, device),
        "legacy": legacy_fitter(seed, device),
        "llm": llm_fitter(seed, annotations, device),
    }


def base_oof(rows, annotations=None, outer_fold=0, device=None, fitters=None):
    rows = list(rows)
    if not rows:
        raise ValueError("Nested base needs fit rows")
    data = Encoded(rows)
    folds = fold_rows(rows)
    if fitters is None:
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        fitters = base_fitters(outer_fold, annotations, device)
    if set(fitters) != set(MODELS):
        raise ValueError("Nested base fitter set differs")
    oof = {}
    models = {}
    entries = {}
    for name in MODELS:
        oof[name], models[name], entries[name] = inner_fold_scores(data, folds, fitters[name])
    feature_matrix = extended_matrix(
        data, oof["sparse"], oof["legacy"], oof["llm"], annotations)
    if feature_matrix.shape != (len(data.candidates), LLM_DIM):
        raise ValueError("Nested base feature matrix width differs")
    return {
        "rows": rows, "data": data, "folds": folds, "oof": oof, "models": models,
        "entries": entries, "matrix": feature_matrix, "labels": candidate_labels(data),
        "matrix_sha256": matrix_digest(feature_matrix),
        "candidate_signature": candidate_signature(data),
        "seed": SEED + outer_fold, "outer_fold": outer_fold,
    }


def save_base_artifacts(folder, result):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name in MODELS:
        for number, model in enumerate(result["models"][name]):
            path = folder / f"{name}_{number}.pt"
            with open(path, "xb") as stream:
                torch.save(model, stream)
            hashes[path.name] = digest(path)
    data = result["data"]
    exclusive_write(folder / "scores.json", {
        "order": [row["chat_id"] for row in data.rows],
        "row_ranges": [list(pair) for pair in data.row_ranges],
        "scores": result["oof"],
        "candidates": len(data.candidates),
    })
    models = {}
    for name in MODELS:
        models[name] = {
            "inner": [
                {
                    "index": entry["index"], "training_rows": entry["training_rows"],
                    "holdout_rows": entry["holdout_rows"],
                    "training_candidates": entry["training_candidates"],
                    "holdout_candidates": entry["holdout_candidates"],
                    "holdout_group_sha256": entry["holdout_group_sha256"],
                    "model_sha256": hashes[f"{name}_{entry['index']}.pt"],
                }
                for entry in result["entries"][name]
            ],
            "scores": len(result["oof"][name]),
        }
    exclusive_write(folder / "metadata.json", {
        "salt": SALT, "k": K, "seed": result["seed"], "outer_fold": result["outer_fold"],
        "rows": len(data.rows), "candidates": len(data.candidates),
        "candidate_signature": result["candidate_signature"],
        "matrix_shape": list(result["matrix"].shape),
        "matrix_sha256": result["matrix_sha256"],
        "folds": result["folds"], "models": models,
    })
    return hashes
