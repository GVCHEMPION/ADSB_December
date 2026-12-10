from pathlib import Path

from boosting_trial import read_json
from cb_crossfit_trial import check_pooled_alignment, summarize as summarize_core
from chain_final import require_chain_cv
from round2 import digest, metrics, outer_split


CONTROL = Path("artifacts/chain_crossfit/cv")
CONTROL_MACRO = 0.8442515837449429
VERTICALS = ("Goods", "Realty", "Services", "Transport")


def load_control(context):
    documents = require_chain_cv(
        context, read_json("artifacts/llm_rewriting_cv/plan.json"))
    records, texts, fold_metrics = [], [], []
    bindings = {
        name: digest(CONTROL / name)
        for name in ("plan.json", "report.json", "audit.json")
    }
    for fold in range(5):
        relative = f"fold_{fold}/evaluation.json"
        payload = read_json(CONTROL / relative)
        expected = outer_split(context["rows"], fold)["evaluation"]
        check_pooled_alignment(payload["records"], payload["predictions"], {
            "records": expected, "texts": [None] * len(expected),
        })
        result = metrics(payload["records"], payload["predictions"])
        if result != payload["metrics"] or result != documents["report"]["folds"][fold]["metrics"]:
            raise ValueError(f"Frozen chain control fold {fold} metrics differ")
        records.extend(payload["records"])
        texts.extend(payload["predictions"])
        fold_metrics.append(result)
        bindings[relative] = digest(CONTROL / relative)
    result = metrics(records, texts)
    if result != documents["report"]["metrics"] or result["macro_f1"] != CONTROL_MACRO:
        raise ValueError("Frozen chain control pooled metrics differ")
    return {
        "name": "frozen_v4_chain", "records": records, "texts": texts,
        "metrics": result, "macro_f1": result["macro_f1"],
        "fold_metrics": fold_metrics, "report_sha256": bindings["report.json"],
        "bindings": bindings,
    }


def summarize(records, texts, control, folds, variant):
    result = summarize_core(records, texts, control, folds)
    result["winner"] = variant if result["passed"] else None
    result["gates"]["primary_macro_interval"]["criterion"] = (
        "99% paired group interval low > 0 and exact macro-F1 > frozen v4 chain")
    return result


def metric_line(result):
    return {
        "macro_f1": result["macro_f1"],
        **{vertical: result[vertical]["f1"] for vertical in VERTICALS},
    }
