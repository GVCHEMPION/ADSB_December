import torch

from baseline import Encoded, load_rows
from boosting_trial import read_json
from llm_final import check_join
from llm_final_annotations import load_external_annotations
from reserve_common import metric_line
from round2 import digest, metrics
from sixth_check import BGE, ROOT, V5, gate, infer, inputs_checked, train
from sweep_audit import replay
from sweep_trial import protected
from timeline_trial import exclusive_write
from v5_final import checked, require


def main():
    torch.set_num_threads(4)
    require(not (ROOT / "val.json").exists(), "Already evaluated")
    marker = read_json(ROOT / "val_started.json")
    require(marker == read_json(ROOT / "fit_audit.json") == dict(
        fit=digest(ROOT / "fit.json"), state=inputs_checked()), "Audit changed")
    require(digest("val.csv") == "19d424038a373db9539ddcbbd61371c309a034bc66d46dbd2610403ff60823e6",
            "Validation data changed")
    prior = checked(V5 / "val_report.json", "3684213421c9dbc88c31ea85c9e1da1f030b8a8ad1d8f8810f9a44e5ea29ed1c")
    raw = checked(BGE / "val_predictions.json", "916cd2dedb11ef36433819a043894f21aa59eca3daf136636c7d762188b9b0bc")
    rows, tags = load_external_annotations("val")
    require(len(rows) == 3621 and all("target" not in r for r in rows), "Unexpected validation inputs")
    path = ROOT / "val_predictions.json"
    if not path.exists():
        report, trained = train()
        require(report == read_json(ROOT / "fit.json"), "Fit replay differs")
        result = infer(trained, report["thresholds"], Encoded(rows), tags, raw)
        exclusive_write(path, dict(result, fit=marker["fit"]))
    result = read_json(path)
    require(result["fit"] == marker["fit"] and result["order"] == raw["order"] and
            result["thresholds"] == read_json(ROOT / "fit.json")["thresholds"], "Prediction drift")
    gold = load_rows("val.csv")
    check_join(rows, gold)
    m = metrics(gold, result["texts"])
    result.update(metrics=m, passed=gate(m, prior["metrics"]), predictions_sha256=digest(path))
    replay(gold, result)
    protected()
    exclusive_write(ROOT / "val.json", result)
    print(metric_line(m), result["passed"])


if __name__ == "__main__":
    main()
