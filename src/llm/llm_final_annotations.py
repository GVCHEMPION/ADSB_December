import argparse
import hashlib
import json
import os
from pathlib import Path

import llm_ablation
import llm_rewriting
from baseline import fingerprint, load_rows
from llm_pilot import (
    _get_json, create_plan, digest, endpoint, load_runtime_manifest, read_json,
    verify_model_alias, verify_runtime_unchanged,
)


OUTPUT = Path("artifacts/llm_final_annotations")
FIT = Path("artifacts/llm_final")
PROTOCOL = "llm-final-annotations-v1"
SPLITS = ("val", "test")
INPUTS = {"val": "val.csv", "test": "test.csv"}
OUTPUT_FILES = ("gen_plan.json", "annotations.jsonl", "generation_report.json", "external.json")
CV_REPORT = Path("artifacts/llm_stack/report.json")
CV_AUDIT = Path("artifacts/llm_stack/audit.json")
GENERATOR_SOURCES = tuple(llm_rewriting.GENERATION_SOURCES)
WRAPPER_SOURCES = tuple(dict.fromkeys((
    "llm_final_annotations.py", "test_llm_final_annotations.py", *GENERATOR_SOURCES,
)))


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sanitize_row(row):
    return {
        "chat_id": row["chat_id"], "vertical": row["vertical"],
        "messages": row["messages"], "group": fingerprint(row),
    }


def rows_digest(rows):
    payload = [
        [row["chat_id"], row["vertical"], row["group"], llm_rewriting.source_sha256(row)]
        for row in rows
    ]
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return _sha(canonical)


def wrapper_source_hashes():
    return {name: digest(name) for name in WRAPPER_SOURCES}


def selected_cv_hashes():
    return {
        "artifacts/llm_stack/report.json": digest(CV_REPORT),
        "artifacts/llm_stack/audit.json": digest(CV_AUDIT),
    }


def frozen_state(manifest):
    return {
        "source_sha256": llm_rewriting.source_hashes(),
        "data_sha256": llm_rewriting.data_hashes(),
        "runtime_manifest": manifest,
        "runtime_manifest_sha256": digest(manifest["actual"]["runtime_manifest_path"]),
    }


def external_metadata(split, rows, state):
    return {
        "protocol": PROTOCOL,
        "split": split,
        "input": INPUTS[split],
        "input_sha256": digest(INPUTS[split]),
        "rows": len(rows),
        "rows_sha256": rows_digest(rows),
        "source_sha256": wrapper_source_hashes(),
        "base_source_sha256": state["source_sha256"],
        "base_data_sha256": state["data_sha256"],
        "runtime_manifest_sha256": state["runtime_manifest_sha256"],
        "runtime_actual": state["runtime_manifest"]["actual"],
        "selected_cv_sha256": selected_cv_hashes(),
    }


def check_external_state(external, split, rows):
    if not isinstance(external, dict) or external.get("protocol") != PROTOCOL:
        raise ValueError("external annotation protocol differs")
    if external.get("split") != split or external.get("input") != INPUTS[split]:
        raise ValueError("external annotation split differs")
    if external.get("input_sha256") != digest(INPUTS[split]):
        raise ValueError("external annotation input changed")
    if external.get("rows") != len(rows) or external.get("rows_sha256") != rows_digest(rows):
        raise ValueError("external annotation rows changed")
    if external.get("source_sha256") != wrapper_source_hashes():
        raise ValueError("external annotation source changed")
    if external.get("base_source_sha256") != llm_rewriting.source_hashes():
        raise ValueError("external annotation generator source changed")
    if external.get("base_data_sha256") != llm_rewriting.data_hashes():
        raise ValueError("external annotation data changed")
    if external.get("selected_cv_sha256") != selected_cv_hashes():
        raise ValueError("external annotation selected CV changed")
    actual = external.get("runtime_actual")
    if not isinstance(actual, dict):
        raise ValueError("external annotation runtime is missing")
    if external.get("runtime_manifest_sha256") != actual.get("runtime_manifest_sha256"):
        raise ValueError("external annotation runtime manifest hash differs")
    verify_runtime_unchanged(actual)


def _strict_passed_gate(fit_directory, report_path):
    from llm_final import require_passed
    return require_passed(fit_directory, report_path=report_path)


def require_passed_report(path=None, fit_directory=FIT):
    path = Path(FIT / "val_report.json") if path is None else Path(path)
    fit_directory = Path(fit_directory)
    try:
        report = read_json(path)
    except OSError:
        raise ValueError("validation report is missing") from None
    if report.get("phase") != "val_evaluated" or report.get("selected") != "catboost":
        raise ValueError("validation report is not a selected catboost evaluation")
    if report.get("passed") is not True:
        raise ValueError("validation report did not pass")
    hashes = report.get("model_sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("validation report model hashes are missing")
    try:
        plan_sha = digest(fit_directory / "plan.json")
        fit_sha = digest(fit_directory / "fit_report.json")
    except OSError:
        raise ValueError("fit artifacts are missing") from None
    if report.get("fit_plan_sha256") != plan_sha:
        raise ValueError("validation report fit plan hash differs")
    if report.get("fit_report_sha256") != fit_sha:
        raise ValueError("validation report fit report hash differs")
    for name, sha in hashes.items():
        if not isinstance(name, str) or not isinstance(sha, str):
            raise ValueError("validation report model hashes are invalid")
        try:
            actual = digest(fit_directory / name)
        except OSError:
            raise ValueError("validated model artifact is missing") from None
        if actual != sha:
            raise ValueError("validated model artifact changed")
    for key in ("source_sha256", "annotation_sha256"):
        value = report.get(key)
        if not isinstance(value, dict) or not value:
            raise ValueError(f"validation report {key} is missing")
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in value.items()):
            raise ValueError(f"validation report {key} is invalid")
    _strict_passed_gate(fit_directory, path)
    return report


def load_external_rows(split, val_report_path=None, fit_directory=FIT):
    if split not in SPLITS:
        raise ValueError("unknown annotation split")
    if split == "test":
        require_passed_report(val_report_path, fit_directory)
    rows = [sanitize_row(row) for row in load_rows(INPUTS[split])]
    if not rows:
        raise ValueError("external annotation split is empty")
    return rows


def load_external_annotations(split, directory=None, val_report_path=None, fit_directory=FIT):
    directory = Path(directory) if directory is not None else OUTPUT / split
    try:
        external = read_json(directory / "external.json")
    except OSError:
        raise ValueError("external annotation metadata is missing") from None
    rows = load_external_rows(split, val_report_path, fit_directory)
    check_external_state(external, split, rows)
    annotations = llm_rewriting.load_annotations(directory, rows)
    return rows, annotations


def prepare_output(output):
    output = Path(output)
    existing = [name for name in OUTPUT_FILES if (output / name).exists()]
    if existing:
        raise FileExistsError(f"final annotation output already started: {existing}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def generate(split, runtime_manifest, output=OUTPUT, workers=None, timeout=120,
             report_path=None, fit_directory=FIT):
    if split not in SPLITS:
        raise ValueError("unknown annotation split")
    folder = prepare_output(Path(output) / split)
    env_key = os.environ.get("ADSB_LLM_API_KEY_FILE")
    if not env_key:
        raise SystemExit("ADSB_LLM_API_KEY_FILE is required")
    manifest = load_runtime_manifest(
        runtime_manifest, llm_ablation.MODEL_PIN, allowed_reasoning=("auto",))
    workers = llm_rewriting.validate_workers(workers, manifest)
    if Path(env_key).resolve() != Path(manifest["api_key_file"]).resolve():
        raise ValueError("environment API key file differs from runtime manifest")
    base_url = manifest["endpoint"]
    alias = manifest["model_alias"]
    health = _get_json(endpoint(base_url, "/health"), timeout)
    if not isinstance(health, dict) or health.get("status") != "ok":
        raise RuntimeError("llama.cpp health check failed")
    verify_model_alias(base_url, alias, timeout)
    rows = load_external_rows(split, report_path, fit_directory)
    state = frozen_state(manifest)
    external = external_metadata(split, rows, state)
    check_external_state(external, split, rows)
    entries = llm_rewriting.prepare_entries(rows)
    llm_rewriting.tokenize_entries(entries, base_url, workers, timeout)
    plan = llm_rewriting.build_plan(entries, state, workers)
    create_plan(folder / "gen_plan.json", plan)
    llm_rewriting._exclusive_json(folder / "external.json", external)
    records = llm_rewriting.run_annotations(entries, folder, alias, base_url, workers, timeout)
    llm_rewriting.check_generation_state(state)
    check_external_state(external, split, rows)
    report = llm_rewriting.build_report(records)
    report.update({
        "plan_sha256": digest(folder / "gen_plan.json"),
        "annotations_sha256": digest(folder / "annotations.jsonl"),
        "external_sha256": digest(folder / "external.json"),
        "source_sha256": state["source_sha256"],
        "data_sha256": state["data_sha256"],
        "runtime_manifest_sha256": state["runtime_manifest_sha256"],
        "runtime_actual": state["runtime_manifest"]["actual"],
    })
    llm_rewriting._exclusive_json(folder / "generation_report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--runtime-manifest", required=True)
    parser.add_argument("--output", default=str(OUTPUT))
    parser.add_argument("--report", default=None)
    parser.add_argument("--fit-directory", default=str(FIT))
    parser.add_argument("--workers", type=int, default=llm_ablation.CONCURRENCY)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.resume:
        parser.error("--resume is not supported; run one uninterrupted generation")
    generate(args.split, args.runtime_manifest, args.output, args.workers, args.timeout,
             args.report, args.fit_directory)


if __name__ == "__main__":
    main()
