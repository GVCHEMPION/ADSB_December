"""Explicit pause/resume control for the bound BGE-M3 CV worker.

prepare binds one native leaf python.exe running ``-u bge_trial.py`` or
``-u sweep_gpu.py`` whose
process chain contains the repository venv launcher. status is read-only.
pause and resume require ``--confirm-pid`` matching the bound PID and re-check
the exact identity immediately before calling the approved PsSuspend binary.

The identity check and the PsSuspend call are separate steps: PID reuse in the
small window between them cannot be fully excluded. No background monitor,
schedule, retry, fallback, or broad process-name signal exists by design.
"""

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

TOOL_SHA256 = "09f76ced3e479fbfbbddb7cbe002c32011eda9f8cb7d60d8a3aa04b51cff3ffa"
TOOL_VERSION = "1.09"
PUBLISHER = "microsoft corporation"
WORKER_SCRIPTS = ("bge_trial.py", "sweep_gpu.py")
PYTHON_NAMES = {"python.exe"}

CIM_SCRIPT = (
    "$ErrorActionPreference='Stop'\n"
    "$items=@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
    "Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine,"
    "@{Name='CreationDate';Expression={$_.CreationDate.ToUniversalTime().ToString('o')}})\n"
    "if($items.Count -eq 0){'[]'}else{"
    "ConvertTo-Json -InputObject $items -Depth 3 -Compress}\n"
)


class PauseError(Exception):
    """A control precondition failed; no signal was sent."""


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def find_root(start=None):
    start = Path(start) if start is not None else Path(__file__).resolve().parent
    for parent in (start, *start.parents):
        if (parent / "artifacts" / "pause_control" / "pssuspend64.exe").is_file():
            return parent
    for parent in (start, *start.parents):
        if (parent / ".git").exists():
            return parent
    raise PauseError("repository root not found")


def pause_dir():
    return find_root() / "artifacts" / "pause_control"


def tool_path():
    return pause_dir() / "pssuspend64.exe"


def target_path():
    return pause_dir() / "target.json"


def audit_path():
    return pause_dir() / "actions.jsonl"


def run_powershell(script, timeout=60):
    exe = shutil.which("pwsh") or shutil.which("powershell")
    if not exe:
        raise PauseError("PowerShell not found")
    prefix = "$OutputEncoding=[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
    try:
        proc = subprocess.run(
            [exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
             "-Command", prefix + script],
            capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise PauseError(f"PowerShell failed: {exc}") from exc
    return proc.returncode, proc.stdout, proc.stderr


def ps_quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def proof_script(tool):
    path = ps_quote(tool)
    return (
        f"$f={path}\n"
        "$v=(Get-Item -LiteralPath $f).VersionInfo.FileVersion\n"
        "$sig=Get-AuthenticodeSignature -LiteralPath $f\n"
        "$key='HKCU:\\Software\\Sysinternals\\PsSuspend'\n"
        "$eula=$null\n"
        "if(Test-Path -LiteralPath $key){$eula=(Get-ItemProperty -LiteralPath $key "
        "-Name EulaAccepted -ErrorAction SilentlyContinue).EulaAccepted}\n"
        "[pscustomobject]@{FileVersion=[string]$v;Status=[string]$sig.Status;"
        "Subject=[string]$sig.SignerCertificate.Subject;EulaAccepted=$eula} | "
        "ConvertTo-Json -Compress\n"
    )


def validate_tool(sha, info):
    if sha.lower() != TOOL_SHA256.lower():
        raise PauseError(f"tool sha256 mismatch: {sha}")
    status = str(info.get("Status") or "")
    if status != "Valid":
        raise PauseError(f"tool signature status is not Valid: {status or 'missing'}")
    subject = str(info.get("Subject") or "")
    if PUBLISHER not in subject.lower():
        raise PauseError(f"tool signer is not Microsoft: {subject or 'missing'}")
    version = str(info.get("FileVersion") or "")
    if version != TOOL_VERSION:
        raise PauseError(f"tool version {version or 'missing'} is not {TOOL_VERSION}")
    eula = info.get("EulaAccepted") in (1, "1", True)
    return {
        "sha256": sha.lower(),
        "file_version": version,
        "signer": subject,
        "signature_status": status,
        "eula_accepted": eula,
    }


def tool_proof(require_eula=False):
    tool = tool_path()
    if not tool.is_file():
        raise PauseError(f"approved tool missing: {tool}")
    sha = hashlib.sha256(tool.read_bytes()).hexdigest()
    rc, out, err = run_powershell(proof_script(tool))
    if rc != 0:
        raise PauseError(f"tool verification failed: {err.strip()}")
    try:
        info = json.loads(out)
    except json.JSONDecodeError as exc:
        raise PauseError("tool verification output is not JSON") from exc
    if not isinstance(info, dict):
        raise PauseError("tool verification output is not an object")
    proof = validate_tool(sha, info)
    if require_eula and not proof["eula_accepted"]:
        raise PauseError(
            "PsSuspend EULA is not accepted; run prepare --accept-eula in a "
            "foreground shell")
    return proof


def query_processes():
    rc, out, err = run_powershell(CIM_SCRIPT)
    if rc != 0:
        raise PauseError(f"process query failed: {err.strip()}")
    data = json.loads(out.strip() or "[]")
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise PauseError("unexpected process query output")
    return data


def command_parts(command):
    if not command:
        return []
    try:
        parts = shlex.split(command, posix=False)
    except ValueError:
        return []
    return [
        part[1:-1] if len(part) >= 2 and part[0] == part[-1] == '"' else part
        for part in parts
    ]


def under_venv(path, root):
    if not path:
        return False
    expected = os.path.normcase(str(Path(root) / ".venv"))
    actual = os.path.normcase(str(Path(path)))
    return actual == expected or actual.startswith(expected + os.sep)


def script_arg_matches(arg, root):
    cleaned = arg.strip('"')
    if Path(cleaned).name.casefold() not in WORKER_SCRIPTS:
        return False
    if "\\" not in cleaned and "/" not in cleaned:
        return True
    return os.path.normcase(str(Path(cleaned))) in {
        os.path.normcase(str(Path(root) / name)) for name in WORKER_SCRIPTS}


def is_worker(proc, root):
    exe_name = Path(proc.get("ExecutablePath") or "").name.casefold()
    if exe_name not in PYTHON_NAMES:
        return False
    parts = command_parts(proc.get("CommandLine") or "")
    if not parts:
        return False
    args = parts[1:]
    if "-u" not in args:
        return False
    return any(script_arg_matches(arg, root) for arg in args)


def normalize_process(proc):
    try:
        pid = int(proc["ProcessId"])
        ppid = int(proc["ParentProcessId"])
    except (KeyError, TypeError, ValueError) as exc:
        raise PauseError("process record has invalid ids") from exc
    return {
        "ProcessId": pid,
        "ParentProcessId": ppid,
        "ExecutablePath": str(proc.get("ExecutablePath") or ""),
        "CommandLine": str(proc.get("CommandLine") or ""),
        "CreationDate": str(proc.get("CreationDate") or ""),
    }


def select_target(processes, root):
    root = Path(root)
    candidates = [p for p in processes if is_worker(p, root)]
    if not candidates:
        raise PauseError("no BGE-M3 CV worker process found")
    parent_ids = {normalize_process(p)["ParentProcessId"] for p in candidates}
    leaves = [p for p in candidates if normalize_process(p)["ProcessId"] not in parent_ids]
    if len(leaves) != 1:
        raise PauseError(f"expected one leaf worker, found {len(leaves)}")
    leaf = normalize_process(leaves[0])
    if under_venv(leaf["ExecutablePath"], root):
        raise PauseError("selected process is the venv launcher, not the native worker")
    by_id = {normalize_process(p)["ProcessId"]: normalize_process(p) for p in candidates}
    current = leaf["ParentProcessId"]
    seen = set()
    proven = False
    while current in by_id and current not in seen:
        seen.add(current)
        ancestor = by_id[current]
        if under_venv(ancestor["ExecutablePath"], root):
            proven = True
            break
        current = ancestor["ParentProcessId"]
    if not proven:
        raise PauseError("worker has no bound venv launcher ancestor in its process chain")
    if leaf["ProcessId"] == os.getpid():
        raise PauseError("refusing to bind the current pause-control process")
    return leaf


def find_exact(processes, expected):
    for proc in processes:
        if int(proc.get("ProcessId", -1)) != expected["ProcessId"]:
            continue
        if str(proc.get("CreationDate") or "") != expected["CreationDate"]:
            continue
        if os.path.normcase(str(proc.get("ExecutablePath") or "")) != os.path.normcase(
                expected["ExecutablePath"]):
            continue
        if str(proc.get("CommandLine") or "") != expected["CommandLine"]:
            continue
        return normalize_process(proc)
    return None


def read_target():
    path = target_path()
    if not path.is_file():
        raise PauseError(f"no target record; run prepare first: {path}")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PauseError(f"target record is unreadable: {exc}") from exc
    if not isinstance(record, dict) or not isinstance(record.get("process"), dict):
        raise PauseError("target record has no process binding")
    return record


def save_target(record):
    path = target_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
    except FileExistsError as exc:
        raise PauseError(f"target record already exists: {path}") from exc


def append_audit(entry):
    path = audit_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")


def last_action():
    path = audit_path()
    if not path.is_file():
        return None
    try:
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        return json.loads(lines[-1]) if lines else None
    except (OSError, json.JSONDecodeError):
        return None


def run_tool(args, timeout=120):
    try:
        proc = subprocess.run(
            args, capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace", shell=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise PauseError(f"PsSuspend failed to run: {exc}") from exc
    return proc.returncode, proc.stdout, proc.stderr


def accept_tool_eula():
    tool_proof(require_eula=False)
    run_tool([str(tool_path()), "-accepteula", "-nobanner"])
    tool_proof(require_eula=True)


def prepare(accept_eula=False):
    if accept_eula:
        accept_tool_eula()
    proof = tool_proof(require_eula=False)
    root = find_root()
    target = select_target(query_processes(), root)
    record = {
        "version": 1,
        "root": str(root),
        "created_at": now_iso(),
        "process": target,
        "tool": proof,
    }
    save_target(record)
    message = {"prepared": True, "target": record, "warning": None}
    if not proof["eula_accepted"]:
        message["warning"] = (
            "PsSuspend EULA is not accepted; run prepare --accept-eula in a "
            "foreground shell before pause")
    print(json.dumps(message, ensure_ascii=False, indent=2))
    return 0


def status():
    result = {"present": False, "target": None, "tool": None, "last_action": last_action()}
    try:
        result["tool"] = tool_proof(require_eula=False)
    except PauseError as exc:
        result["tool_error"] = str(exc)
    path = target_path()
    if not path.is_file():
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    record = read_target()
    result["present"] = True
    result["target"] = record
    try:
        match = find_exact(query_processes(), normalize_process(record["process"]))
    except PauseError as exc:
        result["query_error"] = str(exc)
        result["state"] = "unknown"
    else:
        result["process_present"] = match is not None
        result["identity_matches"] = match is not None
        result["state"] = "identity-present" if match else "identity-mismatch-or-exited"
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def control(action, confirm_pid):
    record = read_target()
    expected = normalize_process(record["process"])
    if int(confirm_pid) != expected["ProcessId"]:
        raise PauseError("--confirm-pid does not match the bound target PID")
    tool_proof(require_eula=True)
    if find_exact(query_processes(), expected) is None:
        raise PauseError("bound process identity no longer matches; refusing to signal")
    args = [str(tool_path()), "-nobanner"]
    if action == "resume":
        args.append("-r")
    args.append(str(expected["ProcessId"]))
    rc, out, err = run_tool(args)
    entry = {
        "timestamp": now_iso(),
        "action": action,
        "pid": expected["ProcessId"],
        "identity": expected,
        "argv": args,
        "returncode": rc,
        "stdout": out.strip(),
        "stderr": err.strip(),
        "ok": rc == 0,
    }
    append_audit(entry)
    if rc != 0:
        raise PauseError(f"PsSuspend returned {rc}; no retry attempted")
    print(json.dumps(
        {"action": action, "pid": expected["ProcessId"], "ok": True, "returncode": 0},
        ensure_ascii=False))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pause_control.py")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument("--accept-eula", action="store_true")
    sub.add_parser("status")
    for name in ("pause", "resume"):
        command = sub.add_parser(name)
        command.add_argument("--confirm-pid", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            return prepare(args.accept_eula)
        if args.command == "status":
            return status()
        return control(args.command, args.confirm_pid)
    except PauseError as exc:
        print(f"pause_control: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
