import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pause_control

ROOT = Path(r"C:\repo")
VENV_PYTHON = r"C:\repo\.venv\Scripts\python.exe"
BASE_PYTHON = r"C:\Python311\python.exe"
FOREIGN_VENV = r"C:\other\.venv\Scripts\python.exe"


def process(pid, ppid, executable, command, created="2026-12-11T22:37:49.0000000Z"):
    return {
        "ProcessId": pid,
        "ParentProcessId": ppid,
        "ExecutablePath": executable,
        "CommandLine": command,
        "CreationDate": created,
    }


def launcher(pid=300, ppid=900):
    return process(pid, ppid, VENV_PYTHON, f'"{VENV_PYTHON}" -u bge_trial.py')


def worker(pid=301, ppid=300, executable=BASE_PYTHON, command=None,
           created="2026-12-11T22:37:49.0000000Z"):
    return process(
        pid, ppid, executable,
        command or f'"{VENV_PYTHON}" -u bge_trial.py', created)


def good_info():
    return {
        "FileVersion": "1.09",
        "Status": "Valid",
        "Subject": "CN=Microsoft Corporation, O=Microsoft Corporation, L=Redmond, S=Washington, C=US",
        "EulaAccepted": 1,
    }


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "artifacts" / "pause_control").mkdir(parents=True)
        (self.root / "bge_trial.py").write_text("", encoding="utf-8")
        root_patch = patch.object(pause_control, "find_root", return_value=self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        (self.root / "artifacts" / "pause_control" / "pssuspend64.exe").write_bytes(b"stub")

    def bind(self, proc=None):
        record = {
            "version": 1,
            "root": str(self.root),
            "created_at": "2026-12-12T00:00:00+00:00",
            "process": proc or worker(),
            "tool": pause_control.validate_tool(
                pause_control.TOOL_SHA256, good_info()),
        }
        pause_control.save_target(record)
        return record

    def launcher(self, pid=300, ppid=900):
        exe = str(self.root / ".venv" / "Scripts" / "python.exe")
        return process(pid, ppid, exe, f'"{exe}" -u bge_trial.py')

    def worker(self, pid=301, ppid=300, created="2026-12-11T22:37:49.0000000Z"):
        exe = str(self.root / ".venv" / "Scripts" / "python.exe")
        return process(pid, ppid, BASE_PYTHON, f'"{exe}" -u bge_trial.py', created)

    def run_main(self, argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = pause_control.main(argv)
        return code, out.getvalue()


class DiscoveryTests(unittest.TestCase):
    def test_two_level_chain_selects_native_leaf(self):
        target = pause_control.select_target([launcher(), worker()], ROOT)
        self.assertEqual(target["ProcessId"], 301)
        self.assertEqual(target["ExecutablePath"], BASE_PYTHON)

    def test_leaf_is_never_the_venv_launcher(self):
        target = pause_control.select_target([launcher(), worker()], ROOT)
        self.assertNotEqual(target["ProcessId"], 300)
        self.assertFalse(target["ExecutablePath"].lower().startswith(str(ROOT).lower()))

    def test_native_child_with_venv_commandline_is_accepted(self):
        child = worker(executable=BASE_PYTHON, command=f'"{VENV_PYTHON}" -u bge_trial.py')
        target = pause_control.select_target([launcher(), child], ROOT)
        self.assertEqual(target["ExecutablePath"], BASE_PYTHON)

    def test_launcher_only_is_refused(self):
        with self.assertRaises(pause_control.PauseError):
            pause_control.select_target([launcher()], ROOT)

    def test_native_worker_without_venv_ancestor_is_refused(self):
        with self.assertRaises(pause_control.PauseError):
            pause_control.select_target([worker(ppid=900)], ROOT)

    def test_foreign_venv_chain_is_refused(self):
        foreign_launcher = process(
            400, 901, FOREIGN_VENV, f'"{FOREIGN_VENV}" -u bge_trial.py')
        foreign_worker = process(
            401, 400, BASE_PYTHON, f'"{FOREIGN_VENV}" -u bge_trial.py')
        with self.assertRaises(pause_control.PauseError):
            pause_control.select_target([foreign_launcher, foreign_worker], ROOT)

    def test_ambiguous_leaf_processes_are_refused(self):
        with self.assertRaises(pause_control.PauseError):
            pause_control.select_target([launcher(300), worker(301, 300), worker(302, 300)], ROOT)

    def test_unrelated_python_is_ignored(self):
        other = process(500, 902, BASE_PYTHON, f'"{BASE_PYTHON}" -m pytest -q')
        target = pause_control.select_target([other, launcher(), worker()], ROOT)
        self.assertEqual(target["ProcessId"], 301)

    def test_worker_without_minus_u_is_ignored(self):
        suspicious = process(600, 903, BASE_PYTHON, f'"{BASE_PYTHON}" bge_trial.py')
        with self.assertRaises(pause_control.PauseError):
            pause_control.select_target([suspicious], ROOT)

    def test_shell_process_is_never_selected(self):
        shell = process(700, 904, r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
                        "powershell.exe -NoProfile")
        target = pause_control.select_target([shell, launcher(), worker()], ROOT)
        self.assertEqual(target["ProcessId"], 301)


class IdentityTests(unittest.TestCase):
    def test_exact_identity_matches_case_insensitive_path(self):
        proc = worker()
        copy = worker(executable=BASE_PYTHON.upper())
        self.assertIsNotNone(pause_control.find_exact([copy], proc))

    def test_pid_reuse_start_time_mismatch_is_refused(self):
        expected = worker()
        reused = worker(created="2026-12-12T01:00:00.0000000Z")
        self.assertIsNone(pause_control.find_exact([reused], expected))

    def test_mutated_commandline_is_refused(self):
        expected = worker()
        mutated = worker(command=f'"{VENV_PYTHON}" -u bge_trial.py --output other')
        self.assertIsNone(pause_control.find_exact([mutated], expected))

    def test_mutated_executable_is_refused(self):
        expected = worker()
        mutated = worker(executable=r"C:\Windows\System32\cmd.exe")
        self.assertIsNone(pause_control.find_exact([mutated], expected))

    def test_missing_process_is_refused(self):
        self.assertIsNone(pause_control.find_exact([launcher()], worker()))


class ToolProofTests(Base):
    def test_valid_binary_is_accepted(self):
        exe = pause_control.tool_path()
        exe.write_bytes(b"x")
        sha = hashlib.sha256(b"x").hexdigest()
        with patch.object(pause_control, "TOOL_SHA256", sha), patch.object(
                pause_control, "run_powershell", return_value=(0, json.dumps(good_info()), "")):
            proof = pause_control.tool_proof()
        self.assertEqual(proof["file_version"], "1.09")
        self.assertTrue(proof["eula_accepted"])

    def test_tampered_binary_is_refused(self):
        pause_control.tool_path().write_bytes(b"tampered")
        with patch.object(pause_control, "run_powershell",
                          return_value=(0, json.dumps(good_info()), "")):
            with self.assertRaises(pause_control.PauseError):
                pause_control.tool_proof()

    def test_wrong_version_is_refused(self):
        info = dict(good_info(), FileVersion="1.10")
        with self.assertRaises(pause_control.PauseError):
            pause_control.validate_tool(pause_control.TOOL_SHA256, info)

    def test_wrong_signer_is_refused(self):
        info = dict(good_info(), Subject="CN=Someone Else")
        with self.assertRaises(pause_control.PauseError):
            pause_control.validate_tool(pause_control.TOOL_SHA256, info)

    def test_invalid_signature_is_refused(self):
        info = dict(good_info(), Status="NotSigned")
        with self.assertRaises(pause_control.PauseError):
            pause_control.validate_tool(pause_control.TOOL_SHA256, info)

    def test_missing_eula_blocks_control(self):
        exe = pause_control.tool_path()
        exe.write_bytes(b"x")
        sha = hashlib.sha256(b"x").hexdigest()
        info = dict(good_info(), EulaAccepted=0)
        with patch.object(pause_control, "TOOL_SHA256", sha), patch.object(
                pause_control, "run_powershell", return_value=(0, json.dumps(info), "")):
            with self.assertRaises(pause_control.PauseError):
                pause_control.tool_proof(require_eula=True)


class CommandTests(Base):
    def test_prepare_binds_leaf_and_writes_exclusive_record(self):
        with patch.object(pause_control, "tool_proof", return_value=dict(
                pause_control.validate_tool(pause_control.TOOL_SHA256, good_info()))), \
                patch.object(pause_control, "query_processes",
                             return_value=[self.launcher(), self.worker()]):
            code, out = self.run_main(["prepare"])
        self.assertEqual(code, 0)
        record = json.loads(pause_control.target_path().read_text(encoding="utf-8"))
        self.assertEqual(record["process"]["ProcessId"], 301)
        self.assertIn('"prepared": true', out)

    def test_prepare_refuses_existing_record(self):
        self.bind()
        with patch.object(pause_control, "tool_proof", return_value=dict(
                pause_control.validate_tool(pause_control.TOOL_SHA256, good_info()))), \
                patch.object(pause_control, "query_processes",
                             return_value=[self.launcher(), self.worker()]):
            code, _ = self.run_main(["prepare"])
        self.assertEqual(code, 2)
        record = json.loads(pause_control.target_path().read_text(encoding="utf-8"))
        self.assertEqual(record["process"]["ProcessId"], 301)

    def test_accept_eula_runs_tool_only_after_proof(self):
        proof = pause_control.validate_tool(pause_control.TOOL_SHA256, good_info())
        with patch.object(pause_control, "tool_proof",
                          return_value=proof) as check, patch.object(
                pause_control, "run_tool", return_value=(1, "usage", "")) as run:
            pause_control.accept_tool_eula()
        self.assertGreaterEqual(check.call_count, 2)
        run.assert_called_once_with(
            [str(pause_control.tool_path()), "-accepteula", "-nobanner"])

    def test_accept_eula_never_runs_unverified_binary(self):
        with patch.object(pause_control, "tool_proof",
                          side_effect=pause_control.PauseError("bad tool")), \
                patch.object(pause_control, "run_tool") as run:
            with self.assertRaises(pause_control.PauseError):
                pause_control.accept_tool_eula()
        run.assert_not_called()

    def test_prepare_accept_eula_refuses_tampered_tool_before_run(self):
        with patch.object(pause_control, "tool_proof",
                          side_effect=pause_control.PauseError("bad tool")), \
                patch.object(pause_control, "run_tool") as run:
            code, _ = self.run_main(["prepare", "--accept-eula"])
        self.assertEqual(code, 2)
        run.assert_not_called()

    def test_prepare_verifies_tool_before_discovery(self):
        with patch.object(pause_control, "tool_proof",
                          side_effect=pause_control.PauseError("bad tool")), \
                patch.object(pause_control, "query_processes") as query:
            code, _ = self.run_main(["prepare"])
        self.assertEqual(code, 2)
        query.assert_not_called()

    def test_status_without_target_never_invokes_tool(self):
        with patch.object(pause_control, "tool_proof", return_value=dict(
                pause_control.validate_tool(pause_control.TOOL_SHA256, good_info()))), \
                patch.object(pause_control, "run_tool") as run:
            code, out = self.run_main(["status"])
        self.assertEqual(code, 0)
        self.assertIn('"present": false', out)
        run.assert_not_called()

    def test_status_rechecks_identity_read_only(self):
        self.bind()
        with patch.object(pause_control, "tool_proof", return_value=dict(
                pause_control.validate_tool(pause_control.TOOL_SHA256, good_info()))), \
                patch.object(pause_control, "query_processes",
                             return_value=[launcher(), worker()]), \
                patch.object(pause_control, "run_tool") as run:
            code, out = self.run_main(["status"])
        self.assertEqual(code, 0)
        self.assertIn('"identity_matches": true', out)
        run.assert_not_called()

    def test_status_reports_stale_identity(self):
        self.bind()
        with patch.object(pause_control, "tool_proof", return_value=dict(
                pause_control.validate_tool(pause_control.TOOL_SHA256, good_info()))), \
                patch.object(pause_control, "query_processes", return_value=[launcher()]), \
                patch.object(pause_control, "run_tool") as run:
            code, out = self.run_main(["status"])
        self.assertEqual(code, 0)
        self.assertIn('"identity_matches": false', out)
        run.assert_not_called()

    def test_pause_requires_confirm_pid(self):
        self.bind()
        with patch.object(pause_control, "run_tool") as run:
            with self.assertRaises(SystemExit):
                self.run_main(["pause"])
        run.assert_not_called()

    def test_pause_rejects_wrong_confirm_pid(self):
        self.bind()
        with patch.object(pause_control, "tool_proof", return_value=dict(
                pause_control.validate_tool(pause_control.TOOL_SHA256, good_info()))), \
                patch.object(pause_control, "query_processes",
                             return_value=[launcher(), worker()]), \
                patch.object(pause_control, "run_tool") as run:
            code, _ = self.run_main(["pause", "--confirm-pid", "999"])
        self.assertEqual(code, 2)
        run.assert_not_called()

    def test_pause_invokes_bound_pid_once(self):
        self.bind()
        with patch.object(pause_control, "tool_proof", return_value=dict(
                pause_control.validate_tool(pause_control.TOOL_SHA256, good_info()))), \
                patch.object(pause_control, "query_processes",
                             return_value=[launcher(), worker()]), \
                patch.object(pause_control, "run_tool",
                             return_value=(0, "suspended", "")) as run:
            code, _ = self.run_main(["pause", "--confirm-pid", "301"])
        self.assertEqual(code, 0)
        run.assert_called_once()
        self.assertEqual(
            run.call_args[0][0],
            [str(pause_control.tool_path()), "-nobanner", "301"])
        journal = pause_control.audit_path().read_text(encoding="utf-8").splitlines()
        self.assertEqual(json.loads(journal[-1])["action"], "pause")

    def test_resume_uses_dash_r_before_pid(self):
        self.bind()
        with patch.object(pause_control, "tool_proof", return_value=dict(
                pause_control.validate_tool(pause_control.TOOL_SHA256, good_info()))), \
                patch.object(pause_control, "query_processes",
                             return_value=[launcher(), worker()]), \
                patch.object(pause_control, "run_tool",
                             return_value=(0, "resumed", "")) as run:
            code, _ = self.run_main(["resume", "--confirm-pid", "301"])
        self.assertEqual(code, 0)
        self.assertEqual(
            run.call_args[0][0],
            [str(pause_control.tool_path()), "-nobanner", "-r", "301"])

    def test_control_refuses_mismatched_identity(self):
        self.bind(worker(created="2026-12-11T22:37:49.0000000Z"))
        mutated = worker(created="2026-12-12T02:00:00.0000000Z")
        with patch.object(pause_control, "tool_proof", return_value=dict(
                pause_control.validate_tool(pause_control.TOOL_SHA256, good_info()))), \
                patch.object(pause_control, "query_processes", return_value=[mutated]), \
                patch.object(pause_control, "run_tool") as run:
            code, _ = self.run_main(["pause", "--confirm-pid", "301"])
        self.assertEqual(code, 2)
        run.assert_not_called()
        self.assertFalse(pause_control.audit_path().exists())

    def test_control_without_target_is_refused(self):
        with patch.object(pause_control, "run_tool") as run:
            code, _ = self.run_main(["pause", "--confirm-pid", "301"])
        self.assertEqual(code, 2)
        run.assert_not_called()

    def test_nonzero_exit_is_audited_as_failure(self):
        self.bind()
        with patch.object(pause_control, "tool_proof", return_value=dict(
                pause_control.validate_tool(pause_control.TOOL_SHA256, good_info()))), \
                patch.object(pause_control, "query_processes",
                             return_value=[launcher(), worker()]), \
                patch.object(pause_control, "run_tool",
                             return_value=(1, "", "Access is denied")):
            code, out = self.run_main(["pause", "--confirm-pid", "301"])
        self.assertEqual(code, 2)
        self.assertNotIn('"ok": true', out)
        entry = json.loads(pause_control.audit_path().read_text(encoding="utf-8"))
        self.assertFalse(entry["ok"])
        self.assertEqual(entry["returncode"], 1)


class HygieneTests(unittest.TestCase):
    def test_module_has_no_gpu_or_encoder_dependencies(self):
        source = Path(pause_control.__file__).read_text(encoding="utf-8").lower()
        self.assertNotIn("torch", source)
        self.assertNotIn("cuda", source)
        self.assertNotIn("bge_encoder", source)


if __name__ == "__main__":
    unittest.main()
