import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from repo_ready.cli import main
from repo_ready.repeat import RepeatStartError

CLEAN_PYTHON = {
    "pyproject.toml": '[project]\nname = "demo"\nversion = "0.1.0"\ndependencies = []\n',
    "requirements.lock": "",
    "tests/test_ok.py": "import unittest\n\n\nclass T(unittest.TestCase):\n"
    "    def test_ok(self):\n        self.assertTrue(True)\n",
}


def write_repo(root: str, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = Path(root, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def run_cli(*argv: str) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(list(argv))
    return code, stdout.getvalue(), stderr.getvalue()


class RepoTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = tmp.name
        write_repo(self.repo, CLEAN_PYTHON)


class TestCheckCommand(RepoTestCase):
    def test_default_format_is_text(self) -> None:
        code, out, err = run_cli("check", self.repo)
        self.assertEqual(code, 0, out)
        self.assertIn("status: PASS", out)
        self.assertEqual(err, "")

    def test_path_defaults_to_current_directory(self) -> None:
        cwd = os.getcwd()
        os.chdir(self.repo)
        try:
            default = run_cli("check", "--format", "json")
        finally:
            os.chdir(cwd)
        self.assertEqual(default, run_cli("check", self.repo, "--format", "json"))

    def test_text_format(self) -> None:
        code, out, _ = run_cli("check", self.repo, "--format", "text")
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("repo-ready report"))

    def test_markdown_format(self) -> None:
        code, out, _ = run_cli("check", self.repo, "--format", "markdown")
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("# repo-ready report"))

    def test_json_stdout_is_single_document(self) -> None:
        code, out, err = run_cli("check", self.repo, "--format", "json")
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["schema_version"], "0.1")
        self.assertEqual(data["status"], "PASS")
        self.assertEqual(data["projects"], ["."])
        self.assertEqual(data["test_commands"], ["python -m unittest discover -s tests -v"])
        self.assertEqual(err, "")

    def test_emit_contract(self) -> None:
        code, out, _ = run_cli("check", self.repo, "--emit-contract", "--format", "json")
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["contract"]["verify_command"], "python -m unittest discover -s tests -v")
        self.assertIn("contract.emitted", [f["id"] for f in data["findings"]])

    def test_output_is_deterministic(self) -> None:
        argv = ("check", self.repo, "--emit-contract", "--format", "json")
        self.assertEqual(run_cli(*argv), run_cli(*argv))

    def test_output_has_no_host_paths(self) -> None:
        for fmt in ("text", "markdown", "json"):
            _, out, _ = run_cli("check", self.repo, "--emit-contract", "--format", fmt)
            self.assertNotIn(self.repo, out)
            self.assertNotIn(os.getcwd(), out)

    def test_warning_repo_exits_one(self) -> None:
        Path(self.repo, "requirements.lock").unlink()
        code, out, _ = run_cli("check", self.repo)
        self.assertEqual(code, 1)
        self.assertIn("dependency.lock_missing", out)


class TestUsageErrors(unittest.TestCase):
    def assert_usage_error(self, *argv: str) -> None:
        code, out, err = run_cli(*argv)
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("usage:", err)

    def test_invalid_format(self) -> None:
        self.assert_usage_error("check", "--format", "yaml")

    def test_repeat_below_two(self) -> None:
        for value in ("1", "0", "-3"):
            with self.subTest(value=value):
                self.assert_usage_error("check", "--repeat", value)

    def test_repeat_not_integer(self) -> None:
        for value in ("two", "2.5", ""):
            with self.subTest(value=value):
                self.assert_usage_error("check", "--repeat", value)

    def test_missing_command(self) -> None:
        self.assert_usage_error()

    def test_unknown_command(self) -> None:
        self.assert_usage_error("run")

    def test_unknown_option(self) -> None:
        self.assert_usage_error("check", "--upload")


class TestPathErrors(unittest.TestCase):
    def test_missing_path_exits_two(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp, "missing"))
            code, out, err = run_cli("check", missing)
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("does not exist", err)

    def test_file_path_exits_two(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            file_path = Path(tmp, "file.txt")
            file_path.write_text("x")
            code, out, err = run_cli("check", str(file_path))
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("is not a directory", err)


class TestHelp(unittest.TestCase):
    def test_help_exits_zero(self) -> None:
        for argv in (["--help"], ["check", "--help"]):
            with self.subTest(argv=argv):
                code, out, _ = run_cli(*argv)
                self.assertEqual(code, 0)
                self.assertIn("usage:", out)

    def test_check_help_lists_options(self) -> None:
        _, out, _ = run_cli("check", "--help")
        for option in ("PATH", "--repeat", "--format", "--emit-contract"):
            self.assertIn(option, out)


class TestRuntimeError(RepoTestCase):
    def test_runtime_error_exits_two(self) -> None:
        with mock.patch("repo_ready.cli.run_check", side_effect=RuntimeError("boom")):
            code, out, err = run_cli("check", self.repo, "--format", "json")
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("boom", err)

    def test_repeat_start_error_exits_two(self) -> None:
        error = RepeatStartError("could not start command: FileNotFoundError")
        with mock.patch("repo_ready.cli.run_repeat", side_effect=error):
            code, out, err = run_cli("check", self.repo, "--repeat", "2")
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("could not start command", err)


class TestRepeatWiring(RepoTestCase):
    def test_python_argv_uses_current_interpreter(self) -> None:
        with mock.patch("repo_ready.cli.run_repeat") as run_repeat:
            run_repeat.return_value.exit_codes = (0, 1, 0)
            run_repeat.return_value.findings = ()
            code, out, _ = run_cli("check", self.repo, "--repeat", "3", "--format", "json")
        argv, root, runs = run_repeat.call_args.args
        self.assertEqual(argv, [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"])
        self.assertEqual((Path(root), runs), (Path(self.repo), 3))
        self.assertEqual(code, 0)
        self.assertEqual(
            json.loads(out)["repeat"],
            {
                "command": "python -m unittest discover -s tests -v",
                "runs": 3,
                "passed": 2,
                "failed": 1,
            },
        )

    def test_repeat_without_command_runs_nothing(self) -> None:
        Path(self.repo, "tests", "test_ok.py").unlink()
        with mock.patch("repo_ready.cli.run_repeat") as run_repeat:
            code, out, _ = run_cli("check", self.repo, "--repeat", "2", "--format", "json")
        run_repeat.assert_not_called()
        data = json.loads(out)
        self.assertEqual(code, 1)
        self.assertIsNone(data["repeat"])
        self.assertIn("repeat.not_run", [f["id"] for f in data["findings"]])


class TestModuleEntryPoint(unittest.TestCase):
    def test_does_not_execute_repository_code(self) -> None:
        src = str(Path(__file__).resolve().parents[1] / "src")
        with tempfile.TemporaryDirectory() as repo:
            write_repo(repo, CLEAN_PYTHON)
            marker = Path(repo, "executed")
            trap = f"open({str(marker)!r}, 'w').close()\n"
            for name in ("conftest.py", "setup.py", "sitecustomize.py", "tests/test_trap.py"):
                Path(repo, name).write_text(trap)
            env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": src}
            result = subprocess.run(
                [sys.executable, "-m", "repo_ready", "check", "--format", "json"],
                cwd=repo,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            json.loads(result.stdout)
            self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
