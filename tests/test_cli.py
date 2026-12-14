import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from repo_ready.cli import main


def run_cli(*argv: str) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(list(argv))
    return code, stdout.getvalue(), stderr.getvalue()


class TestCheckCommand(unittest.TestCase):
    def test_default_format_is_text(self) -> None:
        code, out, err = run_cli("check")
        self.assertEqual(code, 0)
        self.assertIn("status: PASS", out)
        self.assertEqual(err, "")

    def test_text_format(self) -> None:
        code, out, _ = run_cli("check", "--format", "text")
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("repo-ready report"))

    def test_markdown_format(self) -> None:
        code, out, _ = run_cli("check", "--format", "markdown")
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("# repo-ready report"))

    def test_json_stdout_is_single_document(self) -> None:
        code, out, err = run_cli("check", "--format", "json")
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["schema_version"], "0.1")
        self.assertEqual(data["status"], "PASS")
        self.assertEqual(err, "")

    def test_repeat_and_emit_contract(self) -> None:
        code, out, _ = run_cli("check", "--repeat", "3", "--emit-contract", "--format", "json")
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(
            [f["id"] for f in data["findings"]],
            ["contract.unavailable", "repeat.unavailable"],
        )
        self.assertEqual(data["status"], "SKIP")

    def test_output_is_deterministic(self) -> None:
        first = run_cli("check", "--repeat", "2", "--emit-contract", "--format", "json")
        second = run_cli("check", "--repeat", "2", "--emit-contract", "--format", "json")
        self.assertEqual(first, second)

    def test_output_has_no_host_paths(self) -> None:
        for fmt in ("text", "markdown", "json"):
            _, out, _ = run_cli("check", "--format", fmt)
            self.assertNotIn(os.getcwd(), out)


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


class TestHelp(unittest.TestCase):
    def test_help_exits_zero(self) -> None:
        for argv in (["--help"], ["check", "--help"]):
            with self.subTest(argv=argv):
                code, out, _ = run_cli(*argv)
                self.assertEqual(code, 0)
                self.assertIn("usage:", out)

    def test_check_help_lists_options(self) -> None:
        _, out, _ = run_cli("check", "--help")
        for option in ("--repeat", "--format", "--emit-contract"):
            self.assertIn(option, out)


class TestRuntimeError(unittest.TestCase):
    def test_runtime_error_exits_two(self) -> None:
        from unittest import mock

        with mock.patch("repo_ready.cli.run_check", side_effect=RuntimeError("boom")):
            code, out, err = run_cli("check", "--format", "json")
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("boom", err)


class TestModuleEntryPoint(unittest.TestCase):
    def test_does_not_execute_repository_code(self) -> None:
        src = str(Path(__file__).resolve().parents[1] / "src")
        with tempfile.TemporaryDirectory() as repo:
            marker = Path(repo, "executed")
            trap = f"open({str(marker)!r}, 'w').close()\n"
            for name in ("conftest.py", "setup.py", "sitecustomize.py", "test_trap.py"):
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
            self.assertEqual(result.returncode, 0, result.stderr)
            json.loads(result.stdout)
            self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
