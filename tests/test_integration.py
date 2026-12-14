import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from repo_ready.cli import main

UNITTEST_COMMAND = "python -m unittest discover -s tests -v"
PYPROJECT = '[project]\nname = "demo"\nversion = "0.1.0"\ndependencies = []\n'
PASSING_TEST = (
    "import unittest\n\n\nclass T(unittest.TestCase):\n"
    "    def test_ok(self):\n        self.assertTrue(True)\n"
)
# Fails on odd-numbered runs; the counter lives outside the isolated copies.
FLAKY_TEST = """import unittest
from pathlib import Path

COUNTER = Path({counter!r})


class T(unittest.TestCase):
    def test_flaky(self):
        count = int(COUNTER.read_text()) + 1
        COUNTER.write_text(str(count))
        self.assertEqual(count % 2, 0)
"""
CLEAN_PYTHON = {
    "pyproject.toml": PYPROJECT,
    "requirements.lock": "",
    "tests/test_ok.py": PASSING_TEST,
}
CLEAN_NODE = {
    "package.json": json.dumps(
        {"name": "demo", "scripts": {"test": "node --test"}, "devDependencies": {"left-pad": "1.3.0"}}
    ),
    "package-lock.json": json.dumps(
        {
            "lockfileVersion": 3,
            "packages": {"": {"name": "demo", "devDependencies": {"left-pad": "1.3.0"}}},
        }
    ),
    "test/math.test.js": "const assert = require('node:assert');\nassert.equal(1 + 1, 2);\n",
}
SECRET = "repo-ready-secret-value"


def run_cli(*argv: str) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(list(argv))
    return code, stdout.getvalue(), stderr.getvalue()


class IntegrationTestCase(unittest.TestCase):
    def make_repo(self, files: dict[str, str]) -> str:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name, text in files.items():
            path = Path(tmp.name, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return tmp.name

    def check_json(self, repo: str, *options: str) -> tuple[int, dict]:
        code, out, err = run_cli("check", repo, "--format", "json", *options)
        self.assertEqual(err, "")
        return code, json.loads(out)

    def finding_ids(self, data: dict) -> list[str]:
        return [finding["id"] for finding in data["findings"]]


class TestStaticCheck(IntegrationTestCase):
    def test_clean_python_repo(self) -> None:
        code, data = self.check_json(self.make_repo(CLEAN_PYTHON))
        self.assertEqual(code, 0)
        self.assertEqual(data["status"], "PASS")
        self.assertEqual(data["test_commands"], [UNITTEST_COMMAND])
        self.assertEqual(self.finding_ids(data), ["dependency.lock_ok"])

    def test_clean_node_repo(self) -> None:
        code, data = self.check_json(self.make_repo(CLEAN_NODE))
        self.assertEqual(code, 0)
        self.assertEqual(data["test_commands"], ["npm test"])
        self.assertEqual(self.finding_ids(data), ["dependency.lock_ok"])

    def test_warning_repo(self) -> None:
        test = "import os\n\nTOKEN = os.environ['API_TOKEN']\nURL = 'https://example.com'\n"
        repo = self.make_repo({**CLEAN_PYTHON, "tests/test_api.py": test})
        code, data = self.check_json(repo)
        self.assertEqual(code, 1)
        self.assertEqual(data["status"], "WARN")
        self.assertEqual(
            self.finding_ids(data),
            ["dependency.lock_ok", "test.env_undocumented", "test.network_reference"],
        )

    def test_failing_repo(self) -> None:
        repo = self.make_repo({**CLEAN_PYTHON, "requirements.lock": "pytest>=8\n"})
        code, data = self.check_json(repo)
        self.assertEqual(code, 1)
        self.assertEqual(data["status"], "FAIL")
        self.assertIn("dependency.lock_unpinned", self.finding_ids(data))

    def test_default_check_executes_nothing(self) -> None:
        repo = self.make_repo(CLEAN_PYTHON)
        marker = Path(repo, "executed")
        trap = f"open({str(marker)!r}, 'w').close()\n"
        for name in ("conftest.py", "setup.py", "tests/test_trap.py"):
            Path(repo, name).write_text(trap)
        blocked = AssertionError("subprocess started during default check")
        with (
            mock.patch.object(subprocess, "run", side_effect=blocked),
            mock.patch.object(subprocess, "Popen", side_effect=blocked),
        ):
            for fmt in ("text", "markdown", "json"):
                code, _, err = run_cli("check", repo, "--emit-contract", "--format", fmt)
                self.assertEqual(code, 0, err)
        self.assertFalse(marker.exists())

    def test_rendering_is_deterministic_without_host_paths_or_env_values(self) -> None:
        test = "import os\n\nVALUE = os.getenv('REPO_READY_SECRET')\n"
        repo = self.make_repo({**CLEAN_PYTHON, "tests/test_env.py": test})
        with mock.patch.dict(os.environ, {"REPO_READY_SECRET": SECRET}):
            for fmt in ("text", "markdown", "json"):
                with self.subTest(fmt=fmt):
                    argv = ("check", repo, "--emit-contract", "--repeat", "2", "--format", fmt)
                    first, second = run_cli(*argv), run_cli(*argv)
                    self.assertEqual(first, second)
                    _, out, _ = first
                    self.assertIn("REPO_READY_SECRET", out)
                    for forbidden in (repo, os.getcwd(), str(Path.home()), SECRET):
                        self.assertNotIn(forbidden, out)


class TestRepeat(IntegrationTestCase):
    def test_repeat_on_passing_repo(self) -> None:
        code, data = self.check_json(self.make_repo(CLEAN_PYTHON), "--repeat", "2")
        self.assertEqual(code, 0)
        self.assertEqual(
            data["repeat"], {"command": UNITTEST_COMMAND, "runs": 2, "passed": 2, "failed": 0}
        )
        self.assertIn("repeat.consistency_observed", self.finding_ids(data))

    def test_repeat_on_flaky_repo(self) -> None:
        with tempfile.TemporaryDirectory() as state:
            counter = Path(state, "counter")
            counter.write_text("0")
            files = {**CLEAN_PYTHON, "tests/test_ok.py": FLAKY_TEST.format(counter=str(counter))}
            code, data = self.check_json(self.make_repo(files), "--repeat", "2")
        self.assertEqual(code, 1)
        self.assertEqual(data["status"], "FAIL")
        self.assertEqual(
            data["repeat"], {"command": UNITTEST_COMMAND, "runs": 2, "passed": 1, "failed": 1}
        )
        self.assertIn("repeat.tests_failed", self.finding_ids(data))
        self.assertIn("repeat.nondeterministic_status", self.finding_ids(data))

    def test_repeat_refuses_competing_commands(self) -> None:
        code, data = self.check_json(self.make_repo({**CLEAN_PYTHON, **CLEAN_NODE}), "--repeat", "2")
        self.assertEqual(code, 1)
        self.assertIsNone(data["repeat"])
        self.assertIn("repeat.not_run", self.finding_ids(data))

    def test_unstartable_command_exits_two(self) -> None:
        repo = self.make_repo(CLEAN_NODE)
        with mock.patch.dict(os.environ, {"PATH": ""}):
            code, out, err = run_cli("check", repo, "--repeat", "2")
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("could not start command", err)


class TestEmitContract(IntegrationTestCase):
    def test_contract_emitted(self) -> None:
        code, data = self.check_json(self.make_repo(CLEAN_PYTHON), "--emit-contract", "--repeat", "2")
        self.assertEqual(code, 0)
        self.assertEqual(
            data["contract"],
            {
                "ecosystem": "python",
                "lock_files": "requirements.lock",
                "network_mode": "none",
                "repeat_runs": "2",
                "schema_version": "0.1",
                "verify_command": UNITTEST_COMMAND,
            },
        )
        self.assertIn("contract.emitted", self.finding_ids(data))

    def test_contract_refused_without_lock(self) -> None:
        files = {name: text for name, text in CLEAN_PYTHON.items() if name != "requirements.lock"}
        code, data = self.check_json(self.make_repo(files), "--emit-contract")
        self.assertEqual(code, 1)
        self.assertIsNone(data["contract"])
        self.assertIn("contract.blocked", self.finding_ids(data))

    def test_contract_refused_with_competing_commands(self) -> None:
        code, data = self.check_json(self.make_repo({**CLEAN_PYTHON, **CLEAN_NODE}), "--emit-contract")
        self.assertEqual(code, 1)
        self.assertIsNone(data["contract"])
        self.assertIn("contract.unavailable", self.finding_ids(data))

    def test_contract_not_emitted_by_default(self) -> None:
        _, data = self.check_json(self.make_repo(CLEAN_PYTHON))
        self.assertIsNone(data["contract"])


if __name__ == "__main__":
    unittest.main()
