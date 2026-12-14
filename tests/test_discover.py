import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from repo_ready import discover as discover_module
from repo_ready.detect import detect
from repo_ready.discover import CommandCandidate, discover
from repo_ready.models import WARN

PYTEST = "python -m pytest -q"
UNITTEST = "python -m unittest discover -s tests -v"


def write(root: Path, relpath: str, content: str = "") -> None:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def package_json(test_script: object = None) -> str:
    data = {"name": "x"}
    if test_script is not None:
        data["scripts"] = {"test": test_script}
    return json.dumps(data)


class DiscoverTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def commands(self) -> list[str]:
        return [c.command for c in discover(self.root).commands]

    def assert_missing(self, evidence: tuple[str, ...]) -> None:
        result = discover(self.root)
        self.assertEqual(result.commands, ())
        [finding] = result.findings
        self.assertEqual(finding.id, "test.command_missing")
        self.assertEqual(finding.severity, WARN)
        self.assertEqual(finding.evidence, evidence)


class TestPythonDiscovery(DiscoverTestCase):
    def test_pytest_tool_config(self) -> None:
        write(self.root, "pyproject.toml", "[tool.pytest.ini_options]\naddopts = '-q'\n")
        result = discover(self.root)
        self.assertEqual(
            result.commands, (CommandCandidate("python", PYTEST, ("pyproject.toml",)),)
        )
        self.assertEqual(result.findings, ())

    def test_pytest_in_dependencies(self) -> None:
        cases = {
            "dependencies": '[project]\ndependencies = ["pytest>=8"]\n',
            "optional-dependencies": '[project.optional-dependencies]\ndev = ["PyTest ==8.0"]\n',
            "dependency-groups": (
                '[dependency-groups]\nlint = ["ruff"]\n'
                'test = [{include-group = "lint"}, "pytest[testing]; python_version > \'3\'"]\n'
            ),
        }
        for name, content in cases.items():
            with self.subTest(source=name):
                write(self.root, "pyproject.toml", content)
                self.assertEqual(self.commands(), [PYTEST])

    def test_pytest_plugin_alone_is_not_pytest(self) -> None:
        write(self.root, "pyproject.toml", '[project]\ndependencies = ["pytest-cov"]\n')
        self.assert_missing(("pyproject.toml", "tests"))

    def test_pytest_preferred_over_unittest(self) -> None:
        write(self.root, "pyproject.toml", "[tool.pytest.ini_options]\n")
        write(self.root, "tests/test_a.py")
        self.assertEqual(self.commands(), [PYTEST])

    def test_unittest_fallback(self) -> None:
        write(self.root, "pyproject.toml", '[project]\nname = "x"\n')
        write(self.root, "tests/test_b.py")
        write(self.root, "tests/test_a.py")
        write(self.root, "tests/helper.py")
        result = discover(self.root)
        self.assertEqual(
            result.commands,
            (CommandCandidate("python", UNITTEST, ("tests/test_a.py", "tests/test_b.py")),),
        )
        self.assertEqual(result.findings, ())

    def test_unittest_with_requirements_lock_only(self) -> None:
        write(self.root, "requirements.lock", "pytest==8.0\n")
        write(self.root, "tests/test_a.py")
        self.assertEqual(self.commands(), [UNITTEST])

    def test_undiscoverable_tests_are_missing(self) -> None:
        write(self.root, "pyproject.toml")
        write(self.root, "tests/sub/test_a.py")
        write(self.root, "tests/a_test.py")
        write(self.root, "tests/test-a.py")
        write(self.root, "test_root.py")
        self.assert_missing(("pyproject.toml", "tests"))

    def test_malformed_toml_does_not_raise(self) -> None:
        write(self.root, "pyproject.toml", "[tool.pytest\n")
        self.assert_missing(("pyproject.toml", "tests"))
        write(self.root, "tests/test_a.py")
        self.assertEqual(self.commands(), [UNITTEST])


class TestNodeDiscovery(DiscoverTestCase):
    def test_npm_with_package_lock(self) -> None:
        write(self.root, "package.json", package_json("jest"))
        write(self.root, "package-lock.json", "{}")
        result = discover(self.root)
        self.assertEqual(
            result.commands,
            (CommandCandidate("node", "npm test", ("package.json", "package-lock.json")),),
        )
        self.assertEqual(result.findings, ())

    def test_pnpm_with_pnpm_lock(self) -> None:
        write(self.root, "package.json", package_json("vitest run"))
        write(self.root, "pnpm-lock.yaml")
        self.assertEqual(
            discover(self.root).commands,
            (CommandCandidate("node", "pnpm test", ("package.json", "pnpm-lock.yaml")),),
        )

    def test_npm_candidate_without_lockfile(self) -> None:
        write(self.root, "package.json", package_json("node --test"))
        self.assertEqual(
            discover(self.root).commands,
            (CommandCandidate("node", "npm test", ("package.json",)),),
        )

    def test_typescript_project(self) -> None:
        write(self.root, "package.json", package_json("vitest"))
        write(self.root, "tsconfig.json", "{}")
        write(self.root, "src/a.test.ts")
        write(self.root, "pnpm-lock.yaml")
        self.assertEqual(self.commands(), ["pnpm test"])

    def test_missing_or_placeholder_scripts(self) -> None:
        cases = {
            "no scripts": package_json(),
            "no test script": json.dumps({"scripts": {"build": "tsc"}}),
            "scripts not object": json.dumps({"scripts": ["jest"]}),
            "empty": package_json(""),
            "whitespace": package_json("   "),
            "not a string": package_json(1),
            "npm init default": package_json('echo "Error: no test specified" && exit 1'),
            "no test specified": package_json("echo no test specified"),
            "exit 1": package_json("exit 1"),
            "echo then exit 1": package_json("echo todo; exit 1"),
        }
        for name, content in cases.items():
            with self.subTest(case=name):
                write(self.root, "package.json", content)
                self.assert_missing(("package.json",))

    def test_malformed_json_does_not_raise(self) -> None:
        write(self.root, "package.json", "{not json")
        self.assert_missing(("package.json",))

    def test_exit_10_is_not_placeholder(self) -> None:
        write(self.root, "package.json", package_json("jest || exit 10"))
        self.assertEqual(self.commands(), ["npm test"])


class TestMissingAndMultiple(DiscoverTestCase):
    def test_no_project(self) -> None:
        self.assert_missing(("package.json", "pyproject.toml"))

    def test_competing_lockfiles_listed_explicitly(self) -> None:
        write(self.root, "package.json", package_json("jest"))
        write(self.root, "package-lock.json", "{}")
        write(self.root, "pnpm-lock.yaml")
        result = discover(self.root)
        self.assertEqual([c.command for c in result.commands], ["npm test", "pnpm test"])
        [finding] = result.findings
        self.assertEqual(finding.id, "test.command_multiple")
        self.assertEqual(finding.severity, WARN)
        self.assertEqual(
            finding.evidence, ("package-lock.json", "package.json", "pnpm-lock.yaml")
        )

    def test_python_and_node_commands(self) -> None:
        write(self.root, "package.json", package_json("jest"))
        write(self.root, "pnpm-lock.yaml")
        write(self.root, "pyproject.toml", "[tool.pytest.ini_options]\n")
        result = discover(self.root)
        self.assertEqual(
            [(c.ecosystem, c.command) for c in result.commands],
            [("node", "pnpm test"), ("python", PYTEST)],
        )
        self.assertEqual([f.id for f in result.findings], ["test.command_multiple"])

    def test_one_missing_one_found(self) -> None:
        write(self.root, "package.json", package_json())
        write(self.root, "pyproject.toml", "[tool.pytest.ini_options]\n")
        result = discover(self.root)
        self.assertEqual([c.command for c in result.commands], [PYTEST])
        [finding] = result.findings
        self.assertEqual((finding.id, finding.evidence), ("test.command_missing", ("package.json",)))

    def test_discovery_is_deterministic(self) -> None:
        write(self.root, "package.json", package_json("jest"))
        write(self.root, "package-lock.json", "{}")
        write(self.root, "pnpm-lock.yaml")
        write(self.root, "pyproject.toml", '[project]\nname = "x"\n')
        for name in ("test_c.py", "test_a.py", "test_b.py"):
            write(self.root, f"tests/{name}")
        first = discover(self.root)
        self.assertEqual(first, discover(str(self.root)))
        self.assertEqual(first, discover(self.root, detect(self.root)))


class TestNoExecution(DiscoverTestCase):
    def test_no_subprocess_during_discovery(self) -> None:
        write(self.root, "package.json", package_json("jest"))
        write(self.root, "pnpm-lock.yaml")
        write(self.root, "pyproject.toml", "[tool.pytest.ini_options]\n")
        write(self.root, "tests/test_a.py", "raise SystemExit('executed')\n")
        with mock.patch.object(subprocess, "Popen") as popen, mock.patch.object(
            os, "system"
        ) as system, mock.patch.object(os, "posix_spawn", create=True) as spawn:
            result = discover(self.root)
        self.assertEqual(len(result.commands), 2)
        popen.assert_not_called()
        system.assert_not_called()
        spawn.assert_not_called()

    def test_module_does_not_import_subprocess(self) -> None:
        self.assertNotIn("subprocess", vars(discover_module))


if __name__ == "__main__":
    unittest.main()
