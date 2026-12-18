import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.quickstart_wizard import Quickstart, Step, build_quickstart, render_quickstart


class QuickstartWizardTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def write(self, name: str, content: str = "") -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def commands(self, quickstart: Quickstart) -> list[str]:
        return [command for step in quickstart.steps for command in step.commands]

    def test_empty_repo_has_no_steps(self) -> None:
        quickstart = build_quickstart(self.root)
        self.assertEqual(quickstart, Quickstart(None, None, None, (), ()))
        self.assertEqual(
            render_quickstart(quickstart),
            "#!/bin/sh\n# No supported language or test runner was detected.\n",
        )

    def test_missing_root_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            build_quickstart(self.root / "missing")

    def test_python_pip_pytest_from_tool_config(self) -> None:
        self.write(
            "pyproject.toml", '[project]\nname = "x"\n\n[tool.pytest.ini_options]\naddopts = "-q"\n'
        )
        quickstart = build_quickstart(self.root)
        self.assertEqual(
            (quickstart.language, quickstart.package_manager, quickstart.test_runner),
            ("python", "pip", "pytest"),
        )
        self.assertEqual(quickstart.evidence, ("pyproject.toml",))
        self.assertEqual(
            quickstart.steps,
            (
                Step("Check the toolchain", ("python3 --version",)),
                Step(
                    "Install dependencies",
                    (
                        "python3 -m venv .venv",
                        ". .venv/bin/activate",
                        "python -m pip install --upgrade pip",
                        "python -m pip install -e .",
                    ),
                ),
                Step("Run the tests", ("python -m pytest -q",)),
            ),
        )

    def test_python_pytest_from_optional_dependency(self) -> None:
        self.write(
            "pyproject.toml",
            '[project]\nname = "x"\n[project.optional-dependencies]\ntest = ["pytest>=8"]\n',
        )
        self.assertEqual(build_quickstart(self.root).test_runner, "pytest")

    def test_python_pytest_plugin_alone_is_not_pytest(self) -> None:
        self.write("pyproject.toml", '[project]\nname = "x"\ndependencies = ["pytest-cov"]\n')
        self.assertEqual(build_quickstart(self.root).test_runner, "unittest")

    def test_python_requirements_only_with_pytest(self) -> None:
        self.write("requirements.txt", "requests==2.0\n")
        self.write("requirements-dev.txt", "# tools\nPyTest==8.0\n")
        quickstart = build_quickstart(self.root)
        self.assertEqual(quickstart.test_runner, "pytest")
        self.assertEqual(quickstart.evidence, ("requirements-dev.txt", "requirements.txt"))
        install = quickstart.steps[1].commands
        self.assertIn("python -m pip install -r requirements-dev.txt", install)
        self.assertIn("python -m pip install -r requirements.txt", install)
        self.assertNotIn("python -m pip install -e .", install)

    def test_python_unittest_fallback(self) -> None:
        self.write("setup.py", "from setuptools import setup\nsetup()\n")
        quickstart = build_quickstart(self.root)
        self.assertEqual(quickstart.test_runner, "unittest")
        self.assertEqual(quickstart.steps[-1].commands, ("python -m unittest discover -v",))

    def test_python_conftest_selects_pytest(self) -> None:
        self.write("setup.cfg", "[metadata]\nname = x\n")
        self.write("conftest.py")
        quickstart = build_quickstart(self.root)
        self.assertEqual(quickstart.test_runner, "pytest")
        self.assertEqual(quickstart.evidence, ("conftest.py", "setup.cfg"))

    def test_python_uv(self) -> None:
        self.write("pyproject.toml", '[project]\nname = "x"\n[dependency-groups]\ndev = ["pytest"]\n')
        self.write("uv.lock")
        quickstart = build_quickstart(self.root)
        self.assertEqual(quickstart.package_manager, "uv")
        self.assertEqual(
            self.commands(quickstart), ["uv --version", "uv sync", "uv run python -m pytest -q"]
        )
        self.assertEqual(quickstart.evidence, ("pyproject.toml", "uv.lock"))

    def test_python_poetry(self) -> None:
        self.write("pyproject.toml", '[tool.poetry]\nname = "x"\n')
        self.write("poetry.lock")
        self.write("pytest.ini", "[pytest]\n")
        quickstart = build_quickstart(self.root)
        self.assertEqual(
            self.commands(quickstart),
            ["poetry --version", "poetry install", "poetry run python -m pytest -q"],
        )

    def test_malformed_pyproject_does_not_raise(self) -> None:
        self.write("pyproject.toml", "[project\nname = ")
        quickstart = build_quickstart(self.root)
        self.assertEqual((quickstart.language, quickstart.test_runner), ("python", "unittest"))

    def test_wrongly_typed_pyproject_tables_are_ignored(self) -> None:
        self.write(
            "pyproject.toml",
            'tool = "pytest-ish"\n[project]\ndependencies = "pytest"\noptional-dependencies = 3\n',
        )
        self.assertEqual(build_quickstart(self.root).test_runner, "unittest")

    def test_node_npm_with_lockfile_and_jest(self) -> None:
        self.write(
            "package.json",
            json.dumps({"scripts": {"test": "jest"}, "devDependencies": {"jest": "^29"}}),
        )
        self.write("package-lock.json", "{}")
        quickstart = build_quickstart(self.root)
        self.assertEqual(
            (quickstart.language, quickstart.package_manager, quickstart.test_runner),
            ("node", "npm", "jest"),
        )
        self.assertEqual(quickstart.evidence, ("package-lock.json", "package.json"))
        self.assertEqual(
            self.commands(quickstart), ["node --version", "npm --version", "npm ci", "npm test"]
        )

    def test_node_pnpm_vitest_without_script(self) -> None:
        self.write("package.json", json.dumps({"devDependencies": {"vitest": "^1"}}))
        self.write("pnpm-lock.yaml")
        quickstart = build_quickstart(self.root)
        self.assertEqual(quickstart.package_manager, "pnpm")
        self.assertEqual(
            self.commands(quickstart),
            ["node --version", "pnpm --version", "pnpm install --frozen-lockfile", "npx vitest run"],
        )

    def test_node_yarn_custom_script(self) -> None:
        self.write("package.json", json.dumps({"scripts": {"test": "node --test"}}))
        self.write("yarn.lock")
        quickstart = build_quickstart(self.root)
        self.assertEqual(quickstart.test_runner, "yarn test")
        self.assertEqual(quickstart.steps[-1].commands, ("yarn test",))

    def test_node_placeholder_script_has_no_test_step(self) -> None:
        self.write(
            "package.json",
            json.dumps({"scripts": {"test": 'echo "Error: no test specified" && exit 1'}}),
        )
        quickstart = build_quickstart(self.root)
        self.assertIsNone(quickstart.test_runner)
        self.assertEqual(
            [step.title for step in quickstart.steps], ["Check the toolchain", "Install dependencies"]
        )
        self.assertEqual(quickstart.steps[1].commands, ("npm install",))

    def test_node_malformed_package_json(self) -> None:
        for content in ("{not json", "[1, 2]"):
            with self.subTest(content=content):
                self.write("package.json", content)
                quickstart = build_quickstart(self.root)
                self.assertEqual((quickstart.language, quickstart.test_runner), ("node", None))

    def test_go(self) -> None:
        self.write("go.mod", "module example.com/x\n\ngo 1.22\n")
        self.write("go.sum")
        quickstart = build_quickstart(self.root)
        self.assertEqual((quickstart.language, quickstart.test_runner), ("go", "go test"))
        self.assertEqual(quickstart.evidence, ("go.mod", "go.sum"))
        self.assertEqual(
            self.commands(quickstart), ["go version", "go mod download", "go test ./..."]
        )

    def test_rust_with_and_without_lockfile(self) -> None:
        self.write("Cargo.toml", '[package]\nname = "x"\n')
        self.assertEqual(build_quickstart(self.root).steps[1].commands, ("cargo fetch",))
        self.write("Cargo.lock")
        quickstart = build_quickstart(self.root)
        self.assertEqual(quickstart.evidence, ("Cargo.lock", "Cargo.toml"))
        self.assertEqual(
            self.commands(quickstart), ["cargo --version", "cargo fetch --locked", "cargo test"]
        )

    def test_makefile_test_target_fallback(self) -> None:
        self.write("Makefile", "TEST := 1\ntest:\n\techo ok\n")
        quickstart = build_quickstart(self.root)
        self.assertEqual((quickstart.language, quickstart.test_runner), ("make", "make test"))
        self.assertEqual(self.commands(quickstart), ["make --version", "make test"])

    def test_makefile_variable_named_test_is_not_a_target(self) -> None:
        self.write("Makefile", "test := 1\nbuild:\n\techo ok\n")
        self.assertEqual(build_quickstart(self.root).steps, ())

    def test_python_takes_priority_over_node(self) -> None:
        self.write("package.json", "{}")
        self.write("pyproject.toml", '[project]\nname = "x"\n')
        self.assertEqual(build_quickstart(self.root).language, "python")

    def test_nested_manifests_are_ignored(self) -> None:
        self.write("sub/go.mod", "module x\n")
        self.write("sub/package.json", "{}")
        self.assertEqual(build_quickstart(self.root).language, None)

    def test_render_is_numbered_shell_script(self) -> None:
        self.write("go.mod", "module x\n")
        self.assertEqual(
            render_quickstart(build_quickstart(self.root)),
            "#!/bin/sh\n"
            "# Quickstart for this go project, package manager: go modules, test runner: go test\n"
            "set -eu\n"
            "\n# 1. Check the toolchain\ngo version\n"
            "\n# 2. Install dependencies\ngo mod download\n"
            "\n# 3. Run the tests\ngo test ./...\n",
        )

    def test_render_omits_unknown_fields(self) -> None:
        self.write("Makefile", "test:\n\ttrue\n")
        script = render_quickstart(build_quickstart(self.root))
        self.assertIn("# Quickstart for this make project, test runner: make test\n", script)
        self.assertNotIn("package manager", script)

    def test_output_is_deterministic(self) -> None:
        self.write("package.json", json.dumps({"devDependencies": {"mocha": "1", "jest": "1"}}))
        first = build_quickstart(self.root)
        second = build_quickstart(self.root)
        self.assertEqual(first, second)
        self.assertEqual(first.test_runner, "jest")
        self.assertEqual(render_quickstart(first), render_quickstart(second))


if __name__ == "__main__":
    unittest.main()
