import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.ormas_onboarding_brief import (
    BRIEF_FILENAME,
    build_brief,
    render_brief,
    write_brief,
)

PYPROJECT = '[project]\nname = "demo"\nrequires-python = ">=3.11"\n'
PYPROJECT_WITH_PYTHONPATH = PYPROJECT + '\n[tool.pytest.ini_options]\npythonpath = ["src"]\n'


class BriefTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def write(self, name: str, content: str = "") -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def mkdir(self, *names: str) -> None:
        for name in names:
            (self.root / name).mkdir(parents=True, exist_ok=True)


class TestVerifyCommand(BriefTestCase):
    def test_python_src_layout_without_pythonpath_gets_prefix(self) -> None:
        self.write("pyproject.toml", PYPROJECT)
        self.mkdir("src", "tests")
        self.assertEqual(build_brief(self.root)["verify_command"], "PYTHONPATH=src pytest -q")

    def test_python_with_configured_pythonpath(self) -> None:
        self.write("pyproject.toml", PYPROJECT_WITH_PYTHONPATH)
        self.mkdir("src", "tests")
        self.assertEqual(build_brief(self.root)["verify_command"], "pytest -q")

    def test_python_flat_layout(self) -> None:
        self.write("pyproject.toml", PYPROJECT)
        self.mkdir("test")
        self.assertEqual(build_brief(self.root)["verify_command"], "pytest -q")

    def test_python_without_tests_falls_through(self) -> None:
        self.write("pyproject.toml", PYPROJECT)
        self.assertIsNone(build_brief(self.root)["verify_command"])

    def test_non_table_tool_section_is_tolerated(self) -> None:
        self.write("pyproject.toml", 'tool = "oops"\n')
        self.mkdir("src", "tests")
        self.assertEqual(build_brief(self.root)["verify_command"], "PYTHONPATH=src pytest -q")

    def test_node_runner_follows_lockfile(self) -> None:
        self.write("package.json", json.dumps({"scripts": {"test": "vitest run"}}))
        self.assertEqual(build_brief(self.root)["verify_command"], "npm test")
        self.write("yarn.lock")
        self.assertEqual(build_brief(self.root)["verify_command"], "yarn test")
        self.write("pnpm-lock.yaml")
        self.assertEqual(build_brief(self.root)["verify_command"], "pnpm test")

    def test_npm_placeholder_test_script_is_ignored(self) -> None:
        placeholder = 'echo "Error: no test specified" && exit 1'
        self.write("package.json", json.dumps({"scripts": {"test": placeholder}}))
        self.assertIsNone(build_brief(self.root)["verify_command"])

    def test_go_cargo_and_make(self) -> None:
        self.write("Makefile", "build:\n\tgo build\n\ntest: build\n\tgo test\n")
        self.assertEqual(build_brief(self.root)["verify_command"], "make test")
        self.write("Cargo.toml", '[package]\nname = "demo"\n')
        self.assertEqual(build_brief(self.root)["verify_command"], "cargo test")
        self.write("go.mod", "module example.com/demo\n\ngo 1.22\n")
        self.assertEqual(build_brief(self.root)["verify_command"], "go test ./...")

    def test_make_variable_assignment_is_not_a_target(self) -> None:
        self.write("Makefile", "test := unit\n")
        self.assertIsNone(build_brief(self.root)["verify_command"])


class TestAllowedPathsAndHints(BriefTestCase):
    def test_allowed_paths_are_ordered_globs(self) -> None:
        self.mkdir("tests", "src", "lib", "docs")
        self.write("README.md")
        brief = build_brief(self.root)
        self.assertEqual(brief["allowed_paths"], ["src/**", "lib/**", "tests/**"])

    def test_files_named_like_directories_are_ignored(self) -> None:
        self.write("src")
        self.assertEqual(build_brief(self.root)["allowed_paths"], [])

    def test_runtime_hints_collect_versions_and_lockfiles(self) -> None:
        self.write("pyproject.toml", PYPROJECT)
        self.write(".python-version", "# pinned\n3.12.4\n3.11\n")
        self.write("package.json", json.dumps({"engines": {"node": ">=20"}}))
        self.write(".nvmrc", "20.11.0\n")
        self.write("go.mod", "module example.com/demo\n\ngo 1.22\n")
        self.write("rust-toolchain.toml", '[toolchain]\nchannel = "stable"\n')
        self.write("requirements.lock", "")
        self.write("package-lock.json", "{}")
        self.assertEqual(
            build_brief(self.root)["runtime_hints"],
            [
                "Python >=3.11 (pyproject.toml requires-python)",
                "Python 3.12.4 (.python-version)",
                "Node >=20 (package.json engines.node)",
                "Node 20.11.0 (.nvmrc)",
                "Go 1.22 (go.mod)",
                "Rust toolchain pinned in rust-toolchain.toml",
                "Install dependencies from package-lock.json, requirements.lock",
            ],
        )

    def test_missing_lockfile_hint(self) -> None:
        self.assertEqual(
            build_brief(self.root)["runtime_hints"],
            ["No lockfile found; dependency installs may not be reproducible"],
        )


class TestBlockersAndTerminology(BriefTestCase):
    def test_ready_python_repo(self) -> None:
        self.write("pyproject.toml", PYPROJECT_WITH_PYTHONPATH)
        self.mkdir("src", "tests")
        self.write("requirements.lock")
        brief = build_brief(self.root, graded=True)
        self.assertEqual(brief["blockers"], [])
        self.assertTrue(brief["ready"])
        self.assertEqual(brief["visibility"], "public repo")
        self.assertTrue(brief["graded"])

    def test_empty_repo_is_blocked(self) -> None:
        brief = build_brief(self.root, graded=True)
        self.assertFalse(brief["ready"])
        self.assertEqual(
            brief["blockers"],
            [
                "No verify command detected; add a test runner configuration",
                "No conventional source or test directories found for allowed_paths",
                "Graded jobs need a test directory (tests/, test/ or __tests__/)",
            ],
        )

    def test_test_directory_only_required_when_graded(self) -> None:
        self.write("go.mod", "module example.com/demo\n")
        self.mkdir("cmd")
        self.assertEqual(build_brief(self.root)["blockers"], [])
        self.assertEqual(
            build_brief(self.root, graded=True)["blockers"],
            ["Graded jobs need a test directory (tests/, test/ or __tests__/)"],
        )

    def test_malformed_manifests_are_blockers(self) -> None:
        self.write("pyproject.toml", "[project\n")
        self.write("package.json", "[1, 2]")
        self.mkdir("tests")
        blockers = build_brief(self.root)["blockers"]
        self.assertIn("pyproject.toml could not be parsed as TOML", blockers)
        self.assertIn("package.json could not be parsed as a JSON object", blockers)

    def test_private_repo_adds_access_hint(self) -> None:
        brief = build_brief(self.root, visibility="private")
        self.assertEqual(brief["visibility"], "private repo")
        self.assertIn(
            "private repo: grant the runner read access before onboarding",
            brief["runtime_hints"],
        )

    def test_unknown_visibility_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_brief(self.root, visibility="internal")

    def test_brief_is_json_serializable(self) -> None:
        self.mkdir("src")
        self.assertEqual(json.loads(json.dumps(build_brief(self.root))), build_brief(self.root))


class TestRender(BriefTestCase):
    def test_render_ready_brief(self) -> None:
        self.write("pyproject.toml", PYPROJECT_WITH_PYTHONPATH)
        self.mkdir("src", "tests")
        self.write("uv.lock")
        text = render_brief(build_brief(self.root, graded=True))
        self.assertEqual(
            text,
            "# ORMAS onboarding brief\n"
            "\n"
            "- Repository: public repo\n"
            "- Mode: Graded\n"
            "- Status: ready\n"
            "\n"
            "## Verify command\n"
            "\n"
            "`pytest -q`\n"
            "\n"
            "## Recommended allowed_paths\n"
            "\n"
            "- `src/**`\n"
            "- `tests/**`\n"
            "\n"
            "## Runtime hints\n"
            "\n"
            "- Python >=3.11 (pyproject.toml requires-python)\n"
            "- Install dependencies from uv.lock\n"
            "\n"
            "## Blockers\n"
            "\n"
            "- _None._\n",
        )

    def test_render_blocked_private_brief(self) -> None:
        text = render_brief(build_brief(self.root, visibility="private"))
        self.assertIn("- Repository: private repo\n", text)
        self.assertIn("- Mode: Not Graded\n", text)
        self.assertIn("- Status: blocked\n", text)
        self.assertIn("## Verify command\n\n_None detected._\n", text)
        self.assertIn("## Recommended allowed_paths\n\n- _None found._\n", text)
        self.assertIn("- No verify command detected; add a test runner configuration\n", text)

    def test_write_brief_creates_file_deterministically(self) -> None:
        self.write("pyproject.toml", PYPROJECT)
        self.mkdir("tests")
        path = write_brief(self.root)
        self.assertEqual(path, self.root / BRIEF_FILENAME)
        first = path.read_text(encoding="utf-8")
        write_brief(self.root)
        self.assertEqual(path.read_text(encoding="utf-8"), first)
        self.assertEqual(first, render_brief(build_brief(self.root)))


if __name__ == "__main__":
    unittest.main()
