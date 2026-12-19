import contextlib
import io
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from repo_ready.cli_modernization_assessment import (
    PRIORITIES,
    assess_repo_directory,
    render_assessment_markdown,
    run_assessment_cli,
)

TODAY = date(2026, 12, 19)


def write(root: Path, relpath: str, text: str) -> None:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def legacy_repo(root: Path) -> None:
    """A repo with EOL runtimes, untested modules and lockfile drift."""
    write(
        root,
        "pyproject.toml",
        '[project]\nname = "legacy"\nrequires-python = ">=3.8"\n'
        'dependencies = ["requests>=2", "Flask_Login"]\n',
    )
    write(root, "requirements.lock", "# pinned\nrequests==2.31.0 --hash=sha256:aa\n")
    write(root, "package.json", json.dumps({"engines": {"node": "16"}, "dependencies": {"left-pad": "1"}}))
    write(root, "go.mod", "module example.com/legacy\n")
    write(root, "src/pkg/__init__.py", "")
    write(root, "src/pkg/core.py", "VALUE = 1\n")
    for name in ("a", "b", "c"):
        write(root, f"src/pkg/{name}.py", "import pkg.core\n")
    write(root, "src/pkg/tested.py", "")
    write(root, "tests/test_tested.py", "")


def run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = run_assessment_cli(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class TestAssessRepoDirectory(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_empty_repo_has_no_candidates(self) -> None:
        result = assess_repo_directory(self.root, today=TODAY)
        self.assertEqual(result["repo"], self.root.resolve().name)
        self.assertEqual(result["today"], "2026-12-19")
        self.assertEqual(result["eol_runtimes"]["findings"], [])
        self.assertEqual(result["lockfile_drift"], [])
        self.assertEqual(result["characterization"]["skipped"], "source directory 'src' not found")
        self.assertEqual(result["candidates"], [])
        self.assertEqual(result["total_candidates"], 0)
        self.assertEqual(result["summary"]["candidates"], dict.fromkeys(PRIORITIES, 0))

    def test_eol_runtimes_are_summarized(self) -> None:
        legacy_repo(self.root)
        findings = assess_repo_directory(self.root, today=TODAY)["eol_runtimes"]["findings"]
        self.assertEqual(
            [(f["subject"], f["cycle"], f["status"], f["source"]) for f in findings],
            [
                ("python", "3.8", "eol", "pyproject.toml:project.requires-python"),
                ("node", "16", "eol", "package.json:engines.node"),
            ],
        )

    def test_supported_runtime_is_not_reported(self) -> None:
        write(self.root, "pyproject.toml", '[project]\nname = "x"\nrequires-python = ">=3.13"\n')
        result = assess_repo_directory(self.root, today=TODAY)
        self.assertEqual(result["eol_runtimes"]["findings"], [])

    def test_near_eol_runtime_is_p2(self) -> None:
        write(self.root, "pyproject.toml", '[project]\nname = "x"\nrequires-python = ">=3.11"\n')
        result = assess_repo_directory(self.root, today=date(2027, 6, 1))
        self.assertEqual(result["eol_runtimes"]["findings"][0]["status"], "near_eol")
        self.assertEqual([c["priority"] for c in result["candidates"]], ["P2"])

    def test_characterization_gaps_ranked_by_fan_in(self) -> None:
        legacy_repo(self.root)
        characterization = assess_repo_directory(self.root, today=TODAY)["characterization"]
        self.assertIsNone(characterization["skipped"])
        self.assertEqual(characterization["total_modules"], 5)
        self.assertEqual(
            [(gap["module"], gap["priority"]) for gap in characterization["gaps"]],
            [("pkg.core", "high"), ("pkg.a", "low"), ("pkg.b", "low"), ("pkg.c", "low")],
        )

    def test_custom_package_and_tests_dirs(self) -> None:
        write(self.root, "lib/mod.py", "")
        write(self.root, "spec/test_mod.py", "")
        result = assess_repo_directory(self.root, today=TODAY, package_dir="lib", tests_dir="spec")
        self.assertEqual(result["characterization"]["gaps"], [])
        self.assertEqual(result["characterization"]["coverage_ratio"], 1.0)

    def test_lockfile_drift(self) -> None:
        legacy_repo(self.root)
        drift = assess_repo_directory(self.root, today=TODAY)["lockfile_drift"]
        self.assertEqual(
            [(d["manifest"], d["lockfile"], d["kind"], d["unlocked"]) for d in drift],
            [
                ("pyproject.toml", "requirements.lock", "unlocked_dependencies", ["flask-login"]),
                ("package.json", None, "missing_lockfile", []),
                ("go.mod", None, "missing_lockfile", []),
            ],
        )

    def test_locked_dependencies_have_no_drift(self) -> None:
        write(self.root, "pyproject.toml", '[project]\nname = "x"\ndependencies = ["Requests[socks]>=2"]\n')
        write(self.root, "requirements.lock", "requests==2.31.0\n")
        write(self.root, "package.json", json.dumps({"devDependencies": {"@scope/tool": "1"}}))
        write(
            self.root,
            "package-lock.json",
            json.dumps({"lockfileVersion": 3, "packages": {"": {}, "node_modules/@scope/tool": {}}}),
        )
        write(self.root, "Cargo.toml", "[package]\n")
        write(self.root, "Cargo.lock", "")
        self.assertEqual(assess_repo_directory(self.root, today=TODAY)["lockfile_drift"], [])

    def test_poetry_lock_and_node_drift(self) -> None:
        write(
            self.root,
            "pyproject.toml",
            '[tool.poetry.dependencies]\npython = "^3.12"\nclick = "^8"\nrich = "^13"\n',
        )
        write(self.root, "poetry.lock", '[[package]]\nname = "Click"\nversion = "8.1.7"\n')
        write(self.root, "package.json", json.dumps({"dependencies": {"a": "1", "b": "1"}}))
        write(self.root, "package-lock.json", json.dumps({"dependencies": {"a": {}}}))
        drift = assess_repo_directory(self.root, today=TODAY)["lockfile_drift"]
        self.assertEqual([(d["lockfile"], d["unlocked"]) for d in drift], [("poetry.lock", ["rich"]), ("package-lock.json", ["b"])])

    def test_yarn_lock_counts_as_lockfile(self) -> None:
        write(self.root, "package.json", json.dumps({"dependencies": {"a": "1"}}))
        write(self.root, "yarn.lock", "")
        self.assertEqual(assess_repo_directory(self.root, today=TODAY)["lockfile_drift"], [])

    def test_manifest_without_dependencies_needs_no_lockfile(self) -> None:
        write(self.root, "pyproject.toml", '[project]\nname = "x"\ndependencies = []\n')
        write(self.root, "package.json", "{}")
        self.assertEqual(assess_repo_directory(self.root, today=TODAY)["lockfile_drift"], [])

    def test_malformed_manifests_are_ignored(self) -> None:
        write(self.root, "pyproject.toml", "[project\n")
        write(self.root, "package.json", "[1, 2]")
        self.assertEqual(assess_repo_directory(self.root, today=TODAY)["lockfile_drift"], [])

    def test_candidates_are_prioritized(self) -> None:
        legacy_repo(self.root)
        result = assess_repo_directory(self.root, today=TODAY)
        self.assertEqual(
            [(c["id"], c["priority"], c["category"], c["title"]) for c in result["candidates"]],
            [
                ("GC1", "P1", "characterization", "Add characterization tests for pkg.core (fan-in 3)"),
                ("GC2", "P1", "lockfile_drift", "Commit a go lockfile for go.mod"),
                ("GC3", "P1", "lockfile_drift", "Commit a node lockfile for package.json"),
                ("GC4", "P1", "eol_runtime", "Upgrade node 16 (eol) (end of life 2023-09-11)"),
                ("GC5", "P1", "eol_runtime", "Upgrade python 3.8 (eol) (end of life 2024-10-07)"),
                ("GC6", "P2", "lockfile_drift", "Resync requirements.lock with pyproject.toml (1 unlocked)"),
                ("GC7", "P3", "characterization", "Add characterization tests for pkg.a (fan-in 0)"),
                ("GC8", "P3", "characterization", "Add characterization tests for pkg.b (fan-in 0)"),
                ("GC9", "P3", "characterization", "Add characterization tests for pkg.c (fan-in 0)"),
            ],
        )
        self.assertEqual(result["summary"]["candidates"], {"P1": 5, "P2": 1, "P3": 3})
        first = result["candidates"][0]
        self.assertEqual(first["paths"], ["tests/test_core.py"])
        self.assertIn("Tests pin the current behaviour of pkg.core (src/pkg/core.py)", first["criteria"])

    def test_eol_candidate_groups_sources(self) -> None:
        write(self.root, "pyproject.toml", '[project]\nname = "x"\nrequires-python = ">=3.8"\n')
        write(self.root, "Dockerfile", "FROM python:3.8-slim\n")
        candidates = assess_repo_directory(self.root, today=TODAY)["candidates"]
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["paths"], ["Dockerfile", "pyproject.toml"])
        self.assertIn("Dockerfile:1", candidates[0]["criteria"][0])

    def test_limit_truncates_candidates(self) -> None:
        legacy_repo(self.root)
        result = assess_repo_directory(self.root, today=TODAY, limit=2)
        self.assertEqual([c["id"] for c in result["candidates"]], ["GC1", "GC2"])
        self.assertEqual(result["total_candidates"], 9)

    def test_is_deterministic(self) -> None:
        legacy_repo(self.root)
        first = assess_repo_directory(self.root, today=TODAY)
        self.assertEqual(json.dumps(first), json.dumps(assess_repo_directory(str(self.root), today=TODAY)))

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(NotADirectoryError):
            assess_repo_directory(self.root / "missing")
        with self.assertRaises(ValueError):
            assess_repo_directory(self.root, today=TODAY, limit=-1)
        with self.assertRaises(ValueError):
            assess_repo_directory(self.root, today=TODAY, tests_dir="../outside")


class TestRenderMarkdown(unittest.TestCase):
    def test_full_brief(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            legacy_repo(Path(tmp))
            text = render_assessment_markdown(assess_repo_directory(tmp, today=TODAY, limit=3))
        self.assertTrue(text.startswith("# Modernization assessment: "))
        self.assertIn("- EOL runtimes: 2\n", text)
        self.assertIn("- python 3.8 is eol (pyproject.toml:project.requires-python)\n", text)
        self.assertIn("- pkg.core (src/pkg/core.py), fan-in 3, high priority\n", text)
        self.assertIn("- requirements.lock is missing flask-login from pyproject.toml\n", text)
        self.assertIn("- go.mod has no lockfile\n", text)
        self.assertIn("| GC1 | P1 | Add characterization tests for pkg.core (fan-in 3) | tests/test_core.py |", text)
        self.assertNotIn("GC4", text)
        self.assertIn("Showing 3 of 9 candidates.", text)
        self.assertTrue(text.endswith("\n"))

    def test_clean_brief(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            text = render_assessment_markdown(assess_repo_directory(tmp, today=TODAY))
        self.assertIn("- Skipped: source directory 'src' not found.", text)
        self.assertEqual(text.count("- None found."), 2)
        self.assertIn("No candidates: the repository is ready for modernization work.", text)


class TestRunAssessmentCli(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        legacy_repo(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_json_output(self) -> None:
        code, out, err = run_cli([str(self.root), "--format", "json", "--today", "2026-12-19"])
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(out), assess_repo_directory(self.root, today=TODAY))
        self.assertTrue(out.endswith("}\n"))

    def test_markdown_is_default_and_stable(self) -> None:
        argv = [str(self.root), "--today", "2026-12-19", "--limit", "1"]
        code, out, _ = run_cli(argv)
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("# Modernization assessment: "))
        self.assertIn("Showing 1 of 9 candidates.", out)
        self.assertEqual(run_cli(argv)[1], out)

    def test_package_and_tests_dir_options(self) -> None:
        argv = [str(self.root), "--format", "json", "--today", "2026-12-19", "--package-dir", "nope"]
        code, out, _ = run_cli(argv)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["characterization"]["skipped"], "source directory 'nope' not found")

    def test_missing_directory(self) -> None:
        code, out, err = run_cli([str(self.root / "missing")])
        self.assertEqual((code, out), (2, ""))
        self.assertIn("error: not a directory", err)

    def test_escaping_tests_dir(self) -> None:
        code, _, err = run_cli([str(self.root), "--tests-dir", "../x", "--today", "2026-12-19"])
        self.assertEqual(code, 2)
        self.assertIn("tests_dir", err)

    def test_usage_errors(self) -> None:
        for argv in (
            ["--format", "html"],
            ["--today", "19/12/2026"],
            ["--limit", "-1"],
            ["--limit", "many"],
        ):
            with self.subTest(argv=argv):
                code, out, err = run_cli([str(self.root), *argv])
                self.assertEqual((code, out), (2, ""))
                self.assertIn("error:", err)

    def test_help_exits_zero(self) -> None:
        code, out, _ = run_cli(["--help"])
        self.assertEqual(code, 0)
        self.assertIn("--format", out)


if __name__ == "__main__":
    unittest.main()
