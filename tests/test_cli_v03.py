import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.cli import build_parser, main
from repo_ready.pr_comment import MARKER, render_pr_comment
from repo_ready.report import EXIT_ERROR, EXIT_FINDINGS, EXIT_OK

PYPROJECT = '[project]\nname = "demo"\nversion = "0.1.0"\ndependencies = []\n'
TEST_FILE = "import unittest\n\n\nclass T(unittest.TestCase):\n    def test_ok(self):\n        pass\n"
# An unpinned lock file: a single FAIL finding (dependency.lock_unpinned) on requirements.lock.
FAIL_REPO = {
    "pyproject.toml": PYPROJECT,
    "tests/test_ok.py": TEST_FILE,
    "requirements.lock": "requests\n",
}
CLEAN_REPO = {**FAIL_REPO, "requirements.lock": ""}
WORKSPACE_REPO = {
    **CLEAN_REPO,
    "pyproject.toml": PYPROJECT + '\n[tool.uv.workspace]\nmembers = ["packages/*"]\n',
    "packages/lib/pyproject.toml": '[project]\nname = "lib"\nversion = "0.1.0"\n',
}
LIB_MEMBER = {
    "ecosystem": "python",
    "name": "lib",
    "root_relpath": "packages/lib",
    "manifest_relpath": "packages/lib/pyproject.toml",
}


def run_cli(*argv: str) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(list(argv))
    return code, stdout.getvalue(), stderr.getvalue()


class CliTestCase(unittest.TestCase):
    def make_repo(self, files: dict[str, str]) -> str:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name, text in files.items():
            path = Path(tmp.name, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return tmp.name


class TestPrCommentFormat(CliTestCase):
    def test_pr_comment_matches_renderer(self) -> None:
        repo = self.make_repo(FAIL_REPO)
        _, json_out, _ = run_cli("check", repo, "--format", "json")
        code, out, err = run_cli("check", repo, "--format", "pr-comment")
        self.assertEqual(code, EXIT_FINDINGS)
        self.assertEqual(err, "")
        self.assertTrue(out.startswith(MARKER + "\n"))
        self.assertEqual(out, render_pr_comment(json.loads(json_out)))
        self.assertIn("dependency.lock_unpinned", out)
        self.assertNotIn("Scoped to", out)

    def test_pr_comment_clean_repo_exits_zero(self) -> None:
        code, out, _ = run_cli("check", self.make_repo(CLEAN_REPO), "--format", "pr-comment")
        self.assertEqual(code, EXIT_OK)
        self.assertIn("repo-ready check passed", out)

    def test_changed_file_in_scope(self) -> None:
        repo = self.make_repo(FAIL_REPO)
        code, out, _ = run_cli(
            "check", repo, "--format", "pr-comment", "--changed-file", "requirements.lock"
        )
        self.assertEqual(code, EXIT_FINDINGS)
        self.assertIn("Scoped to 1 changed path(s): 1 of 1 finding(s) in scope.", out)
        self.assertIn("dependency.lock_unpinned", out)

    def test_changed_file_out_of_scope(self) -> None:
        repo = self.make_repo(FAIL_REPO)
        code, out, _ = run_cli(
            "check", repo, "--format", "pr-comment", "--changed-file", "src/app.py"
        )
        # Scoping only affects the comment; the exit code still reflects the whole report.
        self.assertEqual(code, EXIT_FINDINGS)
        self.assertIn("Scoped to 1 changed path(s): 0 of 1 finding(s) in scope.", out)
        self.assertIn("No findings.", out)

    def test_changed_file_is_repeatable(self) -> None:
        repo = self.make_repo(FAIL_REPO)
        _, out, _ = run_cli(
            "check",
            repo,
            "--format",
            "pr-comment",
            "--changed-file",
            "src/app.py",
            "--changed-file",
            "requirements.lock",
        )
        self.assertIn("Scoped to 2 changed path(s): 1 of 1 finding(s) in scope.", out)

    def test_changed_file_requires_pr_comment(self) -> None:
        repo = self.make_repo(FAIL_REPO)
        code, out, err = run_cli("check", repo, "--changed-file", "requirements.lock")
        self.assertEqual(code, EXIT_ERROR)
        self.assertEqual(out, "")
        self.assertIn("--changed-file requires --format pr-comment", err)


class TestWorkspaces(CliTestCase):
    def test_json_includes_workspaces(self) -> None:
        code, out, _ = run_cli(
            "check", self.make_repo(WORKSPACE_REPO), "--format", "json", "--workspaces"
        )
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(json.loads(out)["workspaces"], [LIB_MEMBER])

    def test_json_without_members_has_empty_list(self) -> None:
        _, out, _ = run_cli("check", self.make_repo(CLEAN_REPO), "--format", "json", "--workspaces")
        self.assertEqual(json.loads(out)["workspaces"], [])

    def test_text_includes_workspaces(self) -> None:
        code, out, _ = run_cli("check", self.make_repo(WORKSPACE_REPO), "--workspaces")
        self.assertEqual(code, EXIT_OK)
        self.assertTrue(out.endswith("workspaces:\n  [python] lib: packages/lib\n"))

    def test_text_without_members(self) -> None:
        _, out, _ = run_cli("check", self.make_repo(CLEAN_REPO), "--workspaces")
        self.assertTrue(out.endswith("workspaces: none\n"))

    def test_workspaces_only_extend_default_output(self) -> None:
        repo = self.make_repo(WORKSPACE_REPO)
        for fmt in ("json", "text"):
            with self.subTest(fmt=fmt):
                _, plain, _ = run_cli("check", repo, "--format", fmt)
                _, extended, _ = run_cli("check", repo, "--format", fmt, "--workspaces")
                if fmt == "json":
                    data = json.loads(extended)
                    del data["workspaces"]
                    self.assertEqual(data, json.loads(plain))
                else:
                    self.assertTrue(extended.startswith(plain))


class TestBackwardCompatibility(CliTestCase):
    def test_new_flags_default_off(self) -> None:
        args = build_parser().parse_args(["check"])
        self.assertIsNone(args.changed_file)
        self.assertFalse(args.workspaces)
        self.assertEqual(args.format, "text")

    def test_default_output_has_no_workspaces(self) -> None:
        repo = self.make_repo(WORKSPACE_REPO)
        _, json_out, _ = run_cli("check", repo, "--format", "json")
        self.assertNotIn("workspaces", json.loads(json_out))
        _, text_out, _ = run_cli("check", repo)
        self.assertNotIn("workspaces", text_out)

    def test_existing_formats_and_exit_codes(self) -> None:
        for files, expected in ((CLEAN_REPO, EXIT_OK), (FAIL_REPO, EXIT_FINDINGS)):
            repo = self.make_repo(files)
            for fmt in ("text", "markdown", "json", "sarif"):
                with self.subTest(fmt=fmt, expected=expected):
                    code, out, err = run_cli("check", repo, "--format", fmt)
                    self.assertEqual(code, expected)
                    self.assertEqual(err, "")
                    self.assertNotIn(MARKER, out)

    def test_invalid_format_is_still_a_usage_error(self) -> None:
        code, _, _ = run_cli("check", self.make_repo(CLEAN_REPO), "--format", "yaml")
        self.assertEqual(code, EXIT_ERROR)


if __name__ == "__main__":
    unittest.main()
