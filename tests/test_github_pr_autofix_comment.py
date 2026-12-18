import subprocess
import tempfile
import unittest
from pathlib import Path

from repo_ready.github_pr_autofix_comment import (
    HEREDOC_DELIMITER,
    MARKER,
    find_sticky_comment,
    render_autofix_comment,
    render_autofix_step_summary,
)
from repo_ready.pr_autofix_patcher import build_autofix_patch
from repo_ready.scorecard import compute_repo_scorecard

CHECKS = [
    {"name": "has-readme", "category": "docs", "status": "pass"},
    {"name": "lockfile", "category": "deps", "status": "warn"},
    {"name": "pinned", "category": "deps", "status": "fail"},
    {"name": "tests", "category": "testing", "status": "pass", "weight": 2},
]

PATCH = (
    "diff --git a/.gitignore b/.gitignore\n"
    "new file mode 100644\n"
    "--- /dev/null\n"
    "+++ b/.gitignore\n"
    "@@ -0,0 +1 @@\n"
    "+__pycache__/\n"
)

AUTOFIX = {
    "fixes": [{"id": "gitignore-cache", "path": ".gitignore", "created": True, "diff": PATCH}],
    "patch": PATCH,
}

NO_FIXES = {"fixes": [], "patch": ""}


def heredoc_patch(output: str) -> str:
    """Extract the patch text embedded in the ``git apply`` heredoc."""
    lines = output.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("git apply <<'"))
    delimiter = lines[start][len("git apply <<'") : -1]
    end = lines.index(delimiter, start + 1)
    return "\n".join(lines[start + 1 : end]) + "\n"


class TestRenderAutofixComment(unittest.TestCase):
    def test_comment_starts_with_marker_and_score(self) -> None:
        output = render_autofix_comment(compute_repo_scorecard(CHECKS), AUTOFIX)
        self.assertTrue(output.startswith(MARKER + "\n## "))
        self.assertEqual(output.count(MARKER), 1)
        self.assertIn("repo-ready readiness: **70.0/100 (C)**", output)
        self.assertIn("⚠️", output.splitlines()[1])
        self.assertIn("2 pass, 1 warn, 1 fail across 4 check(s).", output)
        self.assertTrue(output.endswith("</details>\n"))

    def test_step_summary_is_comment_without_marker(self) -> None:
        scorecard = compute_repo_scorecard(CHECKS)
        summary = render_autofix_step_summary(scorecard, AUTOFIX)
        self.assertNotIn(MARKER, summary)
        self.assertEqual(render_autofix_comment(scorecard, AUTOFIX), MARKER + "\n" + summary)

    def test_category_and_issue_tables(self) -> None:
        output = render_autofix_comment(compute_repo_scorecard(CHECKS), AUTOFIX)
        self.assertIn("| deps | 25.0 | F | 0 | 1 | 1 |", output)
        self.assertIn("| docs | 100.0 | A | 1 | 0 | 0 |", output)
        self.assertIn("| testing | 100.0 | A | 1 | 0 | 0 |", output)
        self.assertLess(output.index("| FAIL | deps | pinned |"), output.index("| WARN | deps | lockfile |"))

    def test_patch_embedded_in_git_apply_heredoc(self) -> None:
        output = render_autofix_comment(compute_repo_scorecard(CHECKS), AUTOFIX)
        self.assertIn("1 fix(es) available:", output)
        self.assertIn("- `gitignore-cache`: `.gitignore` (new file)", output)
        self.assertIn(f"```bash\ngit apply <<'{HEREDOC_DELIMITER}'\n", output)
        self.assertIn(f"\n{HEREDOC_DELIMITER}\n```\n", output)
        self.assertEqual(heredoc_patch(output), PATCH)

    def test_patch_without_trailing_newline_still_closes_heredoc(self) -> None:
        output = render_autofix_comment(compute_repo_scorecard(CHECKS), {"patch": PATCH.rstrip("\n")})
        self.assertEqual(heredoc_patch(output), PATCH)
        self.assertNotIn("fix(es) available", output)

    def test_no_fixes(self) -> None:
        output = render_autofix_comment(compute_repo_scorecard(CHECKS), NO_FIXES)
        self.assertIn("### Autofix\n\nNo automatic fixes available.\n", output)
        self.assertNotIn("git apply", output)
        self.assertNotIn("<details>", output)

    def test_perfect_score_has_no_issue_table(self) -> None:
        checks = [{"name": "a", "category": "docs", "status": "pass"}]
        output = render_autofix_comment(compute_repo_scorecard(checks), NO_FIXES)
        self.assertIn("## ✅ repo-ready readiness: **100.0/100 (A)**", output)
        self.assertNotIn("| Status | Category | Check |", output)

    def test_empty_scorecard_and_skipped_results(self) -> None:
        output = render_autofix_comment(compute_repo_scorecard([{"bogus": True}]), NO_FIXES)
        self.assertIn("## ❌ repo-ready readiness: **0.0/100 (F)**", output)
        self.assertIn("0 pass, 0 warn, 0 fail across 0 check(s).", output)
        self.assertIn("_1 malformed check result(s) skipped._", output)
        self.assertNotIn("| Category |", output)

    def test_minimal_mappings_use_defaults(self) -> None:
        output = render_autofix_step_summary({}, {})
        self.assertIn("## ❌ repo-ready readiness: **0.0/100 (F)**", output)
        self.assertIn("No automatic fixes available.", output)

    def test_unknown_grade_badge(self) -> None:
        output = render_autofix_step_summary({"score": 50, "grade": "Z"}, NO_FIXES)
        self.assertIn("## ❔ repo-ready readiness: **50.0/100 (Z)**", output)

    def test_table_cells_are_escaped(self) -> None:
        checks = [{"name": "a|b", "category": "x\ny", "status": "fail"}]
        output = render_autofix_comment(compute_repo_scorecard(checks), NO_FIXES)
        self.assertIn("| x<br>y | 0.0 | F | 0 | 0 | 1 |", output)
        self.assertIn("| FAIL | x<br>y | a\\|b |", output)

    def test_fence_outgrows_backticks_in_patch(self) -> None:
        patch = PATCH.replace("__pycache__/", "````code````")
        output = render_autofix_comment(compute_repo_scorecard(CHECKS), {"patch": patch})
        self.assertIn("`````bash\n", output)
        self.assertIn(f"\n{HEREDOC_DELIMITER}\n`````\n", output)
        self.assertEqual(heredoc_patch(output), patch)

    def test_heredoc_delimiter_avoids_collision(self) -> None:
        patch = PATCH + f"{HEREDOC_DELIMITER}\n"
        output = render_autofix_comment(compute_repo_scorecard(CHECKS), {"patch": patch})
        self.assertIn(f"git apply <<'{HEREDOC_DELIMITER}_'\n", output)
        self.assertEqual(heredoc_patch(output), patch)

    def test_long_patch_is_truncated_preview(self) -> None:
        output = render_autofix_comment(compute_repo_scorecard(CHECKS), AUTOFIX, max_patch_lines=3)
        self.assertNotIn("git apply <<", output)
        self.assertIn("<summary>Patch preview (3 of 6 lines)</summary>", output)
        self.assertIn("```diff\ndiff --git a/.gitignore b/.gitignore\nnew file mode 100644\n--- /dev/null\n```", output)
        self.assertNotIn("+__pycache__/", output)
        self.assertIn("_Patch truncated (max_patch_lines=3)", output)

    def test_patch_at_limit_is_not_truncated(self) -> None:
        output = render_autofix_comment(compute_repo_scorecard(CHECKS), AUTOFIX, max_patch_lines=6)
        self.assertEqual(heredoc_patch(output), PATCH)

    def test_output_is_deterministic(self) -> None:
        scorecard = compute_repo_scorecard(CHECKS)
        self.assertEqual(render_autofix_comment(scorecard, AUTOFIX), render_autofix_comment(scorecard, AUTOFIX))

    def test_invalid_arguments(self) -> None:
        scorecard = compute_repo_scorecard(CHECKS)
        with self.assertRaises(TypeError):
            render_autofix_comment([], AUTOFIX)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_autofix_comment(scorecard, "patch")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_autofix_comment(scorecard, {"patch": b"diff"})
        for bad in (-1, 1.5, True, "3"):
            with self.assertRaises(ValueError):
                render_autofix_comment(scorecard, AUTOFIX, max_patch_lines=bad)  # type: ignore[arg-type]


class TestFindStickyComment(unittest.TestCase):
    def test_finds_first_marked_comment(self) -> None:
        comments = [
            {"id": 1, "body": "LGTM"},
            {"id": 2, "body": None},
            {"id": 3, "body": MARKER + "\nold report"},
            {"id": 4, "body": MARKER + "\nnewer report"},
        ]
        self.assertEqual(find_sticky_comment(comments), 3)

    def test_returns_none_without_marker(self) -> None:
        self.assertIsNone(find_sticky_comment([]))
        self.assertIsNone(find_sticky_comment([{"id": 1, "body": "<!-- repo-ready:pr-comment -->"}]))


class TestEndToEnd(unittest.TestCase):
    def test_rendered_patch_applies_with_git(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
            (root / "requirements.txt").write_text("requests\n", encoding="utf-8")
            autofix = build_autofix_patch(root)
            output = render_autofix_comment(compute_repo_scorecard(CHECKS), autofix)
            self.assertIn("- `pytest-config`: `pyproject.toml`\n", output)
            self.assertIn("- `gitignore-cache`: `.gitignore` (new file)\n", output)
            self.assertIn("- `lockfile-pinning-notes`: `requirements.txt`\n", output)
            patch = heredoc_patch(output)
            self.assertEqual(patch, autofix["patch"])
            try:
                result = subprocess.run(
                    ["git", "apply", "--check", "-"],
                    cwd=root,
                    input=patch,
                    capture_output=True,
                    text=True,
                    check=False,
                )
            except FileNotFoundError:
                self.skipTest("git not installed")
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
