import json
import unittest

from repo_ready.models import FAIL, PASS, SKIP, WARN, Finding, Report
from repo_ready.pr_comment import MARKER, escape_cell, render_pr_comment
from repo_ready.report import render_json


def report_dict(*findings: Finding) -> dict:
    return json.loads(render_json(Report(findings=findings)))


def failing_report() -> dict:
    return report_dict(
        Finding("tests.found", PASS, "tests detected"),
        Finding("lock.missing", WARN, "no lockfile", ("pkg/pyproject.toml",)),
        Finding("deps.unpinned", FAIL, "unpinned dependency", ("requirements.txt",)),
        Finding("repeat.skipped", SKIP, "repeat not run"),
        Finding("secrets.found", FAIL, "secret detected", ("src/app.py:12",)),
    )


class TestRenderPrComment(unittest.TestCase):
    def test_empty_report_passes(self) -> None:
        output = render_pr_comment(report_dict())
        self.assertTrue(output.startswith(MARKER + "\n"))
        self.assertIn("repo-ready check passed: **PASS**", output)
        self.assertIn("| ❌ FAIL | 0 |", output)
        self.assertIn("No findings.", output)
        self.assertNotIn("<details>", output)

    def test_passing_report_lists_findings(self) -> None:
        output = render_pr_comment(report_dict(Finding("tests.found", PASS, "tests detected")))
        self.assertIn("repo-ready check passed: **PASS**", output)
        self.assertIn("| ✅ PASS | 1 |", output)
        self.assertIn("| PASS | `tests.found` | tests detected | - |", output)

    def test_multi_severity_failing_report(self) -> None:
        output = render_pr_comment(failing_report())
        self.assertIn("## ❌ repo-ready check failed: **FAIL**", output)
        self.assertIn("| ❌ FAIL | 2 |", output)
        self.assertIn("| ⚠️ WARN | 1 |", output)
        self.assertIn("| ⏭️ SKIP | 1 |", output)
        self.assertIn("| ✅ PASS | 1 |", output)
        self.assertIn("<details>\n<summary>Findings (5)</summary>", output)
        self.assertTrue(output.endswith("</details>\n"))
        rows = [line for line in output.splitlines() if line.startswith("| ") and "`" in line]
        self.assertEqual(
            [row.split(" | ")[1] for row in rows],
            [
                "`deps.unpinned`",
                "`secrets.found`",
                "`lock.missing`",
                "`repeat.skipped`",
                "`tests.found`",
            ],
        )

    def test_output_is_deterministic_and_has_single_marker(self) -> None:
        report = failing_report()
        reversed_report = dict(report, findings=list(reversed(report["findings"])))
        output = render_pr_comment(report)
        self.assertEqual(output, render_pr_comment(reversed_report))
        self.assertEqual(output.count(MARKER), 1)

    def test_changed_paths_filters_findings(self) -> None:
        output = render_pr_comment(failing_report(), changed_paths=["src/app.py"])
        self.assertIn("Scoped to 1 changed path(s): 3 of 5 finding(s) in scope.", output)
        self.assertIn("`secrets.found`", output)
        self.assertIn("`tests.found`", output)
        self.assertIn("`repeat.skipped`", output)
        self.assertNotIn("`deps.unpinned`", output)
        self.assertNotIn("`lock.missing`", output)
        self.assertIn("| ❌ FAIL | 1 |", output)
        self.assertIn("| ⚠️ WARN | 0 |", output)

    def test_empty_changed_paths_keeps_repo_level_findings_only(self) -> None:
        output = render_pr_comment(failing_report(), changed_paths=[])
        self.assertIn("Scoped to 0 changed path(s): 2 of 5 finding(s) in scope.", output)
        self.assertNotIn("`secrets.found`", output)

    def test_max_findings_truncation(self) -> None:
        findings = [Finding(f"check.{i:02d}", WARN, f"issue {i}") for i in range(30)]
        output = render_pr_comment(report_dict(*findings))
        self.assertIn("`check.24`", output)
        self.assertNotIn("`check.25`", output)
        self.assertIn(
            "_Showing 25 of 30 findings; 5 more omitted (max_findings=25)._", output
        )

        output = render_pr_comment(report_dict(*findings), max_findings=2)
        self.assertIn("`check.01`", output)
        self.assertNotIn("`check.02`", output)
        self.assertIn("_Showing 2 of 30 findings; 28 more omitted (max_findings=2)._", output)

    def test_no_truncation_notice_within_limit(self) -> None:
        output = render_pr_comment(failing_report(), max_findings=5)
        self.assertNotIn("omitted", output)

    def test_invalid_max_findings(self) -> None:
        for value in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                render_pr_comment(report_dict(), max_findings=value)

    def test_escape_cell(self) -> None:
        self.assertEqual(escape_cell("a|b\nc\r\nd\re"), "a\\|b<br>c<br>d<br>e")

    def test_table_cells_escape_pipes_and_newlines(self) -> None:
        report = report_dict(
            Finding("odd|id", FAIL, "first line | pipe\nsecond line", ("dir/a|b.txt",))
        )
        output = render_pr_comment(report)
        self.assertIn(
            "| FAIL | `odd\\|id` | first line \\| pipe<br>second line | `dir/a\\|b.txt` |",
            output,
        )
        row = next(line for line in output.splitlines() if "odd" in line)
        unescaped_pipes = row.replace("\\|", "").count("|")
        self.assertEqual(unescaped_pipes, 5)


if __name__ == "__main__":
    unittest.main()
