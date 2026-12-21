import unittest

from repo_ready.compare_runs import diff_audit_reports, render_audit_diff_markdown
from repo_ready.models import FAIL, PASS, SKIP, WARN, Finding, Report


def finding(
    finding_id: str = "lock.missing",
    severity: str = WARN,
    message: str = "no lockfile",
    evidence: list[str] | None = None,
) -> dict:
    return {
        "id": finding_id,
        "severity": severity,
        "message": message,
        "evidence": ["pyproject.toml"] if evidence is None else evidence,
    }


def report(*findings: dict, score: float | None = None, status: str = WARN) -> dict:
    data: dict = {"status": status, "findings": list(findings)}
    if score is not None:
        data["score"] = score
    return data


class TestDiffAuditReports(unittest.TestCase):
    def test_score_delta_resolved_and_regressions(self) -> None:
        fixed = finding("lock.missing")
        kept = finding("docs.readme", message="README missing")
        broken = finding("scan.secret", FAIL, "possible secret", ["src/app.py"])
        diff = diff_audit_reports(
            report(fixed, kept, score=60.0),
            report(kept, broken, score=72.5, status=FAIL),
        )
        self.assertEqual(diff["before_score"], 60.0)
        self.assertEqual(diff["after_score"], 72.5)
        self.assertEqual(diff["score_delta"], 12.5)
        self.assertEqual(diff["before_status"], WARN)
        self.assertEqual(diff["after_status"], FAIL)
        self.assertEqual(diff["resolved"], [fixed])
        self.assertEqual(diff["regressions"], [broken])
        self.assertEqual(diff["unchanged_count"], 1)

    def test_identical_reports_have_no_changes(self) -> None:
        data = report(finding(), score=80)
        diff = diff_audit_reports(data, data)
        self.assertEqual(diff["score_delta"], 0.0)
        self.assertEqual(diff["resolved"], [])
        self.assertEqual(diff["regressions"], [])
        self.assertEqual(diff["unchanged_count"], 1)

    def test_empty_reports(self) -> None:
        diff = diff_audit_reports({}, {})
        self.assertIsNone(diff["before_score"])
        self.assertIsNone(diff["score_delta"])
        self.assertIsNone(diff["before_status"])
        self.assertEqual(diff["resolved"], [])
        self.assertEqual(diff["regressions"], [])
        self.assertEqual(diff["unchanged_count"], 0)

    def test_missing_score_on_one_side_gives_no_delta(self) -> None:
        diff = diff_audit_reports(report(score=50), report())
        self.assertEqual(diff["before_score"], 50.0)
        self.assertIsNone(diff["after_score"])
        self.assertIsNone(diff["score_delta"])

    def test_negative_delta_is_rounded(self) -> None:
        diff = diff_audit_reports(report(score=90.3), report(score=80.1))
        self.assertEqual(diff["score_delta"], -10.2)

    def test_pass_and_skip_findings_are_ignored(self) -> None:
        diff = diff_audit_reports(
            report(finding("a", PASS)), report(finding("b", SKIP), finding("c", PASS))
        )
        self.assertEqual(diff["resolved"], [])
        self.assertEqual(diff["regressions"], [])
        self.assertEqual(diff["unchanged_count"], 0)

    def test_downgrade_to_pass_counts_as_resolved(self) -> None:
        diff = diff_audit_reports(report(finding(severity=FAIL)), report(finding(severity=PASS)))
        self.assertEqual(diff["resolved"], [finding(severity=FAIL)])
        self.assertEqual(diff["regressions"], [])

    def test_severity_change_is_not_a_regression(self) -> None:
        diff = diff_audit_reports(report(finding(severity=WARN)), report(finding(severity=FAIL)))
        self.assertEqual(diff["resolved"], [])
        self.assertEqual(diff["regressions"], [])
        self.assertEqual(diff["unchanged_count"], 1)

    def test_evidence_order_and_duplicates_do_not_matter(self) -> None:
        diff = diff_audit_reports(
            report(finding(evidence=["b.py", "a.py"])),
            report(finding(evidence=["a.py", "b.py", "a.py"])),
        )
        self.assertEqual(diff["regressions"], [])
        self.assertEqual(diff["unchanged_count"], 1)

    def test_message_and_evidence_distinguish_findings(self) -> None:
        diff = diff_audit_reports(
            report(finding(message="old")), report(finding(evidence=["other.toml"]))
        )
        self.assertEqual([item["message"] for item in diff["resolved"]], ["old"])
        self.assertEqual([item["evidence"] for item in diff["regressions"]], [["other.toml"]])

    def test_duplicate_findings_are_counted(self) -> None:
        diff = diff_audit_reports(report(finding(), finding(), finding()), report(finding()))
        self.assertEqual(diff["resolved"], [finding(), finding()])
        self.assertEqual(diff["unchanged_count"], 1)

    def test_duplicate_with_mixed_severity_reports_most_severe(self) -> None:
        diff = diff_audit_reports(
            report(), report(finding(severity=FAIL), finding(severity=WARN))
        )
        self.assertEqual(diff["regressions"], [finding(severity=FAIL), finding(severity=FAIL)])

    def test_output_is_sorted_and_input_order_independent(self) -> None:
        items = [finding("z"), finding("a"), finding("m", FAIL)]
        forward = diff_audit_reports(report(), report(*items))
        backward = diff_audit_reports(report(), report(*reversed(items)))
        self.assertEqual(forward, backward)
        self.assertEqual([item["id"] for item in forward["regressions"]], ["a", "m", "z"])

    def test_accepts_report_objects(self) -> None:
        before = Report(findings=(Finding("lock.missing", WARN, "no lockfile", ("uv.lock",)),))
        after = Report(findings=(Finding("scan.todo", FAIL, "todo found", ("src/a.py",)),))
        diff = diff_audit_reports(before, after)
        self.assertEqual(diff["before_status"], WARN)
        self.assertEqual(diff["after_status"], FAIL)
        self.assertEqual([item["id"] for item in diff["resolved"]], ["lock.missing"])
        self.assertEqual(diff["regressions"][0]["evidence"], ["src/a.py"])

    def test_does_not_mutate_inputs(self) -> None:
        before = report(finding(evidence=["b", "a"]), score=10)
        after = report(score=20)
        diff_audit_reports(before, after)
        self.assertEqual(before, report(finding(evidence=["b", "a"]), score=10))
        self.assertEqual(after, report(score=20))

    def test_rejects_non_report_inputs(self) -> None:
        for bad in (None, "report", 3, ["findings"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                diff_audit_reports(bad, {})
        with self.assertRaises(TypeError):
            diff_audit_reports({}, None)

    def test_rejects_invalid_scores(self) -> None:
        for bad in (True, "80", -1, 100.5, float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                diff_audit_reports({"score": bad}, {})

    def test_accepts_boundary_scores(self) -> None:
        diff = diff_audit_reports({"score": 0}, {"score": 100})
        self.assertEqual(diff["score_delta"], 100.0)

    def test_rejects_malformed_findings(self) -> None:
        cases = [
            {"findings": "oops"},
            {"findings": {"id": "x"}},
            {"findings": ["not a mapping"]},
            {"findings": [finding("")]},
            {"findings": [{"severity": WARN}]},
            {"findings": [finding(severity="CRITICAL")]},
            {"findings": [finding(message=None)]},
            {"findings": [finding(evidence="a.py")]},
            {"findings": [finding(evidence=[1])]},
        ]
        for bad in cases:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                diff_audit_reports(bad, {})


class TestRenderAuditDiffMarkdown(unittest.TestCase):
    def test_renders_score_delta_resolved_and_regressions(self) -> None:
        diff = diff_audit_reports(
            report(finding("lock.missing"), score=60),
            report(finding("scan.secret", FAIL, "secret", ["src/a.py"]), score=55.5, status=FAIL),
        )
        self.assertEqual(
            render_audit_diff_markdown(diff),
            "# repo-ready run comparison\n"
            "\n"
            "- Score: 60.0 -> 55.5 (-4.5)\n"
            "- Status: WARN -> FAIL\n"
            "- Resolved: 1, new regressions: 1, unchanged: 0\n"
            "\n"
            "## Newly resolved findings (1)\n"
            "\n"
            "| Severity | ID | Message | Evidence |\n"
            "| --- | --- | --- | --- |\n"
            "| WARN | `lock.missing` | no lockfile | `pyproject.toml` |\n"
            "\n"
            "## New regressions (1)\n"
            "\n"
            "| Severity | ID | Message | Evidence |\n"
            "| --- | --- | --- | --- |\n"
            "| FAIL | `scan.secret` | secret | `src/a.py` |\n",
        )

    def test_renders_empty_diff(self) -> None:
        text = render_audit_diff_markdown(diff_audit_reports({}, {}))
        self.assertIn("- Score: n/a -> n/a (delta unavailable)\n", text)
        self.assertIn("- Status: unknown -> unknown\n", text)
        self.assertIn("## Newly resolved findings (0)\n\n- none\n", text)
        self.assertTrue(text.endswith("## New regressions (0)\n\n- none\n"))

    def test_positive_delta_has_plus_sign(self) -> None:
        text = render_audit_diff_markdown(diff_audit_reports(report(score=70), report(score=75)))
        self.assertIn("- Score: 70.0 -> 75.0 (+5.0)\n", text)

    def test_partial_score_is_shown(self) -> None:
        text = render_audit_diff_markdown(diff_audit_reports(report(), report(score=42)))
        self.assertIn("- Score: n/a -> 42.0 (delta unavailable)\n", text)

    def test_escapes_table_cells_and_handles_missing_evidence(self) -> None:
        diff = diff_audit_reports(
            report(), report(finding("x", message="a | b\nc", evidence=[]))
        )
        self.assertIn("| WARN | `x` | a \\| b c | - |\n", render_audit_diff_markdown(diff))

    def test_is_deterministic(self) -> None:
        diff = diff_audit_reports(report(finding("b"), finding("a")), report(score=1))
        self.assertEqual(render_audit_diff_markdown(diff), render_audit_diff_markdown(diff))


if __name__ == "__main__":
    unittest.main()
