import io
import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.github_action_runner import (
    EXIT_FINDINGS,
    EXIT_OK,
    EXIT_USAGE,
    exit_code,
    render_annotations,
    render_step_summary,
    run_action,
)
from repo_ready.models import FAIL, PASS, SKIP, WARN, Finding, Report
from repo_ready.report import render_json


def report_dict(*findings: Finding) -> dict:
    return json.loads(render_json(Report(findings=findings)))


MIXED = (
    Finding("tests.found", PASS, "tests detected"),
    Finding("lock.missing", WARN, "no lockfile", ("pkg/pyproject.toml",)),
    Finding("deps.unpinned", FAIL, "unpinned dependency", ("requirements.txt",)),
    Finding("repeat.skipped", SKIP, "repeat not run"),
    Finding("secrets.found", FAIL, "secret detected", ("src/app.py:12",)),
)


class TestExitCode(unittest.TestCase):
    def test_no_findings_is_ok(self) -> None:
        self.assertEqual(exit_code(()), EXIT_OK)

    def test_fail_trips_default_threshold(self) -> None:
        self.assertEqual(exit_code(MIXED), EXIT_FINDINGS)

    def test_warn_only_passes_default_but_fails_strict(self) -> None:
        findings = (Finding("lock.missing", WARN, "no lockfile"),)
        self.assertEqual(exit_code(findings), EXIT_OK)
        self.assertEqual(exit_code(findings, "warn"), EXIT_FINDINGS)

    def test_pass_and_skip_never_fail(self) -> None:
        findings = (Finding("a", PASS, "ok"), Finding("b", SKIP, "skipped"))
        self.assertEqual(exit_code(findings, "warn"), EXIT_OK)

    def test_never_threshold(self) -> None:
        self.assertEqual(exit_code(MIXED, "never"), EXIT_OK)

    def test_unknown_threshold_rejected(self) -> None:
        with self.assertRaises(ValueError):
            exit_code(MIXED, "error")


class TestRenderAnnotations(unittest.TestCase):
    def test_only_fail_and_warn_annotated_in_severity_order(self) -> None:
        self.assertEqual(
            render_annotations(MIXED),
            [
                "::error file=requirements.txt,title=deps.unpinned::unpinned dependency",
                "::error file=src/app.py,line=12,title=secrets.found::secret detected",
                "::warning file=pkg/pyproject.toml,title=lock.missing::no lockfile",
            ],
        )

    def test_finding_without_evidence_has_no_file(self) -> None:
        findings = (Finding("repo.level", WARN, "repository-level issue"),)
        self.assertEqual(
            render_annotations(findings),
            ["::warning title=repo.level::repository-level issue"],
        )

    def test_message_and_properties_are_escaped(self) -> None:
        findings = (Finding("a:b,c", FAIL, "100% broken\r\nsee ::docs::", ("dir,x/f:y.py",)),)
        self.assertEqual(
            render_annotations(findings),
            ["::error file=dir%2Cx/f%3Ay.py,title=a%3Ab%2Cc::100%25 broken%0D%0Asee ::docs::"],
        )

    def test_first_sorted_evidence_path_is_used(self) -> None:
        findings = (Finding("dup", FAIL, "dup", ("z.py", "a.py:3")),)
        self.assertEqual(
            render_annotations(findings), ["::error file=a.py,line=3,title=dup::dup"]
        )

    def test_zero_line_suffix_is_kept_in_file(self) -> None:
        findings = (Finding("x", WARN, "m", ("a.py:0",)),)
        self.assertEqual(render_annotations(findings), ["::warning file=a.py%3A0,title=x::m"])

    def test_no_annotations_for_clean_report(self) -> None:
        self.assertEqual(render_annotations((Finding("ok", PASS, "fine"),)), [])


class TestRenderStepSummary(unittest.TestCase):
    def test_empty_report(self) -> None:
        self.assertEqual(
            render_step_summary(()),
            "## repo-ready check passed\n\n"
            "0 FAIL, 0 WARN, 0 SKIP, 0 PASS (fail_on=fail, exit code 0)\n\n"
            "No findings.\n",
        )

    def test_mixed_checklist(self) -> None:
        self.assertEqual(
            render_step_summary(MIXED),
            "## repo-ready check failed\n\n"
            "2 FAIL, 1 WARN, 1 SKIP, 1 PASS (fail_on=fail, exit code 1)\n\n"
            "- [ ] **FAIL** `deps.unpinned`: unpinned dependency (`requirements.txt`)\n"
            "- [ ] **FAIL** `secrets.found`: secret detected (`src/app.py:12`)\n"
            "- [ ] **WARN** `lock.missing`: no lockfile (`pkg/pyproject.toml`)\n"
            "- [x] **SKIP** `repeat.skipped`: repeat not run\n"
            "- [x] **PASS** `tests.found`: tests detected\n",
        )

    def test_threshold_changes_verdict(self) -> None:
        findings = (Finding("lock.missing", WARN, "no lockfile"),)
        self.assertIn("check passed", render_step_summary(findings))
        strict = render_step_summary(findings, "warn")
        self.assertIn("check failed", strict)
        self.assertIn("(fail_on=warn, exit code 1)", strict)

    def test_multiline_message_and_backticks_stay_on_one_item(self) -> None:
        findings = (Finding("odd`id", WARN, "line one\nline two"),)
        summary = render_step_summary(findings)
        self.assertIn("- [ ] **WARN** `odd'id`: line one line two\n", summary)

    def test_output_is_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(
            render_step_summary(MIXED), render_step_summary(tuple(reversed(MIXED)))
        )


class TestRunAction(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.summary = Path(self.tmp.name) / "summary.md"

    def run_action(self, report: dict, **kwargs) -> tuple[int, str]:
        stdout = io.StringIO()
        env = {"GITHUB_STEP_SUMMARY": str(self.summary)}
        code = run_action(report, env=kwargs.pop("env", env), stdout=stdout, **kwargs)
        return code, stdout.getvalue()

    def test_failing_report(self) -> None:
        code, out = self.run_action(report_dict(*MIXED))
        self.assertEqual(code, EXIT_FINDINGS)
        self.assertEqual(out, "\n".join(render_annotations(MIXED)) + "\n")
        self.assertEqual(self.summary.read_text(encoding="utf-8"), render_step_summary(MIXED))

    def test_clean_report(self) -> None:
        code, out = self.run_action(report_dict(Finding("tests.found", PASS, "ok")))
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(out, "")
        self.assertIn("- [x] **PASS** `tests.found`: ok", self.summary.read_text(encoding="utf-8"))

    def test_summary_is_appended_not_overwritten(self) -> None:
        self.summary.write_text("previous step\n", encoding="utf-8")
        self.run_action(report_dict())
        text = self.summary.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("previous step\n## repo-ready check passed\n"))

    def test_missing_or_empty_summary_env_skips_summary(self) -> None:
        for env in ({}, {"GITHUB_STEP_SUMMARY": ""}):
            code, out = self.run_action(report_dict(*MIXED), env=env)
            self.assertEqual(code, EXIT_FINDINGS)
            self.assertTrue(out.startswith("::error "))
        self.assertFalse(self.summary.exists())

    def test_fail_on_warn_and_never(self) -> None:
        report = report_dict(Finding("lock.missing", WARN, "no lockfile"))
        self.assertEqual(self.run_action(report)[0], EXIT_OK)
        self.assertEqual(self.run_action(report, fail_on="warn")[0], EXIT_FINDINGS)
        self.assertEqual(self.run_action(report_dict(*MIXED), fail_on="never")[0], EXIT_OK)

    def test_accepts_string_evidence_and_missing_findings_key(self) -> None:
        report = {"findings": [{"id": "x", "severity": FAIL, "message": "m", "evidence": "a.py"}]}
        code, out = self.run_action(report)
        self.assertEqual((code, out), (EXIT_FINDINGS, "::error file=a.py,title=x::m\n"))
        self.assertEqual(self.run_action({})[0], EXIT_OK)

    def test_unknown_fail_on_is_usage_error(self) -> None:
        code, out = self.run_action(report_dict(*MIXED), fail_on="sometimes")
        self.assertEqual(code, EXIT_USAGE)
        self.assertTrue(out.startswith("::error title=repo-ready::fail_on must be one of"))
        self.assertFalse(self.summary.exists())

    def test_malformed_findings_are_usage_errors(self) -> None:
        bad_reports = (
            {"findings": [{"id": "x", "severity": "BOGUS", "message": "m"}]},
            {"findings": [{"id": "x", "severity": FAIL, "message": "m", "evidence": ["/etc/x"]}]},
            {"findings": ["not a mapping"]},
        )
        for report in bad_reports:
            with self.subTest(report=report):
                code, out = self.run_action(report)
                self.assertEqual(code, EXIT_USAGE)
                self.assertTrue(out.startswith("::error title=repo-ready::"))
        self.assertFalse(self.summary.exists())


if __name__ == "__main__":
    unittest.main()
