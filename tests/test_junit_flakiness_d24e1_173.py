import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_173 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    analyze_junit_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)

OUTCOME_XML = {
    PASSED: "",
    FAILED: "<failure message='boom'>token=hunter2</failure>",
    SKIPPED: "<skipped/>",
}


def junit(*cases: tuple[str, str, float]) -> str:
    body = "".join(
        f'<testcase classname="pkg" name="{name}" time="{time}">'
        f"{OUTCOME_XML[status]}</testcase>"
        for name, status, time in cases
    )
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def by_id(report):
    return {stats.identifier: stats for stats in report.tests}


class TestParseJunitRun(unittest.TestCase):
    def test_outcomes_and_durations(self) -> None:
        xml = """<testsuite name="s">
          <testcase classname="a" name="ok" time="0.5"/>
          <testcase classname="a" name="err"><error type="E"/></testcase>
          <testcase name="skip"><skipped/></testcase>
          <testcase classname="a" name="no_time"/>
        </testsuite>"""
        self.assertEqual(
            parse_junit_run(xml),
            (
                CaseResult("a.ok", PASSED, 0.5),
                CaseResult("a.err", FAILED, 0.0),
                CaseResult("skip", SKIPPED, 0.0),
                CaseResult("a.no_time", PASSED, 0.0),
            ),
        )

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuite name="s" tests="0"></testsuite>'), ())

    def test_rejects_entity_and_doctype_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- c --><!ENTITY x 'y'></testsuites>",
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_unexpected_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuites><testcase></testsuites>")
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("")
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<html/>")
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_run('<testsuite><testcase name="t" time="-1"/></testsuite>')
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class TestClassification(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            junit(("ok", PASSED, 1), ("bad", FAILED, 1), ("reg", PASSED, 1), ("flip", PASSED, 1)),
            junit(("ok", PASSED, 2), ("bad", FAILED, 2), ("reg", PASSED, 2), ("flip", FAILED, 2)),
            junit(("ok", PASSED, 3), ("bad", FAILED, 3), ("reg", FAILED, 3), ("flip", PASSED, 3)),
            junit(("ok", PASSED, 4), ("bad", FAILED, 4), ("reg", FAILED, 4), ("flip", FAILED, 4)),
        ]
        stats = by_id(analyze_junit_runs(runs))
        self.assertEqual(stats["pkg.ok"].classification, STABLE_PASS)
        self.assertEqual(stats["pkg.bad"].classification, STABLE_FAIL)
        self.assertEqual(stats["pkg.reg"].classification, NEWLY_REGRESSED)
        self.assertEqual(stats["pkg.flip"].classification, FLAKY)
        self.assertEqual(stats["pkg.flip"].transitions, 3)
        self.assertEqual(stats["pkg.reg"].transitions, 1)
        self.assertEqual(stats["pkg.reg"].pass_rate, Fraction(1, 2))
        self.assertEqual(stats["pkg.ok"].pass_rate, Fraction(1))
        self.assertEqual(stats["pkg.bad"].pass_rate, Fraction(0))
        self.assertEqual(stats["pkg.flip"].history, (PASSED, FAILED, PASSED, FAILED))

    def test_recovery_after_failure_is_flaky(self) -> None:
        report = analyze_junit_runs([junit(("t", FAILED, 1)), junit(("t", PASSED, 1))])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_skipped_runs_are_excluded(self) -> None:
        runs = [
            junit(("t", PASSED, 1), ("never", SKIPPED, 0)),
            junit(("t", SKIPPED, 0), ("never", SKIPPED, 0)),
            junit(("t", FAILED, 2), ("never", SKIPPED, 0)),
        ]
        report = analyze_junit_runs(runs)
        self.assertEqual(report.skipped_tests, ("pkg.never",))
        (stats,) = report.tests
        self.assertEqual(stats.classification, NEWLY_REGRESSED)
        self.assertEqual((stats.passed, stats.failed, stats.skipped), (1, 1, 1))
        self.assertEqual(stats.pass_rate, Fraction(1, 2))
        self.assertEqual(stats.duration_p95, 2.0)

    def test_test_absent_from_some_runs(self) -> None:
        report = analyze_junit_runs([junit(("a", PASSED, 1)), junit(("b", FAILED, 1))])
        stats = by_id(report)
        self.assertEqual(report.run_count, 2)
        self.assertEqual(stats["pkg.a"].history, (PASSED,))
        self.assertEqual(stats["pkg.b"].classification, STABLE_FAIL)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [junit(("t", PASSED, seconds)) for seconds in range(20, 0, -1)]
        self.assertEqual(analyze_junit_runs(runs).tests[0].duration_p95, 19.0)
        runs.append(junit(("t", PASSED, 21)))
        self.assertEqual(analyze_junit_runs(runs).tests[0].duration_p95, 20.0)

    def test_empty_suites_and_no_runs(self) -> None:
        for runs in ([], ["<testsuites/>", "<testsuite/>"]):
            with self.subTest(runs=runs):
                report = analyze_junit_runs(runs)
                self.assertEqual((report.tests, report.skipped_tests), ((), ()))
                self.assertEqual(report.run_count, len(runs))


class TestRendering(unittest.TestCase):
    RUNS = [
        junit(("zz_fail", FAILED, 1), ("flip", PASSED, 1), ("ok", PASSED, 1), ("a_fail", FAILED, 1)),
        junit(("zz_fail", FAILED, 1), ("flip", FAILED, 1), ("ok", PASSED, 1), ("a_fail", FAILED, 1)),
        junit(("zz_fail", FAILED, 1), ("flip", PASSED, 1), ("ok", PASSED, 1), ("a_fail", PASSED, 1)),
    ]

    def test_ranked_by_flakiness_then_failures_then_name(self) -> None:
        report = analyze_junit_runs(self.RUNS)
        self.assertEqual(
            [stats.identifier for stats in report.tests],
            ["pkg.flip", "pkg.a_fail", "pkg.zz_fail", "pkg.ok"],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        text = render_json(analyze_junit_runs(self.RUNS))
        self.assertEqual(text, render_json(analyze_junit_runs(list(self.RUNS))))
        payload = json.loads(text)
        self.assertEqual(list(payload), sorted(payload))
        first = payload["tests"][0]
        self.assertEqual(list(first), sorted(first))
        self.assertEqual(first["identifier"], "pkg.flip")
        self.assertEqual(first["pass_rate"], "2/3")
        self.assertNotIn("hunter2", text)

    def test_markdown_table(self) -> None:
        text = render_markdown(analyze_junit_runs(self.RUNS))
        rows = [line for line in text.splitlines() if line.startswith("| ")]
        self.assertEqual(
            rows[2],
            "| 1 | pkg.flip | flaky | 66.67% | 2 | 1 | 0 | 2 | 1.000 |",
        )
        self.assertIn("| 4 | pkg.ok | stable_pass | 100.00% |", text)

    def test_markdown_empty_report_and_escaping(self) -> None:
        empty = render_markdown(analyze_junit_runs(["<testsuites/>"]))
        self.assertIn("_no executed tests_", empty)
        xml = '<testsuite><testcase name="a|b"/><testcase name="s"><skipped/></testcase></testsuite>'
        text = render_markdown(analyze_junit_runs([xml]))
        self.assertIn("| a\\|b |", text)
        self.assertIn("Skipped in every run:\n\n- s\n", text)


if __name__ == "__main__":
    unittest.main()
