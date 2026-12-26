import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6a_167 import (
    FAILED,
    FLAKY,
    NEVER_RUN,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    TestCaseResult,
    UnsafeXMLError,
    analyze_junit_runs,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _report(cases: dict[str, str], time: str = "0.5") -> str:
    """Build a JUnit report; outcomes are 'pass', 'fail', 'error' or 'skip'."""
    body = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error/>",
        "skip": "<skipped/>",
    }
    testcases = "".join(
        f'<testcase classname="pkg.T" name="{name}" time="{time}">{body[kind]}</testcase>'
        for name, kind in cases.items()
    )
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{testcases}</testsuite></testsuites>'


def _by_id(reports):
    return {report.test_id: report for report in reports}


class ParseJunitRunTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_run(
            _report({"b": "fail", "a": "pass", "c": "skip", "d": "error"}, time="1.25")
        )
        self.assertEqual(
            results,
            (
                TestCaseResult("pkg.T.a", PASSED, 1.25),
                TestCaseResult("pkg.T.b", FAILED, 1.25),
                TestCaseResult("pkg.T.c", SKIPPED, 1.25),
                TestCaseResult("pkg.T.d", FAILED, 1.25),
            ),
        )

    def test_single_testsuite_root_and_missing_time(self) -> None:
        results = parse_junit_run('<testsuite><testcase name="t"/></testsuite>')
        self.assertEqual(results, (TestCaseResult("t", PASSED, 0.0),))

    def test_duplicate_ids_keep_worst_outcome_and_longest_duration(self) -> None:
        xml = (
            "<testsuite>"
            '<testcase name="t" time="1"><failure/></testcase>'
            '<testcase name="t" time="3"/>'
            "</testsuite>"
        )
        self.assertEqual(parse_junit_run(xml), (TestCaseResult("t", FAILED, 3.0),))

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(
            parse_junit_run('<testsuites><testsuite name="s" tests="0"/></testsuites>'), ()
        )

    def test_rejects_doctype_and_entity_declarations(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "y">]><testsuite/>',
            '<!DOCTYPE testsuite SYSTEM "file:///etc/passwd"><testsuite/>',
            '<testsuite><!-- <!ENTITY lol "lol"> --></testsuite>',
            '<!doctype testsuite><testsuite/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(UnsafeXMLError):
                    parse_junit_run(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in ["", "<testsuite>", "<report/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_run(payload)
        with self.assertRaises(ValueError):
            parse_junit_run('<testsuite><testcase name="t" time="soon"/></testsuite>')


class ClassifyRunsTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _report({"stable": "pass", "broken": "fail", "regress": "pass", "flaky": "pass", "fixed": "fail"}),
            _report({"stable": "pass", "broken": "fail", "regress": "pass", "flaky": "fail", "fixed": "fail"}),
            _report({"stable": "pass", "broken": "fail", "regress": "fail", "flaky": "pass", "fixed": "pass"}),
            _report({"stable": "pass", "broken": "fail", "regress": "fail", "flaky": "fail", "fixed": "pass"}),
        ]
        reports = _by_id(analyze_junit_runs(runs))
        self.assertEqual(reports["pkg.T.stable"].category, STABLE_PASS)
        self.assertEqual(reports["pkg.T.broken"].category, STABLE_FAIL)
        self.assertEqual(reports["pkg.T.regress"].category, NEWLY_REGRESSED)
        self.assertEqual(reports["pkg.T.flaky"].category, FLAKY)
        self.assertEqual(reports["pkg.T.fixed"].category, FLAKY)
        self.assertEqual(reports["pkg.T.flaky"].flips, 3)
        self.assertEqual(reports["pkg.T.regress"].flips, 1)
        self.assertEqual(reports["pkg.T.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(reports["pkg.T.stable"].pass_rate, Fraction(1))

    def test_regression_in_latest_run_only(self) -> None:
        runs = [_report({"t": "pass"}), _report({"t": "pass"}), _report({"t": "fail"})]
        (report,) = analyze_junit_runs(runs)
        self.assertEqual(report.category, NEWLY_REGRESSED)
        self.assertEqual(report.pass_rate, Fraction(2, 3))

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        runs = [
            _report({"t": "pass", "never": "skip"}),
            _report({"t": "skip", "never": "skip"}),
            _report({"t": "pass", "never": "skip"}),
        ]
        reports = _by_id(analyze_junit_runs(runs))
        self.assertEqual(reports["pkg.T.t"].category, STABLE_PASS)
        self.assertEqual(reports["pkg.T.t"].skipped, 1)
        self.assertEqual(reports["pkg.T.t"].flips, 0)
        never = reports["pkg.T.never"]
        self.assertEqual(never.category, NEVER_RUN)
        self.assertIsNone(never.pass_rate)
        self.assertIsNone(never.duration_p95)

    def test_duration_p95_uses_nearest_rank(self) -> None:
        runs = [[TestCaseResult("t", PASSED, float(seconds))] for seconds in range(1, 21)]
        (report,) = classify_runs(runs)
        self.assertEqual(report.duration_p95, 19.0)
        (single,) = classify_runs([[TestCaseResult("t", PASSED, 2.5)]])
        self.assertEqual(single.duration_p95, 2.5)

    def test_empty_runs(self) -> None:
        self.assertEqual(classify_runs([]), ())
        self.assertEqual(analyze_junit_runs(["<testsuites/>", "<testsuite/>"]), ())

    def test_ranked_by_flips_then_failures_then_id(self) -> None:
        runs = [
            _report({"a": "pass", "b": "fail", "c": "fail", "d": "pass"}),
            _report({"a": "pass", "b": "fail", "c": "pass", "d": "fail"}),
            _report({"a": "pass", "b": "fail", "c": "fail", "d": "pass"}),
        ]
        order = [report.test_id for report in analyze_junit_runs(runs)]
        self.assertEqual(order, ["pkg.T.c", "pkg.T.d", "pkg.T.b", "pkg.T.a"])


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.reports = analyze_junit_runs(
            [
                _report({"ok": "pass", "flip": "pass"}),
                _report({"ok": "pass", "flip": "fail"}),
                _report({"ok": "pass", "flip": "pass"}),
            ]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = render_json(self.reports)
        self.assertEqual(text, render_json(tuple(reversed(self.reports))))
        payload = json.loads(text)
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.assertEqual(payload["summary"][FLAKY], 1)
        self.assertEqual(payload["summary"][STABLE_PASS], 1)
        self.assertEqual(
            payload["tests"][0],
            {
                "category": FLAKY,
                "duration_p95": 0.5,
                "failed": 1,
                "flips": 2,
                "pass_rate": "2/3",
                "passed": 2,
                "skipped": 0,
                "test_id": "pkg.T.flip",
            },
        )

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.reports).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Category |"))
        self.assertEqual(lines[2], "| 1 | pkg.T.flip | flaky | 66.67% | 2 | 1 | 0 | 2 | 0.500 |")
        self.assertEqual(lines[3], "| 2 | pkg.T.ok | stable_pass | 100.00% | 3 | 0 | 0 | 0 | 0.500 |")
        self.assertEqual(render_markdown(self.reports), render_markdown(tuple(reversed(self.reports))))

    def test_markdown_escapes_pipes_and_handles_never_run(self) -> None:
        report = classify_runs([[TestCaseResult("a|b", SKIPPED, 0.0)]])
        self.assertIn("| 1 | a\\|b | skipped | n/a | 0 | 0 | 1 | 0 | n/a |", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
