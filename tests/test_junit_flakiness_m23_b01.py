import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_m23_b01 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_junit_runs,
    parse_junit_run,
    report_to_json,
    report_to_markdown,
)


def _run(**outcomes: str) -> str:
    """Build a JUnit report; values are ``status`` or ``status:time``."""
    cases = []
    for name, spec in outcomes.items():
        status, _, time = spec.partition(":")
        body = {
            PASSED: "",
            FAILED: "<failure message='boom'/>",
            SKIPPED: "<skipped/>",
        }[status]
        cases.append(
            f'<testcase classname="pkg" name="{name}" time="{time or "0.1"}">{body}</testcase>'
        )
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


class TestParseJunitRun(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = (
            '<?xml version="1.0"?><testsuite name="s">'
            '<testcase classname="pkg" name="b" time="1.5"><error/></testcase>'
            '<testcase classname="pkg" name="a" time="0.25"/>'
            '<testcase name="c"><skipped/></testcase>'
            "</testsuite>"
        )
        cases = parse_junit_run(xml)
        self.assertEqual(
            [(c.test_id, c.status, c.duration) for c in cases],
            [("c", SKIPPED, 0.0), ("pkg::a", PASSED, 0.25), ("pkg::b", FAILED, 1.5)],
        )

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuite name="s" tests="0"></testsuite>'), ())

    def test_duplicate_case_keeps_worst_outcome(self) -> None:
        xml = _run(a="passed:0.2").replace(
            "</testsuite>",
            '<testcase classname="pkg" name="a" time="0.9"><failure/></testcase></testsuite>',
        )
        (case,) = parse_junit_run(xml)
        self.assertEqual((case.status, case.duration), (FAILED, 0.9))

    def test_rejects_doctype_and_entity(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><testsuites>&a;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!-- <!ENTITY sneaky "x"> --></testsuites>',
            "<testsuites><testsuite name='<!entity'/></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_invalid_input(self) -> None:
        for payload in ("", "<testsuites>", "<html/>", _run(a="passed:-1"), _run(a="passed:nan")):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_run(payload)
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class TestClassification(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_junit_runs(
            [
                _run(steady="passed:1", broken="failed", flip="passed", regress="passed", skip="skipped"),
                _run(steady="passed:2", broken="failed", flip="failed", regress="passed", skip="skipped"),
                _run(steady="passed:3", broken="failed", flip="passed", regress="failed", skip="skipped"),
                _run(steady="passed:4", broken="failed", flip="failed", regress="failed"),
            ]
        )
        self.by_id = {test.test_id: test for test in self.report.tests}

    def test_multi_run_transitions(self) -> None:
        self.assertEqual(self.by_id["pkg::steady"].classification, STABLE_PASS)
        self.assertEqual(self.by_id["pkg::broken"].classification, STABLE_FAIL)
        self.assertEqual(self.by_id["pkg::flip"].classification, FLAKY)
        self.assertEqual(self.by_id["pkg::regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(self.by_id["pkg::flip"].transitions, 3)
        self.assertEqual(self.by_id["pkg::regress"].transitions, 1)
        self.assertEqual(self.by_id["pkg::flip"].history, (PASSED, FAILED, PASSED, FAILED))

    def test_recovered_test_is_flaky_not_regressed(self) -> None:
        report = analyze_junit_runs([_run(a="failed"), _run(a="passed")])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_exact_pass_rates_and_p95(self) -> None:
        self.assertEqual(self.by_id["pkg::flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(self.by_id["pkg::steady"].pass_rate, Fraction(1))
        self.assertEqual(self.by_id["pkg::broken"].pass_rate, Fraction(0))
        self.assertEqual(self.by_id["pkg::steady"].duration_p95, 4.0)

    def test_p95_nearest_rank(self) -> None:
        runs = [_run(a=f"passed:{i}") for i in range(1, 21)]
        self.assertEqual(analyze_junit_runs(runs).tests[0].duration_p95, 19.0)

    def test_skipped_outcomes_are_excluded_from_rates(self) -> None:
        report = analyze_junit_runs(
            [_run(a="passed", b="skipped"), _run(a="skipped:9", b="skipped"), _run(a="failed")]
        )
        (test,) = report.tests
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 1))
        self.assertEqual(test.transitions, 1)
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.duration_p95, 0.1)
        self.assertEqual(report.never_executed, ("pkg::b",))

    def test_ranking_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [test.test_id for test in self.report.tests],
            ["pkg::flip", "pkg::regress", "pkg::broken", "pkg::steady"],
        )

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", "<testsuites/>"])
        self.assertEqual((report.run_count, report.tests, report.never_executed), (2, (), ()))
        self.assertIn("_no executed tests_", report_to_markdown(report))
        self.assertEqual(json.loads(report_to_json(report))["tests"], [])
        self.assertEqual(analyze_junit_runs([]).run_count, 0)


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            _run(b="passed", a="failed", c="skipped"),
            _run(b="failed", a="failed", c="skipped"),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        text = report_to_json(analyze_junit_runs(self.runs))
        self.assertEqual(text, report_to_json(analyze_junit_runs(self.runs)))
        self.assertEqual(text, json.dumps(json.loads(text), indent=2, sort_keys=True) + "\n")
        payload = json.loads(text)
        self.assertEqual([t["test_id"] for t in payload["tests"]], ["pkg::b", "pkg::a"])
        self.assertEqual(payload["tests"][0]["classification"], NEWLY_REGRESSED)
        self.assertEqual(payload["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(payload["tests"][1]["pass_rate"], "0/2")
        self.assertEqual(payload["never_executed"], ["pkg::c"])

    def test_markdown_table(self) -> None:
        markdown = report_to_markdown(analyze_junit_runs(self.runs))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (2 runs)")
        self.assertEqual(
            lines[4], "| 1 | `pkg::b` | newly_regressed | 1/2 | 1 | 0 | 1 | 0.100 |"
        )
        self.assertEqual(lines[5], "| 2 | `pkg::a` | stable_fail | 0/2 | 2 | 0 | 0 | 0.100 |")
        self.assertEqual(lines[-1], "Never executed: `pkg::c`")

    def test_markdown_escapes_pipes(self) -> None:
        xml = '<testsuite><testcase name="a|b"/></testsuite>'
        self.assertIn("`a\\|b`", report_to_markdown(analyze_junit_runs([xml])))


if __name__ == "__main__":
    unittest.main()
