import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_m23_c01 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    TestResult,
    analyze_junit_runs,
    classify_runs,
    parse_junit_run,
    report_to_json,
    report_to_markdown,
)


def _run(**cases: str) -> str:
    """Build a JUnit report where each keyword maps a test name to an outcome."""
    bodies = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error/>",
        "skip": "<skipped/>",
    }
    testcases = "".join(
        f'<testcase classname="pkg" name="{name}" time="0.5">{bodies[outcome]}</testcase>'
        for name, outcome in cases.items()
    )
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{testcases}</testsuite></testsuites>'


class ParseJunitRunTests(unittest.TestCase):
    def test_parses_statuses_durations_and_namespaces(self) -> None:
        xml_text = (
            '<testsuites xmlns="urn:x"><testsuite>'
            '<testcase classname="a.B" name="ok" time="1.25"/>'
            '<testcase classname="a.B" name="bad"><failure/></testcase>'
            '<testcase name="err"><error/></testcase>'
            '<testcase classname="a.B" name="skip"><skipped/></testcase>'
            "</testsuite></testsuites>"
        )
        self.assertEqual(
            parse_junit_run(xml_text),
            (
                TestResult("a.B.ok", PASSED, 1.25),
                TestResult("a.B.bad", FAILED, 0.0),
                TestResult("err", FAILED, 0.0),
                TestResult("a.B.skip", SKIPPED, 0.0),
            ),
        )

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuite name="s" tests="0"></testsuite>'), ())

    def test_rejects_doctype_and_entity_declarations(self) -> None:
        payloads = (
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        )
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_undefined_entity_reference_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuites>&xxe;</testsuites>")

    def test_rejects_malformed_xml_and_unexpected_root(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuites>")
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<html/>")
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]

    def test_rejects_invalid_durations(self) -> None:
        for raw in ("abc", "-1", "nan", "inf"):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    parse_junit_run(f'<testsuite><testcase name="t" time="{raw}"/></testsuite>')


class ClassifyRunsTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = analyze_junit_runs(
            [
                _run(steady="pass", broken="fail", regress="pass", flap="pass", fixed="fail"),
                _run(steady="pass", broken="fail", regress="pass", flap="fail", fixed="pass"),
                _run(steady="pass", broken="error", regress="fail", flap="pass", fixed="pass"),
                _run(steady="pass", broken="fail", regress="fail", flap="fail", fixed="pass"),
            ]
        )
        by_id = {test.test_id: test for test in report.tests}
        self.assertEqual(by_id["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(by_id["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(by_id["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["pkg.flap"].classification, FLAKY)
        self.assertEqual(by_id["pkg.fixed"].classification, FLAKY)

        flap = by_id["pkg.flap"]
        self.assertEqual(flap.outcomes, (PASSED, FAILED, PASSED, FAILED))
        self.assertEqual(flap.pass_rate, Fraction(1, 2))
        self.assertEqual(flap.flakiness, Fraction(1))
        self.assertEqual(by_id["pkg.regress"].flakiness, Fraction(1, 3))
        self.assertEqual(by_id["pkg.steady"].pass_rate, Fraction(1))
        self.assertEqual(by_id["pkg.broken"].pass_rate, Fraction(0))

    def test_ranking_by_flakiness_then_failures_then_id(self) -> None:
        report = analyze_junit_runs(
            [
                _run(steady="pass", broken="fail", regress="pass", flap="pass", fixed="fail"),
                _run(steady="pass", broken="fail", regress="pass", flap="fail", fixed="pass"),
                _run(steady="pass", broken="fail", regress="fail", flap="pass", fixed="pass"),
                _run(steady="pass", broken="fail", regress="fail", flap="fail", fixed="pass"),
            ]
        )
        self.assertEqual(
            [test.test_id for test in report.tests],
            ["pkg.flap", "pkg.regress", "pkg.fixed", "pkg.broken", "pkg.steady"],
        )

    def test_failure_only_in_latest_run_is_newly_regressed(self) -> None:
        report = analyze_junit_runs([_run(t="pass"), _run(t="pass"), _run(t="fail")])
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)
        self.assertEqual(report.tests[0].pass_rate, Fraction(2, 3))

    def test_skipped_outcomes_are_ignored(self) -> None:
        report = analyze_junit_runs(
            [
                _run(t="pass", ghost="skip"),
                _run(t="skip", ghost="skip"),
                _run(t="fail", ghost="skip"),
            ]
        )
        self.assertEqual(report.skipped_only, ("pkg.ghost",))
        (test,) = report.tests
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.outcomes, (PASSED, FAILED))

    def test_skip_between_failures_keeps_stable_fail(self) -> None:
        report = analyze_junit_runs([_run(t="fail"), _run(t="skip"), _run(t="fail")])
        self.assertEqual(report.tests[0].classification, STABLE_FAIL)

    def test_duration_p95_uses_nearest_rank(self) -> None:
        runs = [[TestResult("t", PASSED, float(seconds))] for seconds in range(20, 0, -1)]
        runs.append([TestResult("t", SKIPPED, 999.0)])
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)

    def test_empty_suites_produce_empty_report(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())
        self.assertEqual(classify_runs([]).tests, ())


class RenderingTests(unittest.TestCase):
    def _report(self):
        return analyze_junit_runs(
            [
                _run(b="pass", a="fail", ghost="skip"),
                _run(a="pass", b="fail", ghost="skip"),
            ]
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = report_to_json(self._report())
        self.assertEqual(first, report_to_json(self._report()))
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual([test["test_id"] for test in payload["tests"]], ["pkg.a", "pkg.b"])
        top = payload["tests"][0]
        self.assertEqual(top["rank"], 1)
        self.assertEqual(top["classification"], FLAKY)
        self.assertEqual(top["pass_rate"], 0.5)
        self.assertEqual(top["pass_rate_exact"], "1/2")
        self.assertEqual(top["duration_p95"], 0.5)
        self.assertEqual(payload["tests"][1]["classification"], NEWLY_REGRESSED)
        self.assertEqual(payload["skipped_only"], ["pkg.ghost"])

    def test_markdown_table(self) -> None:
        markdown = report_to_markdown(self._report())
        self.assertIn("| Rank | Test | Classification | Pass rate | Failures | Flakiness | p95 (s) |", markdown)
        self.assertIn("| 1 | `pkg.a` | flaky | 50.00% (1/2) | 1 | 1.00 | 0.500 |", markdown)
        self.assertIn("| 2 | `pkg.b` | newly_regressed | 50.00% (1/2) | 1 | 1.00 | 0.500 |", markdown)
        self.assertIn("- `pkg.ghost`", markdown)
        self.assertEqual(markdown, report_to_markdown(self._report()))

    def test_markdown_escapes_pipes_and_handles_empty_report(self) -> None:
        report = classify_runs([[TestResult("a|b", PASSED, 0.0)]])
        self.assertIn("`a\\|b`", report_to_markdown(report))
        self.assertIn("_no executed tests_", report_to_markdown(classify_runs([])))


if __name__ == "__main__":
    unittest.main()
