import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o3_182 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestCaseResult,
    analyze_junit_runs,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def junit(cases: dict[str, str], durations: dict[str, str] | None = None) -> str:
    """Build a JUnit report where each case maps to pass/fail/error/skip."""
    bodies = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error type='RuntimeError'/>",
        "skip": "<skipped/>",
    }
    durations = durations or {}
    rows = "".join(
        f'<testcase classname="pkg" name="{name}" time="{durations.get(name, "0.1")}">'
        f"{bodies[kind]}</testcase>"
        for name, kind in cases.items()
    )
    return f'<?xml version="1.0"?><testsuites><testsuite name="unit">{rows}</testsuite></testsuites>'


class ParseJUnitRunTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_run(
            junit({"b_fail": "fail", "a_ok": "pass", "c_err": "error", "d_skip": "skip"}, {"a_ok": "1.5"})
        )
        self.assertEqual(
            results,
            (
                TestCaseResult("pkg::a_ok", PASSED, 1.5),
                TestCaseResult("pkg::b_fail", FAILED, 0.1),
                TestCaseResult("pkg::c_err", FAILED, 0.1),
                TestCaseResult("pkg::d_skip", SKIPPED, 0.1),
            ),
        )

    def test_accepts_bare_testsuite_and_bytes(self) -> None:
        xml = b'<testsuite><testcase name="solo" time="0.2"/></testsuite>'
        self.assertEqual(parse_junit_run(xml), (TestCaseResult("solo", PASSED, 0.2),))

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuites><testsuite tests="0"/></testsuites>'), ())

    def test_duplicate_testcase_in_one_run_keeps_worst_outcome(self) -> None:
        xml = (
            "<testsuite>"
            '<testcase name="t" time="0.3"/>'
            '<testcase name="t" time="0.1"><failure/></testcase>'
            "</testsuite>"
        )
        self.assertEqual(parse_junit_run(xml), (TestCaseResult("t", FAILED, 0.3),))

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite name='&lol;'/></testsuites>",
            '<!DOCTYPE t [<!ENTITY ext SYSTEM "file:///etc/passwd">]><testsuite name="&ext;"/>',
            "<!doctype testsuites><testsuites/>",
            '<testsuites><!ENTITY x "y"></testsuites>',
            b'<!DOCTYPE t SYSTEM "http://example.invalid/t.dtd"><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitParseError, "DOCTYPE/ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_input(self) -> None:
        bad_inputs = [
            "<testsuites>",
            "<report/>",
            '<testsuite><testcase name="t" time="soon"/></testsuite>',
            '<testsuite><testcase name="t" time="-1"/></testsuite>',
            '<testsuite><testcase name="t" time="nan"/></testsuite>',
            '<testsuite><testcase classname="pkg"/></testsuite>',
            "<testsuites/>".encode("utf-16"),
        ]
        for bad in bad_inputs:
            with self.subTest(bad=bad):
                with self.assertRaises(JUnitParseError):
                    parse_junit_run(bad)


class ClassifyRunsTests(unittest.TestCase):
    def classify(self, *runs: dict[str, str]):
        report = analyze_junit_runs([junit(run) for run in runs])
        return report, {test.test_id.removeprefix("pkg::"): test for test in report.tests}

    def test_multi_run_transitions(self) -> None:
        report, tests = self.classify(
            {"ok": "pass", "broken": "fail", "regressed": "pass", "flip": "pass", "fixed": "fail"},
            {"ok": "pass", "broken": "error", "regressed": "pass", "flip": "fail", "fixed": "pass"},
            {"ok": "pass", "broken": "fail", "regressed": "fail", "flip": "pass", "fixed": "pass"},
            {"ok": "pass", "broken": "fail", "regressed": "fail", "flip": "fail", "fixed": "pass"},
        )
        self.assertEqual(report.run_count, 4)
        self.assertEqual(tests["ok"].classification, STABLE_PASS)
        self.assertEqual(tests["broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["regressed"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["flip"].classification, FLAKY)
        self.assertEqual(tests["fixed"].classification, FLAKY)
        self.assertEqual(tests["flip"].transitions, 3)
        self.assertEqual(tests["regressed"].transitions, 1)
        self.assertEqual(tests["flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["fixed"].pass_rate, Fraction(3, 4))
        self.assertEqual(tests["broken"].pass_rate, Fraction(0))

    def test_regression_that_recovers_is_flaky(self) -> None:
        _, tests = self.classify({"t": "pass"}, {"t": "fail"}, {"t": "pass"})
        self.assertEqual(tests["t"].classification, FLAKY)

    def test_skipped_runs_are_excluded_from_rates(self) -> None:
        report, tests = self.classify(
            {"t": "pass", "never": "skip"},
            {"t": "skip", "never": "skip"},
            {"t": "fail", "never": "skip"},
        )
        self.assertEqual(tests["t"].classification, NEWLY_REGRESSED)
        self.assertEqual((tests["t"].passed, tests["t"].failed, tests["t"].skipped), (1, 1, 1))
        self.assertEqual(tests["t"].pass_rate, Fraction(1, 2))
        self.assertNotIn("never", tests)
        self.assertEqual(report.skipped_only, ("pkg::never",))

    def test_tests_missing_from_some_runs(self) -> None:
        _, tests = self.classify({"old": "pass"}, {"old": "pass", "new": "fail"})
        self.assertEqual(tests["new"].classification, STABLE_FAIL)
        self.assertEqual(tests["old"].classification, STABLE_PASS)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestCaseResult("t", PASSED, float(seconds))] for seconds in range(1, 21)]
        runs.append([TestCaseResult("t", SKIPPED, 999.0)])
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.duration_p95_s, 19.0)
        (single,) = classify_runs([[TestCaseResult("t", FAILED, 0.25)]]).tests
        self.assertEqual(single.duration_p95_s, 0.25)

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (2, (), ()))
        self.assertEqual(classify_runs([]).tests, ())


class RenderTests(unittest.TestCase):
    RUNS = (
        {"stable": "pass", "flip": "pass", "broken": "fail", "regressed": "pass", "a|b": "fail"},
        {"stable": "pass", "flip": "fail", "broken": "fail", "regressed": "fail", "a|b": "fail"},
        {"stable": "pass", "flip": "pass", "broken": "fail", "regressed": "fail", "a|b": "skip"},
    )

    def report(self):
        return analyze_junit_runs([junit(run) for run in self.RUNS])

    def test_ranking_by_flakiness_then_failures(self) -> None:
        order = [test.test_id for test in self.report().tests]
        self.assertEqual(
            order, ["pkg::flip", "pkg::regressed", "pkg::broken", "pkg::a|b", "pkg::stable"]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        first = render_json(self.report())
        reversed_input = analyze_junit_runs([junit(dict(reversed(run.items()))) for run in self.RUNS])
        self.assertEqual(first, render_json(reversed_input))
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        flip = data["tests"][0]
        self.assertEqual(list(flip), sorted(flip))
        self.assertEqual(flip["test_id"], "pkg::flip")
        self.assertEqual(flip["classification"], FLAKY)
        self.assertEqual(flip["pass_rate_exact"], "2/3")
        self.assertAlmostEqual(flip["pass_rate"], 2 / 3)
        self.assertTrue(first.endswith("}\n"))

    def test_markdown_table(self) -> None:
        markdown = render_markdown(self.report())
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertIn("| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) |", lines)
        self.assertIn("| 1 | `pkg::flip` | flaky | 2/3 | 1 | 2 | 0.100 |", lines)
        self.assertIn("| 4 | `pkg::a\\|b` | stable_fail | 0/2 | 2 | 0 | 0.100 |", lines)
        self.assertEqual(markdown, render_markdown(self.report()))

    def test_markdown_for_empty_report(self) -> None:
        markdown = render_markdown(analyze_junit_runs([junit({"s": "skip"})]))
        self.assertIn("No executed tests.", markdown)
        self.assertIn("- `pkg::s`", markdown)


if __name__ == "__main__":
    unittest.main()
