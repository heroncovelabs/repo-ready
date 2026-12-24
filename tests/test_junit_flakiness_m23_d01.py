import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_m23_d01 import (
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
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(cases: dict[str, str], times: dict[str, str] | None = None) -> str:
    """Build a JUnit report where each case is ``pass``, ``fail``, ``error`` or ``skip``."""
    times = times or {}
    body = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error type='RuntimeError'/>",
        "skip": "<skipped/>",
    }
    testcases = "".join(
        f'<testcase classname="pkg" name="{name}" time="{times.get(name, "1.0")}">'
        f"{body[kind]}</testcase>"
        for name, kind in cases.items()
    )
    return f"<testsuites><testsuite name='unit'>{testcases}</testsuite></testsuites>"


class ParseJunitXmlTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        results = parse_junit_xml(
            _report({"a": "pass", "b": "fail", "c": "error", "d": "skip"}, {"a": "0.25"})
        )
        self.assertEqual(
            [(r.identifier, r.status) for r in results],
            [("pkg.a", PASSED), ("pkg.b", FAILED), ("pkg.c", FAILED), ("pkg.d", SKIPPED)],
        )
        self.assertEqual(results[0].duration, 0.25)

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuite name="x" tests="0"></testsuite>'), ())

    def test_rejects_entity_declarations(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites><testsuite name='&x;'/></testsuites>",
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_and_unexpected_input(self) -> None:
        for payload in ["", "<testsuites>", "<html/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_xml(payload)
        with self.assertRaisesRegex(ValueError, "invalid time"):
            parse_junit_xml(_report({"a": "pass"}, {"a": "nan"}))
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyRunsTests(unittest.TestCase):
    def _classify(self, *runs: dict[str, str]):
        return {
            test.identifier: test
            for test in analyze_junit_runs([_report(run) for run in runs]).tests
        }

    def test_multi_run_transitions(self) -> None:
        tests = self._classify(
            {"steady": "pass", "broken": "fail", "flaky": "pass", "regressed": "pass"},
            {"steady": "pass", "broken": "error", "flaky": "fail", "regressed": "pass"},
            {"steady": "pass", "broken": "fail", "flaky": "pass", "regressed": "fail"},
            {"steady": "pass", "broken": "fail", "flaky": "pass", "regressed": "fail"},
        )
        self.assertEqual(tests["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.flaky"].classification, FLAKY)
        self.assertEqual(tests["pkg.regressed"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.flaky"].flips, 2)
        self.assertEqual(tests["pkg.regressed"].flips, 1)
        self.assertEqual(tests["pkg.flaky"].pass_rate, Fraction(3, 4))
        self.assertEqual(tests["pkg.regressed"].pass_rate, Fraction(1, 2))

    def test_recovered_failure_is_flaky_not_regressed(self) -> None:
        tests = self._classify({"t": "fail"}, {"t": "pass"})
        self.assertEqual(tests["pkg.t"].classification, FLAKY)

    def test_skipped_runs_are_excluded_from_rates(self) -> None:
        report = analyze_junit_runs(
            [
                _report({"t": "pass", "never": "skip"}),
                _report({"t": "skip", "never": "skip"}),
                _report({"t": "fail"}),
            ]
        )
        (test,) = report.tests
        self.assertEqual(test.outcomes, (PASSED, SKIPPED, FAILED))
        self.assertEqual(test.skips, 1)
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(report.never_executed, ("pkg.never",))

    def test_duration_p95_uses_nearest_rank(self) -> None:
        runs = [
            [TestResult("t", PASSED, float(seconds))] for seconds in range(20, 0, -1)
        ]
        runs.append([TestResult("t", SKIPPED, 999.0)])
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.never_executed, ())
        self.assertEqual(json.loads(render_json(report)), {"never_executed": [], "tests": []})


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_junit_runs(
            [
                _report({"z_ok": "pass", "b_fail": "fail", "a_flaky": "pass", "skip": "skip"}),
                _report({"z_ok": "pass", "b_fail": "fail", "a_flaky": "fail", "skip": "skip"}),
                _report({"z_ok": "pass", "b_fail": "fail", "a_flaky": "pass", "skip": "skip"}),
            ]
        )

    def test_ranked_by_flips_then_failures(self) -> None:
        self.assertEqual(
            [test.identifier for test in self.report.tests],
            ["pkg.a_flaky", "pkg.b_fail", "pkg.z_ok"],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        rendered = render_json(self.report)
        self.assertEqual(rendered, render_json(self.report))
        payload = json.loads(rendered)
        self.assertEqual(list(payload), sorted(payload))
        first = payload["tests"][0]
        self.assertEqual(list(first), sorted(first))
        self.assertEqual(first["pass_rate"], "2/3")
        self.assertEqual(first["outcomes"], [PASSED, FAILED, PASSED])
        self.assertEqual(payload["never_executed"], ["pkg.skip"])

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.report).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification"))
        self.assertEqual(lines[2], "| 1 | pkg.a_flaky | flaky | 2 | 1 | 2/3 | 1.000 |")
        self.assertEqual(lines[3], "| 2 | pkg.b_fail | stable_fail | 0 | 3 | 0/3 | 1.000 |")
        self.assertEqual(lines[-1], "Never executed: pkg.skip")

    def test_markdown_escapes_pipes(self) -> None:
        report = classify_runs([[TestResult("a|b", PASSED, None)]])
        self.assertIn("| a\\|b | stable_pass | 0 | 0 | 1/1 | - |", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
