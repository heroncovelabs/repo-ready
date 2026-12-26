import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7b_067 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    UnsafeXMLError,
    analyze_junit_runs,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _suite(**outcomes: str) -> str:
    """Build a JUnit document; values are 'pass', 'fail', 'error' or 'skip'."""
    bodies = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error message='crash'/>",
        "skip": "<skipped/>",
    }
    cases = "".join(
        f"<testcase classname='pkg' name='{name}' time='1.5'>{bodies[outcome]}</testcase>"
        for name, outcome in outcomes.items()
    )
    return f"<testsuites><testsuite name='s'>{cases}</testsuite></testsuites>"


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_run(_suite(a="pass", b="fail", c="error", d="skip"))
        self.assertEqual(
            [(r.test_id, r.status) for r in results],
            [("pkg::a", "passed"), ("pkg::b", "failed"), ("pkg::c", "failed"), ("pkg::d", "skipped")],
        )
        self.assertEqual(results[0].duration, 1.5)

    def test_single_testsuite_root_and_bytes(self) -> None:
        doc = b"<?xml version='1.0' encoding='UTF-8'?><testsuite><testcase name='t'/></testsuite>"
        self.assertEqual(parse_junit_run(doc), [CaseResult("t", "passed", 0.0)])

    def test_empty_suite(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites><testsuite name='s'/></testsuites>"), [])
        report = analyze_junit_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual(report.runs, 2)
        self.assertEqual(report.tests, ())
        self.assertIn("_no executed tests_", render_markdown(report))

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            "<?xml version='1.0'?><!DOCTYPE x [<!ENTITY a 'aaaa'>]><testsuites>&a;</testsuites>",
            "<!doctype testsuites SYSTEM 'file:///etc/passwd'><testsuites/>",
            "<testsuites><!ENTITY a 'x'></testsuites>",
            "<!DOCTYPE x [<!ENTITY a 'a'><!ENTITY b '&a;&a;'>]><testsuites>&b;</testsuites>".encode(),
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(UnsafeXMLError):
                parse_junit_run(payload)

    def test_rejects_non_utf8_bytes_and_malformed_input(self) -> None:
        utf16 = "<!DOCTYPE x><testsuites/>".encode("utf-16")
        for payload in (utf16, "<testsuites>", "<report/>", "<testsuite><testcase name='t' time='x'/></testsuite>"):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_junit_run(payload)


class ClassifyTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _suite(steady="pass", broken="fail", regress="pass", flip="pass", fixed="fail"),
            _suite(steady="pass", broken="fail", regress="pass", flip="fail", fixed="fail"),
            _suite(steady="pass", broken="fail", regress="fail", flip="pass", fixed="pass"),
            _suite(steady="pass", broken="fail", regress="fail", flip="fail", fixed="pass"),
        ]
        report = analyze_junit_runs(runs)
        by_id = {stats.test_id: stats for stats in report.tests}
        self.assertEqual(by_id["pkg::steady"].status, STABLE_PASS)
        self.assertEqual(by_id["pkg::broken"].status, STABLE_FAIL)
        self.assertEqual(by_id["pkg::regress"].status, NEWLY_REGRESSED)
        self.assertEqual(by_id["pkg::flip"].status, FLAKY)
        self.assertEqual(by_id["pkg::fixed"].status, FLAKY)
        self.assertEqual(by_id["pkg::flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(by_id["pkg::flip"].flakiness, Fraction(1))
        self.assertEqual(by_id["pkg::regress"].flakiness, Fraction(1, 3))
        self.assertEqual(
            [stats.test_id for stats in report.tests],
            ["pkg::flip", "pkg::fixed", "pkg::regress", "pkg::broken", "pkg::steady"],
        )

    def test_regression_after_skip_and_failure_first_is_flaky(self) -> None:
        report = analyze_junit_runs([_suite(t="fail"), _suite(t="pass"), _suite(t="fail")])
        self.assertEqual(report.tests[0].status, FLAKY)
        report = analyze_junit_runs([_suite(t="pass"), _suite(t="skip"), _suite(t="fail")])
        self.assertEqual(report.tests[0].status, NEWLY_REGRESSED)

    def test_skipped_runs_are_excluded(self) -> None:
        report = analyze_junit_runs(
            [_suite(a="pass", b="skip"), _suite(a="skip", b="skip"), _suite(a="pass", b="skip")]
        )
        (stats,) = report.tests
        self.assertEqual((stats.test_id, stats.status), ("pkg::a", STABLE_PASS))
        self.assertEqual((stats.passed, stats.failed, stats.skipped), (2, 0, 1))
        self.assertEqual(stats.pass_rate, Fraction(1))
        self.assertEqual(report.skipped_only, ("pkg::b",))

    def test_duplicate_cases_in_run_fail_if_any_failed(self) -> None:
        run = [CaseResult("t", "failed", 1.0), CaseResult("t", "passed", 2.0)]
        (stats,) = classify_runs([run]).tests
        self.assertEqual((stats.status, stats.failed), (STABLE_FAIL, 1))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[CaseResult("t", "passed", float(seconds))] for seconds in range(20, 0, -1)]
        runs.append([CaseResult("t", "skipped", 999.0)])
        (stats,) = classify_runs(runs).tests
        self.assertEqual(stats.duration_p95, 19.0)


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_junit_runs(
            [_suite(b="pass", a="fail", c="skip"), _suite(a="pass", b="fail", c="skip")]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        rendered = render_json(self.report)
        self.assertEqual(rendered, render_json(self.report))
        data = json.loads(rendered)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual([t["test_id"] for t in data["tests"]], ["pkg::a", "pkg::b"])
        self.assertEqual(data["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(data["skipped_only"], ["pkg::c"])

    def test_markdown_table(self) -> None:
        markdown = render_markdown(self.report)
        self.assertIn("| 1 | pkg::a | flaky | 1/2 | 1 | 1 | 1.500 |", markdown)
        self.assertIn("| 2 | pkg::b | newly_regressed | 1/2 | 1 | 1 | 1.500 |", markdown)
        self.assertIn("- pkg::c", markdown)

    def test_markdown_escapes_pipes(self) -> None:
        report = classify_runs([[CaseResult("a|b", "passed", 0.0)]])
        self.assertIn("| a\\|b |", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
