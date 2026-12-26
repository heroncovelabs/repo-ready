import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8b_095 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JunitXmlError,
    TestResult,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(**outcomes: str) -> str:
    """Build a JUnit report where each keyword maps a test name to an outcome."""
    bodies = {
        PASSED: "",
        FAILED: "<failure message='boom'/>",
        "error": "<error message='crash'/>",
        SKIPPED: "<skipped/>",
    }
    cases = "".join(
        f"<testcase classname='pkg.mod' name='{name}' time='1.5'>{bodies[outcome]}</testcase>"
        for name, outcome in outcomes.items()
    )
    return f"<testsuites><testsuite name='s'>{cases}</testsuite></testsuites>"


def _results(test_id: str, *outcomes: str) -> list[list[TestResult]]:
    return [[TestResult(test_id, outcome, float(i))] for i, outcome in enumerate(outcomes, 1)]


class ParseTest(unittest.TestCase):
    def test_parses_outcomes_ids_and_durations(self) -> None:
        results = parse_junit_xml(
            _report(test_a=PASSED, test_b=FAILED, test_c="error", test_d=SKIPPED)
        )
        self.assertEqual(
            [(r.test_id, r.outcome, r.duration) for r in results],
            [
                ("pkg.mod::test_a", PASSED, 1.5),
                ("pkg.mod::test_b", FAILED, 1.5),
                ("pkg.mod::test_c", FAILED, 1.5),
                ("pkg.mod::test_d", SKIPPED, 1.5),
            ],
        )

    def test_accepts_single_testsuite_root_and_bytes(self) -> None:
        results = parse_junit_xml(b"<testsuite><testcase name='t'/></testsuite>")
        self.assertEqual(results, [TestResult("t", PASSED, 0.0)])

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml("<testsuites><testsuite name='s'/></testsuites>"), [])
        self.assertEqual(analyze_junit_runs(["<testsuites/>", "<testsuite/>"]), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite name='&lol;'/></testsuites>",
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!ENTITY x "y"><testsuites/>',
            b'<!DOCTYPE t [<!ENTITY a "b">]><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JunitXmlError):
                parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in (
            "<testsuites>",
            "<report/>",
            "<testsuite><testcase/></testsuite>",
            "<testsuite><testcase name='t' time='abc'/></testsuite>",
            b"\xff\xfe<testsuites/>",
        ):
            with self.subTest(payload=payload), self.assertRaises(JunitXmlError):
                parse_junit_xml(payload)


class ClassifyTest(unittest.TestCase):
    def _status(self, *outcomes: str) -> str:
        (summary,) = classify_runs(_results("t", *outcomes))
        return summary.status

    def test_multi_run_transitions(self) -> None:
        self.assertEqual(self._status(PASSED, PASSED, PASSED), STABLE_PASS)
        self.assertEqual(self._status(FAILED, FAILED), STABLE_FAIL)
        self.assertEqual(self._status(PASSED, PASSED, FAILED, FAILED), NEWLY_REGRESSED)
        self.assertEqual(self._status(PASSED, FAILED, PASSED), FLAKY)
        self.assertEqual(self._status(FAILED, PASSED), FLAKY)

    def test_exact_pass_rate_flip_rate_and_p95(self) -> None:
        (summary,) = classify_runs(_results("t", PASSED, FAILED, PASSED))
        self.assertEqual(summary.pass_rate, Fraction(2, 3))
        self.assertEqual(summary.flip_rate, Fraction(1))
        self.assertEqual(summary.transitions, 2)
        self.assertEqual(summary.duration_p95, 3.0)

        runs = [[TestResult("t", PASSED, float(d))] for d in range(1, 21)]
        (summary,) = classify_runs(runs)
        self.assertEqual(summary.duration_p95, 19.0)

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        (summary,) = classify_runs(_results("t", PASSED, SKIPPED, PASSED, SKIPPED))
        self.assertEqual(summary.status, STABLE_PASS)
        self.assertEqual((summary.passed, summary.failed, summary.skipped), (2, 0, 2))
        self.assertEqual(summary.pass_rate, Fraction(1))
        self.assertEqual(summary.duration_p95, 3.0)

        (summary,) = classify_runs(_results("t", PASSED, SKIPPED, FAILED))
        self.assertEqual(summary.status, NEWLY_REGRESSED)

    def test_never_executed_tests_are_omitted(self) -> None:
        self.assertEqual(classify_runs(_results("t", SKIPPED, SKIPPED)), [])

    def test_ranks_by_flip_rate_then_failures_then_id(self) -> None:
        runs = analyze_junit_runs(
            [
                _report(a=PASSED, b=PASSED, c=FAILED, d=PASSED, e=FAILED),
                _report(a=PASSED, b=FAILED, c=FAILED, d=FAILED, e=FAILED),
                _report(a=PASSED, b=PASSED, c=FAILED, d=FAILED, e=FAILED),
            ]
        )
        self.assertEqual(
            [(s.test_id.split("::")[1], s.status) for s in runs],
            [
                ("b", FLAKY),
                ("d", NEWLY_REGRESSED),
                ("c", STABLE_FAIL),
                ("e", STABLE_FAIL),
                ("a", STABLE_PASS),
            ],
        )


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.summaries = classify_runs(
            _results("pkg::flaky|case", PASSED, FAILED, PASSED)
            + _results("pkg::ok", PASSED, PASSED)
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = render_json(self.summaries)
        reordered = classify_runs(
            _results("pkg::ok", PASSED, PASSED)
            + _results("pkg::flaky|case", PASSED, FAILED, PASSED)
        )
        self.assertEqual(text, render_json(reordered))
        payload = json.loads(text)
        self.assertEqual([t["test_id"] for t in payload["tests"]], ["pkg::flaky|case", "pkg::ok"])
        self.assertEqual(list(payload["tests"][0]), sorted(payload["tests"][0]))
        self.assertEqual(payload["tests"][0]["pass_rate"], 2 / 3)
        self.assertEqual(payload["tests"][0]["status"], FLAKY)

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.summaries).splitlines()
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[0].startswith("| Rank | Test | Status |"))
        self.assertEqual(
            lines[2], "| 1 | `pkg::flaky\\|case` | flaky | 66.7% | 2 | 1 | 0 | 2 | 3.000 |"
        )
        self.assertEqual(lines[3], "| 2 | `pkg::ok` | stable_pass | 100.0% | 2 | 0 | 0 | 0 | 2.000 |")

    def test_empty_report(self) -> None:
        self.assertEqual(json.loads(render_json([])), {"tests": []})
        self.assertEqual(len(render_markdown([]).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
