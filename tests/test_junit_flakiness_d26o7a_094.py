import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7a_094 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitFlakinessError,
    TestExecution,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(cases: dict[str, str], time: str = "1.0") -> str:
    """Build a JUnit report where each case maps to passed/failed/skipped."""
    bodies = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}
    testcases = "".join(
        f'<testcase classname="suite" name="{name}" time="{time}">{bodies[outcome]}</testcase>'
        for name, outcome in cases.items()
    )
    return f'<testsuites><testsuite name="suite">{testcases}</testsuite></testsuites>'


def _classify(*runs: dict[str, str]):
    results = classify_runs([parse_junit_xml(_report(run)) for run in runs])
    return {result.test_id: result for result in results}


class ParseTest(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = (
            '<?xml version="1.0"?><testsuites><testsuite name="a">'
            '<testcase classname="a" name="ok" time="0.5"/>'
            '<testcase classname="a" name="bad" time="1.25"><failure/></testcase>'
            '<testcase classname="a" name="err"><error/></testcase>'
            '<testcase name="skip"><skipped/></testcase>'
            "</testsuite></testsuites>"
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                TestExecution("a.ok", PASSED, 0.5),
                TestExecution("a.bad", FAILED, 1.25),
                TestExecution("a.err", FAILED, 0.0),
                TestExecution("skip", SKIPPED, 0.0),
            ],
        )

    def test_bare_testsuite_root(self) -> None:
        executions = parse_junit_xml('<testsuite><testcase name="t"/></testsuite>')
        self.assertEqual(executions, [TestExecution("t", PASSED, 0.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(
            parse_junit_xml('<testsuites><testsuite name="e" tests="0"/></testsuites>'),
            [],
        )

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitFlakinessError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in ["<testsuites>", "<html/>", '<testsuite><testcase time="x" name="t"/></testsuite>']:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitFlakinessError):
                    parse_junit_xml(payload)


class ClassifyTest(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        results = _classify(
            {"steady": PASSED, "broken": FAILED, "regress": PASSED, "flip": PASSED, "fixed": FAILED},
            {"steady": PASSED, "broken": FAILED, "regress": PASSED, "flip": FAILED, "fixed": PASSED},
            {"steady": PASSED, "broken": FAILED, "regress": FAILED, "flip": PASSED, "fixed": PASSED},
            {"steady": PASSED, "broken": FAILED, "regress": FAILED, "flip": FAILED, "fixed": PASSED},
        )
        self.assertEqual(results["suite.steady"].classification, STABLE_PASS)
        self.assertEqual(results["suite.broken"].classification, STABLE_FAIL)
        self.assertEqual(results["suite.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(results["suite.flip"].classification, FLAKY)
        self.assertEqual(results["suite.fixed"].classification, FLAKY)
        self.assertEqual(results["suite.flip"].transitions, 3)
        self.assertEqual(results["suite.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(results["suite.steady"].pass_rate, Fraction(1))
        self.assertEqual(results["suite.broken"].pass_rate, Fraction(0))

    def test_skipped_runs_are_ignored_for_rates_and_transitions(self) -> None:
        results = _classify(
            {"t": PASSED, "never": SKIPPED},
            {"t": SKIPPED, "never": SKIPPED},
            {"t": PASSED, "never": SKIPPED},
        )
        self.assertEqual(results["suite.t"].classification, STABLE_PASS)
        self.assertEqual(results["suite.t"].skips, 1)
        self.assertEqual(results["suite.t"].transitions, 0)
        self.assertEqual(results["suite.t"].pass_rate, Fraction(1))
        self.assertEqual(results["suite.never"].classification, SKIPPED)
        self.assertIsNone(results["suite.never"].pass_rate)

    def test_test_missing_from_some_runs(self) -> None:
        results = _classify({"a": PASSED}, {"b": FAILED}, {"a": FAILED})
        self.assertEqual(results["suite.a"].classification, NEWLY_REGRESSED)
        self.assertEqual(results["suite.b"].classification, STABLE_FAIL)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestExecution("t", PASSED, float(i))] for i in range(1, 21)]
        runs.append([TestExecution("t", SKIPPED, 999.0)])
        (result,) = classify_runs(runs)
        self.assertEqual(result.duration_p95, 19.0)

    def test_empty_runs(self) -> None:
        self.assertEqual(classify_runs([]), [])
        self.assertEqual(classify_runs([parse_junit_xml("<testsuites/>")]), [])

    def test_ranked_by_flakiness_then_failures(self) -> None:
        results = classify_runs(
            [
                parse_junit_xml(_report({"z": PASSED, "y": FAILED, "x": PASSED, "w": FAILED})),
                parse_junit_xml(_report({"z": FAILED, "y": FAILED, "x": PASSED, "w": FAILED})),
                parse_junit_xml(_report({"z": PASSED, "y": FAILED, "x": PASSED, "w": FAILED})),
            ]
        )
        self.assertEqual(
            [r.test_id for r in results], ["suite.z", "suite.w", "suite.y", "suite.x"]
        )


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ranked = classify_runs(
            [
                parse_junit_xml(_report({"b": PASSED, "a": PASSED})),
                parse_junit_xml(_report({"b": FAILED, "a": PASSED})),
                parse_junit_xml(_report({"b": PASSED, "a": PASSED})),
            ]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        rendered = render_json(self.ranked)
        self.assertEqual(rendered, render_json(list(self.ranked)))
        payload = json.loads(rendered)
        self.assertEqual(
            payload["summary"],
            {FLAKY: 1, NEWLY_REGRESSED: 0, SKIPPED: 0, STABLE_FAIL: 0, STABLE_PASS: 1},
        )
        self.assertEqual([t["test_id"] for t in payload["tests"]], ["suite.b", "suite.a"])
        self.assertEqual(payload["tests"][0]["pass_rate"], "2/3 (66.67%)")
        self.assertEqual(payload["tests"][0]["duration_p95"], 1.0)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(list(payload["tests"][0]), sorted(payload["tests"][0]))

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.ranked).splitlines()
        self.assertEqual(
            lines[0],
            "| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) |",
        )
        self.assertEqual(lines[2], "| 1 | `suite.b` | flaky | 2/3 (66.67%) | 1 | 2 | 1.000 |")
        self.assertEqual(lines[3], "| 2 | `suite.a` | stable_pass | 1/1 (100.00%) | 0 | 0 | 1.000 |")

    def test_markdown_empty(self) -> None:
        self.assertIn("_no tests_", render_markdown([]))


if __name__ == "__main__":
    unittest.main()
