import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o3_155 import (
    FAILED,
    PASSED,
    SKIPPED,
    CaseResult,
    JUnitParseError,
    aggregate_runs,
    analyze_junit_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(cases: dict[str, str]) -> str:
    """Build a JUnit document from ``{name: outcome}`` with 1s durations."""
    body = {
        PASSED: "",
        FAILED: "<failure message='boom'/>",
        SKIPPED: "<skipped/>",
    }
    testcases = "".join(
        f'<testcase classname="pkg" name="{name}" time="1.0">{body[outcome]}</testcase>'
        for name, outcome in cases.items()
    )
    return f"<testsuites><testsuite name='s'>{testcases}</testsuite></testsuites>"


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            "<testsuites><testsuite name='s'>"
            '<testcase classname="a.B" name="ok" time="0.25"/>'
            '<testcase classname="a.B" name="bad" time="1.5"><failure/></testcase>'
            '<testcase name="err"><error/></testcase>'
            '<testcase classname="a.B" name="skip"><skipped/></testcase>'
            "</testsuite></testsuites>"
        )
        self.assertEqual(
            parse_junit_xml(xml.encode()),
            [
                CaseResult("a.B.ok", PASSED, 0.25),
                CaseResult("a.B.bad", FAILED, 1.5),
                CaseResult("err", FAILED, 0.0),
                CaseResult("a.B.skip", SKIPPED, 0.0),
            ],
        )

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml("<testsuite name='empty'></testsuite>"), [])
        report = analyze_junit_runs(["<testsuites/>", "<testsuites></testsuites>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertIn("_no executed tests_", render_markdown(report))

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites><testsuite name='&x;'/></testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<!-- prolog --><!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload.encode())

    def test_rejects_malformed_documents(self) -> None:
        for payload in [
            "<testsuites>",
            "<html/>",
            "<testsuites><testcase/></testsuites>",
            '<testsuites><testcase name="t" time="soon"/></testsuites>',
            '<testsuites><testcase name="t" time="-1"/></testsuites>',
            "<testsuites/>".encode("utf-16"),
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class AggregateTests(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            {"steady": PASSED, "broken": FAILED, "regress": PASSED, "flip": PASSED, "fixed": FAILED},
            {"steady": PASSED, "broken": FAILED, "regress": PASSED, "flip": FAILED, "fixed": PASSED},
            {"steady": PASSED, "broken": FAILED, "regress": FAILED, "flip": PASSED, "fixed": PASSED},
            {"steady": PASSED, "broken": FAILED, "regress": FAILED, "flip": FAILED, "fixed": PASSED},
        ]
        self.report = analyze_junit_runs([_report(run) for run in runs])
        self.by_id = {test.test_id: test for test in self.report.tests}

    def test_multi_run_transitions(self) -> None:
        classes = {test_id: test.classification for test_id, test in self.by_id.items()}
        self.assertEqual(
            classes,
            {
                "pkg.steady": "stable_pass",
                "pkg.broken": "stable_fail",
                "pkg.regress": "newly_regressed",
                "pkg.flip": "flaky",
                "pkg.fixed": "flaky",
            },
        )
        self.assertEqual(self.by_id["pkg.flip"].flips, 3)
        self.assertEqual(self.by_id["pkg.fixed"].flips, 1)

    def test_exact_pass_rates(self) -> None:
        self.assertEqual(self.by_id["pkg.steady"].pass_rate, Fraction(1))
        self.assertEqual(self.by_id["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(self.by_id["pkg.flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(self.by_id["pkg.fixed"].pass_rate, Fraction(3, 4))

    def test_ranked_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [test.test_id for test in self.report.tests],
            ["pkg.flip", "pkg.regress", "pkg.fixed", "pkg.broken", "pkg.steady"],
        )

    def test_skipped_runs_are_ignored(self) -> None:
        runs = [
            [CaseResult("t", PASSED, 1.0), CaseResult("never", SKIPPED, 0.0)],
            [CaseResult("t", SKIPPED, 0.0), CaseResult("never", SKIPPED, 0.0)],
            [CaseResult("t", PASSED, 2.0)],
        ]
        report = aggregate_runs(runs)
        (test,) = report.tests
        self.assertEqual(test.classification, "stable_pass")
        self.assertEqual((test.passes, test.failures, test.skips), (2, 0, 1))
        self.assertEqual(test.pass_rate, Fraction(1))
        self.assertEqual(test.duration_p95, 2.0)
        self.assertEqual(report.skipped_only, ("never",))
        self.assertIn("- `never`", render_markdown(report))

    def test_duplicate_case_in_run_keeps_worst_outcome(self) -> None:
        runs = [[CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 3.0)]]
        (test,) = aggregate_runs(runs).tests
        self.assertEqual((test.passes, test.failures, test.duration_p95), (0, 1, 3.0))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[CaseResult("t", PASSED, float(value))] for value in range(20, 0, -1)]
        (test,) = aggregate_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)


class RenderTests(unittest.TestCase):
    def test_json_is_deterministic_and_sorted(self) -> None:
        runs_a = [_report({"b": PASSED, "a": FAILED}), _report({"a": PASSED, "b": PASSED})]
        runs_b = [_report({"a": FAILED, "b": PASSED}), _report({"b": PASSED, "a": PASSED})]
        rendered = render_json(analyze_junit_runs(runs_a))
        self.assertEqual(rendered, render_json(analyze_junit_runs(runs_b)))
        data = json.loads(rendered)
        self.assertEqual(json.dumps(data, indent=2, sort_keys=True) + "\n", rendered)
        self.assertEqual(data["summary"], {"flaky": 1, "newly_regressed": 0, "stable_fail": 0, "stable_pass": 1})
        self.assertEqual(data["tests"][0]["test_id"], "pkg.a")
        self.assertEqual(data["tests"][0]["pass_rate"], "1/2")

    def test_markdown_table(self) -> None:
        report = analyze_junit_runs([_report({"x|y": FAILED}), _report({"x|y": PASSED})])
        markdown = render_markdown(report)
        self.assertIn("| Rank | Test | Classification |", markdown)
        self.assertIn("| 1 | `pkg.x\\|y` | flaky | 1/2 (50.00%) | 1 | 1 | 1.000 |", markdown)


if __name__ == "__main__":
    unittest.main()
