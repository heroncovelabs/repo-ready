import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o9b_094 import (
    FAILED,
    FLAKY,
    MISSING,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestResult,
    analyze_reports,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)

_CASE_XML = {
    PASSED: '<testcase classname="pkg" name="{name}" time="{time}"/>',
    FAILED: (
        '<testcase classname="pkg" name="{name}" time="{time}">'
        '<failure message="boom"/></testcase>'
    ),
    SKIPPED: (
        '<testcase classname="pkg" name="{name}" time="{time}">'
        "<skipped/></testcase>"
    ),
}


def _report(**outcomes: str) -> str:
    cases = "".join(
        _CASE_XML[outcome].format(name=name, time="0.5")
        for name, outcome in outcomes.items()
    )
    return f'<testsuites><testsuite name="s">{cases}</testsuite></testsuites>'


def _by_id(report):
    return {entry.test_id: entry for entry in report}


class ParseJUnitXmlTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = (
            '<?xml version="1.0"?><testsuites>'
            '<testsuite name="a">'
            '<testcase classname="pkg.A" name="ok" time="1.25"/>'
            '<testcase classname="pkg.A" name="bad"><error/></testcase>'
            "</testsuite>"
            '<testsuite name="b">'
            '<testcase name="skip" time="0"><skipped/></testcase>'
            "</testsuite></testsuites>"
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                TestResult("pkg.A.bad", FAILED, 0.0),
                TestResult("pkg.A.ok", PASSED, 1.25),
                TestResult("skip", SKIPPED, 0.0),
            ],
        )

    def test_accepts_bare_testsuite_root_and_bytes(self) -> None:
        xml = b'<testsuite><testcase classname="c" name="t" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), [TestResult("c.t", PASSED, 2.0)])

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(
            parse_junit_xml('<testsuites><testsuite name="e"/></testsuites>'), []
        )

    def test_repeated_case_keeps_most_severe_outcome(self) -> None:
        xml = (
            "<testsuite>"
            '<testcase name="t" time="1"><failure/></testcase>'
            '<testcase name="t" time="3"/>'
            "</testsuite>"
        )
        self.assertEqual(parse_junit_xml(xml), [TestResult("t", FAILED, 3.0)])

    def test_rejects_internal_entity(self) -> None:
        xml = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE testsuites [<!ENTITY boom "x">]>'
            '<testsuites><testsuite><testcase name="&boom;"/></testsuite></testsuites>'
        )
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(xml)

    def test_rejects_external_entity_and_lowercase_doctype(self) -> None:
        xml = (
            '<!doctype t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            "<testsuites>&xxe;</testsuites>"
        )
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(xml)
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(xml.encode())

    def test_rejects_entity_hidden_by_utf16_encoding(self) -> None:
        xml = (
            '<!DOCTYPE t [<!ENTITY boom "x">]>'
            '<testsuite><testcase name="&boom;"/></testsuite>'
        )
        for encoding in ("utf-16", "utf-16-le"):
            with self.subTest(encoding=encoding), self.assertRaises(JUnitParseError):
                parse_junit_xml(xml.encode(encoding))

    def test_rejects_malformed_documents(self) -> None:
        for xml in (
            "<testsuites>",
            "<html/>",
            '<testsuite><testcase time="1"/></testsuite>',
            '<testsuite><testcase name="t" time="-1"/></testsuite>',
            '<testsuite><testcase name="t" time="nan"/></testsuite>',
            '<testsuite><testcase name="t" time="fast"/></testsuite>',
        ):
            with self.subTest(xml=xml), self.assertRaises(JUnitParseError):
                parse_junit_xml(xml)


class ClassifyRunsTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        reports = [
            _report(steady=PASSED, broken=FAILED, regress=PASSED, flip=PASSED, fixed=FAILED),
            _report(steady=PASSED, broken=FAILED, regress=PASSED, flip=FAILED, fixed=FAILED),
            _report(steady=PASSED, broken=FAILED, regress=FAILED, flip=PASSED, fixed=PASSED),
            _report(steady=PASSED, broken=FAILED, regress=FAILED, flip=FAILED, fixed=PASSED),
        ]
        report = _by_id(analyze_reports(reports))

        self.assertEqual(report["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(report["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(report["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(report["pkg.flip"].classification, FLAKY)
        self.assertEqual(report["pkg.fixed"].classification, FLAKY)

        self.assertEqual(report["pkg.steady"].pass_rate, Fraction(1))
        self.assertEqual(report["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(report["pkg.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(report["pkg.flip"].flip_rate, Fraction(1))
        self.assertEqual(report["pkg.regress"].flip_rate, Fraction(1, 3))

    def test_regression_needs_failure_in_latest_run(self) -> None:
        runs = [
            [TestResult("t", PASSED, 1.0)],
            [TestResult("t", FAILED, 1.0)],
            [TestResult("t", PASSED, 1.0)],
        ]
        self.assertEqual(classify_runs(runs)[0].classification, FLAKY)

    def test_skipped_and_missing_runs_are_ignored(self) -> None:
        runs = [
            [TestResult("t", PASSED, 1.0), TestResult("never", SKIPPED, 0.0)],
            [TestResult("t", SKIPPED, 0.0), TestResult("never", SKIPPED, 0.0)],
            [],
            [TestResult("t", FAILED, 2.0)],
        ]
        (entry,) = classify_runs(runs)
        self.assertEqual(entry.test_id, "t")
        self.assertEqual(entry.classification, NEWLY_REGRESSED)
        self.assertEqual(entry.history, (PASSED, SKIPPED, MISSING, FAILED))
        self.assertEqual((entry.passed, entry.failed, entry.skipped), (1, 1, 1))
        self.assertEqual(entry.pass_rate, Fraction(1, 2))
        self.assertEqual(entry.duration_p95, 2.0)

    def test_empty_runs(self) -> None:
        self.assertEqual(classify_runs([]), [])
        self.assertEqual(analyze_reports(["<testsuites/>", "<testsuite/>"]), [])

    def test_duration_p95_uses_nearest_rank(self) -> None:
        runs = [[TestResult("t", PASSED, float(seconds))] for seconds in range(1, 21)]
        self.assertEqual(classify_runs(runs)[0].duration_p95, 19.0)
        runs.append([TestResult("t", PASSED, 100.0)])
        self.assertEqual(classify_runs(runs)[0].duration_p95, 20.0)

    def test_ranked_by_flip_rate_then_failures_then_id(self) -> None:
        runs = [
            [TestResult(t, o, 0.1) for t, o in pairs]
            for pairs in (
                [("b", PASSED), ("a", PASSED), ("fail", FAILED), ("ok", PASSED)],
                [("b", FAILED), ("a", FAILED), ("fail", FAILED), ("ok", PASSED)],
                [("b", PASSED), ("a", PASSED), ("fail", FAILED), ("ok", PASSED)],
            )
        ]
        ranked = [entry.test_id for entry in classify_runs(runs)]
        self.assertEqual(ranked, ["a", "b", "fail", "ok"])


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.report = classify_runs(
            [
                [TestResult("x|y", PASSED, 0.25), TestResult("z", FAILED, 1.0)],
                [TestResult("x|y", FAILED, 0.5), TestResult("z", FAILED, 1.5)],
            ]
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        rendered = render_json(self.report)
        self.assertEqual(rendered, render_json(list(self.report)))
        payload = json.loads(rendered)
        first = payload["tests"][0]
        self.assertEqual(list(first), sorted(first))
        self.assertEqual(
            first,
            {
                "classification": NEWLY_REGRESSED,
                "duration_p95": 0.5,
                "failed": 1,
                "flip_rate": "1/1",
                "history": [PASSED, FAILED],
                "pass_rate": "1/2",
                "passed": 1,
                "skipped": 0,
                "test_id": "x|y",
            },
        )
        self.assertEqual(payload["tests"][1]["classification"], STABLE_FAIL)

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.report).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification"))
        self.assertEqual(
            lines[2],
            "| 1 | `x\\|y` | newly_regressed | 50.00% | 1 | 1 | 0 | 1.00 | 0.500 |",
        )
        self.assertEqual(
            lines[3],
            "| 2 | `z` | stable_fail | 0.00% | 0 | 2 | 0 | 0.00 | 1.500 |",
        )

    def test_markdown_empty_report(self) -> None:
        self.assertIn("_no executed tests_", render_markdown([]))


if __name__ == "__main__":
    unittest.main()
