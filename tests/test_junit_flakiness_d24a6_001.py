import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_001 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestOutcome,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(cases: dict[str, str]) -> str:
    """Build a JUnit report from ``{name: status}`` with time 1.0 per case."""
    body = []
    for name, status in cases.items():
        child = {
            PASSED: "",
            FAILED: '<failure message="boom"/>',
            SKIPPED: "<skipped/>",
        }[status]
        body.append(f'<testcase classname="pkg" name="{name}" time="1.0">{child}</testcase>')
    return f'<testsuites><testsuite name="s">{"".join(body)}</testsuite></testsuites>'


def _runs(*reports: dict[str, str]) -> list[tuple[TestOutcome, ...]]:
    return [parse_junit_xml(_report(cases)) for cases in reports]


class ParseJUnitXmlTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = """<?xml version="1.0" encoding="UTF-8"?>
        <testsuites>
          <testsuite name="a">
            <testcase classname="pkg.A" name="test_ok" time="0.25"/>
            <testcase classname="pkg.A" name="test_fail" time="1.5">
              <failure message="nope"/>
            </testcase>
            <testcase classname="pkg.A" name="test_error"><error/></testcase>
          </testsuite>
          <testsuite name="b">
            <testcase name="test_skip" time="0"><skipped/></testcase>
          </testsuite>
        </testsuites>"""
        self.assertEqual(
            parse_junit_xml(xml),
            (
                TestOutcome("pkg.A.test_error", FAILED, 0.0),
                TestOutcome("pkg.A.test_fail", FAILED, 1.5),
                TestOutcome("pkg.A.test_ok", PASSED, 0.25),
                TestOutcome("test_skip", SKIPPED, 0.0),
            ),
        )

    def test_single_testsuite_root(self) -> None:
        xml = '<testsuite name="s"><testcase name="t" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), (TestOutcome("t", PASSED, 2.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuite name="empty" tests="0"/>'), ())

    def test_duplicate_cases_merge_to_most_severe(self) -> None:
        xml = (
            "<testsuite>"
            '<testcase name="t" time="1"/>'
            '<testcase name="t" time="3"><failure/></testcase>'
            '<testcase name="t" time="2"><skipped/></testcase>'
            "</testsuite>"
        )
        self.assertEqual(parse_junit_xml(xml), (TestOutcome("t", FAILED, 3.0),))

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites>&lol;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype testsuites><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitParseError, "DOCTYPE and ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_reports(self) -> None:
        for payload in [
            "<testsuites>",
            "<report/>",
            "<testsuite><testcase/></testsuite>",
            '<testsuite><testcase name="t" time="abc"/></testsuite>',
            '<testsuite><testcase name="t" time="-1"/></testsuite>',
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class ClassifyRunsTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = _runs(
            {"steady": PASSED, "broken": FAILED, "regress": PASSED, "flip": PASSED, "fixed": FAILED},
            {"steady": PASSED, "broken": FAILED, "regress": PASSED, "flip": FAILED, "fixed": PASSED},
            {"steady": PASSED, "broken": FAILED, "regress": FAILED, "flip": PASSED, "fixed": PASSED},
            {"steady": PASSED, "broken": FAILED, "regress": FAILED, "flip": FAILED, "fixed": PASSED},
        )
        report = classify_runs(runs)
        by_name = {test.identifier: test for test in report.tests}
        self.assertEqual(by_name["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(by_name["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(by_name["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_name["pkg.flip"].classification, FLAKY)
        self.assertEqual(by_name["pkg.fixed"].classification, FLAKY)

        self.assertEqual(by_name["pkg.flip"].flips, 3)
        self.assertEqual(by_name["pkg.flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(by_name["pkg.fixed"].pass_rate, Fraction(3, 4))
        self.assertEqual(by_name["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(
            [test.identifier for test in report.tests],
            ["pkg.flip", "pkg.regress", "pkg.fixed", "pkg.broken", "pkg.steady"],
        )
        self.assertEqual(
            report.summary(),
            {FLAKY: 2, NEWLY_REGRESSED: 1, STABLE_FAIL: 1, STABLE_PASS: 1},
        )

    def test_skipped_runs_are_excluded_from_pass_rate(self) -> None:
        runs = _runs(
            {"t": PASSED, "ghost": SKIPPED},
            {"t": SKIPPED, "ghost": SKIPPED},
            {"t": PASSED},
        )
        report = classify_runs(runs)
        (test,) = report.tests
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.statuses, (PASSED, SKIPPED, PASSED))
        self.assertEqual((test.passes, test.failures, test.skips), (2, 0, 1))
        self.assertEqual(test.pass_rate, Fraction(1))
        self.assertEqual(report.skipped_only, ("pkg.ghost",))

    def test_skip_between_pass_and_fail_still_regresses(self) -> None:
        runs = _runs({"t": PASSED}, {"t": SKIPPED}, {"t": FAILED})
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.classification, NEWLY_REGRESSED)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            (TestOutcome("t", PASSED, float(seconds)),) for seconds in range(1, 21)
        ]
        runs.append((TestOutcome("t", SKIPPED, 999.0),))
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)
        (single,) = classify_runs([(TestOutcome("t", PASSED, 0.5),)]).tests
        self.assertEqual(single.duration_p95, 0.5)

    def test_empty_runs(self) -> None:
        report = classify_runs([parse_junit_xml("<testsuites/>")])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (1, (), ()))
        self.assertEqual(classify_runs([]).run_count, 0)


class RenderTests(unittest.TestCase):
    def _report(self):
        return classify_runs(
            _runs(
                {"b|pipe": PASSED, "a": PASSED, "skip": SKIPPED},
                {"b|pipe": FAILED, "a": PASSED, "skip": SKIPPED},
                {"b|pipe": PASSED, "a": PASSED},
            )
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        text = render_json(self._report())
        self.assertEqual(text, render_json(self._report()))
        payload = json.loads(text)
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(payload["skipped_only"], ["pkg.skip"])
        first = payload["tests"][0]
        self.assertEqual(first["identifier"], "pkg.b|pipe")
        self.assertEqual(first["classification"], FLAKY)
        self.assertEqual(first["pass_rate"], "2/3")
        self.assertEqual(first["pass_rate_percent"], 66.67)
        self.assertEqual(first["duration_p95"], 1.0)

    def test_markdown_table(self) -> None:
        markdown = render_markdown(self._report())
        self.assertEqual(
            markdown.splitlines()[4:7],
            [
                "| 1 | `pkg.b\\|pipe` | flaky | 2/3 (66.67%) | 1 | 2 | 0 | 1.000 |",
                "| 2 | `pkg.a` | stable_pass | 1/1 (100.00%) | 0 | 0 | 0 | 1.000 |",
                "",
            ],
        )
        self.assertIn("- `pkg.skip`", markdown)

    def test_markdown_empty_report(self) -> None:
        markdown = render_markdown(classify_runs([]))
        self.assertIn("_no executed tests_", markdown)


if __name__ == "__main__":
    unittest.main()
